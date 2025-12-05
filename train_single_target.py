"""
Training Pipeline for ST-Transformer (Single Target Version)
NEW VERSION for Next.md approach - predicts one player per sample

Key changes from train_st_transformer.py:
1. Each sample = (play, player_to_predict) instead of just play
2. Input shape: [B, T_obs, 22, E] (player_to_predict位置は固定しない)
3. Output shape: [B, T_out, 2] for single player only
4. Uses FactorizedSTTransformerSingleTarget model

Usage:
    # Debug mode (fast iteration)
    python train_single_target.py --debug

    # Full training
    python train_single_target.py
"""

import argparse
import random
from typing import Tuple, Dict, List
import math
import heapq
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from tqdm import tqdm
import json

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("WARNING: wandb not available, logging disabled")

try:
    from muon import Muon
    MUON_AVAILABLE = True
except ImportError:
    MUON_AVAILABLE = False
    print("WARNING: muon not available, will use AdamW instead")

from src.data_loader import (
    load_train_data,
    unify_to_left_direction,
    flip_y_direction,
    get_play_ids,
    build_play_direction_map
)
from src.features import (
    create_basic_features,
    get_feature_columns,
    create_cumulative_displacement_labels_single_player,
    extract_last_known_positions,
    add_player_to_predict_features
)
from src.tensor_utils import (
    create_play_tensor_single_target,
    create_target_tensor_single_player,
    get_target_player_token_index,
    shuffle_player_tokens,
    TemporalHuber,
    cumulative_to_frame_deltas
)
from src.st_transformer import FactorizedSTTransformerSingleTarget
from src.config import Config


def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✓ Random seed fixed to {seed}")


def load_or_create_feature_cache(
    df_input: pd.DataFrame,
    cache_path: Path,
    force_recompute: bool = False,
    is_yflip: bool = False
) -> pd.DataFrame:
    """
    Load cached features if available, otherwise create and persist them.

    Args:
        df_input: Raw input dataframe (already unified to left direction, optionally y-flipped)
        cache_path: Path to cache file (pickle)
        force_recompute: Recompute even if cache exists (e.g., debug mode)
        is_yflip: Whether this is y-flipped data
    """
    if cache_path.exists() and not force_recompute:
        print(f"✓ Loading cached features from {cache_path}")
        return pd.read_pickle(cache_path)

    label = "y-flipped " if is_yflip else ""
    print(f"Creating {label}basic features (this may take some time)...")
    df_features = create_basic_features(df_input.copy())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_features.to_pickle(cache_path)
    print(f"  ✓ {label.capitalize()}feature cache saved to {cache_path}")
    return df_features


def get_warmup_cosine_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    """Create Warmup + Cosine Annealing LR scheduler"""
    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return current_epoch / warmup_epochs
        else:
            progress = (current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def _process_single_play(
    args: Tuple[
        int,
        int,
        pd.DataFrame,
        pd.DataFrame,
        Dict,
        list,
        int,
        int
    ]
) -> Dict:
    """Process one play to create all (play, player) samples (for multiprocessing)."""
    (
        game_id,
        play_id,
        df_features_play,
        df_output_play,
        play_info,
        feature_cols,
        max_timesteps,
        max_players
    ) = args

    result = {
        'samples': [],
        'feature_entry': None,
        'skipped': 0
    }

    if len(df_features_play) == 0 or len(df_output_play) == 0:
        result['skipped'] = 1
        return result

    result['feature_entry'] = ((game_id, play_id), df_features_play)

    players_to_predict = df_features_play[
        df_features_play['player_to_predict'] == True
    ]['nfl_id'].unique()

    for target_player_id in players_to_predict:
        try:
            # Add player_to_predict relative features if enabled
            df_play_with_p2p = df_features_play
            if Config.USE_PLAYER_TO_PREDICT_FEATURES:
                df_play_with_p2p = add_player_to_predict_features(
                    df_features_play.copy(),
                    player_to_predict_id=target_player_id
                )

            feat_tensor, player_mask, frame_mask, player_order = create_play_tensor_single_target(
                df_play_with_p2p,
                feature_cols,
                target_player_id=target_player_id,
                max_players=max_players,
                max_input_frames=Config.WINDOW_SIZE
            )

            # Token index of player_to_predict in fixed layout
            target_player_idx = get_target_player_token_index(player_order, target_player_id)

            dx, dy = create_cumulative_displacement_labels_single_player(
                df_output_play,
                play_info,
                target_player_id=target_player_id
            )

            if len(dx) == 0:
                continue

            target_tensor, target_mask = create_target_tensor_single_player(
                dx, dy, max_timesteps=max_timesteps
            )

            last_position = torch.tensor([
                play_info['last_x'].get(target_player_id, 0.0),
                play_info['last_y'].get(target_player_id, 0.0)
            ], dtype=torch.float32)

            sample_key = (game_id, play_id, target_player_id)
            sample_value = (
                feat_tensor,
                player_mask,
                frame_mask,
                torch.tensor(target_player_idx, dtype=torch.long),
                target_tensor,
                target_mask,
                last_position
            )
            result['samples'].append((sample_key, sample_value))
        except Exception as e:
            print(f"  Warning: Skipping player {target_player_id} in play ({game_id}, {play_id}): {e}")
            continue

    return result


def precompute_player_samples(
    df_features: pd.DataFrame,
    df_input: pd.DataFrame,
    df_output: pd.DataFrame,
    feature_cols: list,
    play_ids: list,
    max_timesteps: int,
    max_players: int,
    num_workers: int = 1,
    is_yflip: bool = False
) -> Tuple[dict, dict, list]:
    """
    Precompute tensors for all (play, player_to_predict) combinations

    Args:
        is_yflip: If True, this is y-flipped data (will add flag to sample keys)

    Returns:
        precomputed_samples: {(game_id, play_id, nfl_id, is_yflip): (feat_tensor, player_mask,
                              frame_mask, target_player_idx, target_tensor,
                              target_mask, last_position)}
        feature_cache: {(game_id, play_id, is_yflip): DataFrame of features}
        player_samples: List of (game_id, play_id, nfl_id, is_yflip) tuples
    """
    label = "y-flipped " if is_yflip else ""
    print(f"\nPrecomputing {label}tensors for all (play, player_to_predict) samples...")

    df_features_proc = df_features.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])
    df_features_proc = df_features_proc.groupby(
        ['game_id', 'play_id', 'nfl_id'],
        sort=False
    ).tail(Config.WINDOW_SIZE)

    df_output_proc = df_output.copy().sort_values(['game_id', 'play_id', 'frame_id'])

    features_by_play = {
        (gid, pid): group.copy()
        for (gid, pid), group in df_features_proc.groupby(['game_id', 'play_id'])
    }
    outputs_by_play = {
        (gid, pid): group.copy()
        for (gid, pid), group in df_output_proc.groupby(['game_id', 'play_id'])
    }
    play_info_by_play = {
        (gid, pid): extract_last_known_positions(df_input, gid, pid)
        for gid, pid in play_ids
    }

    precomputed_samples = {}
    feature_cache = {}
    player_samples = []
    skipped = 0

    def _create_task(game_id: int, play_id: int):
        key = (game_id, play_id)
        input_play = features_by_play.get(key)
        output_play = outputs_by_play.get(key)
        play_info = play_info_by_play.get(key)

        if input_play is None or output_play is None or play_info is None:
            return None

        return (
            game_id,
            play_id,
            input_play,
            output_play,
            play_info,
            feature_cols,
            max_timesteps,
            max_players
        )

    def _merge_result(result: Dict):
        nonlocal skipped
        if result is None:
            return
        skipped += result.get('skipped', 0)

        feature_entry = result.get('feature_entry')
        if feature_entry is not None:
            key, feature_df = feature_entry
            # Add is_yflip flag to feature cache key
            feature_cache[(key[0], key[1], is_yflip)] = feature_df

        for sample_key, sample_value in result.get('samples', []):
            # Add is_yflip flag to sample key
            extended_key = (sample_key[0], sample_key[1], sample_key[2], is_yflip)
            precomputed_samples[extended_key] = sample_value
            player_samples.append(extended_key)

    tasks = []
    for game_id, play_id in play_ids:
        task = _create_task(game_id, play_id)
        if task is None:
            skipped += 1
        else:
            tasks.append(task)

    desc = f"  Preparing {label}plays"
    if num_workers <= 1:
        for task in tqdm(tasks, desc=desc):
            result = _process_single_play(task)
            _merge_result(result)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_process_single_play, task) for task in tasks]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{desc} (multiprocessing)"
            ):
                result = future.result()
                _merge_result(result)

    if skipped > 0:
        print(f"  Skipped {skipped} plays without sufficient data")

    print(f"  Precomputed {len(precomputed_samples)} {label}(play, player) samples from {len(play_ids)} plays")
    return precomputed_samples, feature_cache, player_samples


class NFLSingleTargetDataset(Dataset):
    """Dataset for single-target ST-Transformer training with y-flip and player shuffle augmentation"""

    def __init__(
        self,
        player_samples: list,
        precomputed_samples: dict,
        feature_cache: dict,
        feature_cols: list,
        max_timesteps: int = 55,
        max_players: int = 22,
        scaler: StandardScaler = None,
        fit_scaler: bool = False,
        use_yflip_augmentation: bool = True,
        use_player_shuffle_augmentation: bool = True,
        use_frame_dropout: bool = False,
        use_player_dropout: bool = False,
        frame_dropout_rate: float = 0.3,
        player_dropout_rate: float = 0.2,
        min_frames: int = 3,
        min_players: int = 10,
        seed: int = None
    ):
        """
        Args:
            player_samples: List of (game_id, play_id, nfl_id, is_yflip) tuples
            precomputed_samples: Dict with (game_id, play_id, nfl_id, is_yflip) keys
            use_yflip_augmentation: If True, randomly choose between normal and y-flipped samples during training
            use_player_shuffle_augmentation: If True, randomly shuffle player tokens (except Targeted Receiver & Passer)
            use_frame_dropout: If True, randomly drop frames during training
            use_player_dropout: If True, randomly drop players during training
            frame_dropout_rate: Probability to drop each frame (0.0-1.0)
            player_dropout_rate: Probability to drop each player (0.0-1.0)
            min_frames: Minimum number of frames to keep after dropout
            min_players: Minimum number of players to keep after dropout
            seed: Random seed for reproducible augmentation (if None, non-reproducible)
        """
        self.player_samples = player_samples
        self.precomputed_samples = precomputed_samples
        self.feature_cache = feature_cache
        self.feature_cols = feature_cols
        self.max_timesteps = max_timesteps
        self.max_players = max_players
        self.scaler = scaler
        self.use_yflip_augmentation = use_yflip_augmentation
        self.use_player_shuffle_augmentation = use_player_shuffle_augmentation
        self.use_frame_dropout = use_frame_dropout
        self.use_player_dropout = use_player_dropout
        self.frame_dropout_rate = frame_dropout_rate
        self.player_dropout_rate = player_dropout_rate
        self.min_frames = min_frames
        self.min_players = min_players

        # Create seeded RNG for reproducible augmentation
        self.rng = np.random.default_rng(seed)

        if fit_scaler:
            self.scaler = self.scaler or StandardScaler()
            self._fit_scaler()

        self._cache_scaler_tensors()

    def _fit_scaler(self):
        """Fit scaler on cached feature data"""
        # Use ONLY fold's training samples to avoid data leakage.
        # Also rely on precomputed tensors so p2p列を含む全特徴でスケーリング。
        sum_vec = None
        sumsq_vec = None
        count = 0

        for sample_key in self.player_samples:
            sample_val = self.precomputed_samples.get(sample_key)
            if sample_val is None:
                continue
            feat_tensor = sample_val[0]  # [T, P, E]
            player_mask = sample_val[1]   # [P]
            frame_mask = sample_val[2]    # [T]

            # Convert to numpy and apply masks to remove padding tokens
            feat_np = feat_tensor.detach().cpu().numpy() if isinstance(feat_tensor, torch.Tensor) else np.array(feat_tensor)
            pm_np = player_mask.detach().cpu().numpy() if isinstance(player_mask, torch.Tensor) else np.array(player_mask)
            fm_np = frame_mask.detach().cpu().numpy() if isinstance(frame_mask, torch.Tensor) else np.array(frame_mask)

            valid_mask = np.outer(fm_np.astype(bool), pm_np.astype(bool))  # [T, P]
            if not valid_mask.any():
                continue

            flat = feat_np.reshape(-1, feat_np.shape[-1])[valid_mask.reshape(-1)]

            if sum_vec is None:
                sum_vec = np.zeros(flat.shape[1], dtype=np.float64)
                sumsq_vec = np.zeros(flat.shape[1], dtype=np.float64)

            sum_vec += flat.sum(axis=0)
            sumsq_vec += (flat ** 2).sum(axis=0)
            count += flat.shape[0]

        if count == 0 or sum_vec is None:
            raise ValueError("No feature data available to fit StandardScaler")

        mean = sum_vec / count
        var = (sumsq_vec / count) - (mean ** 2)
        scale = np.sqrt(np.maximum(var, 1e-12))

        self.scaler = self.scaler or StandardScaler()
        # Manually set attributes to avoid holding all samples in memory
        self.scaler.mean_ = mean
        self.scaler.var_ = var
        self.scaler.scale_ = scale
        self.scaler.n_samples_seen_ = np.array([count])
        self.scaler.n_features_in_ = mean.shape[0]
        self.scaler.feature_names_in_ = np.array(self.feature_cols)
        print(f"  StandardScaler fitted on {count} samples (fold-specific)")

    def _cache_scaler_tensors(self):
        """Cache scaler parameters as tensors"""
        self.scaler_mean_tensor = None
        self.scaler_scale_tensor = None

        if self.scaler is None or not hasattr(self.scaler, 'mean_'):
            return

        mean = torch.tensor(self.scaler.mean_, dtype=torch.float32).view(1, 1, 1, -1)
        scale = torch.tensor(self.scaler.scale_, dtype=torch.float32).view(1, 1, 1, -1)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)

        self.scaler_mean_tensor = mean
        self.scaler_scale_tensor = scale

    def __len__(self):
        return len(self.player_samples)

    def __getitem__(self, idx):
        sample_key = self.player_samples[idx]
        sample_key_used = sample_key

        # If y-flip augmentation is enabled and this is a training sample (is_yflip=False),
        # randomly choose between normal and y-flipped version
        if self.use_yflip_augmentation and len(sample_key_used) == 4:
            game_id, play_id, nfl_id, is_yflip = sample_key_used
            # Only apply random flip if the original sample is not already flipped
            if not is_yflip and random.random() < 0.5:
                # Use y-flipped version
                yflip_key = (game_id, play_id, nfl_id, True)
                if yflip_key in self.precomputed_samples:
                    sample_key_used = yflip_key

        # Get the precomputed sample
        feat_tensor, player_mask, frame_mask, target_player_idx, target_tensor, target_mask, last_position = self.precomputed_samples[sample_key_used]

        # IMPORTANT: Clone tensors to avoid modifying cached data
        feat_tensor = feat_tensor.clone()
        player_mask = player_mask.clone()
        frame_mask = frame_mask.clone()

        # Step 1: Apply dropout augmentation BEFORE scaling
        # This ensures dropped tokens remain zero after scaling
        if self.use_frame_dropout:
            from src.tensor_utils import apply_frame_dropout
            feat_tensor, frame_mask = apply_frame_dropout(
                feat_tensor,
                frame_mask,
                dropout_rate=self.frame_dropout_rate,
                min_frames=self.min_frames,
                protect_last=True,
                rng=self.rng
            )

        # Apply player dropout augmentation if enabled
        # Protect only the player_to_predict; others (including TR/QB) can be dropped
        if self.use_player_dropout:
            from src.tensor_utils import apply_player_dropout
            target_idx_value = target_player_idx.item() if isinstance(target_player_idx, torch.Tensor) else target_player_idx
            protected_indices = [target_idx_value]  # player_to_predict only
            feat_tensor, player_mask = apply_player_dropout(
                feat_tensor,
                player_mask,
                protected_indices=protected_indices,
                dropout_rate=self.player_dropout_rate,
                min_players=self.min_players,
                rng=self.rng
            )

        # Step 2: Apply StandardScaler AFTER dropout
        # This way, dropped tokens (already 0) will become -mean/scale
        if self.scaler_mean_tensor is not None and self.scaler_scale_tensor is not None:
            # Ensure scaler tensors match feat_tensor dimensions
            # scaler tensors are [1, 1, 1, F], need to match [T, P, F]
            mean = self.scaler_mean_tensor.squeeze(0).squeeze(0)  # [1, F]
            scale = self.scaler_scale_tensor.squeeze(0).squeeze(0)  # [1, F]
            feat_tensor = (feat_tensor - mean) / scale

        # Step 3: Re-zero padding tokens using masks
        # CRITICAL: Ensure padding remains exactly 0 after scaling
        # This prevents the model from learning spurious patterns from scaled padding values
        # IMPORTANT: Use actual player dimension from feat_tensor, not player_mask length
        T, P_actual, F = feat_tensor.shape

        # Create combined mask: [T, P_actual] where True = valid token
        # frame_mask: [T], player_mask: [22] -> slice to [P_actual]
        player_mask_sliced = player_mask[:P_actual]  # [P_actual]
        combined_mask = frame_mask.unsqueeze(1) & player_mask_sliced.unsqueeze(0)  # [T, P_actual]

        # Expand to features dimension: [T, P_actual, F]
        combined_mask = combined_mask.unsqueeze(2)  # [T, P_actual, 1]

        # Zero out invalid tokens
        feat_tensor = feat_tensor * combined_mask.float()

        # Step 4: Apply player shuffle augmentation AFTER scaling and re-zeroing
        if self.use_player_shuffle_augmentation:
            # Shuffle player tokens while preserving structure
            feat_tensor, player_mask, target_player_idx = shuffle_player_tokens(
                feat_tensor,
                player_mask,
                target_player_idx,
                rng=self.rng
            )
            # Convert shuffled index back to tensor (use recommended method)
            if not isinstance(target_player_idx, torch.Tensor):
                target_player_idx = torch.as_tensor(target_player_idx, dtype=torch.long)

        return feat_tensor, player_mask, frame_mask, target_player_idx, target_tensor, target_mask, last_position, sample_key_used

    def collate_fn(self, batch):
        """Custom collate function"""
        feat_tensors, player_masks, frame_masks, target_indices, target_tensors, target_masks, last_positions, sample_keys = zip(*batch)

        input_batch = torch.stack(feat_tensors)
        player_mask = torch.stack(player_masks)
        frame_mask = torch.stack(frame_masks)
        target_indices = torch.stack(target_indices)
        target_batch = torch.stack(target_tensors)
        target_mask = torch.stack(target_masks)
        batch_last_positions = torch.stack(last_positions)
        batch_sample_keys = list(sample_keys)

        # StandardScaler is now applied in __getitem__ before dropout
        # This ensures dropped features remain zero instead of becoming -mean/scale

        return (
            input_batch,
            player_mask,
            frame_mask,
            target_indices,
            target_batch,
            target_mask,
            batch_last_positions,
            batch_sample_keys
        )


def train_epoch(model, dataloader, optimizer, loss_fn, use_cumsum_loss: bool, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(dataloader, desc="Training")
    for input_batch, player_mask, frame_mask, target_indices, target_batch, target_mask, last_positions, _sample_keys in pbar:
        input_batch = input_batch.to(device)
        player_mask = player_mask.to(device)
        frame_mask = frame_mask.to(device)
        target_indices = target_indices.to(device)
        target_batch = target_batch.to(device)
        target_mask = target_mask.to(device)

        # Forward pass
        predictions = model(
            input_batch,
            target_player_idx=target_indices,
            player_mask=player_mask,
            frame_mask=frame_mask
        )
        # predictions: [B, T_out, 2]
        # target_batch: [B, T_out, 2]
        # target_mask: [B, T_out]

        # Compute frame-to-frame loss
        frame_predictions = cumulative_to_frame_deltas(predictions)
        frame_targets = cumulative_to_frame_deltas(target_batch)
        if use_cumsum_loss:
            loss = loss_fn(predictions, target_batch, target_mask)
        else:
            loss = loss_fn(frame_predictions, frame_targets, target_mask)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = input_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        pbar.set_postfix({'loss': loss.item()})

    return total_loss / total_samples


def _consider_top_frame(
    heap,
    entry,
    top_k: int = 10
):
    """Keep the top-K frames with the largest loss in a min-heap."""
    if len(heap) < top_k:
        heapq.heappush(heap, (entry['loss'], entry))
    elif entry['loss'] > heap[0][0]:
        heapq.heapreplace(heap, (entry['loss'], entry))


def validate(model, dataloader, loss_fn_frame, loss_fn_cumsum, device, top_k: int = 10):
    """Validate on validation set."""
    model.eval()
    total_frame_loss = 0.0
    total_cumsum_loss = 0.0
    total_rmse = 0.0
    total_samples = 0
    top_frames_heap = []

    with torch.no_grad():
        for input_batch, player_mask, frame_mask, target_indices, target_batch, target_mask, last_positions, sample_keys in dataloader:
            input_batch = input_batch.to(device)
            player_mask = player_mask.to(device)
            frame_mask = frame_mask.to(device)
            target_indices = target_indices.to(device)
            target_batch = target_batch.to(device)
            target_mask = target_mask.to(device)
            last_positions = last_positions.to(device)

            predictions = model(
                input_batch,
                target_player_idx=target_indices,
                player_mask=player_mask,
                frame_mask=frame_mask
            )

            frame_predictions = cumulative_to_frame_deltas(predictions)
            frame_targets = cumulative_to_frame_deltas(target_batch)

            frame_loss = loss_fn_frame(frame_predictions, frame_targets, target_mask)
            cumsum_loss = loss_fn_cumsum(predictions, target_batch, target_mask)

            # Compute RMSE (Kaggle format)
            pred_pos = last_positions.unsqueeze(1) + predictions
            true_pos = last_positions.unsqueeze(1) + target_batch
            euclidean_dist = torch.sqrt(((pred_pos - true_pos) ** 2).sum(dim=-1))
            valid_dist = euclidean_dist[target_mask].cpu().numpy()
            if len(valid_dist) > 0:
                rmse = np.sqrt(np.mean(valid_dist ** 2) / 2.0)
            else:
                rmse = 0.0

            batch_size = input_batch.size(0)
            total_frame_loss += frame_loss.item() * batch_size
            total_cumsum_loss += cumsum_loss.item() * batch_size
            total_rmse += rmse * batch_size
            total_samples += batch_size

            # Collect top frame-to-frame errors for debugging
            frame_diff = frame_predictions - frame_targets
            frame_errors = torch.sqrt(torch.sum(frame_diff ** 2, dim=-1))
            abs_err = torch.abs(frame_diff)
            delta = loss_fn_frame.delta
            huber = torch.where(
                abs_err <= delta,
                0.5 * frame_diff * frame_diff,
                delta * (abs_err - 0.5 * delta)
            )
            frame_loss_map = huber.sum(dim=-1)

            # Move data to CPU for heap tracking
            valid_mask = target_mask.cpu().numpy()
            frame_loss_np = frame_loss_map.cpu().numpy()
            frame_error_np = frame_errors.cpu().numpy()
            sample_keys = list(sample_keys)

            for batch_idx in range(batch_size):
                key = sample_keys[batch_idx]
                for frame_idx in range(target_mask.size(1)):
                    if not valid_mask[batch_idx, frame_idx]:
                        continue
                    entry = {
                        'sample_key': key,
                        'frame_idx': int(frame_idx),
                        'loss': float(frame_loss_np[batch_idx, frame_idx]),
                        'error': float(frame_error_np[batch_idx, frame_idx])
                    }
                    _consider_top_frame(top_frames_heap, entry, top_k=top_k)

    avg_frame_loss = total_frame_loss / total_samples
    avg_cumsum_loss = total_cumsum_loss / total_samples
    avg_rmse = total_rmse / total_samples
    sorted_top_frames = [
        entry for _, entry in sorted(top_frames_heap, key=lambda x: x[0], reverse=True)
    ]

    return avg_frame_loss, avg_cumsum_loss, avg_rmse, sorted_top_frames


def train_fold(
    fold: int,
    train_dataset: NFLSingleTargetDataset,
    val_dataset: NFLSingleTargetDataset = None,
    model_config: dict = None,
    train_config: dict = None,
    save_dir: Path = None,
    use_wandb: bool = True
):
    """Train one fold"""
    print(f"\n{'='*80}")
    mode_label = f"Fold {fold}" if val_dataset is not None else "Full data"
    print(f"Training {mode_label}")
    print(f"{'='*80}")

    # Initialize wandb
    exe_name = Config.EXE_NAME
    if use_wandb and WANDB_AVAILABLE:
        run = wandb.init(
            project="NFL_ST-transformer",
            group=f"{exe_name}_SingleTarget_CV{train_config.get('n_folds', 5)}",
            name=f"fold{fold}",
            config={**model_config, **{k: v for k, v in train_config.items() if k != 'device'}, 'fold': fold},
            reinit=True
        )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=0,
        collate_fn=train_dataset.collate_fn
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=train_config['batch_size'],
            shuffle=False,
            num_workers=0,
            collate_fn=val_dataset.collate_fn
        )

    # Create model
    model = FactorizedSTTransformerSingleTarget(**model_config)
    model = model.to(train_config['device'])
    print(f"Using FactorizedSTTransformerSingleTarget (single player output)")

    # Optimizer
    if MUON_AVAILABLE and train_config.get('use_muon', True):
        optimizer = Muon(model.parameters(), lr=train_config['learning_rate'], momentum=0.95)
        print("Using MUON optimizer")
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config['learning_rate'],
            weight_decay=train_config['weight_decay']
        )
        print("Using AdamW optimizer")

    loss_fn_frame = TemporalHuber(delta=0.5, time_decay=0.0)
    loss_fn_cumsum = TemporalHuber(delta=0.5, time_decay=0.03)

    warmup_epochs = train_config.get('warmup_epochs', 5)
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=warmup_epochs, total_epochs=train_config['epochs'])
    print(f"Using Warmup ({warmup_epochs} epochs) + Cosine Annealing scheduler")

    # Training loop
    best_metric = float('inf')
    best_val_cumsum_loss = float('inf') if val_loader is not None else None
    best_val_rmse = float('inf') if val_loader is not None else None
    patience_counter = 0

    switch_start_epoch = max(0, train_config['epochs'] - train_config.get('cumsum_switch_epochs', 0))
    for epoch in range(train_config['epochs']):
        print(f"\nEpoch {epoch+1}/{train_config['epochs']}")

        use_cumsum_loss = epoch >= switch_start_epoch
        active_loss_fn = loss_fn_cumsum if use_cumsum_loss else loss_fn_frame
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            active_loss_fn,
            use_cumsum_loss,
            train_config['device']
        )
        loss_label = 'Cumsum Loss' if use_cumsum_loss else 'Frame Loss'
        print(f"  Train {loss_label}: {train_loss:.6f}")

        val_frame_loss = val_cumsum_loss = val_rmse = None
        top_frames = []
        if val_loader is not None:
            val_frame_loss, val_cumsum_loss, val_rmse, top_frames = validate(
                model,
                val_loader,
                loss_fn_frame,
                loss_fn_cumsum,
                train_config['device']
            )
            print(f"  Val Frame Loss: {val_frame_loss:.6f}, Val Cumsum Loss: {val_cumsum_loss:.6f}, Val RMSE: {val_rmse:.6f}")

        if val_loader is not None and (epoch + 1) % 10 == 0 and top_frames:
            print("  Top frame-to-frame errors:")
            for rank, entry in enumerate(top_frames[:10], start=1):
                game_id, play_id, player_id, is_yflip = entry['sample_key']
                print(
                    f"    {rank:2d}. Game {game_id}, Play {play_id}, "
                    f"Player {player_id} (yflip={is_yflip}) Frame {entry['frame_idx']}: "
                    f"loss={entry['loss']:.4f}, error={entry['error']:.4f}"
                )

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Learning rate: {current_lr:.6f}")

        if use_wandb and WANDB_AVAILABLE:
            log_dict = {
                'epoch': epoch + 1,
                'train_frame_loss': train_loss,
                'learning_rate': current_lr
            }
            if val_loader is not None:
                log_dict.update({
                    'val_frame_loss': val_frame_loss,
                    'val_cumsum_loss': val_cumsum_loss,
                    'val_rmse': val_rmse
                })
            wandb.log(log_dict)

        improved = False
        if val_loader is not None:
            if val_rmse < best_val_rmse:
                improved = True
                best_val_rmse = val_rmse
                best_val_cumsum_loss = val_cumsum_loss
        else:
            if train_loss < best_metric:
                improved = True
                best_metric = train_loss

        if improved:
            patience_counter = 0
            torch.save(model.state_dict(), save_dir / f"model_fold{fold}.pt")
            import joblib
            if train_dataset.scaler is not None:
                joblib.dump(train_dataset.scaler, save_dir / f"scaler_fold{fold}.pkl")
            if val_loader is not None:
                print(f"  ✓ Best model saved (RMSE: {best_val_rmse:.6f})")
            else:
                print(f"  ✓ Best model saved (train loss {best_metric:.6f})")

            if use_wandb and WANDB_AVAILABLE and val_loader is not None:
                wandb.log({'best_val_cumsum_loss': best_val_cumsum_loss, 'best_val_rmse': best_val_rmse})
        else:
            patience_counter += 1
            if val_loader is not None and patience_counter >= train_config['patience']:
                print(f"  Early stopping triggered")
                break

    if use_wandb and WANDB_AVAILABLE:
        if best_val_cumsum_loss is not None and best_val_rmse is not None:
            wandb.run.summary['best_val_cumsum_loss'] = best_val_cumsum_loss
            wandb.run.summary['best_val_rmse'] = best_val_rmse
        wandb.finish()

    return best_val_cumsum_loss, best_val_rmse


def main(args):
    set_seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Save directory: {save_dir}")

    print(f"\n{'='*80}")
    print("Loading Data")
    print(f"{'='*80}")

    train_input, train_output, _ = load_train_data(debug=args.debug, debug_size=args.debug_size)
    direction_map = build_play_direction_map(train_input)
    train_input = unify_to_left_direction(train_input, is_output=False)
    train_output = unify_to_left_direction(train_output, is_output=True, direction_map=direction_map)

    # Create y-flipped versions for data augmentation
    if args.use_yflip_augmentation:
        print("\nCreating y-flipped data for augmentation...")
        train_input_yflip = flip_y_direction(train_input, is_output=False)
        train_output_yflip = flip_y_direction(train_output, is_output=True)
        print("✓ Y-flipped data created")

    input_plays = set(get_play_ids(train_input))
    output_plays = set(get_play_ids(train_output))
    valid_plays = sorted(input_plays & output_plays)

    print(f"Valid plays: {len(valid_plays)}")

    feature_cols = get_feature_columns()
    print(f"Number of features: {len(feature_cols)}")

    # Load cached features (skip in debug unless forced)
    feature_cache_dir = Path(args.feature_cache_dir)
    cache_name = args.feature_cache_name
    if args.debug:
        cache_name = f"debug_{cache_name}"
    feature_cache_path = feature_cache_dir / cache_name
    force_feature_cache = args.force_feature_cache or args.debug

    df_features = load_or_create_feature_cache(
        train_input,
        feature_cache_path,
        force_recompute=force_feature_cache,
        is_yflip=False
    )

    # Precompute all (play, player) samples for normal data
    precomputed_samples, feature_cache, player_samples = precompute_player_samples(
        df_features,
        train_input,
        train_output,
        feature_cols,
        valid_plays,
        max_timesteps=args.max_timesteps,
        max_players=Config.MAX_PLAYER,
        num_workers=args.precompute_workers,
        is_yflip=False
    )

    # Precompute y-flipped samples if augmentation is enabled
    if args.use_yflip_augmentation:
        # Load or create y-flipped feature cache
        cache_name_yflip = cache_name.replace('.pkl', '_yflip.pkl')
        feature_cache_path_yflip = feature_cache_dir / cache_name_yflip

        df_features_yflip = load_or_create_feature_cache(
            train_input_yflip,
            feature_cache_path_yflip,
            force_recompute=force_feature_cache,
            is_yflip=True
        )

        # Precompute y-flipped samples
        precomputed_samples_yflip, feature_cache_yflip, player_samples_yflip = precompute_player_samples(
            df_features_yflip,
            train_input_yflip,
            train_output_yflip,
            feature_cols,
            valid_plays,
            max_timesteps=args.max_timesteps,
            max_players=Config.MAX_PLAYER,
            num_workers=args.precompute_workers,
            is_yflip=True
        )

        # Merge y-flipped samples into main dictionaries
        precomputed_samples.update(precomputed_samples_yflip)
        feature_cache.update(feature_cache_yflip)
        print(f"\n✓ Total samples with y-flip augmentation: {len(precomputed_samples)}")
        print(f"  Normal samples: {len(player_samples)}")
        print(f"  Y-flipped samples: {len(player_samples_yflip)}")

    print(f"Total player samples (base): {len(player_samples)}")

    model_config = {
        'input_dim': len(feature_cols),
        'd_model': args.d_model,
        'nhead': args.nhead,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'max_timesteps': args.max_timesteps
    }

    train_config = {
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'epochs': args.epochs,
        'cumsum_switch_epochs': max(0, args.cumsum_switch_epochs),
        'patience': args.patience,
        'n_folds': args.n_folds,
        'warmup_epochs': args.warmup_epochs,
        'use_muon': args.use_muon,
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    }

    print(f"✓ Device: {train_config['device']}")
    print(f"✓ wandb logging: {'enabled' if args.use_wandb and WANDB_AVAILABLE else 'disabled'}")

    if args.skip_validation:
        print("\n⚠️  Skip validation: training on full dataset without CV folds")
        train_dataset = NFLSingleTargetDataset(
            player_samples, precomputed_samples, feature_cache, feature_cols,
            max_timesteps=args.max_timesteps, max_players=Config.MAX_PLAYER,
            fit_scaler=True,
            use_yflip_augmentation=args.use_yflip_augmentation,
            use_player_shuffle_augmentation=args.use_player_shuffle_augmentation,
            use_frame_dropout=args.use_frame_dropout,
            use_player_dropout=args.use_player_dropout,
            frame_dropout_rate=args.frame_dropout_rate,
            player_dropout_rate=args.player_dropout_rate,
            min_frames=args.min_frames,
            min_players=args.min_players,
            seed=args.seed
        )
        train_fold(
            fold=0,
            train_dataset=train_dataset,
            val_dataset=None,
            model_config=model_config,
            train_config=train_config,
            save_dir=save_dir,
            use_wandb=args.use_wandb
        )
        print(f"\n⚠️  Full-data training complete. Models saved to {save_dir}")
        return

    # Extract game_ids for GroupKFold (group by game to prevent leakage)
    # Use only normal samples for splitting (y-flipped samples will be available during training)
    sample_df = pd.DataFrame(
        [(g, p, n) for g, p, n, _ in player_samples],
        columns=['game_id', 'play_id', 'nfl_id']
    )
    game_ids = sample_df['game_id'].values

    # Cross-validation
    print(f"\n{'='*80}")
    print(f"Starting {args.n_folds}-Fold Cross-Validation")
    print(f"{'='*80}")

    gkf = GroupKFold(n_splits=args.n_folds)
    cv_results = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(player_samples, groups=game_ids), 1):
        train_samples = [player_samples[i] for i in train_idx]
        val_samples = [player_samples[i] for i in val_idx]

        print(f"\nFold {fold}: {len(train_samples)} train samples, {len(val_samples)} val samples")

        train_dataset = NFLSingleTargetDataset(
            train_samples, precomputed_samples, feature_cache, feature_cols,
            max_timesteps=args.max_timesteps, max_players=Config.MAX_PLAYER,
            fit_scaler=True,
            use_yflip_augmentation=args.use_yflip_augmentation,
            use_player_shuffle_augmentation=args.use_player_shuffle_augmentation,
            use_frame_dropout=args.use_frame_dropout,
            use_player_dropout=args.use_player_dropout,
            frame_dropout_rate=args.frame_dropout_rate,
            player_dropout_rate=args.player_dropout_rate,
            min_frames=args.min_frames,
            min_players=args.min_players,
            seed=args.seed  # Pass seed for reproducible augmentation
        )

        val_dataset = NFLSingleTargetDataset(
            val_samples, precomputed_samples, feature_cache, feature_cols,
            max_timesteps=args.max_timesteps, max_players=Config.MAX_PLAYER,
            scaler=train_dataset.scaler,
            use_yflip_augmentation=False,  # No augmentation for validation
            use_player_shuffle_augmentation=False,
            use_frame_dropout=False,  # No dropout for validation
            use_player_dropout=False,
            seed=None  # No need for seed in validation (no augmentation)
        )

        val_loss, val_rmse = train_fold(
            fold, train_dataset, val_dataset, model_config, train_config, save_dir, use_wandb=args.use_wandb
        )

        cv_results.append({'fold': fold, 'val_loss': val_loss, 'val_rmse': val_rmse})

    # Save CV results
    print(f"\n{'='*80}")
    print("Cross-Validation Results")
    print(f"{'='*80}")

    for result in cv_results:
        print(f"Fold {result['fold']}: Val Loss = {result['val_loss']:.6f}, Val RMSE = {result['val_rmse']:.6f}")

    mean_val_loss = np.mean([r['val_loss'] for r in cv_results])
    mean_val_rmse = np.mean([r['val_rmse'] for r in cv_results])

    print(f"\nMean Val Loss: {mean_val_loss:.6f}")
    print(f"Mean Val RMSE: {mean_val_rmse:.6f}")

    with open(save_dir / 'cv_results.json', 'w') as f:
        json.dump({
            'cv_results': cv_results,
            'mean_val_loss': mean_val_loss,
            'mean_val_rmse': mean_val_rmse,
            'model_config': model_config,
            'train_config': {k: v for k, v in train_config.items() if k != 'device'}
        }, f, indent=2)

    print(f"\n✓ Results saved to {save_dir / 'cv_results.json'}")
    print(f"✓ Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('--debug', action='store_true', help='Debug mode (2 weeks, 2 epochs)')
    parser.add_argument('--debug_size', type=int, default=2, help='Number of weeks in debug mode')

    # Model
    parser.add_argument('--d_model', type=int, default=128, help='Transformer hidden dimension')
    parser.add_argument('--nhead', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of transformer layers')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--max_timesteps', type=int, default=55, help='Maximum timesteps to predict')

    # Training
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.02, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum epochs')
    parser.add_argument('--cumsum_switch_epochs', type=int, default=0, help='Number of final epochs to switch training loss to cumulative loss')
    parser.add_argument('--patience', type=int, default=40, help='Early stopping patience')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Number of warmup epochs')
    parser.add_argument('--use_muon', action='store_true', default=True, help='Use MUON optimizer')
    parser.add_argument('--no_muon', dest='use_muon', action='store_false', help='Use AdamW instead')

    # Cross-validation
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--skip_validation', action='store_true', help='Train on full data without CV/validation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Logging
    parser.add_argument('--use_wandb', action='store_true', help='Enable wandb logging')

    # Data augmentation (all enabled by default)
    parser.add_argument('--no_augmentation', action='store_true', help='Disable ALL augmentations')
    parser.add_argument('--no_yflip', dest='use_yflip_augmentation', action='store_false', default=True, help='Disable y-flip augmentation')
    parser.add_argument('--no_player_shuffle', dest='use_player_shuffle_augmentation', action='store_false', default=True, help='Disable player shuffle augmentation')
    parser.add_argument('--no_frame_dropout', dest='use_frame_dropout', action='store_false', default=True, help='Disable frame dropout augmentation')
    parser.add_argument('--no_player_dropout', dest='use_player_dropout', action='store_false', default=True, help='Disable player dropout augmentation')

    # Dropout parameters
    # NOTE: Aggressive dropout can improve generalization. Consider using:
    #   --frame_dropout_rate 0.3-0.5 for stronger temporal regularization
    #   --player_dropout_rate 0.2-0.3 for stronger spatial regularization
    parser.add_argument('--frame_dropout_rate', type=float, default=0.3, help='Frame dropout rate (0.0-1.0, higher=more aggressive)')
    parser.add_argument('--player_dropout_rate', type=float, default=0.2, help='Player dropout rate (0.0-1.0, higher=more aggressive)')
    parser.add_argument('--min_frames', type=int, default=3, help='Minimum frames to keep after dropout')
    parser.add_argument('--min_players', type=int, default=8, help='Minimum players to keep after dropout')

    # Feature caching
    parser.add_argument('--feature_cache_dir', type=str, default='./cache', help='Directory for cached feature files')
    parser.add_argument('--feature_cache_name', type=str, default='train_features.pkl', help='Feature cache filename')
    parser.add_argument('--force_feature_cache', action='store_true', help='Recompute feature cache even if cached file exists')
    parser.add_argument('--precompute_workers', type=int, default=1, help='Number of threads for precomputing player samples')

    # Save
    parser.add_argument('--save_dir', type=str, default='./st_single_target', help='Directory to save models')

    args = parser.parse_args()

    # Handle --no_augmentation flag (disables all augmentations)
    if args.no_augmentation:
        args.use_yflip_augmentation = False
        args.use_player_shuffle_augmentation = False
        args.use_frame_dropout = False
        args.use_player_dropout = False
        print("\n⚠️  All augmentations disabled (--no_augmentation)")

    if args.debug:
        args.epochs = 2
        print("\n🐛 DEBUG MODE: 2 weeks, 2 epochs")

    main(args)
