"""
Tensor Shape Conversion and Masking for ST-Transformer
Phase 4: Convert to [batch, timesteps, players, features] with proper masking

CRITICAL: This is the most important step for ST-Transformer
- Handle variable number of players per play
- Handle variable output length (num_frames_output)
- Create proper masks for loss computation
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, List, Dict
import pandas as pd
from .config import Config


class TemporalHuber(nn.Module):
    """
    Temporal Huber Loss with exponential time decay

    This loss function combines:
    1. Huber loss (robust to outliers)
    2. Exponential time decay (prioritize near-future predictions)

    Args:
        delta: Huber loss threshold
        time_decay: Exponential decay rate (higher = more decay)
    """

    def __init__(self, delta: float = 0.5, time_decay: float = 0.03):
        super().__init__()
        self.delta = delta
        self.time_decay = time_decay

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: [batch, timesteps, players, 2] or [batch, timesteps, 2]
            target: same shape as pred
            mask: [batch, timesteps, players] or [batch, timesteps]

        Returns:
            loss: scalar
        """
        # Compute error
        err = pred - target
        abs_err = torch.abs(err)

        # Huber loss
        huber = torch.where(
            abs_err <= self.delta,
            0.5 * err * err,
            self.delta * (abs_err - 0.5 * self.delta)
        )

        # Apply mask and compute mean
        if mask.dim() < huber.dim():
            # Expand mask to match huber dimensions
            for _ in range(huber.dim() - mask.dim()):
                mask = mask.unsqueeze(-1)

        # Apply temporal decay weights
        if self.time_decay > 0:
            timesteps = pred.size(1)
            t = torch.arange(timesteps, device=pred.device, dtype=torch.float32)
            # Exponential decay: exp(-time_decay * t)
            # Near future (t=0) has weight=1.0, far future has lower weight
            weight = torch.exp(-self.time_decay * t)

            # Reshape weight to match huber dimensions
            # [timesteps] -> [1, timesteps, 1, 1] for 4D or [1, timesteps, 1] for 3D
            if huber.dim() == 4:
                weight = weight.view(1, timesteps, 1, 1)
            elif huber.dim() == 3:
                weight = weight.view(1, timesteps, 1)
            else:
                weight = weight.view(1, timesteps)

            huber = huber * weight
            # IMPORTANT: Apply weight to mask too for correct weighted average
            # This matches version3 implementation
            mask = mask * weight

        masked_huber = huber * mask
        loss = masked_huber.sum() / (mask.sum() + 1e-8)

        return loss


def cumulative_to_frame_deltas(cumulative: torch.Tensor) -> torch.Tensor:
    """
    Convert cumulative displacements into successive frame-to-frame deltas.

    Args:
        cumulative: [B, T, 2] or [T, 2] tensors representing cumulative displacement.

    Returns:
        deltas: Same shape as cumulative but now each timestep is the
            frame-to-frame displacement (first timestep still from the
            last known observation).
    """
    if cumulative.ndim < 3:
        cumulative = cumulative.unsqueeze(0)

    first = cumulative[:, :1, :]
    if cumulative.size(1) == 1:
        deltas = first
    else:
        diffs = cumulative[:, 1:, :] - cumulative[:, :-1, :]
        deltas = torch.cat([first, diffs], dim=1)

    if deltas.shape[0] == 1 and cumulative.ndim < 3:
        return deltas.squeeze(0)

    return deltas


def get_target_player_token_index(
    player_order: List,
    target_player_id: int
) -> int:
    """
    Get the token index (0-21) for player_to_predict in the fixed 22-player layout

    Args:
        player_order: List of player IDs in fixed layout (from create_play_tensor_single_target)
        target_player_id: nfl_id of player_to_predict

    Returns:
        token_idx: Index (0-21) where this player appears in the tensor
    """
    try:
        return player_order.index(target_player_id)
    except ValueError:
        raise ValueError(f"Player {target_player_id} not found in player_order")


def shuffle_player_tokens(
    feat_tensor: torch.Tensor,
    player_mask: torch.Tensor,
    target_player_idx: int,
    rng: np.random.Generator = None
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Shuffle player tokens for data augmentation while preserving structure

    Layout:
    - Tokens 0-10: Offense (includes Targeted Receiver and Passer) → shuffle within offense
    - Tokens 11-21: Defense → shuffle within defense

    Args:
        feat_tensor: [T, P, E] feature tensor
        player_mask: [P_max] player mask (may be larger than feat_tensor's P dimension)
        target_player_idx: Index of player_to_predict
        rng: Random number generator for reproducibility

    Returns:
        shuffled_feat_tensor: [T, P, E] with shuffled player order
        shuffled_player_mask: [P_max] with shuffled mask
        new_target_player_idx: New index of player_to_predict after shuffling
    """
    if rng is None:
        rng = np.random.default_rng()

    # Clone tensors to avoid modifying originals
    shuffled_feat = feat_tensor.clone()
    shuffled_mask = player_mask.clone()

    # CRITICAL: Get actual player dimension from feat_tensor
    # player_mask may be [22] but feat_tensor may be [T, 10, F]
    actual_num_players = feat_tensor.shape[1]

    # Define shuffle ranges (only up to actual_num_players)
    offense_range = list(range(0, min(11, actual_num_players)))  # Tokens 0-10 (or less)
    defense_range = list(range(11, min(22, actual_num_players)))  # Tokens 11-21 (or less)

    # Create shuffled indices for each group
    shuffled_offense = offense_range.copy()
    rng.shuffle(shuffled_offense)

    shuffled_defense = defense_range.copy()
    rng.shuffle(shuffled_defense)

    # Build full permutation map: old_idx -> new_idx (only up to actual_num_players)
    permutation = list(range(actual_num_players))  # Identity permutation

    # Apply shuffles to permutation
    for old_idx, new_idx in zip(offense_range, shuffled_offense):
        permutation[old_idx] = new_idx

    for old_idx, new_idx in zip(defense_range, shuffled_defense):
        permutation[old_idx] = new_idx

    # Apply permutation to features and mask
    # permutation[i] tells us where index i should go
    # We need the inverse: where does each position come from?
    inverse_permutation = [0] * actual_num_players
    for old_idx, new_idx in enumerate(permutation):
        inverse_permutation[new_idx] = old_idx

    # Apply inverse permutation (only up to actual_num_players)
    for new_idx in range(actual_num_players):
        old_idx = inverse_permutation[new_idx]
        shuffled_feat[:, new_idx, :] = feat_tensor[:, old_idx, :]
        shuffled_mask[new_idx] = player_mask[old_idx]

    # Update target_player_idx (only if within bounds)
    if target_player_idx < actual_num_players:
        new_target_player_idx = permutation[target_player_idx]
    else:
        new_target_player_idx = target_player_idx  # Keep as is if out of bounds

    return shuffled_feat, shuffled_mask, new_target_player_idx


def apply_frame_dropout(
    feat_tensor: torch.Tensor,
    frame_mask: torch.Tensor,
    dropout_rate: float = 0.3,
    min_frames: int = 3,
    protect_last: bool = True,
    rng: np.random.Generator = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply frame dropout for data augmentation

    Randomly drops frames from the input sequence to create temporal diversity.
    The LAST frame is always protected to preserve the most recent state.

    Args:
        feat_tensor: [T, P, F] - feature tensor (time, players, features)
        frame_mask: [T] - True for valid frames, False for padding
        dropout_rate: Probability to drop each frame (0.0-1.0)
        min_frames: Minimum number of frames to keep
        protect_last: If True, always keep the last valid frame
        rng: Random number generator for reproducibility

    Returns:
        feat_tensor: [T, P, F] - modified feature tensor (dropped frames set to 0)
        frame_mask: [T] - updated frame mask (dropped frames set to False)
    """
    if dropout_rate <= 0.0 or dropout_rate >= 1.0:
        return feat_tensor, frame_mask

    if rng is None:
        rng = np.random.default_rng()

    # Work with copies to avoid modifying original
    feat_tensor = feat_tensor.clone()
    frame_mask = frame_mask.clone()

    # Identify valid frames
    valid_indices = torch.where(frame_mask)[0].cpu().numpy()
    num_valid = len(valid_indices)

    if num_valid <= min_frames:
        # Too few frames, skip dropout
        return feat_tensor, frame_mask

    # Determine which frames to keep
    if protect_last:
        # Last valid frame index
        last_idx = valid_indices[-1]
        # Frames that can be dropped (all except last)
        droppable_indices = valid_indices[:-1]
    else:
        last_idx = None
        droppable_indices = valid_indices

    # Calculate how many frames to drop
    num_droppable = len(droppable_indices)
    num_to_drop = min(
        int(num_droppable * dropout_rate),
        num_valid - min_frames  # Ensure we keep at least min_frames
    )

    if num_to_drop > 0:
        # Randomly select frames to drop
        drop_indices = rng.choice(droppable_indices, size=num_to_drop, replace=False)

        # Update mask and zero out features
        for idx in drop_indices:
            frame_mask[idx] = False
            feat_tensor[idx, :, :] = 0.0

    return feat_tensor, frame_mask


def apply_player_dropout(
    feat_tensor: torch.Tensor,
    player_mask: torch.Tensor,
    protected_indices: List[int],
    dropout_rate: float = 0.2,
    min_players: int = 10,
    rng: np.random.Generator = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply player dropout for data augmentation

    Randomly drops players from the input to create spatial diversity.
    Protected players (e.g., player_to_predict) are NEVER dropped.

    Args:
        feat_tensor: [T, P, F] - feature tensor (time, players, features)
        player_mask: [P_max] - True for valid players, False for padding (may be larger than feat_tensor's P dimension)
        protected_indices: List of player token indices to protect (e.g., [target_player_idx])
                          Typically: [target_player_idx]
        dropout_rate: Probability to drop each player (0.0-1.0)
        min_players: Minimum number of players to keep
        rng: Random number generator for reproducibility

    Returns:
        feat_tensor: [T, P, F] - modified feature tensor (dropped players set to 0)
        player_mask: [P_max] - updated player mask (dropped players set to False)
    """
    if dropout_rate <= 0.0 or dropout_rate >= 1.0:
        return feat_tensor, player_mask

    if rng is None:
        rng = np.random.default_rng()

    # Work with copies
    feat_tensor = feat_tensor.clone()
    player_mask = player_mask.clone()

    # CRITICAL: Get actual player dimension from feat_tensor
    # player_mask may be [22] but feat_tensor may be [T, 10, F]
    actual_num_players = feat_tensor.shape[1]

    # Identify valid players (only up to actual_num_players)
    valid_indices = torch.where(player_mask[:actual_num_players])[0].cpu().numpy()
    num_valid = len(valid_indices)

    if num_valid <= min_players:
        # Too few players, skip dropout
        return feat_tensor, player_mask

    # Identify droppable players (valid AND not protected AND within bounds)
    protected_set = set(protected_indices)
    droppable_indices = [idx for idx in valid_indices if idx not in protected_set and idx < actual_num_players]
    num_droppable = len(droppable_indices)

    if num_droppable == 0:
        # No droppable players
        return feat_tensor, player_mask

    # Calculate how many players to drop
    num_to_drop = min(
        int(num_droppable * dropout_rate),
        num_valid - min_players  # Ensure we keep at least min_players
    )

    if num_to_drop > 0:
        # Randomly select players to drop
        drop_indices = rng.choice(droppable_indices, size=num_to_drop, replace=False)

        # Update mask and zero out features
        for idx in drop_indices:
            player_mask[idx] = False
            feat_tensor[:, idx, :] = 0.0  # Zero all frames for this player

    return feat_tensor, player_mask


def create_play_tensor_single_target(
    df_features: pd.DataFrame,
    feature_cols: List[str],
    target_player_id: int,
    max_players: int = 22,
    max_input_frames: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """
    Convert play features to tensor format with FIXED player layout
    (固定レイアウトで選手特徴量をテンソル形式に変換)

    NEW VERSION with fixed special positions:
    - Token 0: Targeted Receiver (fixed)
    - Token 1: Passer (fixed)
    - Token 2-10: Other Offense sorted by LOS (x coordinate)
    - Token 11-21: Defense sorted by LOS (x coordinate)
    - Empty slots filled with MASK (zeros)
    - player_to_predict can be at ANY index (0-21)

    Args:
        df_features: DataFrame with features for ONE play (multiple frames)
        feature_cols: List of feature column names
        target_player_id: nfl_id of player_to_predict (can be at any position)
        max_players: Maximum number of players (22 for NFL)
        max_input_frames: Maximum number of input frames (for padding)

    Returns:
        features_tensor: [max_input_frames, max_players, num_features]
        player_mask: [max_players] - True for valid players, False for padding
        frame_mask: [max_input_frames] - True for valid frames, False for padding
        player_order: List of player IDs in fixed layout order
    """
    num_features = len(feature_cols)

    # Get last frame for player ordering
    last_frame_id = df_features['frame_id'].max()
    last_frame = df_features[df_features['frame_id'] == last_frame_id].copy()

    # Identify special players
    targeted_receiver_rows = last_frame[last_frame['is_targeted_receiver'] == 1.0]
    passer_rows = last_frame[last_frame['is_passer'] == 1.0]

    targeted_receiver_id = targeted_receiver_rows['nfl_id'].tolist()[0] if len(targeted_receiver_rows) > 0 else None
    passer_id = passer_rows['nfl_id'].tolist()[0] if len(passer_rows) > 0 else None

    # Separate offense and defense
    offense = last_frame[last_frame['player_side'] == 'Offense'].copy()
    defense = last_frame[last_frame['player_side'] == 'Defense'].copy()

    # Remove targeted receiver and passer from offense for "other offense"
    other_offense = offense[
        (offense['is_targeted_receiver'] != 1.0) &
        (offense['is_passer'] != 1.0)
    ].sort_values('x')

    # Sort defense by LOS
    defense = defense.sort_values('x')

    # Get IDs
    other_offense_ids = other_offense['nfl_id'].tolist()
    defense_ids = defense['nfl_id'].tolist()

    # Initialize with placeholder IDs for empty slots (will be masked)
    player_order = [None] * max_players

    # Token 0: Targeted Receiver
    if targeted_receiver_id is not None:
        player_order[0] = targeted_receiver_id

    # Token 1: Passer
    if passer_id is not None:
        player_order[1] = passer_id

    # Token 2-10: Other Offense (max 9 players)
    for i, pid in enumerate(other_offense_ids):
        if i < 9:
            player_order[2 + i] = pid

    # Token 11-21: Defense (max 11 players)
    for i, pid in enumerate(defense_ids):
        if i < 11:
            player_order[11 + i] = pid

    # Get actual number of frames
    actual_num_frames = 0
    for player_id in player_order:
        if player_id is not None:
            player_data = df_features[df_features['nfl_id'] == player_id]
            actual_num_frames = max(actual_num_frames, len(player_data))
    actual_num_frames = min(actual_num_frames, max_input_frames)

    # Initialize tensor with zeros (padding/masking)
    features_tensor = np.zeros((max_input_frames, max_players, num_features), dtype=np.float32)

    # Fill in player features in fixed layout
    for player_idx, player_id in enumerate(player_order):
        if player_id is None:
            continue  # Skip empty slots (will be masked)

        player_data = df_features[df_features['nfl_id'] == player_id].sort_values('frame_id')
        num_frames = min(len(player_data), max_input_frames)

        # Pad at beginning if fewer frames
        start_idx = max_input_frames - num_frames

        for frame_idx in range(num_frames):
            frame_data = player_data.iloc[frame_idx]
            features_tensor[start_idx + frame_idx, player_idx] = frame_data[feature_cols].values.astype(np.float32)

    # Create masks
    player_mask = np.zeros(max_players, dtype=bool)
    for i, pid in enumerate(player_order):
        if pid is not None:
            player_mask[i] = True

    frame_mask = np.zeros(max_input_frames, dtype=bool)
    if actual_num_frames > 0:
        start_idx = max_input_frames - actual_num_frames
        frame_mask[start_idx:] = True

    return torch.tensor(features_tensor), torch.tensor(player_mask), torch.tensor(frame_mask), player_order


def create_play_tensor(
    df_features: pd.DataFrame,
    feature_cols: List[str],
    max_players: int = 22,
    max_input_frames: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    """
    Convert play features to tensor format with temporal input
    （時間軸入力つきで、プレーの特徴量をテンソル形式に変換する）

    Args:
        df_features: DataFrame with features for ONE play (multiple frames)
        feature_cols: List of feature column names
        max_players: Maximum number of players (for padding)
        max_input_frames: Maximum number of input frames (for padding)

        df_features: 1つのプレーについての特徴量を含む DataFrame（複数フレーム）
        feature_cols: 特徴量列名のリスト
        max_players: 最大選手数（パディング用）
        max_input_frames: 最大入力フレーム数（パディング用）

    Returns:
        features_tensor: [max_input_frames, max_players, num_features]
        player_mask: [max_players] - True for valid players, False for padding
        frame_mask: [max_input_frames] - True for valid frames, False for padding
        player_order: List of player IDs in the order they appear in the tensor

        features_tensor: [max_input_frames, max_players, num_features]
        player_mask: [max_players] — 有効な選手は True、パディングは False
        frame_mask: [max_input_frames] — 有効なフレームは True、パディングは False
        player_order: テンソル内でのプレイヤーID順序リスト
    """
    num_features = len(feature_cols)

    # Get unique players and sort them by tactical importance and distance to target
    # Order: [0] Target WR, [1-8] Other Offense (excl. passer) by distance, [9] Passer, [10-21] Defense by distance
    # This ensures spatial positional encoding has consistent meaning across plays
    # Note: Target WR is excluded from "Other Offense" to avoid duplication

    # Get last frame (most recent) for distance calculation
    last_frame_id = df_features['frame_id'].max()
    last_frame = df_features[df_features['frame_id'] == last_frame_id].copy()

    # Create player info with roles and positions
    player_info = last_frame[['nfl_id', 'is_targeted_receiver', 'is_passer', 'is_offense', 'x', 'y']].copy()

    # Find target receiver position
    target_receiver = player_info[player_info['is_targeted_receiver'] == 1.0]
    if len(target_receiver) == 0:
        # No target receiver, fall back to position-based sorting
        # Sort by: Offense (passer first) → Defense, then by nfl_id for stability
        passer = player_info[player_info['is_passer'] == 1.0]
        offense_others = player_info[(player_info['is_offense'] == 1.0) &
                                     (player_info['is_passer'] == 0.0)].sort_values('nfl_id')
        defense = player_info[player_info['is_offense'] == 0.0].sort_values('nfl_id')

        players = (
            passer['nfl_id'].tolist() +
            offense_others['nfl_id'].tolist() +
            defense['nfl_id'].tolist()
        )
    else:
        target_x = target_receiver['x'].values[0]
        target_y = target_receiver['y'].values[0]

        # Compute distance to target receiver
        player_info['dist_to_target'] = np.sqrt(
            (player_info['x'] - target_x)**2 + (player_info['y'] - target_y)**2
        )

        # Sort players: Target WR → Offense by distance → Passer → Defense by distance
        target_wr = player_info[player_info['is_targeted_receiver'] == 1.0]
        offense_others = player_info[(player_info['is_offense'] == 1.0) &
                                     (player_info['is_targeted_receiver'] == 0.0) &
                                     (player_info['is_passer'] == 0.0)].sort_values('dist_to_target')
        passer = player_info[player_info['is_passer'] == 1.0]
        defense = player_info[player_info['is_offense'] == 0.0].sort_values('dist_to_target')

        # Concatenate in order
        players = (
            target_wr['nfl_id'].tolist() +
            offense_others['nfl_id'].tolist() +
            passer['nfl_id'].tolist() +
            defense['nfl_id'].tolist()
        )

    num_players = len(players)

    if num_players > max_players:
        print(f"WARNING: Play has {num_players} players, exceeding max {max_players}")
        players = players[:max_players]
        num_players = max_players

    # Get actual number of frames across all players (maximum frames any player has)
    actual_num_frames = 0
    for player_id in players:
        player_data = df_features[df_features['nfl_id'] == player_id]
        actual_num_frames = max(actual_num_frames, len(player_data))
    actual_num_frames = min(actual_num_frames, max_input_frames)

    # Initialize tensor with zeros (padding)
    features_tensor = np.zeros((max_input_frames, max_players, num_features), dtype=np.float32)

    # Fill in actual player features across frames
    # Each player should have their past trajectory
    for player_idx, player_id in enumerate(players):
        player_data = df_features[df_features['nfl_id'] == player_id].sort_values('frame_id')

        # Get the actual number of frames for this player
        num_frames = min(len(player_data), max_input_frames)

        # Fill from the end (most recent frames)
        # If player has fewer frames than max_input_frames, pad with zeros at the beginning
        start_idx = max_input_frames - num_frames

        for frame_idx in range(num_frames):
            frame_data = player_data.iloc[frame_idx]
            features_tensor[start_idx + frame_idx, player_idx] = frame_data[feature_cols].values.astype(np.float32)

    # Create masks
    player_mask = np.zeros(max_players, dtype=bool)
    player_mask[:num_players] = True

    # Frame mask: True for valid frames, False for padding at the beginning
    frame_mask = np.zeros(max_input_frames, dtype=bool)
    if actual_num_frames > 0:
        start_idx = max_input_frames - actual_num_frames
        frame_mask[start_idx:] = True

    return torch.tensor(features_tensor), torch.tensor(player_mask), torch.tensor(frame_mask), players


def create_target_tensor_single_player(
    dx: np.ndarray,
    dy: np.ndarray,
    max_timesteps: int = 55
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert displacement labels to tensor format for SINGLE player (NEW for Next.md approach)
    (単一プレイヤーの変位ラベルをテンソル形式に変換)

    Args:
        dx: Displacement in x [num_frames] (1D array)
        dy: Displacement in y [num_frames] (1D array)
        max_timesteps: Maximum number of timesteps (for padding)

    Returns:
        target_tensor: [max_timesteps, 2] - (dx, dy) for single player
        target_mask: [max_timesteps] - True for valid, False for padding
    """
    num_frames = len(dx)

    if num_frames > max_timesteps:
        print(f"WARNING: Truncating {num_frames} frames to {max_timesteps}")
        dx = dx[:max_timesteps]
        dy = dy[:max_timesteps]
        num_frames = max_timesteps

    # Initialize with zeros (padding)
    target_tensor = np.zeros((max_timesteps, 2), dtype=np.float32)

    # Fill in actual displacements
    target_tensor[:num_frames, 0] = dx
    target_tensor[:num_frames, 1] = dy

    # Create mask: True for valid timesteps, False for padding
    target_mask = np.zeros(max_timesteps, dtype=bool)
    target_mask[:num_frames] = True

    return torch.tensor(target_tensor), torch.tensor(target_mask)


def create_target_tensor(
    dx: np.ndarray,
    dy: np.ndarray,
    max_timesteps: int = 40,#55になってるはず
    max_players: int = 22
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert displacement labels to tensor format with padding
    （変位ラベルをパディング付きのテンソル形式に変換する）

    Args:
        dx: Displacement in x [num_frames, num_players]
        dy: Displacement in y [num_frames, num_players]
        max_timesteps: Maximum number of timesteps (for padding)
        max_players: Maximum number of players (for padding)

        dx: x 方向の変位 [num_frames, num_players]
        dy: y 方向の変位 [num_frames, num_players]
        max_timesteps: タイムステップ数の上限（パディング用）
        max_players: 選手数の上限（パディング用）

    Returns:
        target_tensor: [max_timesteps, max_players, 2] - (dx, dy)
        target_mask: [max_timesteps, max_players] - True for valid, False for padding

        target_tensor: [max_timesteps, max_players, 2] — (dx, dy)
        target_mask: [max_timesteps, max_players] — 有効なら True、パディングは False
    """
    num_frames, num_players = dx.shape

    if num_frames > max_timesteps:
        print(f"WARNING: Truncating {num_frames} frames to {max_timesteps}")
        dx = dx[:max_timesteps]
        dy = dy[:max_timesteps]
        num_frames = max_timesteps

    if num_players > max_players:
        print(f"WARNING: Truncating {num_players} players to {max_players}")
        dx = dx[:, :max_players]
        dy = dy[:, :max_players]
        num_players = max_players

    # Initialize with zeros (padding)
    target_tensor = np.zeros((max_timesteps, max_players, 2), dtype=np.float32)

    # Fill in actual displacements
    target_tensor[:num_frames, :num_players, 0] = dx
    target_tensor[:num_frames, :num_players, 1] = dy

    # Create mask: True for valid (timestep, player), False for padding
    target_mask = np.zeros((max_timesteps, max_players), dtype=bool)
    target_mask[:num_frames, :num_players] = True

    return torch.tensor(target_tensor), torch.tensor(target_mask)


def create_batch(
    plays_features: List[pd.DataFrame],
    plays_dx: List[np.ndarray],
    plays_dy: List[np.ndarray],
    feature_cols: List[str],
    max_timesteps: int = 40,
    max_players: int = 22,
    max_input_frames: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create batched tensors for multiple plays with temporal input
    （複数プレーを時間軸入力付きでバッチ化したテンソルを作成する）

    Input shape: [batch, input_frames, players, features]
    Output shape: [batch, output_frames, players, 2]

    Args:
        plays_features: List of feature DataFrames (one per play, with multiple frames)
        plays_dx: List of x displacements (one per play)
        plays_dy: List of y displacements (one per play)
        feature_cols: List of feature column names
        max_timesteps: Maximum output timesteps for padding
        max_players: Maximum players for padding
        max_input_frames: Maximum input frames for padding

    Returns:
        input_batch: [batch, max_input_frames, max_players, num_features]
        player_mask: [batch, max_players]
        frame_mask: [batch, max_input_frames]
        target_batch: [batch, max_timesteps, max_players, 2]
        target_mask: [batch, max_timesteps, max_players]
    """
    batch_size = len(plays_features)

    input_tensors = []
    player_masks = []
    frame_masks = []
    target_tensors = []
    target_masks = []

    for i in range(batch_size):
        # Input features (temporal) - now returns frame_mask and player_order
        feat_tensor, player_mask, frame_mask, player_order = create_play_tensor(
            plays_features[i],
            feature_cols,
            max_players,
            max_input_frames
        )
        input_tensors.append(feat_tensor)
        player_masks.append(player_mask)
        frame_masks.append(frame_mask)

        # Target labels
        tgt_tensor, tgt_mask = create_target_tensor(
            plays_dx[i],
            plays_dy[i],
            max_timesteps,
            max_players
        )
        target_tensors.append(tgt_tensor)
        target_masks.append(tgt_mask)

    # Stack into batches
    input_batch = torch.stack(input_tensors)   # [batch, max_input_frames, max_players, num_features]
    player_mask = torch.stack(player_masks)    # [batch, max_players]
    frame_mask = torch.stack(frame_masks)      # [batch, max_input_frames]
    target_batch = torch.stack(target_tensors) # [batch, max_timesteps, max_players, 2]
    target_mask = torch.stack(target_masks)    # [batch, max_timesteps, max_players]

    return input_batch, player_mask, frame_mask, target_batch, target_mask


def masked_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_fn
) -> torch.Tensor:
    """
    Compute loss only on valid (timestep, player) combinations

    CRITICAL: Only compute loss where mask is True

    Args:
        predictions: [batch, timesteps, players, 2]
        targets: [batch, timesteps, players, 2]
        mask: [batch, timesteps, players]
        loss_fn: Loss function (e.g., nn.SmoothL1Loss)

    Returns:
        Scalar loss value
    """
    # Expand mask to match prediction shape
    mask_expanded = mask.unsqueeze(-1)  # [batch, timesteps, players, 1]

    # Apply mask
    valid_predictions = predictions[mask_expanded.expand_as(predictions)]
    valid_targets = targets[mask_expanded.expand_as(targets)]

    # Compute loss only on valid entries
    if valid_predictions.numel() == 0:
        return torch.tensor(0.0, device=predictions.device)

    loss = loss_fn(valid_predictions, valid_targets)

    return loss


def compute_rmse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor
) -> float:
    """
    Compute RMSE on valid predictions (displacement-based)

    NOTE: This computes RMSE on frame-to-frame displacements.
    For Kaggle evaluation, use compute_kaggle_rmse() instead.

    Args:
        predictions: [batch, timesteps, players, 2]
        targets: [batch, timesteps, players, 2]
        mask: [batch, timesteps, players]

    Returns:
        RMSE value
    """
    mask_expanded = mask.unsqueeze(-1)

    valid_predictions = predictions[mask_expanded.expand_as(predictions)].cpu().numpy()
    valid_targets = targets[mask_expanded.expand_as(targets)].cpu().numpy()

    if len(valid_predictions) == 0:
        return 0.0

    mse = np.mean((valid_predictions - valid_targets) ** 2)
    rmse = np.sqrt(mse)

    return float(rmse)


def compute_kaggle_rmse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    last_positions: torch.Tensor,
    mask: torch.Tensor
) -> float:
    """
    Compute RMSE in Kaggle evaluation format (absolute position-based)

    Kaggle evaluates based on Euclidean distance between predicted and true
    absolute positions, NOT on displacement errors.

    This function assumes predictions/targetsは既に「最終観測点からの累積誤差」。
    1. last_positions を加算して絶対座標へ変換
    2. フレームごとのユークリッド距離を計算
    3. その RMSE を返す

    Args:
        predictions: [batch, timesteps, players, 2] - cumulative displacements from last observation
        targets: [batch, timesteps, players, 2] - cumulative displacements from last observation
        last_positions: [batch, players, 2] - last known positions before prediction starts
        mask: [batch, timesteps, players] - valid frame mask

    Returns:
        RMSE in Kaggle format (yards)
    """
    # 1. Convert cumulative displacements to absolute positions
    last_pos_expanded = last_positions.unsqueeze(1)  # [batch, 1, players, 2]
    pred_positions = last_pos_expanded + predictions   # [batch, timesteps, players, 2]
    true_positions = last_pos_expanded + targets       # [batch, timesteps, players, 2]

    # 2. Compute Euclidean distance per frame
    # distance = sqrt((x_pred - x_true)^2 + (y_pred - y_true)^2)
    squared_diff = (pred_positions - true_positions) ** 2  # [batch, timesteps, players, 2]
    euclidean_distances = torch.sqrt(squared_diff.sum(dim=-1))  # [batch, timesteps, players]

    # 3. Apply mask and compute RMSE (公式: sqrt( mean((dx^2 + dy^2)) / 2 ))
    valid_distances = euclidean_distances[mask].cpu().numpy()

    if len(valid_distances) == 0:
        return 0.0

    rmse = np.sqrt(np.mean(valid_distances ** 2) / 2.0)

    return float(rmse)


if __name__ == "__main__":
    from .data_loader import load_train_data, unify_to_left_direction, get_play_ids
    from .features import create_basic_features, get_feature_columns
    from .features import create_displacement_labels, extract_last_known_positions

    print("=" * 80)
    print("Testing Phase 4: Tensor Shape Conversion & Masking")
    print("=" * 80)

    # Load data
    train_input, train_output = load_train_data(debug=True, debug_size=2)
    train_input = unify_to_left_direction(train_input, is_output=False)

    # Get feature columns
    feature_cols = get_feature_columns()
    print(f"Number of features: {len(feature_cols)}")

    # Get first 3 plays
    all_plays = get_play_ids(train_input)[:3]

    print(f"\nProcessing {len(all_plays)} plays")

    plays_features = []
    plays_dx = []
    plays_dy = []

    for game_id, play_id in all_plays:
        # Input features
        input_play = train_input[
            (train_input['game_id'] == game_id) &
            (train_input['play_id'] == play_id)
        ].copy()

        input_play = create_basic_features(input_play)
        plays_features.append(input_play)

        # Output labels
        output_play = train_output[
            (train_output['game_id'] == game_id) &
            (train_output['play_id'] == play_id)
        ]

        if len(output_play) == 0:
            print(f"  WARNING: No output data for play ({game_id}, {play_id}), skipping")
            continue

        play_info = extract_last_known_positions(train_input, game_id, play_id)

        # Get player order from input to ensure alignment
        player_order = sorted(input_play['nfl_id'].unique())
        dx, dy = create_displacement_labels(output_play, play_info, player_order=player_order)

        plays_dx.append(dx)
        plays_dy.append(dy)

    # Adjust if some plays were skipped
    num_valid_plays = min(len(plays_features), len(plays_dx))
    plays_features = plays_features[:num_valid_plays]
    plays_dx = plays_dx[:num_valid_plays]
    plays_dy = plays_dy[:num_valid_plays]

    print(f"Valid plays with both input and output: {num_valid_plays}")

    print("\n" + "=" * 80)
    print("Test 1: Single Play Tensor")
    print("=" * 80)

    feat_tensor, player_mask, frame_mask, player_order = create_play_tensor(plays_features[0], feature_cols, max_players=22)
    print(f"Features tensor shape: {feat_tensor.shape}")
    print(f"Player mask shape: {player_mask.shape}")
    print(f"Frame mask shape: {frame_mask.shape}")
    print(f"Valid players: {player_mask.sum().item()}")
    print(f"Player order (first 5): {player_order[:5]}")

    tgt_tensor, tgt_mask = create_target_tensor(plays_dx[0], plays_dy[0], max_timesteps=40, max_players=22)
    print(f"\nTarget tensor shape: {tgt_tensor.shape}")
    print(f"Target mask shape: {tgt_mask.shape}")
    print(f"Valid entries: {tgt_mask.sum().item()} / {tgt_mask.numel()}")

    print("\n" + "=" * 80)
    print("Test 2: Batch Creation")
    print("=" * 80)

    input_batch, player_mask, frame_mask, target_batch, target_mask = create_batch(
        plays_features,
        plays_dx,
        plays_dy,
        feature_cols,
        max_timesteps=40,
        max_players=22
    )

    print(f"Input batch shape: {input_batch.shape}")
    print(f"Player mask shape: {player_mask.shape}")
    print(f"Frame mask shape: {frame_mask.shape}")
    print(f"Target batch shape: {target_batch.shape}")
    print(f"Target mask shape: {target_mask.shape}")

    print(f"\nValid players per play:")
    for i in range(len(input_batch)):
        print(f"  Play {i+1}: {player_mask[i].sum().item()} players")

    print(f"\nValid (timestep, player) per play:")
    for i in range(len(target_batch)):
        print(f"  Play {i+1}: {target_mask[i].sum().item()} entries")

    print("\n" + "=" * 80)
    print("Test 3: Masked Loss Computation")
    print("=" * 80)

    # Create dummy predictions (same as targets for testing)
    dummy_predictions = target_batch.clone()

    # Perfect predictions should give 0 loss
    loss_fn = torch.nn.SmoothL1Loss(reduction='mean', beta=0.5)
    loss = masked_loss(dummy_predictions, target_batch, target_mask, loss_fn)
    print(f"Loss with perfect predictions: {loss.item():.6f}")

    # Add some noise
    noise = torch.randn_like(dummy_predictions) * 0.1
    noisy_predictions = dummy_predictions + noise
    loss = masked_loss(noisy_predictions, target_batch, target_mask, loss_fn)
    print(f"Loss with noisy predictions: {loss.item():.6f}")

    # Compute RMSE
    rmse = compute_rmse(noisy_predictions, target_batch, target_mask)
    print(f"RMSE with noisy predictions: {rmse:.6f}")

    print("\n" + "=" * 80)
    print("Phase 4 testing complete!")
    print("=" * 80)
