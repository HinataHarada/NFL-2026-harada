"""
st_single_target/v0 モデルのエラー分析スクリプト

- 学習データを左向きに統一して特徴量を生成
- 保存済み fold モデルと scaler を読み込み、TTA 付きで推論
- Kaggle RMSE（全体/前10フレーム）と x/y 個別のRMSEを計算
- サンプル別・フレーム別の誤差を集計し、ワースト事例を出力
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

from src.config import Config
from src.data_loader import build_play_direction_map, flip_y_direction, load_train_data, unify_to_left_direction
from src.features import (
    add_player_to_predict_features,
    create_basic_features,
    create_cumulative_displacement_labels_single_player,
    extract_last_known_positions,
    get_feature_columns,
)
from src.st_transformer import FactorizedSTTransformerSingleTarget
from src.tensor_utils import (
    compute_kaggle_rmse,
    create_play_tensor_single_target,
    get_target_player_token_index,
    shuffle_player_tokens,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FEATURE_COLS = get_feature_columns(include_p2p_features=True)
MAX_INPUT_FRAMES = Config.WINDOW_SIZE
MAX_HORIZON = Config.MAX_FUTURE_HORIZON
DEFAULT_MODEL_DIR = Path("st_single_target/v0")
TTA_SEED = 12345


def load_models(
    model_dir: Path,
) -> Tuple[List[FactorizedSTTransformerSingleTarget], List, List[int]]:
    """保存済み fold モデルと scaler を読み込む"""
    if not model_dir.exists():
        raise FileNotFoundError(f"モデルディレクトリが見つかりません: {model_dir}")

    model_paths = sorted(model_dir.glob("model_fold*.pt"))
    if not model_paths:
        raise FileNotFoundError(f"model_fold*.pt が見つかりません ({model_dir})")

    model_entries = []
    for mp in model_paths:
        fold = int(mp.stem.replace("model_fold", ""))
        scaler_path = model_dir / f"scaler_fold{fold}.pkl"
        if not scaler_path.exists():
            print(f"[WARN] scaler_fold{fold}.pkl が無いためスキップ")
            continue

        scaler = joblib.load(scaler_path)
        model = FactorizedSTTransformerSingleTarget(
            input_dim=len(FEATURE_COLS),
            d_model=128,
            nhead=8,
            num_layers=4,
            dropout=0.2,
            max_timesteps=MAX_HORIZON,
        )
        state = torch.load(mp, map_location=DEVICE)
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()

        model_entries.append((fold, model, scaler))

    if not model_entries:
        raise RuntimeError("モデルを1つもロードできませんでした")

    model_entries.sort(key=lambda x: x[0])
    folds, models, scalers = zip(*model_entries)

    print(f"[LOAD] fold モデル {len(models)} 個をロード ({model_dir})")
    return list(models), list(scalers), list(folds)


def scale_and_mask(
    feat_tensor: torch.Tensor,
    player_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    scaler,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """StandardScaler を適用し、padding 位置を 0 に戻す"""
    feat_tensor = feat_tensor.to(DEVICE)
    player_mask = player_mask.to(DEVICE)
    frame_mask = frame_mask.to(DEVICE)

    mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=DEVICE).view(1, -1)
    scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=DEVICE).view(1, -1)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    feat_tensor = (feat_tensor - mean) / scale

    player_dim = feat_tensor.shape[1]
    combined_mask = (frame_mask.unsqueeze(1) & player_mask[:player_dim].unsqueeze(0)).unsqueeze(2)
    feat_tensor = feat_tensor * combined_mask.float()
    return feat_tensor, player_mask, frame_mask


def build_feature_cache(
    df_input_left: pd.DataFrame,
    direction_map: Dict[Tuple[int, int], str],
    enable_yflip: bool = True,
) -> Dict[Tuple[int, int], dict]:
    """プレー単位で特徴量と付随情報をキャッシュ"""
    cache: Dict[Tuple[int, int], dict] = {}

    for (gid, pid), df_play in tqdm(
        df_input_left.groupby(["game_id", "play_id"]),
        desc="特徴量生成",
    ):
        if df_play.empty:
            continue

        # 学習時と同様、各選手の直近 MAX_INPUT_FRAMES フレームにそろえる
        df_play_recent = (
            df_play
            .groupby(["nfl_id"], group_keys=False)
            .tail(MAX_INPUT_FRAMES)
            .sort_values(["frame_id", "nfl_id"])
        )

        feat = create_basic_features(df_play_recent)

        entry = {
            "features": feat,
            "horizon": min(MAX_HORIZON, int(df_play_recent["num_frames_output"].max())),
            "last_pos": extract_last_known_positions(df_play_recent, gid, pid),
            "play_dir": direction_map.get((gid, pid), "left"),
        }

        if enable_yflip:
            df_yflip = flip_y_direction(df_play_recent, is_output=False)
            entry["features_yflip"] = create_basic_features(df_yflip)

        cache[(gid, pid)] = entry

    return cache


def build_player_fold_map(feature_cache: Dict[Tuple[int, int], dict]) -> Dict[Tuple[int, int, int], int]:
    """GroupKFold と同じルールで (game, play, player) -> fold を割り当てる"""
    samples = []
    groups = []

    for (gid, pid), ctx in feature_cache.items():
        for nid in iter_target_players(ctx["features"]):
            samples.append((gid, pid, nid))
            groups.append(gid)

    if not samples:
        return {}

    fold_map: Dict[Tuple[int, int, int], int] = {}
    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(samples, groups=groups), start=1):
        for idx in val_idx:
            fold_map[samples[idx]] = fold_idx

    return fold_map


def forward_single(
    model: FactorizedSTTransformerSingleTarget,
    feat_tensor: torch.Tensor,
    player_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    target_idx: int,
    horizon: int,
) -> np.ndarray:
    """1 回分の順伝播を実行"""
    target_idx_tensor = torch.tensor([int(target_idx)], device=DEVICE)
    with torch.no_grad():
        out = model(
            feat_tensor.unsqueeze(0),
            target_player_idx=target_idx_tensor,
            player_mask=player_mask.unsqueeze(0),
            frame_mask=frame_mask.unsqueeze(0),
            num_timesteps=horizon,
        )
    return out.squeeze(0).detach().cpu().numpy()


def predict_single_player(
    ctx: dict,
    target_nfl_id: int,
    models: List[FactorizedSTTransformerSingleTarget],
    scalers: List,
    enable_yflip: bool = True,
    enable_shuffle: bool = True,
    shuffle_rounds: int = 2,
    rng: np.random.Generator | None = None,
    model_folds: List[int] | None = None,
    sample_fold: int | None = None,
) -> np.ndarray:
    """1 プレイヤー分の累積予測を fold+TTA 平均で返す"""
    if rng is None:
        rng = np.random.default_rng(TTA_SEED)

    horizon = ctx["horizon"]

    def prepare_variant(feat_df: pd.DataFrame, is_yflip: bool):
        local_df = feat_df
        if Config.USE_PLAYER_TO_PREDICT_FEATURES:
            local_df = add_player_to_predict_features(
                local_df.copy(),
                player_to_predict_id=target_nfl_id,
            )

        feat_tensor, player_mask, frame_mask, player_order = create_play_tensor_single_target(
            local_df,
            FEATURE_COLS,
            target_player_id=target_nfl_id,
            max_players=Config.MAX_PLAYER,
            max_input_frames=MAX_INPUT_FRAMES,
        )

        try:
            target_idx = get_target_player_token_index(player_order, target_nfl_id)
        except ValueError:
            return None

        return {
            "feat_tensor": feat_tensor,
            "player_mask": player_mask,
            "frame_mask": frame_mask,
            "target_idx": target_idx,
            "is_yflip": is_yflip,
        }

    variants = []
    base_variant = prepare_variant(ctx["features"], is_yflip=False)
    if base_variant is not None:
        variants.append(base_variant)

    if enable_yflip and ctx.get("features_yflip") is not None:
        yflip_variant = prepare_variant(ctx["features_yflip"], is_yflip=True)
        if yflip_variant is not None:
            variants.append(yflip_variant)

    if not variants:
        return np.zeros((horizon, 2), dtype=np.float32)

    variant_outputs = []
    for variant in variants:
        variant_preds = []

        model_indices = list(range(len(models)))
        if sample_fold is not None and model_folds is not None:
            model_indices = [i for i, f in enumerate(model_folds) if f == sample_fold]
            if not model_indices:
                print(f"[WARN] fold {sample_fold} のモデルが無いため全モデル平均を使用します")
                model_indices = list(range(len(models)))

        for model_idx in model_indices:
            model = models[model_idx]
            scaler = scalers[model_idx]
            ft, pm, fm = scale_and_mask(
                variant["feat_tensor"].clone(),
                variant["player_mask"].clone(),
                variant["frame_mask"].clone(),
                scaler,
            )

            variant_preds.append(forward_single(model, ft, pm, fm, variant["target_idx"], horizon))

            if enable_shuffle and shuffle_rounds > 0:
                for _ in range(shuffle_rounds):
                    s_feat, s_mask, new_idx = shuffle_player_tokens(
                        ft.clone(),
                        pm.clone(),
                        variant["target_idx"],
                        rng=rng,
                    )
                    variant_preds.append(forward_single(model, s_feat, s_mask, fm.clone(), new_idx))

        if not variant_preds:
            continue

        variant_mean = np.mean(variant_preds, axis=0)

        if variant["is_yflip"]:
            variant_mean[:, 1] *= -1.0

        variant_outputs.append(variant_mean)

    if not variant_outputs:
        return np.zeros((horizon, 2), dtype=np.float32)

    return np.mean(variant_outputs, axis=0)


def calc_rmse_axis(
    pred_cum: np.ndarray,
    target_cum: np.ndarray,
    last_xy: Tuple[float, float],
    max_frames: int | None = None,
) -> Tuple[float, float, float]:
    """Kaggle RMSE と x/y 個別 RMSE を計算"""
    num_frames = len(target_cum) if max_frames is None else min(len(target_cum), max_frames)
    if num_frames == 0:
        return 0.0, 0.0, 0.0

    pred = torch.tensor(pred_cum[:num_frames], dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    target = torch.tensor(target_cum[:num_frames], dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    last_pos = torch.tensor([[[last_xy[0], last_xy[1]]]], dtype=torch.float32)
    mask = torch.ones((1, num_frames, 1), dtype=torch.bool)

    rmse = compute_kaggle_rmse(pred, target, last_pos, mask)

    pred_abs = last_pos.unsqueeze(1) + pred
    true_abs = last_pos.unsqueeze(1) + target
    diff = pred_abs - true_abs

    err_x = diff[..., 0][mask].cpu().numpy()
    err_y = diff[..., 1][mask].cpu().numpy()

    rmse_x = float(np.sqrt(np.mean(err_x ** 2))) if len(err_x) > 0 else 0.0
    rmse_y = float(np.sqrt(np.mean(err_y ** 2))) if len(err_y) > 0 else 0.0

    return float(rmse), rmse_x, rmse_y


def calc_frame_errors(
    pred_cum: np.ndarray,
    target_cum: np.ndarray,
    last_xy: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """フレームごとの誤差（Kaggle形式と x/y 差分）を返す"""
    num_frames = len(target_cum)
    if num_frames == 0:
        return np.array([]), np.array([]), np.array([])

    pred = torch.tensor(pred_cum[:num_frames], dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    target = torch.tensor(target_cum[:num_frames], dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    last_pos = torch.tensor([[[last_xy[0], last_xy[1]]]], dtype=torch.float32)

    pred_abs = (last_pos.unsqueeze(1) + pred).squeeze(0).squeeze(1)  # [F, 2]
    true_abs = (last_pos.unsqueeze(1) + target).squeeze(0).squeeze(1)
    diff = pred_abs - true_abs

    err = torch.sqrt((diff.pow(2).sum(dim=-1)) / 2.0).cpu().numpy()
    err_x = diff[:, 0].cpu().numpy()
    err_y = diff[:, 1].cpu().numpy()

    return err, err_x, err_y


def iter_target_players(feat: pd.DataFrame) -> Iterable[int]:
    """player_to_predict が立っている選手 ID を返す"""
    return feat[feat["player_to_predict"] == True]["nfl_id"].unique()


def run_error_analysis(args):
    models, scalers, model_folds = load_models(Path(args.model_dir))
    rng = np.random.default_rng(TTA_SEED)

    print("[DATA] 学習データを読み込み中...")
    train_input, train_output, _ = load_train_data(debug=args.debug, debug_size=args.debug_size)
    direction_map = build_play_direction_map(train_input)

    print("[DATA] 左向きへ統一中...")
    input_left = unify_to_left_direction(train_input, is_output=False)
    output_left = unify_to_left_direction(train_output, is_output=True, direction_map=direction_map)

    feature_cache = build_feature_cache(
        input_left,
        direction_map,
        enable_yflip=not args.disable_yflip,
    )
    fold_map = build_player_fold_map(feature_cache)
    print(f"[INFO] fold 割り当て済みサンプル数: {len(fold_map)}")

    output_by_play = {
        key: df for key, df in output_left.groupby(["game_id", "play_id"])
    }

    play_keys = list(feature_cache.keys())
    if args.limit_plays is not None:
        play_keys = play_keys[: args.limit_plays]
        print(f"[INFO] 最初の {len(play_keys)} プレイのみ評価します（limit_plays）")

    summary_rows = []
    frame_rows = []

    for gid, pid in tqdm(play_keys, desc="推論/評価"):
        ctx = feature_cache[(gid, pid)]
        out_play = output_by_play.get((gid, pid))
        if out_play is None or out_play.empty:
            continue

        feat = ctx["features"]
        for target_id in iter_target_players(feat):
            player_output = out_play[out_play["nfl_id"] == target_id].sort_values("frame_id")
            if player_output.empty:
                continue

            dx, dy = create_cumulative_displacement_labels_single_player(
                player_output,
                ctx["last_pos"],
                target_player_id=target_id,
            )
            if len(dx) == 0:
                continue

            target_cum = np.stack([dx, dy], axis=1)
            pred_cum = predict_single_player(
                ctx,
                target_id,
                models,
                scalers,
                enable_yflip=not args.disable_yflip,
                enable_shuffle=not args.disable_shuffle,
                shuffle_rounds=args.shuffle_rounds,
                rng=rng,
                model_folds=model_folds,
                sample_fold=fold_map.get((gid, pid, target_id)),
            )

            frames = player_output["frame_id"].to_numpy()
            num_frames = len(target_cum)
            last_x = ctx["last_pos"]["last_x"].get(target_id, 0.0)
            last_y = ctx["last_pos"]["last_y"].get(target_id, 0.0)
            last_xy = (last_x, last_y)

            rmse_full, rmse_x_full, rmse_y_full = calc_rmse_axis(pred_cum, target_cum, last_xy, None)
            rmse_10, rmse_x_10, rmse_y_10 = calc_rmse_axis(pred_cum, target_cum, last_xy, max_frames=10)

            frame_err, frame_err_x, frame_err_y = calc_frame_errors(pred_cum, target_cum, last_xy)

            summary_rows.append(
                {
                    "game_id": gid,
                    "play_id": pid,
                    "nfl_id": target_id,
                    "num_frames": num_frames,
                    "rmse_full": rmse_full,
                    "rmse_x_full": rmse_x_full,
                    "rmse_y_full": rmse_y_full,
                    "rmse_first10": rmse_10,
                    "rmse_x_first10": rmse_x_10,
                    "rmse_y_first10": rmse_y_10,
                }
            )

            for idx, frame_id in enumerate(frames):
                if idx >= len(frame_err):
                    break
                frame_rows.append(
                    {
                        "game_id": gid,
                        "play_id": pid,
                        "nfl_id": target_id,
                        "frame_id": int(frame_id),
                        "frame_idx": idx + 1,
                        "frame_rmse": frame_err[idx],
                        "frame_err_x": frame_err_x[idx],
                        "frame_err_y": frame_err_y[idx],
                    }
                )

    if not summary_rows:
        print("[WARN] 評価対象サンプルがありませんでした")
        return

    summary_df = pd.DataFrame(summary_rows)
    frame_df = pd.DataFrame(frame_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "sample_metrics.csv"
    frame_path = args.output_dir / "frame_errors.csv"
    summary_df.to_csv(summary_path, index=False)
    frame_df.to_csv(frame_path, index=False)

    print(f"[SAVE] サンプル集計: {summary_path}")
    print(f"[SAVE] フレーム別誤差: {frame_path}")

    topk_full = summary_df.sort_values("rmse_full", ascending=False).head(args.top_k)
    topk_10 = summary_df.sort_values("rmse_first10", ascending=False).head(args.top_k)
    worst_by_frame = (
        frame_df.sort_values("frame_rmse", ascending=False)
        .groupby("frame_idx", group_keys=False)
        .head(args.frame_top_k)
    )

    topk_full.to_csv(args.output_dir / "worst_samples_full.csv", index=False)
    topk_10.to_csv(args.output_dir / "worst_samples_first10.csv", index=False)
    worst_by_frame.to_csv(args.output_dir / "worst_each_frame.csv", index=False)

    overall_rmse = float(np.sqrt(np.mean(frame_df["frame_rmse"] ** 2)))
    overall_rmse_10 = float(
        np.sqrt(np.mean(frame_df[frame_df["frame_idx"] <= 10]["frame_rmse"] ** 2))
    ) if not frame_df[frame_df["frame_idx"] <= 10].empty else float("nan")
    overall_rmse_x = float(np.sqrt(np.mean(frame_df["frame_err_x"] ** 2)))
    overall_rmse_y = float(np.sqrt(np.mean(frame_df["frame_err_y"] ** 2)))

    print(f"[METRIC] 全フレーム Kaggle RMSE: {overall_rmse:.4f}")
    print(f"[METRIC] 先頭10フレーム Kaggle RMSE: {overall_rmse_10:.4f}")
    print(f"[METRIC] 全フレーム RMSE x/y: {overall_rmse_x:.4f} / {overall_rmse_y:.4f}")
    print(f"\n[WORST] rmse_full 上位サンプル (top {args.top_k}):")
    print(topk_full[["game_id", "play_id", "nfl_id", "num_frames", "rmse_full"]].head())
    print(f"\n[WORST] rmse_first10 上位サンプル (top {args.top_k}):")
    print(topk_10[["game_id", "play_id", "nfl_id", "num_frames", "rmse_first10"]].head())
    print(f"\n[WORST] フレーム別最大誤差サンプル (各 frame_idx 上位 {args.frame_top_k} 件):")
    print(worst_by_frame[["frame_idx", "game_id", "play_id", "nfl_id", "frame_rmse"]].head(15))


def parse_args():
    parser = argparse.ArgumentParser(description="st_single_target/v0 モデルのエラー分析")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="fold モデルと scaler のディレクトリ",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/error_analysis"), help="結果CSVの保存先")
    parser.add_argument("--limit-plays", type=int, default=None, help="評価するプレー数を制限（先頭から）")
    parser.add_argument("--top-k", type=int, default=50, help="ワーストサンプルの出力件数")
    parser.add_argument("--frame-top-k", type=int, default=10, help="フレーム別ワーストを各 frame_idx で何件出すか")
    parser.add_argument("--shuffle-rounds", type=int, default=2, help="プレイヤーシャッフルTTAの回数")
    parser.add_argument("--disable-yflip", action="store_true", help="y反転TTAを無効化")
    parser.add_argument("--disable-shuffle", action="store_true", help="プレイヤーシャッフルTTAを無効化")
    parser.add_argument("--debug", action="store_true", help="デバッグモード（load_train_data の debug を有効化）")
    parser.add_argument("--debug-size", type=int, default=2, help="デバッグ時に読み込む週数")
    return parser.parse_args()


if __name__ == "__main__":
    run_error_analysis(parse_args())
