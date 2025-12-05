"""
Kaggle 推論用スクリプト (ST-Transformer v0)

- `/kaggle/input/NFL-v9/st-transformer/v0` に保存した fold モデルと scaler を読み込む
- `predict(test, test_input)` を評価サーバーに渡して使う前提
- すべてのプレーを左向きに統一して特徴量を作成し、最後に元の向きへ戻す
- 学習は「最終観測点からの累積差分」なので、推論も累積で解釈してから絶対座標へ戻す
- 要求 horizon を超える frame は「最後の予測を維持」して穴を埋める
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import polars as pl
import torch

# src パスを解決（ローカルでも /kaggle/input/NFL-v9 でも動くように）
BASE_DIR = Path(__file__).resolve().parent
KAGGLE_DIR = Path("/kaggle/input/NFL-v9")

for cand in (BASE_DIR, KAGGLE_DIR):
    if (cand / "src").exists():
        sys.path.insert(0, str(cand))
        break

from src.config import Config
from src.data_loader import flip_y_direction, unify_to_left_direction, unmirror_predictions
from src.data_quality import detect_flipped_orientation, correct_flipped_orientation
from src.features import (
    add_player_to_predict_features,
    create_basic_features,
    extract_last_known_positions,
    get_feature_columns,
)
from src.st_transformer import FactorizedSTTransformerSingleTarget
from src.tensor_utils import (
    create_play_tensor_single_target,
    get_target_player_token_index,
    shuffle_player_tokens,
)

# =============================================================================
# グローバル設定
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/kaggle/input/NFL-v9/st-transformer/v0"))
FEATURE_COLS = get_feature_columns(include_p2p_features=True)
MAX_INPUT_FRAMES = Config.WINDOW_SIZE
MAX_HORIZON = Config.MAX_FUTURE_HORIZON
ENABLE_Y_FLIP_TTA = True  # y反転TTAを使うか
ENABLE_PLAYER_SHUFFLE_TTA = True  # プレイヤーシャッフルTTAを使うか（TR/QB固定）
PLAYER_SHUFFLE_TTA_ROUNDS = 2  # シャッフルを繰り返す回数（各foldごと）
TTA_SEED = 12345  # TTA用の乱数シード
_tta_rng = np.random.default_rng(TTA_SEED)

_models_loaded = False
_models = []
_scalers = []


# =============================================================================
# モデル & スケーラ読み込み
# =============================================================================
def load_models_once():
    """初回呼び出し時に fold モデルと scaler をまとめてロード"""
    global _models_loaded, _models, _scalers

    if _models_loaded:
        return

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"MODEL_DIR が見つかりません: {MODEL_DIR}")

    model_paths = sorted(MODEL_DIR.glob("model_fold*.pt"))
    if not model_paths:
        raise FileNotFoundError(f"model_fold*.pt が見つかりません ({MODEL_DIR})")

    for mp in model_paths:
        fold_str = mp.stem.replace("model_fold", "")
        scaler_path = MODEL_DIR / f"scaler_fold{fold_str}.pkl"
        if not scaler_path.exists():
            print(f"[WARN] scaler が見つからないため fold{fold_str} をスキップ")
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

        _models.append(model)
        _scalers.append(scaler)

    if not _models:
        raise RuntimeError("モデルが 1 つもロードできませんでした")

    _models_loaded = True
    print(f"[LOAD] fold モデル {_models.__len__()} 個をロード ({MODEL_DIR})")


# =============================================================================
# ヘルパー
# =============================================================================
def _build_play_cache(test_input_pd: pd.DataFrame, direction_map: Dict[Tuple[int, int], str]):
    """プレー単位で特徴量・最後の位置・horizon をキャッシュ"""
    cache = {}

    # 左向き統一（特徴量は左基準で作成する）
    unified = test_input_pd.copy()

    # 訓練時と同じ o 裏返り補正を適用
    required_cols = {"game_id", "play_id", "nfl_id", "frame_id", "s", "o", "dir", "player_role"}
    if required_cols.issubset(unified.columns):
        flipped = detect_flipped_orientation(unified)
        if not flipped.empty:
            unified = correct_flipped_orientation(unified, flipped)
            print(f"[DATA] 補正: o を反転した対象 {len(flipped)} 組")
    else:
        print("[WARN] o 裏返り検出に必要な列が不足しているため補正をスキップします")

    unified = unify_to_left_direction(unified, is_output=False)
    unified = unified.sort_values(["game_id", "play_id", "frame_id", "nfl_id"])

    for (gid, pid), df_play in unified.groupby(["game_id", "play_id"]):
        if df_play.empty:
            continue

        # 学習時と同じく「各選手ごとの直近 MAX_INPUT_FRAMES フレーム」にそろえる
        # （そうしないと特徴は序盤、last_pos は終盤という食い違いが生じる）
        df_play = (
            df_play
            .groupby(["nfl_id"], group_keys=False)
            .tail(MAX_INPUT_FRAMES)
            .sort_values(["frame_id", "nfl_id"])
        )

        feat = create_basic_features(df_play)
        feat_yflip = None
        if ENABLE_Y_FLIP_TTA:
            df_play_yflip = flip_y_direction(df_play, is_output=False)
            feat_yflip = create_basic_features(df_play_yflip)

        horizon = int(df_play["num_frames_output"].max()) if "num_frames_output" in df_play else MAX_HORIZON
        horizon = min(MAX_HORIZON, max(1, horizon))

        cache_entry = {
            "features": feat,
            "horizon": horizon,
            "last_pos": extract_last_known_positions(df_play, gid, pid),
            "play_dir": direction_map.get((gid, pid), "left"),
        }

        if feat_yflip is not None:
            cache_entry["features_yflip"] = feat_yflip

        cache[(gid, pid)] = cache_entry

    return cache


def _scale_and_mask(feat_tensor: torch.Tensor, player_mask: torch.Tensor, frame_mask: torch.Tensor, scaler) -> torch.Tensor:
    """StandardScaler を適用し、padding 位置を 0 に戻す"""
    feat_tensor = feat_tensor.to(DEVICE)
    player_mask = player_mask.to(DEVICE)
    frame_mask = frame_mask.to(DEVICE)

    mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=DEVICE).view(1, -1)
    scale = torch.tensor(scaler.scale_, dtype=torch.float32, device=DEVICE).view(1, -1)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    feat_tensor = (feat_tensor - mean) / scale

    P = feat_tensor.shape[1]
    combined_mask = (frame_mask.unsqueeze(1) & player_mask[:P].unsqueeze(0)).unsqueeze(2)
    feat_tensor = feat_tensor * combined_mask.float()
    return feat_tensor, player_mask, frame_mask


def _predict_single_player(ctx: dict, target_nfl_id: int) -> np.ndarray:
    """1 プレイヤー分を全 fold + TTA で推論して平均を返す"""
    horizon = ctx["horizon"]

    def _prepare_variant(feat_df: pd.DataFrame, is_yflip: bool):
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

    base_variant = _prepare_variant(ctx["features"], is_yflip=False)
    if base_variant is not None:
        variants.append(base_variant)

    if ENABLE_Y_FLIP_TTA and ctx.get("features_yflip") is not None:
        yflip_variant = _prepare_variant(ctx["features_yflip"], is_yflip=True)
        if yflip_variant is not None:
            variants.append(yflip_variant)

    if not variants:
        return np.zeros((horizon, 2), dtype=np.float32)

    def _forward_single(model, ft, pm, fm, target_idx: int):
        target_idx_tensor = torch.tensor([int(target_idx)], device=DEVICE)
        with torch.no_grad():
            out = model(
                ft.unsqueeze(0),
                target_player_idx=target_idx_tensor,
                player_mask=pm.unsqueeze(0),
                frame_mask=fm.unsqueeze(0),
                num_timesteps=horizon,
            )
        return out.squeeze(0).detach().cpu().numpy()

    variant_outputs = []
    for variant in variants:
        variant_preds = []

        for model, scaler in zip(_models, _scalers):
            ft, pm, fm = _scale_and_mask(
                variant["feat_tensor"].clone(),
                variant["player_mask"].clone(),
                variant["frame_mask"].clone(),
                scaler,
            )

            # ベース（シャッフルなし）
            variant_preds.append(_forward_single(model, ft, pm, fm, variant["target_idx"]))

            # プレイヤーシャッフルTTA
            if ENABLE_PLAYER_SHUFFLE_TTA and PLAYER_SHUFFLE_TTA_ROUNDS > 0:
                for _ in range(PLAYER_SHUFFLE_TTA_ROUNDS):
                    s_feat, s_mask, new_idx = shuffle_player_tokens(
                        ft.clone(),
                        pm.clone(),
                        variant["target_idx"],
                        rng=_tta_rng,
                    )
                    variant_preds.append(_forward_single(model, s_feat, s_mask, fm.clone(), new_idx))

        if not variant_preds:
            continue

        variant_mean = np.mean(variant_preds, axis=0)

        # y反転分は符号を戻す
        if variant["is_yflip"]:
            variant_mean[:, 1] *= -1.0

        variant_outputs.append(variant_mean)

    if not variant_outputs:
        return np.zeros((horizon, 2), dtype=np.float32)

    return np.mean(variant_outputs, axis=0)


# =============================================================================
# Kaggle 評価用 predict 関数
# =============================================================================
def predict(test: pl.DataFrame, test_input: pl.DataFrame) -> pl.DataFrame:
    """
    評価サーバーが呼び出すエントリーポイント

    Args:
        test: 予測対象フレーム (game_id, play_id, nfl_id, frame_id)
        test_input: 過去フレーム (play_direction を含む)
    """
    load_models_once()

    test_pd = test.to_pandas() if hasattr(test, "to_pandas") else pd.DataFrame(test)
    test_input_pd = test_input.to_pandas() if hasattr(test_input, "to_pandas") else pd.DataFrame(test_input)

    # 元の向きを保存（後で戻すため）
    direction_map = (
        test_input_pd[["game_id", "play_id", "play_direction"]]
        .drop_duplicates()
        .set_index(["game_id", "play_id"])["play_direction"]
        .to_dict()
    )

    play_cache = _build_play_cache(test_input_pd, direction_map)

    # 予測結果をマップに格納（キーは play + player + frame）
    pred_map = {}

    for (gid, pid, nid), frames in test_pd.groupby(["game_id", "play_id", "nfl_id"]):
        ctx = play_cache.get((gid, pid))
        if ctx is None:
            continue  # 安全側: 何もない場合はスキップ

        # fold 平均予測（累積Δx, Δy）
        cum_disp = _predict_single_player(ctx, nid)
        horizon = cum_disp.shape[0]

        last_x = ctx["last_pos"]["last_x"].get(nid, 0.0)
        last_y = ctx["last_pos"]["last_y"].get(nid, 0.0)
        play_dir = ctx["play_dir"]

        for _, row in frames.sort_values("frame_id").iterrows():
            step = int(row["frame_id"]) - 1
            step_idx = min(step, horizon - 1)

            dx, dy = cum_disp[step_idx]
            x_uni = last_x + dx
            y_uni = last_y + dy

            x_uni = float(np.clip(x_uni, Config.FIELD_X_MIN, Config.FIELD_X_MAX))
            y_uni = float(np.clip(y_uni, Config.FIELD_Y_MIN, Config.FIELD_Y_MAX))

            x_out, y_out = unmirror_predictions(x_uni, y_uni, play_dir)
            pred_map[(gid, pid, nid, row["frame_id"])] = (x_out, y_out)

    # 入力順を維持して DataFrame を構築
    rows = []
    for row in test_pd.itertuples(index=False):
        key = (row.game_id, row.play_id, row.nfl_id, row.frame_id)
        if key in pred_map:
            px, py = pred_map[key]
        else:
            ctx = play_cache.get((row.game_id, row.play_id))
            if ctx is not None:
                lx = ctx["last_pos"]["last_x"].get(row.nfl_id, Config.FIELD_X_MIN)
                ly = ctx["last_pos"]["last_y"].get(row.nfl_id, Config.FIELD_Y_MIN)
                px, py = unmirror_predictions(lx, ly, ctx["play_dir"])
            else:
                px, py = Config.FIELD_X_MIN, Config.FIELD_Y_MIN
        rows.append({"x": px, "y": py})

    return pl.DataFrame(rows)


# =============================================================================
# ローカル/コンペ環境での起動
# =============================================================================
if __name__ == "__main__":
    try:
        import kaggle_evaluation.nfl_inference_server as nfl

        server = nfl.NFLInferenceServer(predict)
        if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
            print("[SERVER] Starting inference server...")
            server.serve()
        else:
            print("[SERVER] Running local gateway for testing...")
            server.run_local_gateway(("/kaggle/input/nfl-big-data-bowl-2026-prediction/",))
    except ImportError:
        print("kaggle_evaluation が無い環境では predict 関数のみ利用できます。")
