# NFL Player Trajectory Prediction - Single Target Version

**入力はリッチ、出力は1人**: シンプルなアプローチで学習の安定性と精度向上を目指す

## 📋 概要

このプロジェクトは、NFL Big Data Bowl 2026のプレイヤー軌道予測を行うST-Transformer（Spatio-Temporal Transformer）の実装です。従来の「全プレイヤーの未来を予測する」アプローチから、**「1人のプレイヤーのみを予測する」** シンプルなアプローチに変更することで、学習の安定性と精度向上を目指しています。

### 主な特徴

- ✅ **1サンプル = 1プレー × 1人(player_to_predict)**
- ✅ **入力は全22人のコンテキスト** (リッチな情報)
- ✅ **出力は1人の軌道のみ** (シンプルなタスク)
- ✅ **Multi-Query Attention**: 全220トークン(10フレーム×22人)から直接55フレーム予測
- ✅ **Factorized ST-Transformer** で空間・時間的相互作用を学習
- ✅ **データ拡張**: Y-flip、Player Shuffle、Frame/Player Dropout

---

## 🏗️ アーキテクチャ

### データフロー

```
1プレー × N人(player_to_predict) → N個のサンプル

各サンプル:
  入力: [B, T_obs=10, 22, E]
    ├─ token0: Targeted Receiver (TR) ※固定
    ├─ token1: Passer (QB) ※固定
    ├─ token2~10: その他のオフェンス（x座標順、LOS基準）
    └─ token11~21: ディフェンス（x座標順、LOS基準）
    ※ player_to_predict はインデックスで指定（0-21のいずれか）

  ↓ Input Projection + Positional Encoding

  ↓ FactorizedSTTransformerSingleTarget

  ST Layers (4層の Factorized Attention)
    ├─ Temporal Attention: 各プレイヤーの時系列パターン
    └─ Spatial Attention: フレーム内のプレイヤー間相互作用

  ↓ Cross-Attention (Target Player Extraction)
    target_features = Extract player_to_predict features from all tokens

  ↓ Multi-Query Attention (NEW: 情報損失なし)
    55個のクエリが全220トークン(10×22)にアテンド
    [B, 220, D] → [B, 55, D]

  ↓ ResidualMLP Decoder (Deep 3-layer decoder)

  ↓ Output Head

  出力: [B, T_out=55, 2]
    └─ player_to_predict の累積変位(Δx, Δy)
```

### モデル構造

**FactorizedSTTransformerSingleTarget**
- **入力次元**: 特徴量数（デフォルト: 基本特徴 + player_to_predict相対特徴）
- **隠れ次元**: 128 (d_model)
- **アテンションヘッド数**: 8
- **ST Layer数**: 4
- **Future Decoder**: ResidualMLP (3層)
- **最大出力フレーム数**: 55

**アーキテクチャの改善点**:
- **Multi-Query Attention**: 220トークン → 55トークン直接変換（旧版: 220→10→1→55で情報損失）
- **Deep Decoder**: ResidualMLPで3層のスキップ接続
- **適切なマスク処理**: パディングトークンを完全に無視

---

## 📁 ファイル構成

```
NFL-2026-harada/
├── train_single_target.py              # メイントレーニングスクリプト
├── st_transformer_submission.py        # Kaggle推論スクリプト
├── error_analysis_single_target.py     # エラー分析スクリプト
├── README.md                            # このファイル
├── DEVELOPMENT_HISTORY.md              # 開発履歴
├── sample.md                            # サンプルコード・使用例
│
├── src/
│   ├── st_transformer.py               # モデル定義
│   │   ├── FactorizedSTTransformerSingleTarget
│   │   ├── FactorizedSTLayer
│   │   ├── TemporalAttentionLayer
│   │   ├── SpatialAttentionLayer
│   │   └── ResidualMLP
│   │
│   ├── st_transformer_multitask.py     # マルチタスクモデル（実験用）：精度向上には至らず
│   │
│   ├── tensor_utils.py                 # データ処理ユーティリティ
│   │   ├── create_play_tensor_single_target()
│   │   ├── create_target_tensor_single_player()
│   │   ├── shuffle_player_tokens()
│   │   ├── apply_frame_dropout()
│   │   ├── apply_player_dropout()
│   │   └── TemporalHuber (loss function)
│   │
│   ├── features.py                     # 特徴量エンジニアリング
│   │   ├── create_basic_features()
│   │   ├── add_player_to_predict_features()
│   │   └── create_cumulative_displacement_labels_single_player()
│   │
│   ├── data_loader.py                  # データ読み込み・前処理
│   │   ├── load_train_data()
│   │   ├── unify_to_left_direction()
│   │   ├── flip_y_direction()
│   │   └── unmirror_predictions()
│   │
│   ├── coordinate_system.py            # 座標系処理（Azimuth座標系）
│   │   ├── decompose_velocity_azimuth()
│   │   ├── compute_angle_to_target()
│   │   └── angle_difference()
│   │
│   ├── data_quality.py                 # データ品質チェック
│   │   ├── detect_flipped_orientation()
│   │   └── correct_flipped_orientation()
│   │
│   ├── utils.py                        # ユーティリティ関数
│   ├── config.py                       # 設定
│   └── __init__.py
│
├── NFL-data/                           # データディレクトリ
│   └── train/
│       ├── input_2023_w01.csv
│       ├── output_2023_w01.csv
│       └── ...
│
├── cache/                              # 特徴量キャッシュ（初回実行時に自動生成）
│   ├── train_features.pkl
│   └── train_features_yflip.pkl
│
└── st_single_target/                   # モデル保存先
    ├── model_fold1.pt
    ├── scaler_fold1.pkl
    └── cv_results.json
```

---

## 🚀 使い方

### 1. 環境構築

```bash
# 必要なパッケージのインストール
pip install torch numpy pandas scikit-learn tqdm

# オプション: MUON optimizer (推奨)
pip install muon-optimizer

# オプション: wandb (ロギング用)
pip install wandb
```

### 2. デバッグモード (動作確認)

```bash
python train_single_target.py --debug
```

**デバッグモードの設定:**
- 2週間分のデータのみ
- 1エポックのみ
- 高速な動作確認

### 3. 本番トレーニング

```bash
# 基本的な実行
python train_single_target.py \
  --batch_size 256 \
  --learning_rate 0.02 \
  --epochs 100 \
  --n_folds 5

# wandbロギング付き
python train_single_target.py \
  --batch_size 256 \
  --learning_rate 0.02 \
  --epochs 100 \
  --n_folds 5 \
  --use_wandb
```

### 4. 主なオプション

| オプション | デフォルト | 説明 |
|-----------|----------|------|
| `--debug` | False | デバッグモード(2週間、2エポック) |
| `--batch_size` | 256 | バッチサイズ |
| `--learning_rate` | 0.02 | 学習率(MUON用) |
| `--epochs` | 100 | 最大エポック数 |
| `--patience` | 20 | Early stopping の patience |
| `--n_folds` | 5 | Cross-validation の fold 数 |
| `--d_model` | 128 | Transformer隠れ層次元 |
| `--nhead` | 8 | アテンションヘッド数 |
| `--num_layers` | 4 | ST Layer 数 |
| `--max_timesteps` | 55 | 最大予測フレーム数 |
| `--use_muon` | True | MUON optimizer 使用 |
| `--no_muon` | - | AdamW に変更 |
| `--use_wandb` | False | wandb ロギング有効化 |
| `--save_dir` | ./st_single_target | モデル保存先 |
| `--precompute_workers` | 1 | (play, player) サンプル生成の並列ワーカー数 |
| `--no_yflip` | - | Y-flip拡張を無効化 |
| `--no_player_shuffle` | - | Player shuffle拡張を無効化 |
| `--no_frame_dropout` | - | Frame dropout拡張を無効化 |
| `--no_player_dropout` | - | Player dropout拡張を無効化 |
| `--frame_dropout_rate` | 0.3 | Frame dropout率 (0.0-1.0) |
| `--player_dropout_rate` | 0.2 | Player dropout率 (0.0-1.0) |
| `--no_augmentation` | - | 全ての拡張を無効化 |

### 5. 特徴量キャッシュの活用

`create_basic_features` の実行コストを抑えるため、特徴量付きの DataFrame をローカルにキャッシュできます。デフォルトでは `./cache/train_features.pkl` を参照します。

1. **初回生成**
   ```bash
   python train_single_target.py --feature_cache_dir ./cache
   ```
   実行完了後、`cache/train_features.pkl` が作成され、次回以降は自動的に読み込まれます。

2. **キャッシュの場所やファイル名を変更したい場合**
   ```bash
   python train_single_target.py \
     --feature_cache_dir /path/to/cache \
     --feature_cache_name custom_features.pkl
   ```

3. **キャッシュを無視して再計算したい場合**
   - `--force_feature_cache` を付与するか、もしくは `--debug` モードで実行すると毎回再計算します。
   ```bash
   python train_single_target.py --force_feature_cache
   ```

4. **他環境で流用する場合**
   生成済みの `cache/train_features.pkl` を共有し、同じ `--feature_cache_dir`/`--feature_cache_name` を指定すれば計算をスキップできます。

---

## 📊 データ仕様

### 入力データ

**形状**: `[B, T_obs=10, 22, E]`

- `B`: バッチサイズ
- `T_obs`: 観測フレーム数 (過去10フレーム)
- `22`: 最大プレイヤー数 (NFL仕様)
- `E`: 特徴量数（設定により変動）

**特徴量の構成** (合計: 101 or 109特徴量):
1. **基本特徴**: `create_basic_features()` で生成 (101特徴量)
   - **位置**: x, y (2)
   - **速度**: velocity_x, velocity_y, s (3)
   - **加速度**: acceleration_x, acceleration_y, acceleration_magnitude (3)
     ※ 速度変化から計算（より信頼性が高い）
   - **向き**: Dir_X, Dir_Y (sin/cos), Orientation_X, Orientation_Y (sin/cos), dir, o (8)
   - **ボール関連**: BallDistanceX/Y, DistanceToBall, BallAngleX/Y, angle_to_ball, angle_diff_to_ball, required_v_x/y (9)
   - **役割情報**: is_offense, is_targeted_receiver, is_passer, is_coverage, is_other_route_runner, absolute_yardline_normalized (6)
   - **フィールド境界**: dist_to_sideline_left/right, dist_from_sideline, dist_from_endzone (4)
   - **ターゲット整合性**: velocity_alignment, velocity_perpendicular (2)
   - **物理特性**: bmi, kinetic_energy, momentum_x/y (4)
   - **運動変化**: s_change, dir_change, o_change, a_change, orientation_diff (5)
   - **幾何学的予測**: geo_endpoint_x/y (2)
   - **距離変化率**: d2ball_dt, d2ball_ddt, time_to_intercept (3)
   - **時間的緊急性**: time_to_end, time_urgency, time_dist_urgency (3)
   - **プレイヤー相互作用**: nearest_opp_dist/angle/rel_vx/rel_vy, is_being_chased, nearest_tm_dist/angle, opp_density_3y/5y, tm_density_3y/5y, local_congestion (12)
   - **Passer相対特徴**: dist_to_passer, angle_to_passer_x/y, relative_velocity_to_passer_x/y, relative_acceleration_to_passer_x/y, is_passer_flag (8)
   - **Targeted Receiver相対特徴**: dist_to_target_receiver, angle_to_target_receiver_x/y, relative_velocity_to_tr_x/y, relative_acceleration_to_tr_x/y, is_target_receiver_flag (8)
   - **守備カバレッジ**: target_ambiguity_score, dist_to_2nd_nearest_wr, nearest_is_TR, num_wrs_in_radius_5/10, coverage_switch_indicator, dist_to_TR_change_rate, is_closing_on_TR, TR_pursuit_consistency, dist_to_nearest_non_TR_wr, threat_score_of_nearest_non_TR, TR_distance_vs_nearest_wr_distance (12)
   - **チーム展開**: TeamDistance, EnemyTeamDistance, TeamXstd, EnemyXstd, TeamYstd, EnemyYstd (6)
   - **距離ランキング**: DistanceToBallRank, DistanceToBallRank_AttTeam, DistanceToBallRank_DefTeam (3)

2. **player_to_predict相対特徴** (オプション、Config.USE_PLAYER_TO_PREDICT_FEATURES=True時に追加される +8特徴量):
   - dist_to_player_to_predict
   - angle_to_player_to_predict_x/y (sin/cos)
   - relative_velocity_to_p2p_x/y
   - relative_acceleration_to_p2p_x/y
   - is_player_to_predict

**座標系**: Azimuth座標系を使用
- 0度 = 北（フィールド上方向、+y方向）
- 時計回りが正
- 速度分解: vx = s × sin(θ), vy = s × cos(θ)

### 出力データ

**形状**: `[B, T_out=55, 2]`

- `B`: バッチサイズ
- `T_out`: 予測フレーム数 (最大55フレーム)
- `2`: (累積Δx, 累積Δy) - 最終観測点からの累積変位

### マスク

- **player_mask**: `[B, 22]` - 有効なプレイヤー位置
- **frame_mask**: `[B, T_obs]` - 有効な観測フレーム
- **target_mask**: `[B, T_out]` - 有効な予測フレーム

---

## 🧪 推論・評価

### Kaggle推論

```bash
# ローカルテスト
python st_transformer_submission.py

# Kaggle環境で自動起動
# NFLInferenceServer が predict() 関数を呼び出す
```

**推論の特徴**:
- **TTA (Test-Time Augmentation)**:
  - Y-flip TTA: y方向反転による予測平均
  - Player Shuffle TTA: プレイヤートークンのシャッフル
- **Fold平均**: 全foldモデルの予測を平均
- **データ品質チェック**: o (orientation) の裏返り補正

### エラー分析

```bash
# 基本的な実行
python error_analysis_single_target.py

# オプション付き実行
python error_analysis_single_target.py \
  --model-dir st_single_target/v0 \
  --output-dir output/error_analysis \
  --top-k 50 \
  --shuffle-rounds 2
```

**出力ファイル**:
- `sample_metrics.csv`: サンプル別のRMSE統計
- `frame_errors.csv`: フレーム別の誤差
- `worst_samples_full.csv`: 全フレームでのワーストサンプル
- `worst_samples_first10.csv`: 先頭10フレームでのワーストサンプル
- `worst_each_frame.csv`: フレーム別ワースト事例

---

## 🔧 NFLSingleTargetDataset の仕様

### クラス概要

```python
class NFLSingleTargetDataset(Dataset):
    """
    Dataset for single-target ST-Transformer training with augmentation

    1サンプル = 1プレー × 1人(player_to_predict)
    """
```

### 主要メソッド

#### `__init__`

```python
def __init__(
    self,
    player_samples: list,                      # [(game_id, play_id, nfl_id, is_yflip), ...]
    precomputed_samples: dict,                 # 事前計算されたテンソル
    feature_cache: dict,                       # 特徴量キャッシュ
    feature_cols: list,                        # 特徴量カラム名
    max_timesteps: int = 55,
    max_players: int = 22,
    scaler: StandardScaler = None,             # 標準化用 (validationで使用)
    fit_scaler: bool = False,                  # scalerをfitするか (trainingで使用)
    use_yflip_augmentation: bool = True,       # Y-flip拡張
    use_player_shuffle_augmentation: bool = True,  # Player shuffle拡張
    use_frame_dropout: bool = False,           # Frame dropout拡張
    use_player_dropout: bool = False,          # Player dropout拡張
    frame_dropout_rate: float = 0.3,
    player_dropout_rate: float = 0.2,
    seed: int = None                           # 再現性のためのシード
):
```

#### `__getitem__`

```python
def __getitem__(self, idx):
    """
    Returns:
        feat_tensor: [T_obs, 22, E] - 入力特徴量（拡張・正規化済み）
        player_mask: [22] - プレイヤーマスク
        frame_mask: [T_obs] - フレームマスク
        target_player_idx: scalar - player_to_predictのトークンインデックス
        target_tensor: [T_out, 2] - ラベル (累積変位)
        target_mask: [T_out] - ターゲットマスク
        last_position: [2] - 最終観測位置
    """
```

**処理フロー**:
1. Y-flip拡張: ランダムに通常版/Y-flip版を選択
2. Frame/Player dropout: マスクを更新してドロップアウト
3. StandardScaler適用
4. パディングトークンを0にマスク
5. Player shuffle拡張: TR/QB以外をシャッフル

#### `collate_fn`

```python
def collate_fn(self, batch):
    """
    バッチ化（StandardScalerは__getitem__で適用済み）

    Returns:
        input_batch: [B, T_obs, 22, E]
        player_mask: [B, 22]
        frame_mask: [B, T_obs]
        target_indices: [B] - 各サンプルのplayer_to_predictインデックス
        target_batch: [B, T_out, 2]
        target_mask: [B, T_out]
        batch_last_positions: [B, 2]
    """
```

### データ前処理

**precompute_player_samples()**
- 全(play, player_to_predict, is_yflip)組み合わせを事前計算
- 通常版とY-flip版の両方を生成
- メモリに保存して高速化
- StandardScaler用の特徴量もキャッシュ

**特徴量の正規化:**
- Training set で StandardScaler を fold毎に fit
- Validation set では同じ scaler を使用
- `__getitem__`でサンプル毎に適用（dropout後）

---

## 📈 学習の流れ

### 1. データ準備

```python
# 1プレーから複数サンプル生成
precomputed_samples, feature_cache, player_samples = precompute_player_samples(
    train_input, train_output, feature_cols, valid_plays,
    max_timesteps=55, max_players=22
)

# 例: 1000プレー × 平均8人 = 8000サンプル
```

### 2. Cross-Validation

```python
# GroupKFold でゲームIDごとに分割
gkf = GroupKFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(gkf.split(player_samples, groups=game_ids)):
    # Training dataset (scaler を fit)
    train_dataset = NFLSingleTargetDataset(..., fit_scaler=True)

    # Validation dataset (同じ scaler を使用)
    val_dataset = NFLSingleTargetDataset(..., scaler=train_dataset.scaler)
```

### 3. トレーニングループ

```python
for epoch in range(epochs):
    # Training
    train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)

    # Validation
    val_loss, val_rmse = validate(model, val_loader, loss_fn, device)

    # Learning rate scheduling (Warmup + Cosine Annealing)
    scheduler.step()

    # Early stopping (Kaggle RMSE based)
    if val_rmse < best_val_rmse:
        save_model()
```

### 4. 損失関数

**TemporalHuber Loss**
- Huber Loss (外れ値に頑健)
- 時間的減衰 (近未来を重視)
- マスク処理対応

```python
loss_fn = TemporalHuber(delta=0.5, time_decay=0.0)
loss = loss_fn(predictions, targets, target_mask)
```

### 5. Optimizer

**MUON (推奨)**
- 高い学習率(0.02)で安定学習
- Momentum=0.95

**AdamW (代替)**
- 学習率: 1e-4
- Weight decay: 1e-5

### 6. Learning Rate Schedule

**Warmup + Cosine Annealing**
- Warmup: 5 epochs (線形増加)
- Cosine Annealing: 残りepochs

---

## 🎯 評価指標

### 1. TemporalHuber Loss
- 学習時の損失関数
- 時間減衰付き

### 2. RMSE (displacement)
- 変位ベースのRMSE
- 学習監視用

### 3. RMSE (Kaggle format)
- 絶対座標ベースのRMSE
- Kaggle評価基準
- **Early stopping に使用**

```python
# 累積変位 → 絶対座標変換
pred_positions = last_positions + predictions
true_positions = last_positions + targets

# ユークリッド距離
euclidean_dist = sqrt((pred_pos - true_pos)^2)

# Kaggle RMSE
rmse = sqrt(mean(euclidean_dist^2) / 2)
```

---

## 💾 出力ファイル

トレーニング完了後、以下のファイルが `--save_dir` に保存されます:

```
st_single_target/
├── model_fold1.pt              # Fold 1 のベストモデル
├── model_fold2.pt
├── model_fold3.pt
├── model_fold4.pt
├── model_fold5.pt
├── scaler_fold1.pkl            # Fold 1 の StandardScaler
├── scaler_fold2.pkl
├── scaler_fold3.pkl
├── scaler_fold4.pkl
├── scaler_fold5.pkl
└── cv_results.json             # CV結果サマリー
```

### cv_results.json の内容

```json
{
  "cv_results": [
    {
      "fold": 1,
      "val_loss": 0.456,
      "val_rmse": 1.234
    },
    ...
  ],
  "mean_val_loss": 0.450,
  "mean_val_rmse": 1.250,
  "model_config": {...},
  "train_config": {...}
}
```

---

## 🔍 設計の特徴

### データ拡張戦略

| 拡張手法 | 説明 | 効果 |
|---------|------|------|
| **Y-flip** | y座標を反転した版を事前生成 | フィールド対称性の学習 |
| **Player Shuffle** | 攻撃・守備それぞれの内部でトークンをランダムシャッフル<br>※token0-10（TR/QB含む）とtoken11-21をそれぞれ内部でシャッフル | プレイヤー順序への過学習防止<br>TR/QBも含めてシャッフルすることで位置不変性を学習 |
| **Frame Dropout** | 一部フレームをランダムドロップ（最終フレームは保護） | 時間的頑健性の向上 |
| **Player Dropout** | 一部プレイヤーをランダムドロップ（player_to_predictは保護） | 欠損への対応力向上 |

### アーキテクチャの改善

**旧版の問題点**:
- 220トークン → 10トークン → 1トークン → 55トークンの多段階プーリング
- 情報損失が大きい
- 予測精度の頭打ち

**新版の改善**:
- **Multi-Query Attention**: 220トークン → 55トークン直接変換
- **情報損失なし**: 全spatio-temporal情報を保持
- **Deep Decoder**: ResidualMLP (3層) で強力な表現力

### データ品質管理

- **方向統一**: `unify_to_left_direction()`
  - 全プレーを左向き（`play_direction == "left"`）に統一
  - `play_direction == "right"` の場合：
    - x座標をミラーリング: `x' = FIELD_X_MAX - x`
    - y座標をミラーリング: `y' = FIELD_Y_MAX - y`
    - 角度を180度回転: `dir' = (dir + 180) % 360`, `o' = (o + 180) % 360`
  - 入力データと出力データの両方に適用（CRITICAL）
- **Y-flip拡張**: `flip_y_direction()`（データ拡張用）
  - y座標を反転: `y' = FIELD_Y_MAX - y`
  - 角度を水平反転: `dir' = (180 - dir) % 360`, `o' = (180 - o) % 360`
  - 方向統一後に適用
- **o (orientation) の裏返り補正**: `detect_flipped_orientation()` / `correct_flipped_orientation()`
  - センサー誤差による向き（o）の180度ずれを検出・補正
  - 方向統一の前に実施
- **最終観測フレームの統一**: 各選手の直近10フレームを使用

---

## 🛠️ トラブルシューティング

### Q1: メモリ不足エラー

```bash
# バッチサイズを減らす
python train_single_target.py --batch_size 128

# または d_model を小さくする
python train_single_target.py --d_model 64
```

### Q2: Loss が下がらない

- Learning rate を調整
  ```bash
  python train_single_target.py --learning_rate 0.01
  ```
- Warmup epochs を増やす
  ```bash
  python train_single_target.py --warmup_epochs 10
  ```

### Q3: MUON optimizer が使えない

```bash
# AdamW に切り替え
python train_single_target.py --no_muon --learning_rate 1e-4
```

### Q4: データが見つからない

```bash
# デバッグモードで確認
python train_single_target.py --debug

# data/ ディレクトリの確認
ls data/train/
```

---

## 📚 主要な実装ポイント

### 1. プレイヤートークンの配置

```python
# create_play_tensor_single_target() in tensor_utils.py
# Token配置ルール（固定レイアウト）:
# - token0: Targeted Receiver (TR) ※固定
# - token1: Passer (QB) ※固定
# - token2~10: その他のオフェンス（9人まで）※x座標でソート（LOS基準）
# - token11~21: ディフェンス（11人まで）※x座標でソート（LOS基準）
# - 空きスロットはマスク（zeros）
# player_to_predictはtarget_player_idxで指定（0-21のいずれか）
```

### 2. データ正規化の順序

```python
# NFLSingleTargetDataset.__getitem__() の処理順:
# 1. Frame/Player dropout (マスク更新)
# 2. StandardScaler適用
# 3. パディング位置を0にマスク  # CRITICAL: dropout後に実施
# 4. Player shuffle
```

### 3. Test-Time Augmentation

```python
# st_transformer_submission.py
# - Y-flip: 通常版とY-flip版の予測平均
# - Player Shuffle: シャッフル版を複数回生成して平均
# - Fold平均: 全foldモデルの予測を平均
```

### 4. データ品質チェック

```python
# detect_flipped_orientation() in data_quality.py
# s (speed) と velocity_magnitude の不一致を検出
# 閾値: abs(s - v_mag) > 0.5 かつ abs(180-s - v_mag) < 0.5
```

---

## 📝 ライセンス

このプロジェクトは個人用の研究・学習目的です。

---

## 🙏 謝辞

- NFL Big Data Bowl 2026
- Anthropic Claude Code
- MUON Optimizer

---

**最終更新**: 2025-11-26
