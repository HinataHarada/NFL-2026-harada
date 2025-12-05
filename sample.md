# CLAUDE.md

このファイルは、このリポジトリで作業する際にClaude Code (claude.ai/code) へのガイダンスを提供します。

## プロジェクト概要

これは**NFL Big Data Bowl 2026**コンペティションの**予測部門**プロジェクトです。目標は、パス投球後からキャッチ/不成功まで、各フレームにおける選手の位置(x, y)を予測することです。将来のライブデータ（2025年シーズン週）で評価されます。

**主な課題**: 投球前のトラッキングデータ、ボール着地点、出力フレーム長から、将来の選手軌道（10 fps）を予測します。

## コンペティションの背景（nfl_big_data_bowl_2026_agent.mdより）

- **入力**: 投球前のトラッキング要約 + 対象レシーバ情報 + ボール着地点(ball_land_x, ball_land_y) + 予測フレーム長(num_frames_output)
- **出力**: 投球後の各フレームにおける選手位置(x, y)
- **評価**: 将来のライブデータ（2025年12月～2026年1月）でのRMSE
- **提出**: Kaggle Notebooksのみ、9時間実行制限、インターネット不可、出力は`submission.csv`必須
- **重要**: 分布シフトが予想される（将来の週）ため、過学習とリークを回避

## コアアーキテクチャ

### モデルパイプライン（8段階の特徴量エンジニアリング）

コードベースは`prepare_sequences_fixed()`内で洗練された特徴量エンジニアリングパイプラインを実装しています：

1. **方向の統一** (`unify_left_direction`): 右方向のプレーを'left'方向にミラーして一貫した学習を実現
2. **基本特徴** (`create_base_features`): 物理属性、運動学（速度/加速度分解）、役割、ボール関連特徴
3. **時系列特徴** (`create_lag_features`): ラグ特徴（1-5フレーム）、ローリングウィンドウ（3, 5）、EMAスムージング
4. **対戦相手との相互作用** (`get_opponent_features`): 最近接対戦相手距離、接近速度、ディフェンダー-レシーバーミラー関係
5. **ルートパターン** (`extract_route_patterns`): 軌道特徴（直線性、旋回、深さ/幅）のKMeansクラスタリング（7クラスタ）
6. **GNN埋め込み** (`compute_neighbor_embeddings`): 指数距離重み付けによるグラフベースの近傍特徴（K=6、半径=30、tau=8）
7. **高度な特徴** (`add_advanced_features`): 差分特徴、フィールド境界、プレッシャーメトリクス、戦術的特徴
8. **幾何学的特徴** (`add_geometric_features`): **コアイノベーション** - 物理ベースのエンドポイント推定:
   - レシーバーはボール着地点に収束
   - ディフェンダーは空間オフセット付きでレシーバーをミラー
   - エンドポイント到達に必要な速度/加速度

### モデルアーキテクチャ

**SpatioTemporalTransformer**（1108-1186行目）:
- 入力投影 → Transformerエンコーダー（4層、8ヘッド）→ 注意プーリング → 残差MLP → 累積変位
- XとY方向で別々のモデル
- frame-to-frame 学習に合わせて `time_decay=0` で TemporalHuber（delta=0.5）を使用

### 学習戦略

- **5分割GroupKFold**: `game_id`でグループ化してリークを防止
- **分割ごとの特徴標準化**: trainデータのみでfit
- **可変長シーケンス**: マスク付きパディングで最大94フレーム
- **早期停止**: patience=40エポック
- **デバッグモード**: `is_debug=True`で2週間、2エポックの高速イテレーション

## コードの実行方法

### 学習

```python
# クイックデバッグ学習（2週間、2エポック）
is_debug = True  # Configセクションで設定
python 1104my0-582train.py

# フル学習（19週間、最大250エポック）
is_debug = False
python 1104my0-582train.py
```

### 主要な設定パラメータ

`Config`クラス内（39-63行目）:
- `DATA_DIR`: コンペティションデータへのパス（`/kaggle/input/nfl-big-data-bowl-2026-prediction`）
- `WINDOW_SIZE = 12`: 時間的入力ウィンドウサイズ
- `MAX_FUTURE_HORIZON = 94`: 最大予測長
- `SEED = 42`: 再現性のための乱数シード
- `N_FOLDS = 5`: クロスバリデーション分割数
- `EPOCHS = 2 if is_debug else 250`: 学習エポック数
- `NFILE = 2 if is_debug else 19`: ロードする週次ファイル数

幾何学的特徴パラメータ:
- `K_NEIGH = 6`: GNNの近傍数
- `RADIUS = 30.0`: 近傍検索の空間半径
- `TAU = 8.0`: 距離減衰パラメータ
- `N_ROUTE_CLUSTERS = 7`: ルートパターンクラスタ数

### モデルの成果物

モデルは`./new_all_alldrop0.2/`に保存されます:
- `model_x_fold{1-5}.pth`: X方向モデル
- `model_y_fold{1-5}.pth`: Y方向モデル
- `scaler_fold{1-5}.pkl`: 特徴量スケーラー
- `route_kmeans.pkl`, `route_scaler.pkl`: ルートクラスタリングオブジェクト
- `feature_columns.pkl`: 特徴量カラム名

## 重要な実装の詳細

### 座標系と角度

**重要**: NFLの座標系は**+y = 0°、時計回り**を使用:
```python
# 正しい速度分解
theta = np.deg2rad(df['dir'].fillna(0))
df['velocity_x'] = df['s'] * np.sin(theta)
df['velocity_y'] = df['s'] * np.cos(theta)
```

### 方向の統一

すべてのプレーは学習前に"left"方向にミラーされます:
- 右方向のプレー: `x' = 120 - x`、`y' = 53.3 - y`、`dir' = (dir + 180) % 360`
- 入力データと出力データの両方に一貫して適用する必要があります
- `build_play_direction_map()`が`play_direction`列からマッピングを作成

### 可変長出力の処理

各プレーは異なる`num_frames_output`を持ちます:
- 学習: マスク付きで`MAX_FUTURE_HORIZON`までパディング
- 損失: マスクを使用して有効なフレームのみで計算
- 推論: 選手ごとに必要なフレームのみ生成

### 特徴量エンジニアリングの依存関係

順序が重要です！各ステップは前のステップに依存します:
1. 方向の統一を最初に実行
2. 時系列特徴の前に基本特徴（velocity_x/yが必要）
3. 対戦相手特徴には基本特徴が必要
4. 幾何学的特徴には対戦相手特徴が必要（ミラー関係）

## よくある落とし穴（agent.mdより）

- [ ] **角度座標系**: sin/cos分解の誤り
- [ ] **可変長**: `num_frames_output`を無視すると形状の不一致が発生
- [ ] **評価範囲**: `player_to_predict == True`のみがスコアリング対象
- [ ] **将来LBの過学習**: モデルは未見の将来週で評価される
- [ ] **提出IDフォーマット**: `{game_id}_{play_id}_{nfl_id}_{frame_id}`必須
- [ ] **出力ファイル名**: 正確に`submission.csv`である必要があります

## コード構造

```
NFL/
├── 1104my0-582train.py        # メイン学習スクリプト（最新版）
├── 1105my0-577train.py        # 代替学習スクリプト
├── 1104my0-582train.ipynb     # ノートブック版（Kaggle用）
├── 1105my0-577train.ipynb     # 代替ノートブック
├── nfl_big_data_bowl_2026_agent.md  # コンペティション戦略ガイド
└── new_all_alldrop0.2/        # モデル出力ディレクトリ
```

### メインスクリプトのセクション

1. **39-73行目**: 設定とシード設定
2. **83-168行目**: 基本特徴量エンジニアリング
3. **174-221行目**: 時系列特徴
4. **227-308行目**: 対戦相手相互作用特徴
5. **314-379行目**: ルートパターンクラスタリング
6. **385-477行目**: GNN近傍埋め込み
7. **483-567行目**: 幾何学的特徴（高インパクト）
8. **573-652行目**: 高度な特徴
9. **658-692行目**: 時間ベース特徴
10. **702-740行目**: 方向統一ユーティリティ
11. **842-1027行目**: シーケンス準備（すべての特徴を統合）
12. **1037-1061行目**: TemporalHuber損失
13. **1066-1208行目**: モデルアーキテクチャ
14. **1214-1295行目**: 学習ループ
15. **1301-1409行目**: メイン実行パイプライン

## 推論パターン

提出用の作成:
1. すべての5分割モデルとスケーラーをロード
2. route_kmeansとroute_scalerをロード
3. `is_training=False`で`prepare_sequences_fixed()`を実行
4. すべての分割から予測を生成してアンサンブル（平均）
5. 右方向プレーの予測をアンミラー
6. 絶対位置に変換（last_x/last_yを加算）
7. フィールド境界にクリップ（x: 0-120、y: 0-53.3）
8. `{game_id}_{play_id}_{nfl_id}_{frame_id},x,y`としてフォーマット

## パフォーマンスの考慮事項

- **メモリ**: 特徴量エンジニアリングはタイムステップあたり約150以上の特徴を作成
- **学習時間**: フル学習（19週間 × 5分割 × 250エポック）は数時間かかる可能性
- **デバッグモード**: 高速イテレーションには`is_debug=True`を使用（2週間、2エポック）
- **バッチサイズ**: 256はGPUメモリ用に最適化

## コードからの主要な洞察

1. **幾何学的特徴が中心**: 物理ベースのエンドポイント推定（レシーバー → ボール、ディフェンダー → レシーバーのミラー）を使用することが画期的な洞察
2. **残差学習**: モデルは幾何学的ベースラインへの補正を学習
3. **X/Y別々のモデル**: 各軸に独立したモデルを学習することでパフォーマンスが向上
4. **時間的注意**: 注意プーリング付きTransformerが不均一な時間的重要性を捉える
5. **近傍相互作用**: 指数距離重み付けによるGNN-lite特徴が選手間の相互作用を捉える

## 開発ワークフロー

このコードを修正する際:
1. **常に最初にデバッグモードを使用**: `is_debug=True`で高速イテレーション
2. **特徴の順序を維持**: 特徴量エンジニアリングステップには依存関係があります
3. **方向統一をテスト**: trainとtestの両方でミラーリングが機能することを確認
4. **シーケンス長を検証**: `num_frames_output`の処理を確認
5. **分割の分散を監視**: 高い分散はリークまたは過学習を示唆
6. **フィールド境界チェック**: 最終予測を常に有効なフィールド座標にクリップ

## データファイルとフォーマット

### データセット概要

データセットは10 fps（フレーム毎秒）のNFL選手トラッキングデータで、2023年シーズン中のパス投球前後の選手の動きを捉えています。

**データの場所**: `/kaggle/input/nfl-big-data-bowl-2026-prediction/`

### ファイル構造

#### トレーニングデータ（18週間、2023年シーズン）

**入力ファイル**: `train/input_2023_w[01-18].csv`（投球前トラッキング）
- **目的**: パスが投げられる直前の選手の位置と属性
- **主要カラム**:
  - `game_id, play_id, nfl_id, frame_id`: 識別子
  - `player_to_predict` (bool): Trueの選手のみが評価対象（スコアリングに影響）
  - `play_direction` (str): 'left'または'right'（座標変換に重要）
  - `absolute_yardline_number` (int): フィールド位置のコンテキスト
  - **選手属性**: `player_name, player_height, player_weight, player_birth_date, player_position`
  - `player_side` (str): 'Offense'または'Defense'
  - `player_role` (str): 'Targeted Receiver', 'Passer', 'Defensive Coverage', 'Other Route Runner'など
  - **運動学的状態**:
    - `x, y` (float): ヤード単位の位置（フィールド: 0-120 x 0-53.3）
    - `s` (float): ヤード毎秒の速度
    - `a` (float): ヤード毎秒²の加速度
    - `o` (float): 体の向き角度（度、+y=0°、時計回り）
    - `dir` (float): 移動方向角度（度、+y=0°、時計回り）
  - **予測コンテキスト**:
    - `num_frames_output` (int): 投球後に予測するフレーム数（プレーごとに可変）
    - `ball_land_x, ball_land_y` (float): ボールが着地する場所（既知のターゲット）

**出力ファイル**: `train/output_2023_w[01-18].csv`（投球後の正解データ）
- **目的**: パスが投げられた後の実際の選手位置
- **主要カラム**:
  - `game_id, play_id, nfl_id, frame_id`: 識別子（frame_idの最大値 = num_frames_output）
  - `x, y` (float): 各フレームでの正解位置

#### テストデータ

**テスト入力**: `test_input.csv`
- トレーニング入力ファイルと同じ構造
- 対応する出力ファイルなし（これを予測する）

**テストテンプレート**: `test.csv`
- 含まれるのは: `game_id, play_id, nfl_id, frame_id`のみ
- 提出IDフォーマットの検証に使用

**サンプル提出**: `sample_submission.csv`
- フォーマット: `id, x, y`
- `id` = `{game_id}_{play_id}_{nfl_id}_{frame_id}`（アンダースコア区切り）

### 重要なデータ特性

1. **座標系**:
   - フィールド寸法: x ∈ [0, 120]ヤード、y ∈ [0, 53.3]ヤード
   - 角度: +y軸 = 0°、時計回りが正（速度分解に重要）

2. **可変シーケンス長**:
   - 各プレーは異なる`num_frames_output`を持つ（通常10-94フレーム）
   - 学習（パディング）と推論（出力長）の両方に影響

3. **時間解像度**:
   - 10 fpsサンプリングレート
   - 1フレーム = 0.1秒

4. **プレー方向**:
   - プレーは'left'または'right'に進む
   - 一貫した学習のために座標をミラーする必要がある（方向統一を参照）

5. **評価範囲**:
   - `player_to_predict == True`の選手のみがRMSEにカウントされる
   - 通常、主要な攻撃・防御選手を含む

6. **将来の分布シフト**:
   - 学習: 2023年シーズン週1-18
   - 評価: 2025年シーズン週（ライブデータ、未見のチーム/条件）

## 必要な依存関係

```python
torch, numpy, pandas, polars, sklearn, tqdm, joblib, pickle
```

## ユーザーとの協働: アイディア出しとコラボレーション

このコードベースに対してアイディアや改善を提案する際:

1. **アイディアは小出しで提示する** - 一度に複数の提案で圧倒しないこと。一つの概念ずつ導入する。

2. **推論を共有する** - 提案の背後にある思考プロセス、仮説、理論的根拠を常に説明する:
   - 「XがYを改善するかもしれないと考えているのは...」
   - 「データの特性から、私の仮説は...」
   - 「このアプローチは...によって問題に対処できるかもしれません」

3. **協力する、指示しない** - 提案は確定的な解決策ではなく、議論として提示する:
   - 「...をすべき」ではなく「...を試してみたらどうでしょうか」を使う
   - 「この推論は理にかなっていますか？」とフィードバックを求める
   - 不確実性を認める: 「これは推測ですが...」

4. **観察を一緒に構築する** - 結果やエラーを分析する際:
   - 気づいたパターンを共有する
   - 根本原因についての仮説を提案する
   - ユーザーに検証や考えの洗練を依頼する

5. **フィードバックに基づいて反復する** - 各提案の後:
   - より深く掘り下げる前にユーザーの応答を待つ
   - ユーザーの専門知識と好みに基づいてアプローチを調整する
   - 仮説がユーザーの直感と合わない場合は方向転換する準備をする

この協働的アプローチは、解決策がユーザーのコンペティション領域に対する理解と一致することを保証し、ミスアライメントされたアイディアへの無駄な努力を防ぎます。

方角は方位角（Azimuth）座標系 / 北基準・時計回り座標系 です。

---

# 開発履歴・ワークフロー

このセクションは、NFL Player Trajectory Prediction プロジェクトの開発過程で行った主要な変更と意思決定の記録です。

---

## 📅 タイムライン

### Phase 1: 初期実装 - 時系列のみのアプローチ

**初期設計**:
- 入力形状: `[B, T_obs, E]` - 時系列のみ
- プレイヤー間の空間的相互作用を考慮せず
- 1プレイヤーの過去軌跡のみから未来を予測

**問題点**:
- プレイヤー間の相互作用（特にTR-QB、offense-defense）を捉えられない
- NFLの戦術的な文脈（ルートランニング、カバレッジ等）が欠落
- 予測精度が限定的

**決定**: プレイヤー間相互作用を明示的にモデル化する必要がある → **Spatio-Temporal Transformer**へ

---

### Phase 2: Spatio-Temporal Transformer の導入

**アーキテクチャ変更**:
```
[B, T_obs, E] → [B, T_obs, P, E]
```

- **入力形状**: `[B, T_obs=10, P=22, E]`
  - 時間軸とプレイヤー軸を明示的に分離
  - 全22人のコンテキストを入力に含める

- **Factorized ST Layers**:
  - Temporal Attention: 各プレイヤーの時系列パターン
  - Spatial Attention: フレーム内のプレイヤー間相互作用
  - 分離型アーキテクチャで計算効率を改善

**効果**:
- プレイヤー間の戦術的相互作用を学習可能に
- TR-QB間のタイミング、defense-offenseの駆け引きを捉えられる

---

### Phase 3: プレイヤー配置戦略の試行錯誤

#### 試行1: TR-QB固定 + Offense/Defense分離

**プレイヤー配置ルール**:
```python
# Token配置 (初期版)
token0: Targeted Receiver (TR)
token1: Passer (QB)
token2~11: Offense players (TR/QB以外)
token12~21: Defense players
```

**意図**:
- 重要なプレイヤー（TR, QB）を固定位置に配置
- Offense/Defenseを明確に分離して戦術的パターンを学習

**マスク処理**:
- プレイヤー数が22人未満の場合、残りの位置をマスク
- `player_mask`: 有効なプレイヤー位置を示すバイナリマスク

#### 試行2: Cross-Attention による player_to_predict の強調

**問題認識**:
- すべてのプレイヤーを等しく扱うと、player_to_predictの情報が埋もれる
- 予測対象プレイヤーに「フォーカス」する機構が必要

**実装**:
```python
# Cross-Attention レイヤーを追加
# Query: player_to_predict の特徴
# Key/Value: 全プレイヤーの特徴
player_repr, _ = self.player_cross_attn(
    target_features, x_all, x_all,
    key_padding_mask=key_padding_mask
)
```

**効果**:
- player_to_predictが他のプレイヤーとの関係性を学習
- 予測精度が向上

---

### Phase 4: データ拡張の導入

#### 4.1 Y-flip Augmentation

**動機**:
- フィールドはy軸に対して対称
- 左サイド/右サイドで同じパターンが出現するはず

**実装**:
```python
# 事前にy-flip版のデータを生成
df_yflip = flip_y_direction(df_input, is_output=False)

# 学習時にランダムに選択
if random.random() < 0.5:
    sample_key = yflip_key  # y-flip版を使用
```

**効果**:
- データ量が実質2倍に
- フィールド対称性の学習が改善

#### 4.2 Player Shuffle Augmentation

**動機**:
- プレイヤーの順序に過学習している可能性
- トークン位置に依存しない表現を学習すべき

**実装 (初期版)**:
```python
# TR (token0) と QB (token1) は固定
# token2~21 をシャッフル
protected_indices = [0, 1]  # TR, QB
```

**効果**:
- プレイヤー順序への過学習を軽減
- 汎化性能の向上

#### 4.3 Frame Dropout

**動機**:
- 過去10フレーム全てが常に利用可能とは限らない
- 一部フレームが欠損しても頑健に予測できるべき
- 時間的な過学習を防ぐ

**実装**:
```python
# apply_frame_dropout() in tensor_utils.py
def apply_frame_dropout(
    feat_tensor: torch.Tensor,
    frame_mask: torch.Tensor,
    dropout_rate: float = 0.3,
    min_frames: int = 3,
    protect_last: bool = True,  # 最終フレームは保護
    rng: np.random.Generator = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    フレームをランダムにドロップアウト
    - dropout_rate: 各フレームをドロップする確率（0.3 = 30%）
    - min_frames: 最低限保持するフレーム数（3フレーム）
    - protect_last: 最終フレームを必ず保護
    """
```

**設定**:
- `--frame_dropout_rate 0.3`: 各フレームを30%の確率でドロップ
- `--min_frames 3`: 最低3フレームは保持
- 最終フレーム（最新の観測）は必ず保護

**効果**:
- 時間的欠損への頑健性向上
- 過去データへの過学習を防止
- より汎化性能の高いモデルに

#### 4.4 Player Dropout

**動機**:
- 全22人が常に観測できるとは限らない
- 一部プレイヤーが欠損しても予測できるべき
- プレイヤー数が少ないプレーへの対応力向上

**実装**:
```python
# apply_player_dropout() in tensor_utils.py
def apply_player_dropout(
    feat_tensor: torch.Tensor,
    player_mask: torch.Tensor,
    protected_indices: List[int],  # TR, QB, player_to_predict
    dropout_rate: float = 0.2,
    min_players: int = 10,
    rng: np.random.Generator = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    プレイヤーをランダムにドロップアウト
    - dropout_rate: 各プレイヤーをドロップする確率（0.2 = 20%）
    - min_players: 最低限保持するプレイヤー数（10人）
    - protected_indices: 必ず保護するプレイヤー（TR, QB, player_to_predict）
    """
```

**保護対象**:
```python
protected_indices = [0, 1, target_player_idx]
# 0: Targeted Receiver (TR)
# 1: Passer (QB)
# target_player_idx: 予測対象プレイヤー
```

**設定**:
- `--player_dropout_rate 0.2`: 各プレイヤーを20%の確率でドロップ
- `--min_players 10`: 最低10人は保持
- TR/QB/player_to_predictは必ず保護

**効果**:
- 空間的欠損への頑健性向上
- プレイヤー数が少ないプレーへの対応力向上
- 周辺プレイヤーへの過度な依存を防止

---

### Phase 5: エラー分析による問題発見

#### エラー分析の実施

**スクリプト**: `error_analysis_single_target.py`

**分析内容**:
```bash
python error_analysis_single_target.py \
  --model-dir st_single_target/v0 \
  --output-dir output/error_analysis \
  --top-k 50
```

**出力**:
- サンプル別RMSE統計
- フレーム別誤差
- ワーストケース分析

#### 発見された問題: Defense選手の予測精度が低い

**観察**:
- TR (Targeted Receiver) の予測は比較的良好
- **Defense選手（特にTRを追わないdefense）の誤差が大きい**
- ワーストサンプルの多くがdefense選手

**仮説**:
1. Defense選手は戦術的に多様な動きをする（TRを追う、ゾーンカバー、ブリッツ等）
2. TRとの関係性が弱いdefense選手は特徴が不足している可能性
3. TR/QB固定配置が、defense選手の学習を阻害している可能性

---

### Phase 6: 特徴量追加の試み

**追加した特徴量グループ**:
```python
# Config.FEATURE_GROUPS に追加
- "target_alignment": TR方向への配向
- "coverage": カバレッジ関連特徴
- "route": ルートランニング特徴
- "curvature": 軌道の曲率
- "passer": パサー関連特徴
```

**player_to_predict相対特徴**:
```python
# add_player_to_predict_features() を実装
# player_to_predictからの相対位置・速度を追加 (8次元)
Config.USE_PLAYER_TO_PREDICT_FEATURES = True
```

**結果**:
- **予測精度にほとんど変動なし**
- 特徴量不足ではなく、別の構造的問題がある可能性

---

### Phase 7: Player Shuffle固定の見直し（現在の仮説）

#### 問題の再検討

**仮説**:
> TR (token0) と QB (token1) を固定してシャッフルしていることが、
> defense選手の予測精度低下の原因ではないか？

**理由**:
1. **位置バイアス**:
   - token0とtoken1が常にTR/QBで固定される
   - モデルが「token0は予測しやすい」という位置依存のバイアスを学習
   - defense選手（token2以降）は「予測しにくい位置」と学習される

2. **Player Shuffle の不完全性**:
   - token2~21のシャッフルだけでは不十分
   - TR/QBが常に特権的な位置にあるため、順序バイアスが残る

3. **Cross-Attentionの限界**:
   - Cross-Attentionでplayer_to_predictを強調しても、
   - トークン位置のバイアスは解消されない

#### 提案される改善策

**Option A: 完全なPlayer Shuffle**
```python
# TR/QBも含めて全プレイヤーをシャッフル
# protected_indices = []  # 固定なし
protected_indices = [target_player_idx]  # player_to_predictのみ保護
```

**利点**:
- 位置バイアスの完全な除去
- 全プレイヤーが平等に学習される

**懸念**:
- TR/QBの戦術的重要性が失われる可能性
- 予測精度が低下するリスク

**Option B: Positional Encodingの見直し**
```python
# 学習可能なrole-based positional encoding
self.role_pe = nn.Embedding(num_roles, d_model)
# roles: TR, QB, WR, RB, OL, DL, LB, CB, S, etc.
```

**利点**:
- トークン位置ではなく、役割で区別
- シャッフルしても役割情報は保持

**Option C: 動的配置戦略**
```python
# player_to_predictを常にtoken0に配置
# その他のプレイヤーを距離順/役割順で配置
# → 現在の実装に近い
```

---

## 🔬 現在の実装状態

### アーキテクチャ

```
Input: [B, T_obs=10, P=22, E]
  ├─ token0: TR (固定)
  ├─ token1: QB (固定)
  └─ token2~21: その他（player_to_predictからの距離順）

↓ Input Projection + Positional Encoding

↓ Factorized ST Layers (×4)
  ├─ Temporal Attention
  └─ Spatial Attention

↓ Cross-Attention (Target Player Extraction)
  ├─ Query: target_features (player_to_predictの時系列特徴)
  └─ Key/Value: x_all (全220トークン)

↓ Multi-Query Attention
  ├─ 55個のクエリ ← 全220トークンにアテンド
  └─ [B, 220, D] → [B, 55, D]

↓ ResidualMLP Decoder (3層)

↓ Output Head

Output: [B, T_out=55, 2]
```

### データ拡張

| 手法 | 実装状態 | 設定 | 備考 |
|------|---------|------|------|
| Y-flip | ✅ 実装済み | 事前生成 | ランダムに通常版/Y-flip版を選択 |
| Player Shuffle | ⚠️ 部分実装 | TR/QB固定 | **要改善: 位置バイアスの可能性** |
| Frame Dropout | ✅ 実装済み | rate=0.3, min=3 | 最終フレームは保護、時間的頑健性向上 |
| Player Dropout | ✅ 実装済み | rate=0.2, min=10 | TR/QB/player_to_predict保護、空間的頑健性向上 |

---

## 🎯 次のステップ（提案）

### 1. Player Shuffle戦略の再検討 (優先度: 高)

**実験A**: TR/QBも含めた完全シャッフル
```python
# train_single_target.py の修正
protected_indices = [target_player_idx]  # player_to_predictのみ
```

**実験B**: Role-based Positional Encoding
```python
# st_transformer.py に追加
self.role_pe = nn.Embedding(num_roles=10, embedding_dim=d_model)
```

**評価指標**:
- 全体のKaggle RMSE
- TR vs Defense の個別RMSE
- ワーストサンプルの分布

### 2. Defense選手専用の特徴量 (優先度: 中)

**候補**:
- Zone coverage indicators
- Blitz probability features
- QB pressure features
- Route anticipation features

### 3. Multi-Task Learning (優先度: 低)

**アイデア**:
- 主タスク: 軌道予測
- 補助タスク: 役割分類、プレイ結果予測
- Defense選手の学習を補助

---

## 📊 実験結果の記録テンプレート

### Experiment Template

```markdown
## Experiment: [実験名]

**日付**: YYYY-MM-DD
**目的**: [実験の目的]
**変更点**:
- 変更1
- 変更2

**ハイパーパラメータ**:
- batch_size: 256
- learning_rate: 0.02
- epochs: 100
- その他

**結果**:
| 指標 | Baseline | 実験結果 | 差分 |
|------|---------|---------|------|
| Overall RMSE | X.XXX | X.XXX | ±X.XXX |
| TR RMSE | X.XXX | X.XXX | ±X.XXX |
| Defense RMSE | X.XXX | X.XXX | ±X.XXX |

**考察**:
- 観察1
- 観察2

**次のアクション**:
- TODO1
- TODO2
```

---

## 🔖 重要な学び

### 1. データ拡張の順序が重要

```python
# 正しい順序（現在の実装）
# NFLSingleTargetDataset.__getitem__() 内の処理順序
1. Y-flip拡張: ランダムに通常版/Y-flip版を選択
2. Frame/Player dropout: マスクを更新してドロップアウト
3. StandardScaler適用: 正規化
4. パディング位置を0にマスク: CRITICAL - dropout後に実施
5. Player shuffle: TR/QB以外をシャッフル
```

**理由**:
- **dropout → スケーリング → マスクの順序が重要**
  - dropout後にスケーリングすることで、ドロップされたトークンが正しく0になる
  - スケーリング前にdropoutすると、`-mean/scale`になってしまう
  - スケーリング後に再度マスクして、パディングを確実に0にする
- **Player shuffleは最後**
  - スケーリング後にシャッフルすることで、正規化済みの特徴量がシャッフルされる
  - target_player_idxも更新される

### 2. マスク処理の徹底

```python
# パディングトークンを完全に無視
key_padding_mask = ~combined_mask  # True = IGNORE
attn_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
```

**理由**:
- パディングトークンがアテンションに影響すると、予測が不安定になる
- 情報損失を防ぐため

### 3. 事前計算の重要性

```python
# precompute_player_samples() で事前計算
# - 全(play, player_to_predict)組み合わせ
# - Y-flip版も含めて
# → 学習時のオーバーヘッドを削減
```

**効果**:
- 特徴量生成（重い処理）を1回だけ実行
- メモリとのトレードオフだが、学習速度が大幅改善

---

## 📚 参考リンク

- [README.md](README.md): プロジェクト概要・使い方
- [train_single_target.py](train_single_target.py): メイントレーニングスクリプト
- [error_analysis_single_target.py](error_analysis_single_target.py): エラー分析スクリプト
- [src/st_transformer.py](src/st_transformer.py): モデル実装
- [src/tensor_utils.py](src/tensor_utils.py): データ処理ユーティリティ

---

**最終更新**: 2025-11-26
