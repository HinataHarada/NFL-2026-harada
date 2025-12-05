# 開発履歴・ワークフロー

このドキュメントは、NFL Player Trajectory Prediction プロジェクトの開発過程で行った主要な変更と意思決定の記録です。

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
