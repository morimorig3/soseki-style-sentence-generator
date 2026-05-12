# 設計書 — 漱石風テキスト生成AI v2（LSTM版）

## 1. 概要

### v1 との違い

| 項目 | v1 | v2 |
|---|---|---|
| モデル | Embedding → Affine → ReLU → Affine | Embedding → LSTM → Affine |
| 文脈 | 直前の1単語のみ | 直前 `seq_len` 単語（デフォルト20） |
| 学習データ形式 | 単語ペア `(w_t, w_{t+1})` | 系列 `(w_{t-seq_len}…w_{t-1}) → w_t` |
| 推論時の状態 | なし | 隠れ状態 `(h, c)` を引き継ぐ |
| 期待する改善 | — | 長距離依存を学習できる |

### 学習目標

「ゼロから作るDeep Learning 2（自然言語処理編）」の内容をベースに、  
LSTMをNumPyのみでスクラッチ実装し、v1と同一の学習データで再学習する。

---

## 2. ディレクトリ構成

```
soseki-style-text-generator-v2/
├── data/
│   ├── raw/                    # 青空文庫の生テキスト（v1から流用可）
│   └── processed/
│       ├── vocab.pkl           # {word_to_id, id_to_word}
│       ├── train_data.npz      # inputs(N, seq_len), targets(N,)
│       └── frequent_words.json # UI用頻出単語リスト
├── models/
│   ├── final_model.pkl         # 学習済みモデル重み
│   ├── vocab.pkl               # 推論用語彙（train完了後にコピー）
│   └── checkpoint_epoch{n}.pkl
├── scripts/
│   ├── download.py             # 青空文庫ダウンロード（v1と同一）
│   └── extract_frequent_words.py
├── src/
│   ├── layers.py               # 基本レイヤー（Embedding, Affine, LSTM系）
│   ├── model.py                # LSTMLanguageModel
│   ├── tokenizer.py            # 形態素解析 → dataset作成
│   ├── train.py                # 学習スクリプト
│   └── generate.py             # CLI生成スクリプト
├── app.py                      # Streamlit WebUI
├── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. レイヤー設計（`src/layers.py`）

v1のレイヤー（`Embedding`, `Affine`, `ReLU`, `SoftmaxWithLoss`）に加えて、  
以下を追加実装する。

### 3.1 LSTMCell

1ステップ分のLSTM演算。行列積をまとめて4倍サイズで計算することで効率化する。

```
入力:  x_t  shape (batch, input_dim)
       h_t-1 shape (batch, hidden_dim)
       c_t-1 shape (batch, hidden_dim)

重み:
  Wx: (input_dim,  4*hidden_dim)   # 入力→ゲート
  Wh: (hidden_dim, 4*hidden_dim)   # 隠れ→ゲート
  b:  (4*hidden_dim,)

ゲート計算:
  A = x_t @ Wx + h_t-1 @ Wh + b   # (batch, 4*hidden_dim)
  f, i, g, o = split(A, 4, axis=1) # 各 (batch, hidden_dim)

  f = sigmoid(f)  # forget gate
  i = sigmoid(i)  # input gate
  g = tanh(g)     # cell gate
  o = sigmoid(o)  # output gate

状態更新:
  c_t = f * c_t-1 + i * g
  h_t = o * tanh(c_t)

出力:  h_t, c_t  各 shape (batch, hidden_dim)
```

逆伝播：BTTは `TimeLSTM` 側で管理する。

```python
class LSTMCell:
    def __init__(self, Wx, Wh, b):
        self.params = [Wx, Wh, b]
        self.grads  = [np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)]

    def forward(self, x, h_prev, c_prev) -> tuple[np.ndarray, np.ndarray]:
        ...

    def backward(self, dh_next, dc_next) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # dx, dh_prev, dc_prev を返す
        ...
```

### 3.2 TimeLSTM

`seq_len` ステップ分を展開するラッパー。  
`stateful=True` のとき、バッチ間で `(h, c)` を引き継ぐ（学習時に使用）。

```
入力:  xs  shape (batch, seq_len, input_dim)
       h_0 shape (batch, hidden_dim)  ← 前バッチ末尾 or 0
       c_0 shape (batch, hidden_dim)

出力:  hs  shape (batch, seq_len, hidden_dim)
```

```python
class TimeLSTM:
    def __init__(self, Wx, Wh, b, stateful=False):
        self.cell = LSTMCell(Wx, Wh, b)
        self.stateful = stateful
        self.h, self.c = None, None   # 引き継ぎ状態

    def set_state(self, h, c): ...
    def reset_state(self): ...

    def forward(self, xs) -> np.ndarray: ...     # → hs
    def backward(self, dhs) -> np.ndarray: ...   # → dxs
```

### 3.3 TimeEmbedding

系列入力 `(batch, seq_len)` に対してEmbeddingを適用。

```python
class TimeEmbedding:
    # forward: (batch, seq_len) → (batch, seq_len, embedding_dim)
    # backward: dout → dW に加算
```

### 3.4 TimeAffine

系列出力 `(batch, seq_len, hidden_dim)` に対してAffineを適用。

```python
class TimeAffine:
    # forward: (batch, seq_len, H) → (batch, seq_len, vocab_size)
    # backward: dout → dW, db に加算
```

### 3.5 TimeSoftmaxWithLoss（オプション）

系列全体のCross Entropyを計算。系列ごとに損失を平均する。  
（v2では「最終ステップのみ予測」と「全ステップ予測」を選べる設計にする。  
　まずはシンプルに**最終ステップのみ予測**で実装する。）

---

## 4. モデル設計（`src/model.py`）

### 4.1 LSTMLanguageModel

```
学習時フロー:
  x (batch, seq_len)
  → TimeEmbedding → (batch, seq_len, emb_dim)
  → TimeLSTM     → (batch, seq_len, hidden_dim)
  → 最終ステップ抽出 → (batch, hidden_dim)
  → Affine       → (batch, vocab_size)
  → SoftmaxWithLoss → loss (スカラー)

推論時フロー:
  1単語 x (batch,) を逐次入力
  TimeLSTMの stateful=True で (h, c) を引き継ぐ
  → Softmax確率分布 → temperature sampling
```

```python
class LSTMLanguageModel:
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256):
        # 重み初期化
        Wx = np.random.randn(embedding_dim, 4*hidden_dim) * (1/np.sqrt(embedding_dim))
        Wh = np.random.randn(hidden_dim,    4*hidden_dim) * (1/np.sqrt(hidden_dim))
        b  = np.zeros(4 * hidden_dim)
        W_emb = np.random.randn(vocab_size, embedding_dim) * 0.01
        W_out = np.random.randn(hidden_dim, vocab_size)    * (1/np.sqrt(hidden_dim))
        b_out = np.zeros(vocab_size)

        self.embed = TimeEmbedding(W_emb)
        self.lstm  = TimeLSTM(Wx, Wh, b, stateful=True)
        self.affine = Affine(W_out, b_out)

    def forward(self, x, t) -> float:
        # x: (batch, seq_len), t: (batch,)
        ...

    def backward(self): ...

    def predict_step(self, x_id: int) -> np.ndarray:
        # 1単語を入力 → 確率分布 (vocab_size,)
        # (h, c) は self.lstm が保持し続ける
        ...

    def reset_state(self): ...
```

### 4.2 ハイパーパラメータ（推奨値）

| 項目 | 値 |
|---|---|
| seq_len | 20 |
| embedding_dim | 128 |
| hidden_dim | 256 |
| エポック | 30 |
| バッチサイズ | 64 |
| 学習率（Adam） | 0.001 |
| 勾配クリッピング | max_norm = 5.0 |

---

## 5. データ前処理（`src/tokenizer.py`）

v1との変更点：`create_dataset` の戻り値をシーケンス形式に変更する。

```python
SEQ_LEN = 20  # コンテキスト長

def create_dataset(words, word_to_id, seq_len=SEQ_LEN):
    """
    Returns
    -------
    inputs  : np.ndarray shape (N, seq_len)  dtype int32
    targets : np.ndarray shape (N,)           dtype int32
    """
    ids = [word_to_id[w] for w in words]
    N = len(ids) - seq_len
    inputs  = np.array([ids[i : i+seq_len] for i in range(N)], dtype=np.int32)
    targets = np.array([ids[i+seq_len]     for i in range(N)], dtype=np.int32)
    return inputs, targets
```

MeCab形態素解析・語彙構築部分はv1と同一。

---

## 6. 学習（`src/train.py`）

### 6.1 勾配クリッピング

LSTMの学習安定化のために追加する。

```python
def clip_grads(grads, max_norm):
    total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
    clip = max_norm / (total_norm + 1e-6)
    if clip < 1.0:
        for g in grads:
            g *= clip
```

### 6.2 学習ループの変更点

- `inputs` が `(N, seq_len)` になるためバッチのスライスが2次元に変わる
- バッチ間で状態を引き継ぐ `stateful=True` は使わず、  
  シャッフルしたランダムバッチで学習する（実装シンプル化のため）
- `model.reset_state()` を各バッチ先頭で呼ぶ

```python
for epoch in ...:
    perm = np.random.permutation(N)
    for batch in ...:
        x_batch = inputs[perm[...]]   # (batch_size, seq_len)
        t_batch = targets[perm[...]]  # (batch_size,)
        model.reset_state()
        loss = model.forward(x_batch, t_batch)
        model.backward()
        clip_grads(model.grads, max_norm=5.0)
        optimizer.update(model.params, model.grads)
```

### 6.3 チェックポイント保存形式

```python
{
    "params":        [p.copy() for p in model.params],
    "vocab_size":    vocab_size,
    "embedding_dim": EMBEDDING_DIM,
    "hidden_dim":    HIDDEN_DIM,
    "seq_len":       SEQ_LEN,
    "epoch":         epoch,
}
```

---

## 7. テキスト生成（`src/generate.py`）

v1との変更点：最初に `seq_len` 単語分のウォームアップを行い、  
LSTM隠れ状態を初期化してから逐次生成する。

```python
def generate(model, word_to_id, id_to_word, start_word, length, temperature):
    # ウォームアップ: start_wordを seq_len 回入力して状態を温める
    model.reset_state()
    for _ in range(seq_len):
        model.predict_step(word_to_id[start_word])

    words = [start_word]
    current_id = word_to_id[start_word]
    for _ in range(length - 1):
        probs = model.predict_step(current_id)
        current_id = sample(probs, temperature)
        words.append(id_to_word[current_id])
    return words
```

---

## 8. WebUI（`app.py`）

### 8.1 v1との変更点

- `load_resources()` でモデルをロードする際に `seq_len` もチェックポイントから読む
- Session Stateに `h_state`, `c_state` を追加し、LSTM隠れ状態を保持する
- 開始単語を変更したとき・リセット時に `model.reset_state()` を呼ぶ
- 説明キャプションをv2用に更新する

### 8.2 Session State

```python
# 追加するstate
st.session_state.h_state = None  # np.ndarray or None
st.session_state.c_state = None
```

### 8.3 状態の受け渡し

Streamlitは毎回スクリプトを再実行するため、  
LSTM隠れ状態 `(h, c)` を Session State に保存・復元する必要がある。

```python
# 単語生成前に状態を復元
if st.session_state.h_state is not None:
    model.lstm.set_state(st.session_state.h_state, st.session_state.c_state)

# 生成後に状態を保存
st.session_state.h_state = model.lstm.h.copy()
st.session_state.c_state = model.lstm.c.copy()
```

### 8.4 UIレイアウト（v1と同一）

```
タイトル: 夏目漱石風テキスト生成AIくん（LSTM版）
キャプション: LSTM実装の説明

─────────────────────────────────
開始単語を選択
  [selectbox]  [🎲ランダム]
─────────────────────────────────
現在の文章
  <生成テキスト表示>
─────────────────────────────────
設定
  [追加する単語数スライダー]  [Temperatureスライダー]

[単語をN個追加]  [1文生成]  [リセット]
```

---

## 9. 依存ライブラリ（`requirements.txt`）

v1と同一。LSTMはNumPyのみで実装するため追加ライブラリ不要。

```
numpy
mecab-python3
streamlit
```

---

## 10. 実装順序

1. `src/layers.py` — `LSTMCell`, `TimeLSTM`, `TimeEmbedding`, `TimeAffine` を追加
2. `src/model.py` — `LSTMLanguageModel` を実装
3. `src/tokenizer.py` — `create_dataset` をシーケンス形式に変更
4. `src/train.py` — 勾配クリッピング追加、バッチ形状変更
5. `src/generate.py` — ウォームアップ追加
6. `app.py` — LSTM状態のSession State管理を追加
7. 学習実行 → `models/final_model.pkl` 生成
8. `streamlit run app.py` で動作確認

---

## 11. v1との後方互換性

v2は別ディレクトリ（`soseki-style-text-generator-v2/`）に作成する。  
v1の `models/vocab.pkl`（語彙辞書）は学習データが同じであれば流用可能だが、  
`seq_len` の概念が増えるため `train_data.npz` は再生成が必要。

---

## 12. 参考資料

- 「ゼロから作るDeep Learning 1」— v1の実装ベース
- 「ゼロから作るDeep Learning 2」第6章 — LSTM実装の参考
- 青空文庫「吾輩は猫である」— 学習データ
