import numpy as np

from src.layers import Affine, Attention, SoftmaxWithLoss, TimeEmbedding, TimeLSTM

EMBEDDING_DIM = 128
HIDDEN_DIM = 256
SEQ_LEN = 20


class LSTMLanguageModel:
    """
    Embedding → TimeLSTM → Attention → Affine → SoftmaxWithLoss

    アテンションにより全ステップの隠れ状態を重み付き平均した
    context vector で次の単語を予測する。

    推論時は sliding window で直近 seq_len 語を保持し、
    毎ステップ LSTM + Attention をフルに実行する。
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
        seq_len: int = SEQ_LEN,
    ) -> None:
        Wx = (np.random.randn(embedding_dim, 4 * hidden_dim) * (1 / np.sqrt(embedding_dim))).astype(np.float32)
        Wh = (np.random.randn(hidden_dim, 4 * hidden_dim) * (1 / np.sqrt(hidden_dim))).astype(np.float32)
        b = np.zeros(4 * hidden_dim, dtype=np.float32)
        W_emb = (np.random.randn(vocab_size, embedding_dim) * 0.01).astype(np.float32)
        W_out = (np.random.randn(hidden_dim, vocab_size) * (1 / np.sqrt(hidden_dim))).astype(np.float32)
        b_out = np.zeros(vocab_size, dtype=np.float32)

        self.embed = TimeEmbedding(W_emb)
        self.lstm = TimeLSTM(Wx, Wh, b, stateful=False)
        self.attn = Attention()
        self.affine = Affine(W_out, b_out)
        self.loss_layer = SoftmaxWithLoss()

        self._seq_len = seq_len
        self._buffer: list[int] = []
        self._train_shape: tuple | None = None

        # Attention はパラメータなし
        self.params: list[np.ndarray] = self.embed.params + self.lstm.params + self.affine.params
        self.grads: list[np.ndarray] = self.embed.grads + self.lstm.grads + self.affine.grads

    def forward(self, x: np.ndarray, t: np.ndarray) -> float:
        """
        Parameters
        ----------
        x : shape (batch, seq_len)
        t : shape (batch,)
        """
        self._train_shape = x.shape
        emb = self.embed.forward(x)                      # (batch, seq_len, emb_dim)
        hs = self.lstm.forward(emb)                      # (batch, seq_len, hidden_dim)
        h_last = hs[:, -1, :]                            # (batch, hidden_dim)
        context, _ = self.attn.forward(hs, h_last)      # (batch, hidden_dim)
        score = self.affine.forward(context)             # (batch, vocab_size)
        return self.loss_layer.forward(score, t)

    def backward(self) -> None:
        assert self._train_shape is not None
        N, T = self._train_shape

        dout = self.loss_layer.backward()                # (batch, vocab_size)
        dcontext = self.affine.backward(dout)            # (batch, hidden_dim)

        dhs, dh_last = self.attn.backward(dcontext)     # (batch, seq_len, H), (batch, H)
        # h_last = hs[:, -1, :] なので dh_last を dhs[:, -1, :] に加算
        dhs[:, -1, :] += dh_last

        dxs = self.lstm.backward(dhs)                   # (batch, seq_len, emb_dim)
        self.embed.backward(dxs)

    def predict_step(self, x_id: int) -> np.ndarray:
        """
        1単語を sliding window に追加し、直近 seq_len 語から次の単語の確率分布を返す。
        学習時と同じ LSTM + Attention をフルに実行するため、精度が安定する。
        """
        self._buffer.append(x_id)
        if len(self._buffer) > self._seq_len:
            self._buffer.pop(0)

        buf = list(self._buffer)
        if len(buf) < self._seq_len:
            # バッファが埋まるまで先頭単語でパディング
            buf = [buf[0]] * (self._seq_len - len(buf)) + buf

        x = np.array([buf], dtype=np.int32)             # (1, seq_len)
        self.lstm.reset_state()
        emb = self.embed.forward(x)                     # (1, seq_len, emb_dim)
        hs = self.lstm.forward(emb)                     # (1, seq_len, hidden_dim)
        h_last = hs[:, -1, :]
        context, _ = self.attn.forward(hs, h_last)     # (1, hidden_dim)
        score = self.affine.forward(context)[0]         # (vocab_size,)

        score = score.astype(np.float64)
        score -= score.max()
        exp_s = np.exp(score)
        return exp_s / exp_s.sum()

    def reset_state(self) -> None:
        self.lstm.reset_state()
        self._buffer = []
