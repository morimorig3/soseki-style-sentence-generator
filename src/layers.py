import numpy as np


class Embedding:
    """単語ID → 埋め込みベクトル (重み行列から対応行を抽出)"""

    def __init__(self, W: np.ndarray) -> None:
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.idx: np.ndarray | None = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        (W,) = self.params
        self.idx = idx
        return W[idx]

    def backward(self, dout: np.ndarray) -> None:
        assert self.idx is not None
        (dW,) = self.grads
        dW[...] = 0
        np.add.at(dW, self.idx, dout)


class Affine:
    """全結合層: out = x @ W + b"""

    def __init__(self, W: np.ndarray, b: np.ndarray) -> None:
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        W, b = self.params
        self.x = x
        return x @ W + b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x is not None
        W, _ = self.params
        dW, db = self.grads
        dW[...] = self.x.T @ dout
        db[...] = dout.sum(axis=0)
        return dout @ W.T


class ReLU:
    def __init__(self) -> None:
        self.params: list = []
        self.grads: list = []
        self.mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.mask is not None
        return dout * self.mask


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum(axis=1, keepdims=True)


class SoftmaxWithLoss:
    def __init__(self) -> None:
        self.params: list = []
        self.grads: list = []
        self.y: np.ndarray | None = None
        self.t: np.ndarray | None = None

    def forward(self, x: np.ndarray, t: np.ndarray) -> float:
        self.t = t
        self.y = _softmax(x)
        batch_size = x.shape[0]
        log_p = np.log(self.y[np.arange(batch_size), t] + 1e-7)
        return float(-log_p.sum() / batch_size)

    def backward(self) -> np.ndarray:
        assert self.y is not None and self.t is not None
        batch_size = self.y.shape[0]
        dx = self.y.copy()
        dx[np.arange(batch_size), self.t] -= 1
        return dx / batch_size


# ── LSTM 系レイヤー ────────────────────────────────────────────────────────────

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class TimeEmbedding:
    """系列入力 (batch, seq_len) → (batch, seq_len, emb_dim)"""

    def __init__(self, W: np.ndarray) -> None:
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.idx: np.ndarray | None = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        (W,) = self.params
        self.idx = idx
        return W[idx]

    def backward(self, dout: np.ndarray) -> None:
        assert self.idx is not None
        (dW,) = self.grads
        dW[...] = 0
        np.add.at(dW, self.idx, dout)


class TimeAffine:
    """(batch, seq_len, H) → (batch, seq_len, V)"""

    def __init__(self, W: np.ndarray, b: np.ndarray) -> None:
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        W, b = self.params
        self.x = x
        N, T, H = x.shape
        out = x.reshape(N * T, H) @ W + b
        return out.reshape(N, T, -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x is not None
        W, _ = self.params
        dW, db = self.grads
        N, T, V = dout.shape
        H = self.x.shape[2]
        dout_2d = dout.reshape(N * T, V)
        x_2d = self.x.reshape(N * T, H)
        dx = (dout_2d @ W.T).reshape(N, T, H)
        dW[...] = x_2d.T @ dout_2d
        db[...] = dout_2d.sum(axis=0)
        return dx


class LSTMCell:
    """
    1ステップ分の LSTM 演算。
    ゲート計算を4倍サイズの行列積にまとめて効率化する。
    """

    def __init__(self, Wx: np.ndarray, Wh: np.ndarray, b: np.ndarray) -> None:
        self.params = [Wx, Wh, b]
        self.grads = [np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)]
        self.cache: tuple | None = None

    def forward(
        self, x: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        Wx, Wh, b = self.params
        H = Wh.shape[0]
        A = x @ Wx + h_prev @ Wh + b  # (batch, 4H)

        f = _sigmoid(A[:, :H])
        i = _sigmoid(A[:, H : 2 * H])
        g = np.tanh(A[:, 2 * H : 3 * H])
        o = _sigmoid(A[:, 3 * H :])

        c_next = f * c_prev + i * g
        h_next = o * np.tanh(c_next)

        self.cache = (x, h_prev, c_prev, f, i, g, o, c_next)
        return h_next, c_next

    def backward(
        self, dh_next: np.ndarray, dc_next: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Wx, Wh, _ = self.params
        dWx, dWh, db = self.grads
        x, h_prev, c_prev, f, i, g, o, c_next = self.cache  # type: ignore[misc]

        tanh_c = np.tanh(c_next)
        dc = dh_next * o * (1 - tanh_c ** 2) + dc_next

        df = dc * c_prev * f * (1 - f)
        di = dc * g * i * (1 - i)
        dg = dc * i * (1 - g ** 2)
        do = dh_next * tanh_c * o * (1 - o)

        dA = np.concatenate([df, di, dg, do], axis=1)

        dWx[...] = x.T @ dA
        dWh[...] = h_prev.T @ dA
        db[...] = dA.sum(axis=0)

        dx = dA @ Wx.T
        dh_prev = dA @ Wh.T
        dc_prev = dc * f

        return dx, dh_prev, dc_prev


class TimeLSTM:
    """
    seq_len ステップ分の LSTM を展開するラッパー。
    stateful=True のとき (h, c) をバッチ間で引き継ぐ。
    """

    def __init__(
        self, Wx: np.ndarray, Wh: np.ndarray, b: np.ndarray, stateful: bool = False
    ) -> None:
        self.cell = LSTMCell(Wx, Wh, b)
        self.stateful = stateful
        self.h: np.ndarray | None = None
        self.c: np.ndarray | None = None
        self._caches: list = []

    @property
    def params(self) -> list:
        return self.cell.params

    @property
    def grads(self) -> list:
        return self.cell.grads

    def set_state(self, h: np.ndarray, c: np.ndarray) -> None:
        self.h = h
        self.c = c

    def reset_state(self) -> None:
        self.h = None
        self.c = None

    def forward(self, xs: np.ndarray) -> np.ndarray:
        N, T, D = xs.shape
        H = self.cell.params[1].shape[0]

        if not self.stateful or self.h is None:
            self.h = np.zeros((N, H), dtype=xs.dtype)
        if not self.stateful or self.c is None:
            self.c = np.zeros((N, H), dtype=xs.dtype)

        hs = np.empty((N, T, H), dtype=xs.dtype)
        self._caches = []

        for t in range(T):
            h, c = self.cell.forward(xs[:, t, :], self.h, self.c)
            self._caches.append(self.cell.cache)
            self.h = h
            self.c = c
            hs[:, t, :] = h

        return hs

    def backward(self, dhs: np.ndarray) -> np.ndarray:
        N, T, H = dhs.shape
        D = self.cell.params[0].shape[0]

        dWx_acc = np.zeros_like(self.cell.params[0])
        dWh_acc = np.zeros_like(self.cell.params[1])
        db_acc = np.zeros_like(self.cell.params[2])

        dxs = np.empty((N, T, D), dtype=dhs.dtype)
        dh_next = np.zeros((N, H), dtype=dhs.dtype)
        dc_next = np.zeros((N, H), dtype=dhs.dtype)

        for t in reversed(range(T)):
            self.cell.cache = self._caches[t]
            dh = dhs[:, t, :] + dh_next
            dx, dh_next, dc_next = self.cell.backward(dh, dc_next)
            dxs[:, t, :] = dx
            dWx_acc += self.cell.grads[0]
            dWh_acc += self.cell.grads[1]
            db_acc += self.cell.grads[2]

        self.cell.grads[0][...] = dWx_acc
        self.cell.grads[1][...] = dWh_acc
        self.cell.grads[2][...] = db_acc

        return dxs


class Attention:
    """
    Luong スタイルのドット積アテンション（パラメータなし）。

    query  : 最終ステップの隠れ状態 h_last  (batch, H)
    keys/values: 全ステップの隠れ状態 hs    (batch, seq_len, H)

    スコア: e_t = h_last · hs_t
    重み:   alpha = softmax(e)               (batch, seq_len)
    出力:   context = Σ_t alpha_t * hs_t    (batch, H)
    """

    def __init__(self) -> None:
        self.params: list = []
        self.grads: list = []
        self.cache: tuple | None = None

    def forward(
        self, hs: np.ndarray, h_last: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # scores: (batch, seq_len)
        scores = np.einsum("bh,bth->bt", h_last, hs)
        scores -= scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores)
        alpha = exp_s / exp_s.sum(axis=1, keepdims=True)

        # context: (batch, H)
        context = np.einsum("bt,bth->bh", alpha, hs)

        self.cache = (hs, h_last, alpha)
        return context, alpha

    def backward(self, dcontext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hs, h_last, alpha = self.cache  # type: ignore[misc]

        # context = Σ alpha_t * hs_t
        dhs = np.einsum("bt,bh->bth", alpha, dcontext)     # (batch, seq_len, H)
        dalpha = np.einsum("bh,bth->bt", dcontext, hs)     # (batch, seq_len)

        # softmax backward
        dalpha_sum = (dalpha * alpha).sum(axis=1, keepdims=True)
        dscores = alpha * (dalpha - dalpha_sum)             # (batch, seq_len)

        # scores = h_last · hs_t
        dh_last = np.einsum("bt,bth->bh", dscores, hs)     # (batch, H)
        dhs += np.einsum("bt,bh->bth", dscores, h_last)    # (batch, seq_len, H)

        return dhs, dh_last
