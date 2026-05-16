import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

from src.model import EMBEDDING_DIM, HIDDEN_DIM, LSTMLanguageModel

# ── ハイパーパラメータ ───────────────────────────────────────────────────────
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_NORM = 5.0
SAVE_CHECKPOINT = True

# ── パス ────────────────────────────────────────────────────────────────────
TRAIN_DATA_PATH = Path("data/processed/train_data.npz")
VOCAB_PATH = Path("data/processed/vocab.pkl")
MODELS_DIR = Path("models")


# ── Adam ─────────────────────────────────────────────────────────────────────
class Adam:
    def __init__(
        self, lr: float = 0.001, beta1: float = 0.9, beta2: float = 0.999
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.iter = 0
        self.m: list[np.ndarray] = []
        self.v: list[np.ndarray] = []

    def update(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        if not self.m:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        self.iter += 1
        lr_t = (
            self.lr
            * np.sqrt(1.0 - self.beta2 ** self.iter)
            / (1.0 - self.beta1 ** self.iter)
        )
        for i, (param, grad) in enumerate(zip(params, grads)):
            self.m[i] += (1.0 - self.beta1) * (grad - self.m[i])
            self.v[i] += (1.0 - self.beta2) * (grad ** 2 - self.v[i])
            param -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + 1e-7)


# ── 勾配クリッピング ──────────────────────────────────────────────────────────
def clip_grads(grads: list[np.ndarray], max_norm: float) -> None:
    total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
    clip = max_norm / (total_norm + 1e-6)
    if clip < 1.0:
        for g in grads:
            g *= clip


# ── チェックポイント保存 ─────────────────────────────────────────────────────
def save_checkpoint(model: LSTMLanguageModel, epoch: int, vocab_size: int, seq_len: int) -> None:
    path = MODELS_DIR / f"checkpoint_epoch{epoch}.pkl"
    with path.open("wb") as f:
        pickle.dump(
            {
                "params": [p.copy() for p in model.params],
                "vocab_size": vocab_size,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "seq_len": seq_len,
                "epoch": epoch,
            },
            f,
        )
    print(f"保存完了: {path}")


def save_final(model: LSTMLanguageModel, vocab_size: int, seq_len: int) -> None:
    path = MODELS_DIR / "final_model.pkl"
    with path.open("wb") as f:
        pickle.dump(
            {
                "params": [p.copy() for p in model.params],
                "vocab_size": vocab_size,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "seq_len": seq_len,
            },
            f,
        )
    print(f"保存完了: {path}")

    vocab_dst = MODELS_DIR / "vocab.pkl"
    shutil.copy(VOCAB_PATH, vocab_dst)
    print(f"保存完了: {vocab_dst}")


# ── メイン ──────────────────────────────────────────────────────────────────
def main() -> None:
    for path in (TRAIN_DATA_PATH, VOCAB_PATH):
        if not path.exists():
            print(f"ファイルが見つかりません: {path}", file=sys.stderr)
            sys.exit(1)

    MODELS_DIR.mkdir(exist_ok=True)

    data = np.load(TRAIN_DATA_PATH)
    inputs: np.ndarray = data["inputs"]   # (N, seq_len)
    targets: np.ndarray = data["targets"] # (N,)
    n_samples = len(inputs)
    seq_len = inputs.shape[1]

    with VOCAB_PATH.open("rb") as f:
        vocab = pickle.load(f)
    vocab_size: int = len(vocab["word_to_id"])

    print(f"学習データ数: {n_samples}")
    print(f"語彙数: {vocab_size}")
    print(f"seq_len: {seq_len}")

    model = LSTMLanguageModel(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, seq_len=seq_len)
    optimizer = Adam(lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        perm = np.random.permutation(n_samples)
        inputs_s = inputs[perm]
        targets_s = targets[perm]

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples - BATCH_SIZE + 1, BATCH_SIZE):
            x_batch = inputs_s[start : start + BATCH_SIZE]   # (batch, seq_len)
            t_batch = targets_s[start : start + BATCH_SIZE]  # (batch,)

            model.reset_state()
            loss = model.forward(x_batch, t_batch)
            model.backward()
            clip_grads(model.grads, MAX_NORM)
            optimizer.update(model.params, model.grads)

            total_loss += loss
            n_batches += 1

            if n_batches % 100 == 0:
                print(f"[{n_batches}] loss: {loss:.3f}")

        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch} 平均loss: {avg_loss:.3f}  ppl: {np.exp(avg_loss):.1f}")

        if SAVE_CHECKPOINT:
            save_checkpoint(model, epoch, vocab_size, seq_len)

    save_final(model, vocab_size, seq_len)


if __name__ == "__main__":
    main()
