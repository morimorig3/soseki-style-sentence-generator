import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

from src.model import LSTMLanguageModel

MODEL_PATH = Path("models/final_model.pkl")
VOCAB_PATH = Path("models/vocab.pkl")


def load_model() -> tuple[LSTMLanguageModel, dict, dict, int]:
    for path in (MODEL_PATH, VOCAB_PATH):
        if not path.exists():
            print(f"ファイルが見つかりません: {path}", file=sys.stderr)
            sys.exit(1)

    with MODEL_PATH.open("rb") as f:
        ckpt = pickle.load(f)
    with VOCAB_PATH.open("rb") as f:
        vocab = pickle.load(f)

    model = LSTMLanguageModel(ckpt["vocab_size"], ckpt["embedding_dim"], ckpt["hidden_dim"], seq_len=ckpt["seq_len"])
    for p, saved in zip(model.params, ckpt["params"]):
        p[...] = saved

    return model, vocab["word_to_id"], vocab["id_to_word"], ckpt["seq_len"]


def sample(probs: np.ndarray, temperature: float) -> int:
    """temperature サンプリングで次の単語IDを返す"""
    p = probs ** (1.0 / temperature)
    p = p / p.sum()
    return int(np.random.choice(len(p), p=p))


def generate(
    model: LSTMLanguageModel,
    word_to_id: dict,
    id_to_word: dict,
    start_word: str,
    length: int,
    temperature: float,
    seq_len: int,
) -> list[str]:
    if start_word not in word_to_id:
        print(f"未知語: '{start_word}'", file=sys.stderr)
        sys.exit(1)

    start_id = word_to_id[start_word]

    model.reset_state()
    words = [start_word]
    current_id = start_id
    for _ in range(length - 1):
        probs = model.predict_step(current_id)
        current_id = sample(probs, temperature)
        words.append(id_to_word[current_id])

    return words


def main() -> None:
    parser = argparse.ArgumentParser(description="漱石風テキスト生成")
    parser.add_argument("--input", default="吾輩", help="開始単語 (デフォルト: 吾輩)")
    parser.add_argument("--length", type=int, default=20, help="生成する単語数 (デフォルト: 20)")
    parser.add_argument("--temperature", type=float, default=1.0, help="サンプリング温度 (デフォルト: 1.0)")
    args = parser.parse_args()

    model, word_to_id, id_to_word, seq_len = load_model()

    print(f"開始単語: {args.input}")
    print("生成中...\n")

    words = generate(
        model, word_to_id, id_to_word,
        start_word=args.input,
        length=args.length,
        temperature=args.temperature,
        seq_len=seq_len,
    )
    print(" ".join(words))


if __name__ == "__main__":
    main()
