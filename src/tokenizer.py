import pickle
import subprocess
import sys
from pathlib import Path

import MeCab
import numpy as np

SEQ_LEN = 20
PROCESSED_DIR = Path("data/processed")
VOCAB_PATH = PROCESSED_DIR / "vocab.pkl"
TRAIN_DATA_PATH = PROCESSED_DIR / "train_data.npz"


def _build_tagger() -> MeCab.Tagger:
    """MeCab Tagger を初期化して返す。失敗時は sys.exit(1)"""

    def run(arg: str) -> str:
        return subprocess.check_output(["mecab-config", arg]).decode().strip()

    candidates = [
        "-Owakati",
        f"-Owakati -r {run('--sysconfdir')}/mecabrc",
        f"-Owakati -d {run('--dicdir')}/ipadic -r {run('--sysconfdir')}/mecabrc",
    ]
    for args in candidates:
        try:
            return MeCab.Tagger(args)
        except RuntimeError:
            continue

    print("MeCabの初期化に失敗しました。辞書・設定ファイルのパスを確認してください。", file=sys.stderr)
    sys.exit(1)


def tokenize_text(text: str) -> list[str]:
    """MeCab分かち書きで単語リストを返す"""
    tagger = _build_tagger()
    return tagger.parse(text).split()


def create_vocab(words: list[str]) -> tuple[dict, dict]:
    """語彙辞書を作成して返す (word_to_id, id_to_word)"""
    unique_words = sorted(set(words))
    word_to_id = {word: idx for idx, word in enumerate(unique_words)}
    id_to_word = {idx: word for word, idx in word_to_id.items()}
    return word_to_id, id_to_word


def create_dataset(
    words: list[str], word_to_id: dict, seq_len: int = SEQ_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """
    系列形式のデータセットを作成する。

    Returns
    -------
    inputs  : shape (N, seq_len)  各サンプルの入力系列
    targets : shape (N,)          各サンプルの正解単語ID
    """
    ids = np.array([word_to_id[w] for w in words], dtype=np.int32)
    N = len(ids) - seq_len
    inputs = np.array([ids[i : i + seq_len] for i in range(N)], dtype=np.int32)
    targets = np.array([ids[i + seq_len] for i in range(N)], dtype=np.int32)
    return inputs, targets


def main() -> None:
    cleaned_files = sorted(PROCESSED_DIR.glob("*_cleaned.txt"))
    if not cleaned_files:
        print(f"*_cleaned.txt が見つかりません: {PROCESSED_DIR}", file=sys.stderr)
        sys.exit(1)

    print(f"対象ファイル ({len(cleaned_files)}件):")
    for p in cleaned_files:
        print(f"  {p.name}")

    text = "\n\n".join(p.read_text(encoding="utf-8") for p in cleaned_files)

    print("形態素解析中...")
    words = tokenize_text(text)
    print(f"単語数: {len(words)}")

    word_to_id, id_to_word = create_vocab(words)
    print(f"語彙数: {len(word_to_id)}")

    inputs, targets = create_dataset(words, word_to_id)
    print(f"学習データ数: {len(inputs)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with VOCAB_PATH.open("wb") as f:
        pickle.dump({"word_to_id": word_to_id, "id_to_word": id_to_word}, f)
    np.savez_compressed(TRAIN_DATA_PATH, inputs=inputs, targets=targets)
    print(f"保存完了: {VOCAB_PATH}, {TRAIN_DATA_PATH}")


if __name__ == "__main__":
    main()
