import json
import pickle
from pathlib import Path

import numpy as np
import streamlit as st

from src.generate import sample
from src.model import LSTMLanguageModel

MODEL_PATH = Path("models/final_model.pkl")
VOCAB_PATH = Path("models/vocab.pkl")
FREQUENT_WORDS_PATH = Path("data/processed/frequent_words.json")


@st.cache_resource
def load_resources() -> tuple[LSTMLanguageModel, dict, dict, int, list[str]]:
    with MODEL_PATH.open("rb") as f:
        ckpt = pickle.load(f)
    with VOCAB_PATH.open("rb") as f:
        vocab = pickle.load(f)
    with FREQUENT_WORDS_PATH.open(encoding="utf-8") as f:
        frequent_words: list[str] = json.load(f)

    model = LSTMLanguageModel(
        vocab_size=ckpt["vocab_size"],
        embedding_dim=ckpt["embedding_dim"],
        hidden_dim=ckpt["hidden_dim"],
    )
    for p, saved in zip(model.params, ckpt["params"]):
        p[...] = saved

    return model, vocab["word_to_id"], vocab["id_to_word"], ckpt["seq_len"], frequent_words


def _restore_state(model: LSTMLanguageModel) -> None:
    """Session State から sliding window buffer を復元する。"""
    model._buffer = list(st.session_state.get("buffer", []))


def _save_state(model: LSTMLanguageModel) -> None:
    """sliding window buffer を Session State に保存する。"""
    st.session_state["buffer"] = list(model._buffer)


def init_state() -> None:
    if "current_text" not in st.session_state:
        st.session_state["current_text"] = []
    if "buffer" not in st.session_state:
        st.session_state["buffer"] = []
    if "selected_word" not in st.session_state:
        st.session_state["selected_word"] = "吾輩"


def reset(start_word: str) -> None:
    st.session_state["current_text"] = [start_word]
    st.session_state["buffer"] = []


def main() -> None:
    st.set_page_config(page_title="漱石風テキスト生成AI（LSTM版）", layout="centered")

    st.title("夏目漱石風テキスト生成AIくん（LSTM版）")
    st.caption(
        "ゼロから作るDeep Learning 2をベースに、NumPyのみでLSTMをスクラッチ実装したテキスト生成器です。"
    )
    st.caption(
        "「吾輩は猫である」を学習データとして直前20単語の文脈を学習しています。v1（1単語文脈）と比べ、より自然な流れの文章生成を目指しています。"
    )

    model, word_to_id, id_to_word, seq_len, frequent_words = load_resources()
    init_state()

    candidates = [w for w in frequent_words if w in word_to_id]

    if st.session_state["selected_word"] not in candidates:
        st.session_state["selected_word"] = candidates[0]

    # 初回のみ開始単語をセット
    if not st.session_state["current_text"]:
        reset(st.session_state["selected_word"])

    # ── 開始単語の選択 ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("開始単語を選択")

    col_random, col_select = st.columns([1, 4])

    with col_random:
        if st.button("🎲", use_container_width=True, help="ランダム選択"):
            word = str(np.random.choice(candidates))
            st.session_state["selected_word"] = word
            reset(word)
            st.rerun()

    with col_select:
        selected = st.selectbox(
            "開始単語",
            candidates,
            index=candidates.index(st.session_state["selected_word"]),
            label_visibility="collapsed",
        )

    if selected != st.session_state["selected_word"]:
        st.session_state["selected_word"] = selected
        reset(selected)
        st.rerun()

    # ── 現在の文章 ───────────────────────────────────────────────────────────
    st.divider()
    st.subheader("現在の文章")

    if st.session_state["current_text"]:
        text = "".join(st.session_state["current_text"])
        st.markdown(
            f"<p style='font-size:1.1rem; line-height:2.0;'>{text}</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<p style='color:gray;'>（開始単語を選択してください）</p>",
            unsafe_allow_html=True,
        )

    # ── 設定 ─────────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("設定")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        n_words = st.slider(
            "追加する単語数",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="ボタン1回で追加する単語の数",
        )
    with col_s2:
        temperature = st.slider(
            "Temperature",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="低いほど確率の高い単語を選びやすくなります。高いほどランダム性が増します。",
        )
        col_lo, col_hi = st.columns(2)
        col_lo.caption("← 保守的")
        col_hi.caption("多様 →")

    # ── 操作ボタン ───────────────────────────────────────────────────────────
    col_add, col_sentence, col_reset = st.columns([3, 3, 2])

    with col_add:
        if st.button(
            f"単語を {n_words} 個追加",
            type="primary",
            use_container_width=True,
        ):
            _restore_state(model)
            current_id = word_to_id.get(st.session_state["current_text"][-1])
            if current_id is not None:
                for _ in range(n_words):
                    probs = model.predict_step(current_id)
                    current_id = sample(probs, temperature)
                    st.session_state["current_text"].append(id_to_word[current_id])
            _save_state(model)
            st.rerun()

    with col_sentence:
        if st.button("1文生成", use_container_width=True):
            _restore_state(model)
            current_id = word_to_id.get(st.session_state["current_text"][-1])
            if current_id is not None:
                for _ in range(100):
                    probs = model.predict_step(current_id)
                    current_id = sample(probs, temperature)
                    word = id_to_word[current_id]
                    st.session_state["current_text"].append(word)
                    if word == "。":
                        break
            _save_state(model)
            st.rerun()

    with col_reset:
        if st.button("リセット", use_container_width=True):
            reset(st.session_state["selected_word"])
            st.rerun()


if __name__ == "__main__":
    main()
