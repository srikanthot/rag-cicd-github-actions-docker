"""Streamlit chat front end. Talks to the API at API_URL (default http://localhost:8000)."""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EXAMPLES = [
    "What Bay-O-Net fuse link is used for a 750 kVA transformer at 13.8 kV?",
    "How do I energize the transformer?",
    "What is the restricted approach boundary for 26.4 kV equipment?",
    "What fuse link is used for a 2500 kVA transformer?",
]

st.set_page_config(page_title="Technical manuals assistant", layout="wide")


@st.cache_data(ttl=30)
def health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json()
    except requests.RequestException:
        return None


def ask(question: str, history: list[dict]) -> dict:
    payload = {"question": question, "history": [{"role": m["role"], "content": m["content"]} for m in history[-6:]]}
    try:
        resp = requests.post(f"{API_URL}/api/chat", json=payload, timeout=90)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        return {
            "answer": f"The API could not be reached ({type(exc).__name__}).",
            "grounded": False,
            "citations": [],
            "reason": "request failed",
        }


def show_answer(msg: dict) -> None:
    st.markdown(msg["content"])
    meta = msg.get("meta") or {}
    if not meta:
        return
    if not meta.get("grounded"):
        st.caption(f"Not answered from the manuals: {meta.get('reason', '')}")
        return
    score = meta.get("top_score")
    st.caption(f"Grounded · top relevance {score:.2f} · {meta.get('latency_ms', 0)} ms" if score is not None else "")
    for c in meta.get("citations", []):
        label = f"[{c['ref']}] {c['source_file']}" + (f", page {c['page']}" if c.get("page") else "")
        with st.expander(label):
            if c.get("section"):
                st.markdown(f"**{c['section']}**")
            st.write(c["snippet"])
            if c.get("url"):
                st.link_button("Open the page", c["url"])


with st.sidebar:
    st.header("Service")
    info = health()
    if info:
        st.success(f"API up · v{info['version']} · {info['git_sha'][:7]}")
        st.json(info["config"], expanded=False)
    else:
        st.error(f"API not reachable at {API_URL}")
    st.header("Try")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Technical manuals assistant")
st.caption("Answers come only from the indexed manuals, with the source page for every value.")

st.session_state.setdefault("messages", [])
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("Ask about ratings, procedures or limits") or st.session_state.pop("pending", None)
if question:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the manuals"):
        result = ask(question, history)
        reply = {"role": "assistant", "content": result["answer"], "meta": result}
        show_answer(reply)
    st.session_state.messages.append(reply)
