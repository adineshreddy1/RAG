import streamlit as st

from ui import chat_tab, eval_tab, sidebar

st.set_page_config(page_title="Local RAG", page_icon="📚", layout="wide")
st.title("📚 Local RAG")
st.session_state.setdefault("messages", [])

settings = sidebar.render()
chat, evaluation = st.tabs(["💬 Chat", "📊 Evaluation"])
with chat:
    chat_tab.render(settings)
with evaluation:
    eval_tab.render(settings)
