import streamlit as st

from rag import store
from rag.chunking import CHUNKERS
from rag.ingestion import ingest


def render() -> dict:
    """Draws the sidebar and returns the current settings."""
    with st.sidebar:
        st.header("Documents")
        files = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)

        st.subheader("Indexing options")
        chunk_mode = st.selectbox("Chunking", list(CHUNKERS))
        contextual = st.toggle("Contextual chunks (doc summary)", value=True)
        st.caption("Changing these needs Clear database + re-index.")

        if st.button("Index files") and files:
            bar, total = st.progress(0.0), 0
            for k, f in enumerate(files):
                total += ingest(f, chunk_mode, contextual)
                bar.progress((k + 1) / len(files))
            st.success(f"Indexed {total} chunks")
        st.caption(f"Chunks stored: {store.get_collection().count()}")

        if st.button("Clear database"):
            store.clear_collection()
            st.session_state.messages = []
            st.rerun()

        st.header("Retrieval options")
        retrieval = {
            "hybrid": st.toggle("Hybrid search (vector + BM25)", value=True),
            "rerank": st.toggle("Reranker", value=True),
            "top_k": st.slider("Chunks sent to LLM (top-k)", 1, 10, 4),
        }
        rewrite = st.toggle("Conversation-aware query rewrite", value=True)
        use_threshold = st.toggle("Relevance threshold", value=True)
        threshold = st.slider("Minimum score", 0.0, 1.0, 0.30, 0.05, disabled=not use_threshold)
        st.caption("Score = reranker relevance (0-1) when Reranker is on, otherwise cosine similarity. "
                   "Tune it using the Evaluation tab.")

    return {"retrieval": retrieval, "rewrite": rewrite,
            "use_threshold": use_threshold, "threshold": threshold}
