import pandas as pd
import streamlit as st

from rag import store
from rag.evaluation import compare_modes, generate_eval_set, run_eval


def render(settings: dict):
    cfg = settings["retrieval"]
    st.write("Measure retrieval quality with questions whose correct source you know. "
             "Columns: `question`, `source` (file name), optional `chunk` (index) or `snippet` (text that must appear).")
    c1, c2 = st.columns(2)
    n_gen = c1.number_input("Questions to auto-generate", 5, 100, 20)
    if c1.button("Auto-generate eval set"):
        if store.get_collection().count() == 0:
            st.warning("Index documents first.")
        else:
            with st.spinner("Generating questions..."):
                st.session_state.eval_df = generate_eval_set(int(n_gen))
    up = c2.file_uploader("Or upload CSV / JSON", type=["csv", "json"])
    if up is not None and st.session_state.get("eval_src") != up.name:
        st.session_state.eval_df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_json(up)
        st.session_state.eval_src = up.name

    if "eval_df" not in st.session_state:
        return

    st.session_state.eval_df = st.data_editor(st.session_state.eval_df, num_rows="dynamic", use_container_width=True)
    st.download_button("Download eval set (CSV)", st.session_state.eval_df.to_csv(index=False), "eval_set.csv")

    a, b = st.columns(2)
    if a.button("Run with current settings"):
        with st.spinner("Evaluating..."):
            metrics, detail = run_eval(st.session_state.eval_df, cfg)
        st.json(metrics)
        st.dataframe(detail, use_container_width=True)
        if not detail.empty and detail["hit"].any() and (~detail["hit"]).any():
            st.caption(f"Avg top-1 score — hits: {detail[detail.hit].top1_score.mean():.2f}, "
                       f"misses: {detail[~detail.hit].top1_score.mean():.2f}. "
                       "A threshold between these separates good from bad retrievals.")
    if b.button("Compare retrieval modes"):
        with st.spinner("Comparing 4 modes..."):
            st.dataframe(compare_modes(st.session_state.eval_df, cfg), use_container_width=True)
