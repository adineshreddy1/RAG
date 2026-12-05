import streamlit as st

from rag import llm, store
from rag.pipeline import decline_message, prepare


def render(settings: dict):
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    q = st.chat_input("Ask about your documents")
    if not q:
        return

    st.chat_message("user").markdown(q)
    history = st.session_state.messages
    with st.chat_message("assistant"):
        if store.get_collection().count() == 0:
            reply = "Please upload and index some documents first."
            st.markdown(reply)
        else:
            p = prepare(q, history, settings)
            if not p["kept"]:
                reply = decline_message(p["hits"])
                st.markdown(reply)
            else:
                reply = st.write_stream(llm.answer_stream(q, history, p["kept"]))
            with st.expander("Sources & debug"):
                st.caption(f"Search query: {p['search_query']}")
                for h in p["hits"]:
                    flag = "✅" if h in p["kept"] else "⛔"
                    st.markdown(f"{flag} **{h['meta']['source']} #{h['meta']['chunk']}** "
                                f"(score {h['score']:.2f})\n\n{h['text'][:300]}...")
    st.session_state.messages += [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
