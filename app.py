from __future__ import annotations

import streamlit as st

from engine import FinancialRAGEngine
from ui.components import render_answer, render_history, render_page_shell, render_sidebar, render_welcome
from ui.styles import APP_STYLE


st.set_page_config(page_title="FinanceRAG Engine", page_icon=":bank:", layout="wide")


@st.cache_resource
def get_engine() -> FinancialRAGEngine:
    return FinancialRAGEngine()


def main() -> None:
    engine = get_engine()
    documents = engine.list_documents()
    stats = engine.stats()

    st.markdown(APP_STYLE, unsafe_allow_html=True)
    render_page_shell()

    filters = render_sidebar(engine, documents, stats)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        render_welcome()

    render_history(st.session_state.messages)

    query = st.chat_input("Ask about your financial documents")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving evidence and generating a cited answer..."):
                result = engine.query(query, filters=filters)
        except Exception as exc:
            st.error(f"Query failed: {exc}")
            st.session_state.messages.append({"role": "assistant", "content": f"Query failed: {exc}"})
            return
        answer = result["answer"]
        render_answer(answer, result["trace"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer.text,
            "sources": [source.to_dict() for source in answer.sources],
            "trace": result["trace"],
        }
    )


if __name__ == "__main__":
    main()
