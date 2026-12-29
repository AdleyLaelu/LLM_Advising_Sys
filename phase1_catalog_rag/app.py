"""
app.py — Streamlit RAG UI
"""

import streamlit as st
from rag_agent import CatalogRAG

st.set_page_config(page_title="University Catalog RAG", layout="wide")

st.title("🎓 University Catalog Search (RAG + LM Studio)")

st.write("Ask questions about degree requirements, policies, course descriptions, etc.")

@st.cache_resource
def load_rag():
    return CatalogRAG()

rag = load_rag()

query = st.text_input("Enter your question:")

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        result = rag.answer(query)

        st.subheader("Answer:")
        st.write(result["answer"])

        st.subheader("Retrieved Catalog Chunks:")
        for i, chunk in enumerate(result["chunks"], 1):
            st.markdown(f"**Chunk {i}** — page {chunk['page']} — {chunk['source']}")
            st.info(chunk["text"])
