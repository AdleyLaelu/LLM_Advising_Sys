"""
rag_agent.py

Simple RAG helper for UniversityCatalog.pdf
using Chroma + HuggingFace embeddings + LM Studio (ChatOpenAI).
"""

import os
from pathlib import Path
from typing import Dict, Any, List

from dotenv import load_dotenv
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage

# -----------------------------
# CONFIG
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

INDEX_DIR = PROJECT_ROOT / os.getenv("INDEX_DIR", "stores/chroma_index")
EMB_MODEL = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION = os.getenv("COLLECTION", "university_catalog")


def _build_llm() -> ChatOpenAI:
    """Build LM Studio-backed ChatOpenAI client."""
    base = os.getenv("LM_BASE_URL", "http://127.0.0.1:1234/v1")
    key = os.getenv("LM_API_KEY", "lm-studio")
    model = os.getenv("MODEL_ID", "qwen2.5-0.5b-instruct")

    return ChatOpenAI(
        api_key=key,
        base_url=base,
        model=model,
        temperature=0.2,
        max_tokens=300,   #keep answers short to stay fast
    )


def _format_sources(docs: List[Document]) -> str:
    """Turn retrieved docs into a single context string."""
    lines = []
    for d in docs:
        m = d.metadata or {}
        page = m.get("page")
        src = m.get("source_file", "")
        snippet = (d.page_content or "").replace("\n", " ")[:300].strip()
        prefix = f"(p.{page + 1}) " if isinstance(page, int) else ""
        lines.append(f"{prefix}{snippet}  [src: {src}]")
    return "\n\n".join(lines)


SYSTEM_PROMPT = """                      #to reduce hallucinations
You are a helpful university academic advisor.
You answer ONLY using the provided catalog excerpts.
If information is missing, reply: "insufficient catalog context".
Do NOT add invented details.  
Do NOT infer rules not written in the catalog.  
Do NOT guess or assume anything.  
Copy the meaning exactly from the retrieved catalog text.

Keep answers short and clear: at most 3–5 concise sentences.
"""


class CatalogRAG:
    """RAG wrapper over the University Catalog Chroma index."""

    def __init__(self) -> None:
        # Embeddings
        self.emb = HuggingFaceEmbeddings(model_name=EMB_MODEL)

        # Vector store
        self.vs = Chroma(
            collection_name=COLLECTION,
            persist_directory=str(INDEX_DIR),
            embedding_function=self.emb,
            client_settings=Settings(
                anonymized_telemetry=False,
                persist_directory=str(INDEX_DIR),
            ),
        )

        # LLM (LM Studio)
        self.llm = _build_llm()

    def retrieve(self, question: str, k: int = 4) -> List[Document]:
        """Retrieve top-k similar chunks from Chroma."""
        retriever = self.vs.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
        return retriever.invoke(question)

    def answer(self, question: str) -> Dict[str, Any]:
        """RAG: retrieve context + generate answer."""
        docs = self.retrieve(question)
        if not docs:
            return {"answer": "insufficient catalog context", "chunks": []}

        context = _format_sources(docs)

        sys_msg = SystemMessage(content=SYSTEM_PROMPT)
        user_msg = HumanMessage(
            content=f"Question: {question}\n\nCONTEXT:\n{context}"
        )

        try:
            text = self.llm.invoke([sys_msg, user_msg]).content.strip()
        except Exception as e:
            text = f"Error contacting LM Studio: {e}"

        return {
            "answer": text,
            "chunks": [
                {
                    "page": d.metadata.get("page"),
                    "source": d.metadata.get("source_file"),
                    "text": d.page_content[:300].replace("\n", " "),
                }
                for d in docs[:5]
            ],
        }


__all__ = ["CatalogRAG"]
