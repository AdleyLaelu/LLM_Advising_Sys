import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from chromadb.config import Settings

# --- Configuration ---
INDEX_DIR = "stores/chroma_index"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "gsu_catalog"

# --- Initialize embeddings + Chroma vector store ---
embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)
vs = Chroma(
    collection_name=COLLECTION,
    persist_directory=INDEX_DIR,
    embedding_function=embeddings,
    client_settings=Settings(
        anonymized_telemetry=False,
        persist_directory=INDEX_DIR
    ),
)

# --- Create retriever with filter for BSCS only ---
retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 5,
        "filter": {"program": "BSCS"}   # ✅ restrict results to BSCS only
    },
)

query = "Area G major requirements for BSCS program"

# Use the new LangChain interface
docs = retriever.invoke(query)

print(f"\n🔍 Retrieved {len(docs)} documents\n")

for i, d in enumerate(docs, 1):
    print(f"--- Result {i} (page {d.metadata.get('page')}) ---")
    print(d.page_content[:500].replace("\n", " "))
    print("📘 Source:", d.metadata.get("source_file"), "Program:", d.metadata.get("program"))
    print()
