"""
ingest_catalog.py

One-time ingestion for UniversityCatalog.pdf:

- Loads the PDF
- Splits into overlapping chunks
- Embeds with HuggingFace
- Stores in persistent Chroma index (stores/chroma_index)

Run:

    python ingest_catalog.py
"""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from chromadb.config import Settings

# -----------------------------
# CONFIG
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
PDF_PATH = PROJECT_ROOT / "data" / "programs" / "UniversityCatalog.pdf"

load_dotenv(PROJECT_ROOT / ".env")

INDEX_DIR = PROJECT_ROOT / os.getenv("INDEX_DIR", "stores/chroma_index")
EMB_MODEL = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION = os.getenv("COLLECTION", "university_catalog")


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    print(f"📄 Loading {PDF_PATH.name}")
    loader = PyPDFLoader(str(PDF_PATH))
    pages = loader.load()
    print(f"✅ Loaded {len(pages)} pages")

    # Ensure metadata
    for d in pages:
        d.metadata = d.metadata or {}
        d.metadata["source_file"] = PDF_PATH.name
        if "page" not in d.metadata:
            d.metadata["page"] = d.metadata.get("page_number", 0)

    # --- Chunking ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"✂️  Split into {len(chunks)} chunks")

    # --- Embeddings ---
    print(f"🧠 Loading embedding model: {EMB_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)

    # --- Reset index dir for clean rebuild ---
    if INDEX_DIR.exists():
        print(f"🧹 Removing old index at {INDEX_DIR}")
        shutil.rmtree(INDEX_DIR)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    client_settings = Settings(
        anonymized_telemetry=False,
        persist_directory=str(INDEX_DIR),
    )

    print(f"💾 Building Chroma index in {INDEX_DIR} (collection={COLLECTION})")
    _ = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(INDEX_DIR),
        client_settings=client_settings,
    )

    # With langchain-chroma, using persist_directory writes data automatically.
    print("🎉 Done! Catalog has been indexed.")


if __name__ == "__main__":
    main()
