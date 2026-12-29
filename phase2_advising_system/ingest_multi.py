import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from chromadb.config import Settings

# ==============================
# CONFIGURATION
# ==============================
DATA_DIR = Path("data/programs")
INDEX_DIR = os.getenv("INDEX_DIR", "stores/chroma_index")
EMB_MODEL = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION = os.getenv("COLLECTION", "gsu_catalog")


# ==============================
# HELPER FUNCTION
# ==============================
def infer_program_label(pdf_path: Path) -> str:
    """Infer the program name from file name."""
    name = pdf_path.stem.upper()
    for key in ["BSCS", "BSCGDD", "BBA", "CIS"]:
        if key in name:
            return "BBA-CIS" if "CIS" in name or "BBA" in name else key
    return name


# ==============================
# INGESTION PIPELINE
# ==============================
def main():
    load_dotenv()
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    assert pdfs, f"No PDFs found in {DATA_DIR}"

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)
    client_settings = Settings(anonymized_telemetry=False, persist_directory=INDEX_DIR)
    vs = Chroma(
        collection_name=COLLECTION,
        persist_directory=INDEX_DIR,
        embedding_function=embeddings,
        client_settings=client_settings,
    )

    total = 0
    for pdf in pdfs:
        program = infer_program_label(pdf)
        print(f"\n📄 Processing {pdf.name} → program={program}")

        loader = PyPDFLoader(str(pdf))
        pages = loader.load()

        # ✅ Only keep the BSCS pages for accuracy
        if program == "BSCS":
            pages = [p for p in pages if 337 <= p.metadata.get("page", 0) <= 345]
            print(f"   🔍 Filtering BSCS pages → kept {len(pages)} pages (338–344).")

        # Inject metadata
        for i, d in enumerate(pages):
            d.metadata = d.metadata or {}
            d.metadata["program"] = program
            d.metadata["source_file"] = pdf.name
            d.metadata["page"] = d.metadata.get("page", i)

        # Split into semantic chunks
        chunks = splitter.split_documents(pages)
        for c in chunks:
            c.metadata = c.metadata or {}
            c.metadata.setdefault("program", program)
            c.metadata.setdefault("type", "program_section")

        # Store in vector database
        if chunks:
            vs.add_documents(chunks)
            total += len(chunks)
            print(f"  ➕ Added {len(chunks)} chunks")
            print(f"  🧩 Preview of first chunk:\n   {chunks[0].page_content[:200]}...\n")

    print(f"✅ Indexed {total} chunks across {len(pdfs)} PDFs → {INDEX_DIR}/{COLLECTION}")
    print("🧠 You can now run your Streamlit RAG app to query program data.")


if __name__ == "__main__":
    main()
