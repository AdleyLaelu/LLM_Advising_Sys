import os
import json
from typing import Dict, Any
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from chromadb.config import Settings

from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage


# ==============================
# CONFIGURATION
# ==============================
INDEX_DIR  = os.getenv("INDEX_DIR", "stores/chroma_index")
EMB_MODEL  = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
COLLECTION = os.getenv("COLLECTION", "gsu_catalog")

PA_SYSTEM = """You are the {PROGRAM} Program Advisor.
Answer ONLY using the provided catalog snippets.
If snippets are insufficient, answer exactly: "insufficient catalog context".
Return JSON only with fields drawn from this schema when relevant:

{{
  "type": "audit|recommendation|prerequisite_check|fact_query|plan|policy_check",
  "unmet_courses": [ "CSCxxxx" ],
  "recommended_courses": [ "..." ],
  "blocking_prereqs": [ "CSCxxxx" ],
  "prerequisite": "CSCxxxx",
  "credit_hours": 120,
  "terms": [ {{"term":"Fall","courses":["..."]}} ],
  "policy": "text",
  "evidence": [ {{"page": 0, "source": "file.pdf"}} ]
}}
Always output valid JSON. Do not include explanations outside of JSON.
"""


# ==============================
# HELPER FUNCTIONS
# ==============================
def build_llm():
    """Build connection to local or remote LLM (e.g., LM Studio)."""
    base = os.getenv("LM_BASE_URL", "http://127.0.0.1:1234/v1")
    key  = os.getenv("LM_API_KEY", "lm-studio")
    model = os.getenv("MODEL_ID", "llama-2-7b-chat-hf")
    return ChatOpenAI(api_key=key, base_url=base, model=model, temperature=0.2)


def format_sources(docs):
    """Format retrieved chunks for display and model input."""
    lines = []
    for d in docs:
        m = d.metadata or {}
        pg = m.get("page")
        src = m.get("source_file", "")
        snippet = (d.page_content or "").replace("\n", " ")[:500].strip()
        pfx = f"(p.{pg+1}) " if isinstance(pg, int) else ""
        lines.append(f"{pfx}{snippet} [src:{src}]")
    return "\n\n".join(lines)


# ==============================
# PROGRAM AGENT
# ==============================
class ProgramAgent:
    def __init__(self):
        load_dotenv()
        self.embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)
        self.vs = Chroma(
            collection_name=COLLECTION,
            persist_directory=INDEX_DIR,
            embedding_function=self.embeddings,
            client_settings=Settings(
                anonymized_telemetry=False,
                persist_directory=INDEX_DIR,
            ),
        )
        self.llm = build_llm()

    def answer(self, query: str, program: str, k: int = 6) -> Dict[str, Any]:
        """
        Retrieve and answer program-level queries with RAG + JSON-safe response.
        Restricts retrieval to the given program (e.g., BSCS, BBA-CIS, etc.)
        """
        retriever = self.vs.as_retriever(
            search_type="similarity",     # switched from MMR for stronger recall
            search_kwargs={
                "k": k,
                "filter": {"program": program}  # ✅ restrict to program chunks
            },
        )

        try:
            docs = retriever.invoke(query)  # ✅ use invoke (new API)
        except Exception as e:
            return {"type": "error", "message": f"Retriever error: {str(e)}"}

        if not docs:
            return {"type": "fact_query", "error": "no_catalog_hits"}

        # Combine retrieved snippets
        context = format_sources(docs)

        # Build system and user messages
        sys_msg = SystemMessage(content=PA_SYSTEM.format(PROGRAM=program))
        user_msg = HumanMessage(
            content=f"Question: {query}\n\nCATALOG SNIPPETS:\n{context}\n\nReturn JSON only."
        )

        # Query LLM safely
        try:
            output = self.llm.invoke([sys_msg, user_msg]).content.strip()
        except Exception as e:
            return {"type": "error", "message": f"LLM call failed: {str(e)}"}

        # Parse JSON output safely
        try:
            parsed = json.loads(output)
            if isinstance(parsed, dict) and "type" in parsed:
                data = parsed
            else:
                raise ValueError("Invalid JSON structure.")
        except Exception:
            data = {
                "type": "raw",
                "text": output,
                "note": "Model did not return valid JSON. Showing raw output."
            }

        # ✅ Add human-readable summary for Streamlit
        summary = []
        if data.get("type") == "error":
            summary.append("❌ Model failed to answer properly.")
        elif data.get("type") == "raw":
            summary.append("⚠️ The model did not return JSON; raw text shown below.")
        elif data.get("type") == "fact_query":
            summary.append("ℹ️ No relevant catalog data found for this query.")
        else:
            if data.get("credit_hours"):
                summary.append(f"📘 **Total credit hours required:** {data['credit_hours']}")
            if data.get("unmet_courses"):
                summary.append("⚠️ **Courses still missing:** " + ", ".join(data["unmet_courses"]))
            if data.get("recommended_courses"):
                summary.append("🌟 **Recommended next courses:** " + ", ".join(data["recommended_courses"]))
            if data.get("blocking_prereqs"):
                summary.append("🔗 **Blocking prerequisites:** " + ", ".join(data["blocking_prereqs"]))
            if data.get("policy"):
                summary.append("📋 **Policy note:** " + str(data["policy"]))

        data["summary"] = "\n".join(summary)

        # ✅ Attach retrieved snippets for Streamlit debug
        data["retrieved_context"] = [
            {
                "text": d.page_content[:400].replace("\n", " "),
                "page": d.metadata.get("page"),
                "source": d.metadata.get("source_file"),
            }
            for d in docs[:5]
        ]

        return data
