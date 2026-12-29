# AI Curriculum Advisor — Local RAG + LoRA Multi-Agent System

A local AI academic advisor that answers student questions about degree requirements, prerequisites, policies and program switches **using only the official university catalog**. Everything runs on-device: local LLMs served by **LM Studio**, a **ChromaDB** vector store, and a **LoRA-fine-tuned** Llama 3.1 8B (Apple MLX). No student data goes to a cloud API.

Built in two phases:

| Folder | What it is |
|---|---|
| [`phase1_catalog_rag/`](phase1_catalog_rag) | **Catalog Search (RAG).** Semantic search over the full university catalog; answers with Qwen 2.5 0.5B via LM Studio and shows the source pages. |
| [`phase2_advising_system/`](phase2_advising_system) | **Multi-Agent Advisor (RAG + LoRA).** A router sends in-program questions to a RAG **Program Agent** (filtered by program, Llama 2 7B via LM Studio) and cross-program questions ("what double-counts if I switch majors?") to a **College Agent** fine-tuned with LoRA. |

## Architecture (Phase 2)

```
Student question + profile
        │
        ▼
  User Agent  ── normalizes profile (program, completed courses, interests)
        │
        ▼
   Router  ── intent detection
     ┌──────────┴───────────┐
     ▼                      ▼
Program Agent (RAG)     College Agent (LoRA)
 Chroma, filtered        Llama 3.1 8B + LoRA adapter (MLX)
 by program → Llama 2    reasons across programs using the
 via LM Studio           Program Agent's result
 → JSON + page evidence  → JSON (double-counting, equivalents, plan)
```

## Highlights

- **Grounded answers:** strict "catalog-only" prompts, temperature 0.2, and a fixed `insufficient catalog context` refusal instead of guessing
- **Traceable:** every answer shows the retrieved catalog chunks with page numbers
- **Program-aware retrieval:** chunks tagged with `program` metadata and filtered at search time
- **Structured output:** JSON schemas per agent with safe parsing fallbacks and readable summaries
- **Fine-tuning + RAG together:** LoRA (rank 8) trained on a custom JSONL dataset for cross-program reasoning
- **Fully local:** LM Studio's OpenAI-compatible API + LangChain `ChatOpenAI`

## Tech Stack

Python · Streamlit · LangChain · ChromaDB · Sentence-Transformers (`all-MiniLM-L6-v2`) · LM Studio · Qwen 2.5 / Llama 2 / Llama 3.1 · Apple MLX (`mlx_lm`) · LoRA · PyPDF

## Running it

1. Install [LM Studio](https://lmstudio.ai), download a model (e.g. `qwen2.5-0.5b-instruct`) and **start the local server** (port 1234).
2. In either phase folder:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env          # adjust model IDs / paths
   ```
3. Put the catalog PDF(s) in `data/programs/` (not included in this repo):
   - Phase 1: `UniversityCatalog.pdf`
   - Phase 2: `GSU_BSCS.pdf`, `GSU_BBA_CIS.pdf`, `GSU_BSCGDD.pdf`
4. Build the vector index, then launch the app:
   ```bash
   python ingest_catalog.py      # Phase 1   (Phase 2: python ingest_multi.py)
   streamlit run app.py
   ```
5. Phase 2 only: the College Agent needs Apple Silicon, a Llama 3.1 8B Instruct MLX model and a LoRA adapter trained on `data/lora/` — see [LLM-Fine-Tunning-Lora](https://github.com/AdleyLaelu/LLM-Fine-Tunning-Lora). Set both paths in `.env`.

Helpful checks: `python test_llm_connection.py` (is LM Studio reachable?) and `python test_retriever.py` (what does the vector search return?).
