# RAG Knowledge Assistant (Docs → Q&A with citations)

A complete, runnable portfolio project that ingests PDF/HTML/Markdown documents and answers questions **only** using retrieved sources, with **chunk-level citations**.

- Backend: **FastAPI**
- UI: **Streamlit**
- Embeddings: **sentence-transformers (local, default)**
- Vector store: **FAISS (default)** or **Postgres + pgvector (optional)**
- Retrieval: **query rewriting** + **hybrid search** (BM25 + vector), configurable
- Guardrails: refuses when sources don’t support an answer
- Feedback: 👍/👎 + optional comment, persisted to SQLite, exportable
- Eval: precision@k + citation coverage metric
- Logging: debug-level with structured context behind `.env` switch `LOGGING=on/off`

---

## Quickstart (end-to-end)

### 0) Prereqs
- Python **3.11+**
- (Optional) Postgres 14+ if you want `pgvector`

### 1) Create venv + install deps
```bash
python -m venv .venv
# mac/linux:
source .venv/bin/activate
# windows (powershell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
