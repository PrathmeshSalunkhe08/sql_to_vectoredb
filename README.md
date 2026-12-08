# SQL-to-VectorDB RAG

Turn SQL Server tables into a self-contained **ChromaDB** vector database so you can ask natural-language questions **without needing a SQL connection at query time**.

---

## How It Works

```text
[SQL Server (Read-Only SELECT)]
        │
        ▼  (1) Sync / Ingest: python store_tables_to_vectordb.py
[ChromaDB (./chroma_store)]
        │
        ▼  (2) Query (Zero SQL): python ask_question.py "your question"
[Hybrid Retrieval + Gemini Answer]
```

1. **Ingestion & Sync (`store_tables_to_vectordb.py`)**
   - Connects to SQL Server using **read-only `SELECT` queries** (never alters, updates, or deletes anything in SQL).
   - Preserves **table names, column meanings, and foreign-key joins** (`JoinPlanBuilder`).
   - Handles **large & wide tables** without losing context:
     - Uses **$O(1)$ keyset pagination** (`WHERE pk > last_pk`) for single-PK tables and **server streaming** for composite/no-PK tables.
     - Splits wide/long rows into **header-anchored chunks** (`row_to_chunks`) so trailing columns are never truncated by embedding token limits.
   - Stores a **schema + aggregate stats document** (`__schema__<table>`) with row counts, numeric `sum`/`avg`/`min`/`max`, and category counts.
   - **Cleans up stale vectors**: automatically deletes ChromaDB entries for rows or tables removed from SQL.

2. **Querying (`ask_question.py`) — Zero SQL Connection**
   - Connects **only to ChromaDB** (`./chroma_store`) and Gemini—deleting SQL rows or disconnecting SQL Server does not affect answers.
   - Uses `VectorRetriever` combining:
     - **Direct $O(1)$ ID lookup** (e.g., `Record_ID 500`)
     - **Exact token & number matching** (e.g., `OLATL58022274R1`, `HDFC0000123`)
     - **Fuzzy word matching** (e.g., `"Kishore Singh"` matches `"Kishoree Singh"`)
     - **Semantic vector search** + **full multi-chunk row reconstruction**
   - Automatically fails over across fallback Gemini models if the primary model returns `503 UNAVAILABLE`.

---

## Project Files

| File | Purpose |
| --- | --- |
| `rag_service.py` | **Integration SDK (`SQLVectorRAG`)**: importable Python API returning structured JSON responses. |
| `sql_to_vectordb.py` | Core engine: schema reader, join builder, chunking, keyset/streaming ingestion, stale cleanup, and `VectorRetriever`. |
| `store_tables_to_vectordb.py` | Reads SQL tables (`SELECT`-only) and syncs rows + schema stats into ChromaDB. |
| `ask_question.py` | CLI wrapper to ask natural-language questions strictly from ChromaDB + Gemini. |
| `requirements.txt` | Python dependencies (`SQLAlchemy`, `pyodbc`, `chromadb`, `python-dotenv`, `google-genai`). |
| `.env.example` | Safe configuration template to copy to `.env` when sharing or deploying. |

---

## Quick Start

### 1. Activate Virtual Environment (Python 3.13)
```powershell
cd c:\Users\PrathameshSalunkhe\Downloads\sql_to_db\sql_to_db
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
Set your values in `.env`:
- `SQL_CONNECTION_STRING` — SQL Server ODBC connection string (used only by `store_tables_to_vectordb.py`).
- `TABLES_TO_INGEST` — Comma-separated table names (leave empty to ingest all tables).
- `SENSITIVE_COLUMNS` — Columns to mask (`XXXX...`) inside ChromaDB at rest.
- `GEMINI_API_KEY` & `GEMINI_MODEL` (e.g., `gemini-3.8-flash`).

### 3. Sync SQL Data to ChromaDB
Run whenever you want to index new/updated rows or remove deleted SQL rows from ChromaDB:
```powershell
python store_tables_to_vectordb.py
```

### 4. Ask Questions (CLI)
```powershell
python ask_question.py "Give all details for Record_ID 500."
python ask_question.py "What is the Loan_Amount_Rs, EMI_Rs, and Bank_Name for Kishore Singh?"
python ask_question.py "How many total rows are indexed and what is the sum and average of Loan_Amount_Rs?"
```

### 5. Integrate Into Your App (`rag_service.py`)
```python
from rag_service import SQLVectorRAG

rag = SQLVectorRAG.from_env()
result = rag.ask("List applicants from Pune, MH with Loan_Amount_Rs above 400000.")
print(result["answer"])
print("Matched:", result["total_matched"], "Mode:", result["mode"])
```
