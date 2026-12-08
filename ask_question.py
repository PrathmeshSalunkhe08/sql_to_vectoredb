"""
ask_question.py
=================
100% Vector-DB-Only Question Answering (NO SQL connection at query time).
"""

import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

from sql_to_vectordb import VectorRetriever


_LIST_OR_ANALYTICS_RE = re.compile(
    r"\b(all|list|every|show|display|find|give me|how many|count|total|sum|average|avg|"
    r"min|max|highest|lowest|compare|breakdown|summary|above|below|greater|less|"
    r"more than|under|over|between|where|from|in)\b",
    re.IGNORECASE,
)


def load_config():
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv(".env")

    collection_name = os.getenv("CHROMA_COLLECTION", "").strip()
    persist_dir = os.getenv("CHROMA_PATH", "./chroma_store").strip()
    if not collection_name:
        raise ValueError("CHROMA_COLLECTION is missing from .env")
    if not persist_dir:
        raise ValueError("CHROMA_PATH is missing from .env")

    return {
        "collection_name": collection_name,
        "persist_dir": persist_dir,
        "top_k": int(os.getenv("TOP_K", "5")),
        "gemini_api_key": os.getenv("GEMINI_API_KEY"),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    }


def build_context_block(schema_docs: list[dict], retrieved_rows: list[dict],
                        aggregates: dict | None = None,
                        completeness: dict | None = None,
                        structured_filter_applied: bool = False) -> str:
    """Builds a grounded factual context strictly from ChromaDB records and Python stats."""
    sections = []

    if schema_docs:
        schema_lines = [f"- [{s['source_table']}] {s['summary']}" for s in schema_docs]
        sections.append("[INDEXED TABLE SCHEMAS & PRE-COMPUTED STATS (from Vector DB)]:\n" + "\n".join(schema_lines))

    if completeness:
        sections.append(
            f"[RETRIEVAL COMPLETENESS]: total_matched={completeness['total_matched']}, "
            f"total_scanned={completeness['total_scanned']}, is_complete={completeness['is_complete']}"
        )

    if aggregates:
        sections.append(f"[PYTHON-COMPUTED EXACT AGGREGATES]: {json.dumps(aggregates)}")

    if retrieved_rows:
        display_rows = retrieved_rows[:100]
        row_lines = [
            f"[Record {i} -- table='{r['source_table']}', id='{r['row_id']}', "
            f"chunks={r['chunks_merged']}, score={r['score']}] {r['text']}"
            for i, r in enumerate(display_rows, 1)
        ]
        if len(retrieved_rows) > 100:
            row_lines.append(f"... ({len(retrieved_rows) - 100} additional matched rows omitted from prompt; exact count={len(retrieved_rows)})")
        sections.append("[RETRIEVED VECTOR DB RECORDS]:\n" + "\n".join(row_lines))
    elif structured_filter_applied:
        sections.append("[RETRIEVED VECTOR DB RECORDS]: 0 matching records found for the exact filter.")
    else:
        sections.append("No matching records were found in the vector database.")

    return "\n\n".join(sections)


_DEFAULT_FALLBACK_MODELS = (
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)


def _call_gemini_with_retry(client, model_name: str, prompt: str,
                            max_retries: int = 2, backoff_seconds: int = 3):
    env_fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    candidates = []
    for m in [model_name, *env_fallbacks, *_DEFAULT_FALLBACK_MODELS]:
        if m and m not in candidates:
            candidates.append(m)

    last_err = None
    for idx, candidate in enumerate(candidates):
        attempts = max_retries if idx == 0 else 1
        for attempt in range(1, attempts + 1):
            try:
                response = client.models.generate_content(model=candidate, contents=prompt)
                if idx > 0:
                    print(f"[INFO] Used fallback Gemini model '{candidate}' due to temporary high demand.")
                return response.text, None
            except genai_errors.ServerError as e:
                last_err = e
                print(f"[WARN] Gemini '{candidate}' busy (attempt {attempt}/{attempts}): {e}")
                if attempt < attempts:
                    time.sleep(backoff_seconds * attempt)
            except genai_errors.ClientError as e:
                if idx == 0:
                    return None, f"Gemini rejected the request (check GEMINI_API_KEY / GEMINI_MODEL='{candidate}'): {e}"
                last_err = e
                break
    return None, f"Gemini unavailable across fallback models: {last_err}"


def generate_vector_filter_spec(client, model_name: str, schema_docs: list[dict], question: str) -> dict | None:
    """Extracts a structured query plan JSON from the user's question."""
    if not schema_docs:
        return None
    schema_text = "\n".join(f"- [{s['source_table']}] {s['summary']}" for s in schema_docs)
    prompt = f"""Extract a JSON query plan for searching a vector database of table records.
Return ONLY valid JSON (no markdown, no explanation) with this exact shape:
{{"table_name": null, "text_filters": [], "text_contains": [], "numeric_filters": [], "numeric_columns": [], "group_by": null, "is_structured": false}}

RULES:
- `is_structured`: true if the question asks for a list, filter, count, sum, avg, min, max, or group-by.
- `table_name`: exact table name from SCHEMA if the question targets one specific table (or if only 1 table exists), else null.
- `text_filters`: list of {{"column": "<exact_column_name>", "op": "==|!=|contains|icontains|startswith", "value": "<text>"}} for column-specific text filters.
- `text_contains`: list of general text substrings that MUST appear in the record when column is unspecified (e.g. ["Pune", "MH"]).
- `numeric_filters`: list of {{"column": "<exact_column_name>", "op": ">|<|>=|<=|==|!=", "value": <number>}} using ONLY exact column names from SCHEMA.
- `numeric_columns`: list of numeric column names from SCHEMA to compute sum/avg/min/max on (if asked).
- `group_by`: exact column name from SCHEMA if asked for a breakdown/group-by, else null.

SCHEMA:
{schema_text}

QUESTION: {question}

JSON:"""
    raw_text, err = _call_gemini_with_retry(client, model_name, prompt, max_retries=1, backoff_seconds=2)
    if err or not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE).strip()
    try:
        spec = json.loads(cleaned)
        if not isinstance(spec, dict):
            return None
        if spec.get("is_structured") or spec.get("text_filters") or spec.get("text_contains") or spec.get("numeric_filters") or spec.get("table_name"):
            return spec
    except Exception:
        return None
    return None


def generate_grounded_answer(client, model_name: str, question: str, context_block: str,
                             max_retries: int = 2, backoff_seconds: int = 3):
    """Generates a strictly grounded answer using only ChromaDB retrieved context."""
    prompt = f"""You are answering a question using ONLY the verified vector database records and Python-computed stats provided below.

RULES (very important):
1. Answer using ONLY the information in the "VERIFIED VECTOR DB DATA" section below.
2. Do NOT use any outside knowledge, assumptions, or guesses.
3. Use `[PYTHON-COMPUTED EXACT AGGREGATES]` and `[RETRIEVAL COMPLETENESS]` for all counts, sums, averages, min/max, and group-by numbers. Never invent or recalculate differently.
4. If 0 matching records were found for an exact filter, state clearly that 0 matching records were found.
5. Be direct and concise. State exact values (numbers, IDs, names, dates) exactly as given.

VERIFIED VECTOR DB DATA:
{context_block}

QUESTION: {question}

ANSWER:"""

    text_out, err = _call_gemini_with_retry(
        client, model_name, prompt, max_retries=max_retries, backoff_seconds=backoff_seconds
    )
    if err:
        print(f"[ERROR] {err}")
        return None, True
    return text_out, False


def main():
    config = load_config()

    if not config["gemini_api_key"]:
        print("[ERROR] GEMINI_API_KEY is missing from .env")
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip() or input("Ask a question about your data: ").strip()
    if not question:
        print("No question provided.")
        sys.exit(1)

    retriever = VectorRetriever(
        collection_name=config["collection_name"],
        persist_dir=config["persist_dir"],
    )
    if retriever.collection.count() == 0:
        print(f"[ERROR] Collection '{config['collection_name']}' at '{config['persist_dir']}' is empty. Run store_tables_to_vectordb.py first.")
        sys.exit(1)

    client = genai.Client(api_key=config["gemini_api_key"])
    schema_docs = retriever.get_all_schema_docs()
    is_broad = bool(_LIST_OR_ANALYTICS_RE.search(question))

    retrieved_rows = []
    aggregates = None
    completeness = None
    structured_filter_applied = False

    if is_broad:
        spec = generate_vector_filter_spec(client, config["gemini_model"], schema_docs, question)
        if spec:
            try:
                res = retriever.filter_rows(
                    text_contains=spec.get("text_contains"),
                    numeric_filters=spec.get("numeric_filters"),
                    text_filters=spec.get("text_filters"),
                    table_name=spec.get("table_name"),
                    limit=None,
                )
                structured_filter_applied = True
                retrieved_rows = res["rows"]
                completeness = {
                    "total_matched": res["total_matched"],
                    "total_scanned": res["total_scanned"],
                    "is_complete": res["is_complete"],
                }
                if spec.get("numeric_columns") or spec.get("group_by") or res["total_matched"] > 0:
                    aggregates = retriever.compute_aggregates(
                        retrieved_rows,
                        numeric_columns=spec.get("numeric_columns"),
                        group_by=spec.get("group_by"),
                    )
            except ValueError as ve:
                print(f"[ERROR] Invalid filter specification: {ve}")
                sys.exit(1)

    # Only use semantic retrieval if no structured filter was applied.
    if not structured_filter_applied:
        effective_k = max(config["top_k"], 8)
        retrieved_rows = retriever.search(question, n_results=effective_k)

    print("\n--- Retrieved from Vector DB (zero SQL connection) ---")
    print(f" [Collection] '{config['collection_name']}' @ '{config['persist_dir']}'")
    print(f" [Schema docs loaded] {len(schema_docs)}")
    print(f" [Structured filter applied] {structured_filter_applied}")
    print(f" [Matching records] {len(retrieved_rows)}")
    for r in retrieved_rows[:25]:
        print(f" - [{r['source_table']}] {r['row_id']} (score={r['score']}, chunks={r['chunks_merged']})")
    if len(retrieved_rows) > 25:
        print(f" ... and {len(retrieved_rows) - 25} more matching records")

    context_block = build_context_block(
        schema_docs, retrieved_rows,
        aggregates=aggregates,
        completeness=completeness,
        structured_filter_applied=structured_filter_applied,
    )

    answer, used_fallback = generate_grounded_answer(
        client, config["gemini_model"], question, context_block
    )

    print("\n--- Answer ---")
    if used_fallback:
        print("(Gemini was unavailable or misconfigured, so here is the retrieved Vector DB data directly:)\n")
        print(context_block)
    else:
        print(answer)


if __name__ == "__main__":
    main()
