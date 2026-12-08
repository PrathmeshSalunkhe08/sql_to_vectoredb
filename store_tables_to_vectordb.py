"""
store_tables_to_vectordb.py
=============================
SQL DB SYNC (read-only on SQL Server):
Reads your SQL table(s) using strictly SELECT queries, stores new/updated
rows, table schemas, aggregate stats, and joined relationships into ChromaDB,
and removes stale vectors whose SQL rows were deleted.

Once this script finishes, `ask_question.py` runs 100% against ChromaDB with
NO SQL connection at query time.

RUN
---
    python store_tables_to_vectordb.py
"""

import os
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sql_to_vectordb import SQLToVectorDB


def main():
    load_dotenv(".env")

    sql_connection_string = os.getenv("SQL_CONNECTION_STRING", "").strip()
    if not sql_connection_string:
        raise ValueError("SQL_CONNECTION_STRING is missing from .env")
    db_url = "mssql+pyodbc:///?odbc_connect=" + quote_plus(sql_connection_string)

    schema = os.getenv("SQL_SCHEMA") or None
    collection_name = os.getenv("CHROMA_COLLECTION", "default_collection")
    persist_dir = os.getenv("CHROMA_PATH", "./chroma_store")
    batch_size = int(os.getenv("BATCH_SIZE", "200"))
    max_chunk_chars = int(os.getenv("MAX_CHUNK_CHARS", "800"))

    tables_to_ingest = [t.strip() for t in os.getenv("TABLES_TO_INGEST", "").split(",") if t.strip()]
    excluded_tables = [t.strip() for t in os.getenv("EXCLUDED_TABLES", "").split(",") if t.strip()]
    sensitive_columns = {c.strip() for c in os.getenv("SENSITIVE_COLUMNS", "").split(",") if c.strip()}

    # ---- Step 1: connect ----
    pipeline = SQLToVectorDB(
        db_url=db_url,
        collection_name=collection_name,
        persist_dir=persist_dir,
        max_join_depth=2,          # follows foreign keys 2 tables deep (tune if needed)
        sensitive_columns=sensitive_columns,
        schema=schema,
    )
    print(f"[OK] Connected. Storing into collection '{collection_name}' at '{persist_dir}'.")

    # ---- Step 2: store the table(s) ----
    if tables_to_ingest:
        for table in tables_to_ingest:
            pipeline.ingest_table(table, batch_size=batch_size, max_chunk_chars=max_chunk_chars)
    else:
        # No specific tables listed -> store EVERY table in the schema
        pipeline.ingest_all_tables(
            batch_size=batch_size,
            exclude=excluded_tables,
            max_chunk_chars=max_chunk_chars,
        )

    print("\n[DONE] Your table data is now stored in the vector DB, "
          "with relationships/joins preserved and sensitive columns masked.")


if __name__ == "__main__":
    main()