"""
test.py
=======
Inspects the configured ChromaDB collection from .env (read-only).
"""

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv


def main():
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv(".env")

    persist_dir = os.getenv("CHROMA_PATH", "./chroma_store").strip()
    collection_name = os.getenv("CHROMA_COLLECTION", "").strip()
    if not collection_name:
        raise ValueError("CHROMA_COLLECTION is missing from .env")

    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_collection(collection_name)

    schemas = col.get(where={"doc_type": "schema"})
    rows = col.get(where={"doc_type": "row"}, include=["metadatas"])
    unique_rows = {(m or {}).get("row_id") or rid for rid, m in zip(rows.get("ids", []), rows.get("metadatas", []))}

    print(f"Collection: {collection_name} @ {persist_dir}")
    print(f"Total stored documents/chunks: {col.count()}")
    print(f"Schema documents: {len(schemas.get('ids', []))}")
    print(f"Logical rows: {len(unique_rows)}")


if __name__ == "__main__":
    main()
