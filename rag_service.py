"""
rag_service.py
==============
Clean, importable integration API for SQL-to-VectorDB RAG.

Usage in your app (FastAPI, Flask, CLI, etc.):
    from rag_service import SQLVectorRAG

    rag = SQLVectorRAG.from_env()
    result = rag.ask("What is the Loan_Amount_Rs for Record_ID 500?")
    print(result["answer"])
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from ask_question import (
    _LIST_OR_ANALYTICS_RE,
    build_context_block,
    generate_grounded_answer,
    generate_vector_filter_spec,
)
from sql_to_vectordb import VectorRetriever


class SQLVectorRAG:
    """Thread-safe, zero-SQL query service backed by ChromaDB and Gemini."""

    def __init__(
        self,
        collection_name: str,
        persist_dir: str = "./chroma_store",
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-3.8-flash",
        top_k: int = 5,
    ):
        if not collection_name:
            raise ValueError("collection_name is required.")
        if not gemini_api_key:
            raise ValueError("gemini_api_key is required.")

        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self.gemini_model = gemini_model
        self.top_k = top_k

        self.retriever = VectorRetriever(
            collection_name=collection_name,
            persist_dir=persist_dir,
        )
        self.client = genai.Client(api_key=gemini_api_key)

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "SQLVectorRAG":
        """Loads configuration from `.env` (or project-root `.env` by default)."""
        target = Path(env_path) if env_path else Path(__file__).resolve().parent / ".env"
        if target.exists():
            load_dotenv(target)
        else:
            load_dotenv(".env")

        return cls(
            collection_name=os.getenv("CHROMA_COLLECTION", "").strip(),
            persist_dir=os.getenv("CHROMA_PATH", "./chroma_store").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            top_k=int(os.getenv("TOP_K", "5")),
        )

    def ask(self, question: str) -> dict:
        """Answers a natural-language question strictly from ChromaDB."""
        q = (question or "").strip()
        if not q:
            raise ValueError("Question cannot be empty.")
        if self.retriever.collection.count() == 0:
            raise RuntimeError(
                f"Collection '{self.collection_name}' at '{self.persist_dir}' is empty. "
                "Run store_tables_to_vectordb.py first."
            )

        schema_docs = self.retriever.get_all_schema_docs()
        is_broad = bool(_LIST_OR_ANALYTICS_RE.search(q))

        retrieved_rows = []
        aggregates = None
        completeness = None
        structured_filter_applied = False

        if is_broad:
            spec = generate_vector_filter_spec(self.client, self.gemini_model, schema_docs, q)
            if spec:
                res = self.retriever.filter_rows(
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
                    aggregates = self.retriever.compute_aggregates(
                        retrieved_rows,
                        numeric_columns=spec.get("numeric_columns"),
                        group_by=spec.get("group_by"),
                    )

        if not structured_filter_applied:
            effective_k = max(self.top_k, 8)
            retrieved_rows = self.retriever.search(q, n_results=effective_k)

        context_block = build_context_block(
            schema_docs,
            retrieved_rows,
            aggregates=aggregates,
            completeness=completeness,
            structured_filter_applied=structured_filter_applied,
        )
        answer, used_fallback = generate_grounded_answer(
            self.client, self.gemini_model, q, context_block
        )

        return {
            "question": q,
            "answer": context_block if used_fallback else answer,
            "mode": "structured_filter" if structured_filter_applied else "semantic_search",
            "total_matched": completeness["total_matched"] if completeness else len(retrieved_rows),
            "is_complete": completeness["is_complete"] if completeness else False,
            "aggregates": aggregates,
            "records": retrieved_rows,
            "used_fallback": used_fallback,
        }
