"""
Automated acceptance tests for SQL Server -> ChromaDB RAG.
Runs 100% in-memory / ephemeral without touching any external SQL Server.
"""

import sys
import unittest
from decimal import Decimal
from pathlib import Path

import chromadb
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sql_to_vectordb as s
import ask_question


class TestAcceptanceSuite(unittest.TestCase):
    def _make_pipeline(self, engine, name="acc_test", sensitive=frozenset()):
        p = s.SQLToVectorDB.__new__(s.SQLToVectorDB)
        p.engine = engine
        p.schema = None
        p.schema_reader = s.SchemaReader(engine)
        p.join_builder = s.JoinPlanBuilder(engine, p.schema_reader, 2)
        p.client = chromadb.EphemeralClient()
        p.sensitive_columns = set(sensitive)
        p.collection = p.client.get_or_create_collection(name)
        return p

    def test_zero_sql_after_ingest_and_exact_id_name_fuzzy(self):
        # T-01, T-02, T-03, T-04
        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE emp (emp_id INTEGER PRIMARY KEY, name TEXT, city TEXT)"))
            conn.execute(text("INSERT INTO emp VALUES (101, 'Kishoree Singh', 'Agra'), (102, 'Kapil Chauhan', 'Delhi')"))

        p = self._make_pipeline(engine, "t01")
        p.ingest_all_tables()
        engine.dispose()
        p.engine = None  # T-01: SQL disconnected

        r = s.VectorRetriever(pipeline=p)
        self.assertEqual(r.search("employee 102", n_results=1)[0]["row_id"], "emp_102")
        self.assertEqual(r.search("Kishore Singh", n_results=1)[0]["row_id"], "emp_101")

    def test_pagination_over_450_rows_and_zero_match_filter(self):
        # T-05, T-06, T-07, T-08
        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE cust (id INTEGER PRIMARY KEY, city TEXT, amount TEXT)"))
            for i in range(1, 456):
                city = "Pune" if i <= 450 else "Mumbai"
                conn.execute(text("INSERT INTO cust VALUES (:i, :c, :a)"), {"i": i, "c": city, "a": str(1000 + i)})

        p = self._make_pipeline(engine, "t06")
        p.ingest_all_tables(batch_size=100)
        r = s.VectorRetriever(pipeline=p)

        res = r.filter_rows(text_filters=[{"column": "city", "op": "==", "value": "Pune"}], table_name="cust")
        self.assertEqual(res["total_matched"], 450)
        self.assertTrue(res["is_complete"])

        # T-05: Zero-match filter returns 0 rows
        zero = r.filter_rows(text_filters=[{"column": "city", "op": "==", "value": "Atlantis"}], table_name="cust")
        self.assertEqual(zero["total_matched"], 0)
        self.assertEqual(zero["rows"], [])

        # T-08: Invalid column/operator raises ValueError
        with self.assertRaises(ValueError):
            r.filter_rows(numeric_filters=[{"column": "nonexistent", "op": ">", "value": 10}], table_name="cust")
        with self.assertRaises(ValueError):
            r.filter_rows(numeric_filters=[{"column": "amount", "op": "INVALID", "value": 10}], table_name="cust")

    def test_high_precision_decimal_and_field_level_filter(self):
        # T-09, T-10, C-04
        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE tx (id INTEGER PRIMARY KEY, city TEXT, notes TEXT, amt TEXT)"))
            conn.execute(text("INSERT INTO tx VALUES (1, 'Pune', 'clean', '123456789012345.67'), (2, 'Delhi', 'Pune branch', '123456789012345.68')"))

        p = self._make_pipeline(engine, "t10")
        p.ingest_all_tables()
        r = s.VectorRetriever(pipeline=p)

        # C-04: City == 'Pune' must match id=1 only, NOT id=2 where 'Pune' is in notes
        city_res = r.filter_rows(text_filters=[{"column": "city", "op": "==", "value": "Pune"}], table_name="tx")
        self.assertEqual([x["row_id"] for x in city_res["rows"]], ["tx_1"])

        # T-10: Exact Decimal boundary
        dec_res = r.filter_rows(numeric_filters=[{"column": "amt", "op": ">", "value": "123456789012345.67"}], table_name="tx")
        self.assertEqual([x["row_id"] for x in dec_res["rows"]], ["tx_2"])
        agg = r.compute_aggregates(dec_res["rows"], numeric_columns=["amt"])
        self.assertEqual(agg["numeric"]["amt"]["sum"], "123456789012345.68")

    def test_composite_fk_incoming_fk_and_sensitive_pk(self):
        # T-12, T-13, T-15, T-18
        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE parent (a INTEGER, b INTEGER, label TEXT, PRIMARY KEY (a, b))"))
            conn.execute(text("CREATE TABLE child (cid INTEGER PRIMARY KEY, a INTEGER, b INTEGER, FOREIGN KEY (a, b) REFERENCES parent(a, b))"))
            conn.execute(text("CREATE TABLE sec (ssn TEXT PRIMARY KEY, val TEXT)"))
            conn.execute(text("INSERT INTO parent VALUES (1, 10, 'Right'), (1, 20, 'Wrong')"))
            conn.execute(text("INSERT INTO child VALUES (5, 1, 10)"))
            conn.execute(text("INSERT INTO sec VALUES ('999-88-7777', 'ok')"))

        p = self._make_pipeline(engine, "t12", sensitive={"ssn"})
        p.ingest_all_tables()
        r = s.VectorRetriever(pipeline=p)

        # T-12: Composite FK joins (1, 10) -> 'Right', not 'Wrong'
        c_hit = r.search("child 5", n_results=1)[0]
        self.assertIn("Right", c_hit["text"])
        self.assertNotIn("Wrong", c_hit["text"])

        # T-15: Sensitive PK never appears raw in Chroma IDs, docs, or metadata
        sec_docs = p.collection.get(where={"source_table": "sec"})
        raw_blob = str(sec_docs)
        self.assertNotIn("999-88-7777", raw_blob)

        # T-18: Delete child row and re-sync -> stale vector removed
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM child WHERE cid = 5"))
        p.ingest_table("child")
        self.assertEqual(len(p.collection.get(where={"$and": [{"doc_type": "row"}, {"source_table": "child"}]})["ids"]), 0)

        # Zero SQL imports in ask_question.py
        aq_src = Path("sql_to_db/ask_question.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("sqlalchemy", aq_src)
        self.assertNotIn("pyodbc", aq_src)


if __name__ == "__main__":
    unittest.main()
