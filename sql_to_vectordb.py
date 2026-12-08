"""
sql_to_vectordb.py  (v2 -- handles complex multi-table schemas)
================================================================
Converts data from ANY SQL database (SQLite / MySQL / PostgreSQL / SQL
Server via SQLAlchemy) into a ChromaDB vector store WITHOUT losing
relational context -- even across complex, multi-table schemas.

WHAT THIS VERSION HANDLES
--------------------------
  1. MULTI-LEVEL JOINS: e.g. employees -> departments -> companies.
     Controlled by `max_join_depth` (default 2 hops). Not just the
     immediate foreign key -- it follows the chain.
  2. SELF-REFERENCING TABLES: e.g. employees.manager_id -> employees.emp_id
     (an employee's manager is another employee). Handled via SQL table
     aliasing so there's no column-name collision.
  3. MULTIPLE FKs TO THE SAME TABLE / JUNCTION (many-to-many) TABLES:
     e.g. employee_projects(emp_id, project_id) linking employees <-> projects.
     Every foreign key on a table is joined, not just the first one.
  4. COMPOSITE PRIMARY KEYS: tables with more than one PK column (common in
     junction tables) are supported -- the vector DB id combines all of them.
  5. LARGE TABLES: rows are fetched and embedded in PAGINATED BATCHES
     (ordered by primary key) instead of loading an entire table into
     memory at once.
  6. WHOLE-DATABASE INGESTION: `ingest_all_tables()` auto-discovers every
     table in the database and ingests all of them in one call.
  7. TABLES WITH NO PRIMARY KEY: falls back to a row hash as a synthetic id
     (with a warning), so ingestion doesn't crash on legacy tables.

INSTALL
-------
    pip install sqlalchemy chromadb --break-system-packages
    # For SQL Server / SSMS specifically, also:
    pip install pyodbc --break-system-packages

USAGE
-----
    Edit the CONFIG section at the bottom and run:
        python sql_to_vectordb.py
"""

import hashlib
import hmac
import json
import os
import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from urllib.parse import quote_plus

import chromadb
from sqlalchemy import create_engine, inspect, MetaData, Table, select, and_, Date, DateTime


# ----------------------------------------------------------------------
# 1. SCHEMA INTROSPECTION
# ----------------------------------------------------------------------
class SchemaReader:
    """Reads table structure so the pipeline auto-adapts to ANY table
    without hardcoding column names."""

    def __init__(self, engine, schema: str = None):
        self.engine = engine
        self.inspector = inspect(engine)
        self.schema = schema  # e.g. "dbo" for SQL Server -- None lets the DB use its default

    def get_all_table_names(self) -> list:
        return self.inspector.get_table_names(schema=self.schema)

    def get_table_info(self, table_name: str) -> dict:
        columns = self.inspector.get_columns(table_name, schema=self.schema)
        pk_constraint = self.inspector.get_pk_constraint(table_name, schema=self.schema)
        fks = self.inspector.get_foreign_keys(table_name, schema=self.schema)

        pk_cols = pk_constraint.get("constrained_columns") or []

        return {
            "columns": [c["name"] for c in columns],
            "column_types": {c["name"]: str(c["type"]) for c in columns},
            "primary_key": pk_cols,  # list -- supports composite keys; may be empty
            "foreign_keys": [
                {
                    "constrained_columns": list(fk["constrained_columns"]),
                    "referred_table": fk["referred_table"],
                    "referred_columns": list(fk["referred_columns"]),
                    "fk_column": fk["constrained_columns"][0],
                    "ref_table": fk["referred_table"],
                    "ref_column": fk["referred_columns"][0],
                }
                for fk in fks
                if fk.get("constrained_columns")
                and fk.get("referred_columns")
                and len(fk["constrained_columns"]) == len(fk["referred_columns"])
            ],
        }

    def get_incoming_foreign_keys(self, target_table: str) -> list[dict]:
        """Discovers child tables whose foreign keys reference `target_table`."""
        incoming = []
        for tbl in self.get_all_table_names():
            if tbl == target_table:
                continue
            for fk in self.get_table_info(tbl)["foreign_keys"]:
                if fk["referred_table"] == target_table:
                    incoming.append({
                        "child_table": tbl,
                        "child_columns": fk["constrained_columns"],
                        "parent_columns": fk["referred_columns"],
                    })
        return incoming

    def _get_categorical_samples(self, table_name: str, sensitive_columns: set,
                                 max_distinct: int = 8, scan_limit: int = 1000) -> dict:
        """Bounded read-only lookup of low-cardinality non-sensitive values
        (e.g. Gender='M') from at most `scan_limit` rows so large tables never
        trigger full table scans."""
        table = Table(table_name, MetaData(), autoload_with=self.engine, schema=self.schema)
        samples = {}
        with self.engine.connect() as conn:
            for col in table.columns:
                name = col.name
                if name in sensitive_columns or name.lower() == "id" or name.lower().endswith("_id"):
                    continue
                type_str = str(col.type).upper()
                if not any(tok in type_str for tok in ("CHAR", "TEXT", "STR", "BOOL")):
                    continue
                try:
                    sample_subq = select(col).where(col.is_not(None)).limit(scan_limit).subquery()
                    stmt = select(sample_subq.c[name]).distinct().limit(max_distinct + 1)
                    vals = [r[0] for r in conn.execute(stmt)]
                except Exception:
                    continue
                if 0 < len(vals) <= max_distinct:
                    cleaned = [str(v).strip() for v in vals if str(v).strip() and len(str(v)) <= 60]
                    if cleaned:
                        samples[name] = cleaned
        return samples

    def get_schema_summary(self, table_names: list[str] | None = None,
                           sample_values: bool = False,
                           sensitive_columns: set = frozenset()) -> str:
        """Builds a concise, exact schema description for LLM SQL grounding."""
        names = table_names if table_names else self.get_all_table_names()
        lines = []
        for t in names:
            info = self.get_table_info(t)
            cols_desc = ", ".join(
                f"{col} ({info['column_types'].get(col, 'UNKNOWN')})"
                for col in info["columns"]
            )
            pk_desc = ", ".join(info["primary_key"]) if info["primary_key"] else "none"
            fk_desc = "; ".join(
                f"{fk['fk_column']} -> {fk['ref_table']}.{fk['ref_column']}"
                for fk in info["foreign_keys"]
            ) or "none"
            prefix = f"{self.schema}.{t}" if self.schema else t
            line = f"Table {prefix}: columns=[{cols_desc}]; primary_key=[{pk_desc}]; foreign_keys=[{fk_desc}]"
            if sample_values:
                samples = self._get_categorical_samples(t, set(sensitive_columns))
                if samples:
                    line += f"; sample_values={json.dumps(samples)}"
            lines.append(line)
        return "\n".join(lines)


# ----------------------------------------------------------------------
# 2. VALUE / TEXT HELPERS
# ----------------------------------------------------------------------
def humanize_column(col_name: str) -> str:
    return col_name.replace("_", " ").title()


def stringify_value(value):
    if value is None:
        return "unknown"
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def mask_value(column_name: str, value, sensitive_columns: set) -> str:
    """
    Banking-grade PII masking for the TEXT that gets embedded. The full,
    unmasked value is still kept in metadata (see note in ingest_table) so
    an authorized live SQL re-fetch can retrieve it -- but it never sits in
    the vector index as plain, searchable text.

    e.g. account_number '409812345678' -> 'XXXXXXXX5678'
    """
    if column_name not in sensitive_columns or value is None:
        return stringify_value(value)
    s = str(value)
    if len(s) <= 4:
        return "X" * len(s)
    return "X" * (len(s) - 4) + s[-4:]


_RESERVED_META_KEYS = {"source_table", "pk_columns", "lookup_columns", "doc_type", "row_id", "chunk_index"}
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "which",
    "who", "whom", "whose", "where", "when", "how", "many", "much", "all",
    "are", "was", "were", "have", "has", "had", "does", "did", "can", "could",
    "show", "list", "give", "find", "tell", "about", "record", "records",
    "table", "data", "sql", "row", "rows", "details", "info", "information",
}


def _select_lookup_columns(base_table, row: dict, sensitive_columns: set, max_cols: int = 6) -> list[str]:
    """Picks deterministic, non-sensitive base-table columns to identify a row
    when the SQL table has no formal PRIMARY KEY constraint."""
    candidates = []
    for col in base_table.columns:
        name = col.name
        if name in sensitive_columns:
            continue
        val = row.get(name)
        if val is None or isinstance(val, (bytes, bytearray, dict, list)):
            continue
        is_id_like = name.lower() == "id" or name.lower().endswith("_id")
        is_float = isinstance(val, float)
        # Prioritize ID-like columns first, then exact non-float scalars, then floats.
        priority = (0 if is_id_like else 1, 1 if is_float else 0, name)
        candidates.append((priority, name))
    candidates.sort(key=lambda item: item[0])
    return [name for _, name in candidates[:max_cols]]


def _coerce_sql_value(sa_col, raw_value):
    """Converts stringified Chroma metadata back to native SQL filter types."""
    if raw_value is None or not isinstance(raw_value, str):
        return raw_value
    col_type = sa_col.type
    try:
        if isinstance(col_type, DateTime):
            return datetime.fromisoformat(raw_value)
        if isinstance(col_type, Date):
            return date.fromisoformat(raw_value[:10])
    except ValueError:
        return raw_value
    return raw_value


def _build_row_header_and_parts(
    table_name: str,
    row: dict,
    pk_cols: list,
    col_source: dict,
    col_original_name: dict = None,
    sensitive_columns: set = frozenset(),
) -> tuple[str, str, list[str]]:
    """Shared formatter producing `(base_header, anchor_header, field_parts)`."""
    col_original_name = col_original_name or {}
    if pk_cols:
        pk_repr = ", ".join(
            f"{c}={mask_value(col_original_name.get(c, c), row.get(c), sensitive_columns)}"
            for c in pk_cols
        )
    else:
        id_col = next((c for c in row if c.lower() == "id" or c.lower().endswith("_id")), None)
        if id_col:
            pk_repr = f"{id_col}={mask_value(col_original_name.get(id_col, id_col), row.get(id_col), sensitive_columns)}"
        else:
            pk_repr = "no primary key"
    base_header = f"Record from '{table_name}' table ({pk_repr})"

    # Pick up to 2 short non-sensitive entity labels (e.g. Name, Title, Code)
    # to repeat on every chunk when wide/long rows are split.
    anchors = [pk_repr] if pk_repr != "no primary key" else []
    for col, val in row.items():
        if len(anchors) >= 3:
            break
        if col in pk_cols or col in col_source or val is None:
            continue
        orig = col_original_name.get(col, col)
        if orig in sensitive_columns:
            continue
        low = orig.lower()
        if any(k in low for k in ("name", "title", "code", "application_id", "type", "status")):
            s_val = str(stringify_value(val)).strip()
            if s_val and len(s_val) <= 60:
                anchors.append(f"{humanize_column(col)}={s_val}")
    anchor_header = f"Record from '{table_name}' table ({'; '.join(anchors) or pk_repr})"

    parts = []
    for col, val in row.items():
        if col in pk_cols:
            continue
        if val is None or (isinstance(val, str) and not val.strip()):
            continue  # omit NULL/blank fields so embeddings focus on real data
        original_col = col_original_name.get(col, col)
        label = humanize_column(original_col if col in col_source else col)
        note = f" ({col_source[col]})" if col in col_source else ""
        parts.append(f"{label}{note} is {mask_value(original_col, val, sensitive_columns)}")

    return base_header, anchor_header, parts


def row_to_text(table_name: str, row: dict, pk_cols: list, col_source: dict,
                 col_original_name: dict = None, sensitive_columns: set = frozenset()) -> str:
    """
    Turns one (already denormalized, possibly multi-hop-joined) row into a
    self-describing sentence, labeling any column that came from a joined
    table so the relationship context is explicit.
    """
    base_header, _, parts = _build_row_header_and_parts(
        table_name, row, pk_cols, col_source, col_original_name, sensitive_columns
    )
    if not parts:
        return base_header + "."
    return base_header + ": " + ", ".join(parts) + "."


def _split_long_part(part: str, max_body_chars: int) -> list[str]:
    """Splits an oversized field text cleanly at word boundaries."""
    if len(part) <= max_body_chars:
        return [part]
    prefix, sep, value = part.partition(" is ")
    label_prefix = f"{prefix} (cont.) is " if sep else ""
    chunks = []
    remaining = part
    while len(remaining) > max_body_chars:
        cut = remaining.rfind(" ", 0, max_body_chars)
        if cut <= len(label_prefix) + 10:
            cut = max_body_chars
        chunks.append(remaining[:cut].rstrip())
        remaining = label_prefix + remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def row_to_chunks(
    table_name: str,
    row: dict,
    pk_cols: list,
    col_source: dict,
    col_original_name: dict = None,
    sensitive_columns: set = frozenset(),
    max_chunk_chars: int = 800,
) -> list[str]:
    """Splits wide/long rows into header-anchored chunks so embedding models
    never silently truncate trailing columns or long text fields."""
    base_header, anchor_header, parts = _build_row_header_and_parts(
        table_name, row, pk_cols, col_source, col_original_name, sensitive_columns
    )
    if not parts:
        return [base_header + "."]
    full_text = f"{base_header}: {', '.join(parts)}."
    if len(full_text) <= max_chunk_chars:
        return [full_text]

    budget = max(120, max_chunk_chars - len(anchor_header) - 20)
    expanded_parts = []
    for p in parts:
        expanded_parts.extend(_split_long_part(p, budget))

    groups = []
    current = []
    cur_len = 0
    for p in expanded_parts:
        add_len = len(p) + (2 if current else 0)
        if current and cur_len + add_len > budget:
            groups.append(", ".join(current))
            current = [p]
            cur_len = len(p)
        else:
            current.append(p)
            cur_len += add_len
    if current:
        groups.append(", ".join(current))

    total_parts = len(groups)
    return [
        f"{anchor_header} [part {idx}/{total_parts}]: {body}."
        for idx, body in enumerate(groups, 1)
    ]


def make_row_id(table_name: str, row: dict, pk_cols: list,
                sensitive_columns: set = frozenset(), hmac_key: bytes | None = None) -> str:
    """Builds a stable unique id. Uses keyed HMAC-SHA256 if any PK column is
    sensitive or if the table has no primary key, so raw PII never enters IDs."""
    key = hmac_key or os.getenv("VECTOR_ID_SECRET", "default-local-vector-key").encode("utf-8")
    if pk_cols:
        if any(c in sensitive_columns for c in pk_cols):
            payload = json.dumps({c: stringify_value(row.get(c)) for c in pk_cols}, sort_keys=True).encode("utf-8")
            digest = hmac.new(key, payload, hashlib.sha256).hexdigest()[:24]
            return f"{table_name}_sec_{digest}"
        key_part = "_".join(str(row.get(c)) for c in pk_cols)
        return f"{table_name}_{key_part}"
    payload = json.dumps({k: stringify_value(v) for k, v in row.items()}, default=str, sort_keys=True).encode("utf-8")
    digest = hmac.new(key, payload, hashlib.sha256).hexdigest()[:24]
    return f"{table_name}_nopk_{digest}"


# ----------------------------------------------------------------------
# 3. MULTI-LEVEL JOIN BUILDER
# ----------------------------------------------------------------------
class JoinPlanBuilder:
    """
    Builds a SQLAlchemy join chain starting from a base table, following
    foreign keys outward up to `max_join_depth` hops. Handles:
      - self-referencing FKs (via table aliasing)
      - multiple tables being reached (via unique aliases per hop)
      - junction / many-to-many tables (every FK on a table is followed)
    """

    def __init__(self, engine, schema_reader: SchemaReader, max_join_depth: int = 2,
                 max_joined_tables: int = 25):
        self.engine = engine
        self.schema_reader = schema_reader
        self.metadata = MetaData()
        self.max_join_depth = max_join_depth
        self.max_joined_tables = max_joined_tables  # safety cap for dense schemas

    def get_base_table(self, table_name: str) -> Table:
        """Returns the exact Table instance registered in self.metadata so
        WHERE / ORDER BY clauses never create duplicate FROM table references."""
        return Table(table_name, self.metadata, autoload_with=self.engine,
                     schema=self.schema_reader.schema)

    def build(self, base_table_name: str):
        schema = self.schema_reader.schema
        base_table = self.get_base_table(base_table_name)
        base_info = self.schema_reader.get_table_info(base_table_name)

        join_clause = base_table
        select_cols = list(base_table.columns)
        col_source = {}          # selected column label -> human-readable provenance note
        col_original_name = {c.name: c.name for c in base_table.columns}  # label -> real column name
        joined_table_count = 0

        # frontier items: (sqlalchemy table-or-alias object, real table name, depth)
        frontier = [(base_table, base_table_name, 0)]
        visited_edges = set()
        alias_seq = 0

        while frontier and joined_table_count < self.max_joined_tables:
            current_obj, current_name, depth = frontier.pop(0)
            if depth >= self.max_join_depth:
                continue

            info = self.schema_reader.get_table_info(current_name)
            for fk in info["foreign_keys"]:
                if joined_table_count >= self.max_joined_tables:
                    break
                fk_cols = fk["constrained_columns"]
                ref_cols = fk["referred_columns"]
                ref_name = fk["referred_table"]
                edge_key = (current_name, tuple(fk_cols), ref_name, tuple(ref_cols))
                if edge_key in visited_edges:
                    continue
                visited_edges.add(edge_key)

                alias_seq += 1
                alias_label = f"{ref_name}_{alias_seq}"
                ref_obj = Table(ref_name, self.metadata, autoload_with=self.engine,
                                 schema=schema).alias(alias_label)

                on_clause = and_(*[
                    current_obj.c[fk_c] == ref_obj.c[ref_c]
                    for fk_c, ref_c in zip(fk_cols, ref_cols)
                ])
                join_clause = join_clause.join(ref_obj, on_clause, isouter=True)
                joined_table_count += 1

                is_self_ref = (ref_name == current_name)
                ref_col_set = set(ref_cols)
                for c in ref_obj.columns:
                    if c.name in ref_col_set:
                        continue  # skip the join key(s) -- redundant with fk_cols
                    col_label = f"{alias_label}_{c.name}"
                    select_cols.append(c.label(col_label))
                    col_original_name[col_label] = c.name
                    if is_self_ref:
                        col_source[col_label] = (f"from '{ref_name}' table, self-referenced "
                                                  f"via '{','.join(fk_cols)}'")
                    else:
                        col_source[col_label] = f"from '{ref_name}' table"

                frontier.append((ref_obj, ref_name, depth + 1))

        stmt = select(*select_cols).select_from(join_clause)
        return stmt, base_info, col_source, col_original_name


# ----------------------------------------------------------------------
# 4. VECTOR DB INGESTION (ChromaDB) -- paginated / batched
# ----------------------------------------------------------------------
class SQLToVectorDB:
    def __init__(self, db_url: str | None = None, collection_name: str = "default_collection",
                 persist_dir: str = "./chroma_store",
                 embedding_fn=None, max_join_depth: int = 2,
                 sensitive_columns: set = frozenset(), schema: str = None):
        """
        db_url: SQLAlchemy connection URL for ingestion/sync. Pass None when
        reading strictly from the vector DB at query time (no SQL connection).
        sensitive_columns: column names masked in the vector DB at rest.
        """
        self.engine = create_engine(db_url) if db_url else None
        self.schema = schema
        self.schema_reader = SchemaReader(self.engine, schema=schema) if self.engine else None
        self.join_builder = JoinPlanBuilder(self.engine, self.schema_reader, max_join_depth) if self.engine else None
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.sensitive_columns = set(sensitive_columns)

        kwargs = {"name": collection_name}
        if embedding_fn is not None:
            kwargs["embedding_function"] = embedding_fn
        self.collection = self.client.get_or_create_collection(**kwargs)

    def _require_sql(self):
        if self.engine is None or self.schema_reader is None or self.join_builder is None:
            raise RuntimeError("A SQL connection (db_url) is required for ingestion/sync.")

    def ingest_table_schema(self, table_name: str, row_count: int, stats_summary: dict | None = None):
        """Stores a table-level schema + aggregate summary document so offline
        vector-only queries keep table structure, column meanings, and counts."""
        self._require_sql()
        summary = self.schema_reader.get_schema_summary(
            [table_name],
            sample_values=True,
            sensitive_columns=self.sensitive_columns,
        )
        doc_parts = [summary, f"Total indexed rows: {row_count}."]
        if stats_summary:
            if stats_summary.get("numeric"):
                doc_parts.append(f"Numeric stats: {json.dumps(stats_summary['numeric'])}.")
            if stats_summary.get("categories"):
                doc_parts.append(f"Category counts: {json.dumps(stats_summary['categories'])}.")
        doc_text = " ".join(doc_parts)
        info = self.schema_reader.get_table_info(table_name)
        schema_id = f"__schema__{table_name}"
        self.collection.upsert(
            ids=[schema_id],
            documents=[doc_text],
            metadatas=[{
                "doc_type": "schema",
                "source_table": table_name,
                "pk_columns": json.dumps(info["primary_key"]),
                "row_count": row_count,
            }],
        )
        return schema_id

    @staticmethod
    def _update_stats_accumulator(acc: dict, row: dict, pk_cols: list,
                                  col_original_name: dict, sensitive_columns: set):
        """Accumulates exact numeric and low-cardinality category stats during ingestion."""
        num_stats = acc.setdefault("numeric", {})
        cat_counts = acc.setdefault("categories", {})
        cat_overflow = acc.setdefault("_overflow", set())

        for col, val in row.items():
            if val is None or col in pk_cols:
                continue
            orig = col_original_name.get(col, col)
            if orig in sensitive_columns or orig.lower() == "id" or orig.lower().endswith("_id"):
                continue

            if isinstance(val, (int, float, Decimal)) and not isinstance(val, bool):
                dval = val if isinstance(val, Decimal) else Decimal(str(val))
                st = num_stats.setdefault(col, {"count": 0, "sum": Decimal("0"), "min": dval, "max": dval})
                st["count"] += 1
                st["sum"] += dval
                st["min"] = min(st["min"], dval)
                st["max"] = max(st["max"], dval)
            elif isinstance(val, str) and col not in cat_overflow:
                sval = val.strip()
                if not sval or len(sval) > 60:
                    continue
                counts = cat_counts.setdefault(col, Counter())
                counts[sval] += 1
                if len(counts) > 25:
                    cat_overflow.add(col)
                    cat_counts.pop(col, None)

    @staticmethod
    def _finalize_stats(acc: dict) -> dict:
        numeric_out = {}
        for col, st in acc.get("numeric", {}).items():
            cnt = st["count"]
            avg_val = (st["sum"] / Decimal(cnt)) if cnt else Decimal("0")
            numeric_out[col] = {
                "count": cnt,
                "sum": str(st["sum"]),
                "avg": str(avg_val.quantize(Decimal("0.0001"))) if cnt else "0",
                "min": str(st["min"]),
                "max": str(st["max"]),
            }
        cat_out = {col: dict(counter) for col, counter in acc.get("categories", {}).items()}
        overflow = sorted(acc.get("_overflow", set()))
        return {
            "numeric": numeric_out,
            "categories": cat_out,
            "incomplete_categories": overflow,
        }

    def _delete_stale_table_ids(self, table_name: str, seen_ids: set[str]) -> int:
        """Removes ChromaDB documents for rows/chunks deleted or resized in SQL."""
        existing = self.collection.get(where={"source_table": table_name}, include=[])
        stale_ids = [doc_id for doc_id in existing.get("ids", []) if doc_id not in seen_ids]
        for i in range(0, len(stale_ids), 500):
            self.collection.delete(ids=stale_ids[i:i + 500])
        return len(stale_ids)

    def _build_row_metadata(self, table_name: str, base_table, row: dict, pk_cols: list,
                            col_original_name: dict, base_id: str, chunk_index: int) -> dict:
        """Builds lean, PII-safe metadata for ChromaDB containing only the
        identifier keys needed for live SQL re-fetch plus compact scalar filters."""
        lookup_cols = [] if pk_cols else _select_lookup_columns(base_table, row, self.sensitive_columns)
        key_cols = set(pk_cols) | set(lookup_cols)
        metadata = {
            "doc_type": "row",
            "row_id": base_id,
            "chunk_index": chunk_index,
            "source_table": table_name,
            "pk_columns": json.dumps(pk_cols),
        }
        if not pk_cols:
            metadata["lookup_columns"] = json.dumps(lookup_cols)

        for col, val in row.items():
            original_col = col_original_name.get(col, col)
            if original_col in self.sensitive_columns:
                if col in key_cols:
                    metadata[col] = mask_value(original_col, val, self.sensitive_columns)
                continue
            safe_val = stringify_value(val)
            scalar = safe_val if isinstance(safe_val, (str, int, float, bool)) else json.dumps(safe_val, default=str)
            # Keep key columns unconditionally; skip oversized text blobs from metadata to keep Chroma lean at scale.
            if col in key_cols or len(str(scalar)) <= 250:
                metadata[col] = scalar
        return metadata

    def _iter_table_batches(self, stmt, base_table, pk_cols: list, batch_size: int, resume_after_pk=None):
        """Yields row batches efficiently for large tables:
        - Single-column PK: O(1) keyset cursor pagination (no OFFSET scan slowdown).
        - Composite/No PK: single-pass server streaming via stream_results=True."""
        if len(pk_cols) == 1:
            pk_col_name = pk_cols[0]
            pk_col_obj = base_table.c[pk_col_name]
            ordered_stmt = stmt.order_by(pk_col_obj.asc())
            last_pk = resume_after_pk
            while True:
                page_stmt = ordered_stmt if last_pk is None else ordered_stmt.where(pk_col_obj > last_pk)
                page_stmt = page_stmt.limit(batch_size)
                with self.engine.connect() as conn:
                    rows = [dict(r._mapping) for r in conn.execute(page_stmt)]
                if not rows:
                    break
                last_pk = rows[-1][pk_col_name]
                yield rows
            return

        order_cols = [base_table.c[c] for c in pk_cols] if pk_cols else [list(base_table.columns)[0]]
        ordered_stmt = stmt.order_by(*order_cols)
        with self.engine.connect() as conn:
            result = conn.execution_options(stream_results=True).execute(ordered_stmt)
            while True:
                batch = result.fetchmany(batch_size)
                if not batch:
                    break
                yield [dict(r._mapping) for r in batch]

    def ingest_table(self, table_name: str, batch_size: int = 200,
                     max_chunk_chars: int = 800, resume_after_pk=None):
        self._require_sql()
        stmt, base_info, col_source, col_original_name = self.join_builder.build(table_name)
        pk_cols = base_info["primary_key"]
        base_table = self.join_builder.get_base_table(table_name)

        total_rows = 0
        total_chunks = 0
        seen_ids = set()
        seen_base_pks = set()
        stats_acc = {}
        progress_step = max(batch_size * 5, 1000)
        next_progress = progress_step

        for rows in self._iter_table_batches(stmt, base_table, pk_cols, batch_size, resume_after_pk):
            ids, documents, metadatas = [], [], []
            for row in rows:
                base_id = make_row_id(table_name, row, pk_cols, self.sensitive_columns)
                if base_id not in seen_base_pks:
                    seen_base_pks.add(base_id)
                    total_rows += 1
                    self._update_stats_accumulator(
                        stats_acc, row, pk_cols, col_original_name, self.sensitive_columns
                    )
                chunks = row_to_chunks(
                    table_name, row, pk_cols, col_source,
                    col_original_name, self.sensitive_columns,
                    max_chunk_chars=max_chunk_chars,
                )
                for chunk_idx, doc_text in enumerate(chunks):
                    chunk_id = base_id if chunk_idx == 0 else f"{base_id}__chunk_{chunk_idx}"
                    seen_ids.add(chunk_id)
                    metadata = self._build_row_metadata(
                        table_name, base_table, row, pk_cols, col_original_name, base_id, chunk_idx
                    )
                    ids.append(chunk_id)
                    documents.append(doc_text)
                    metadatas.append(metadata)
                    if len(ids) >= batch_size:
                        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
                        total_chunks += len(ids)
                        ids, documents, metadatas = [], [], []

            if ids:
                self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
                total_chunks += len(ids)

            if total_rows >= next_progress:
                print(f"[PROGRESS] '{table_name}': {total_rows} rows ({total_chunks} chunks) indexed...")
                next_progress += progress_step

        removed = 0
        if resume_after_pk is None:
            stats_summary = self._finalize_stats(stats_acc)
            schema_id = self.ingest_table_schema(table_name, total_rows, stats_summary=stats_summary)
            seen_ids.add(schema_id)
            removed = self._delete_stale_table_ids(table_name, seen_ids)

        pk_note = f"PK: {pk_cols}" if pk_cols else "NO PRIMARY KEY FOUND -- used lookup columns + content hash"
        sync_note = f", removed {removed} stale vector(s)" if removed else ""
        print(f"[OK] Ingested {total_rows} rows ({total_chunks} chunks) from '{table_name}' ({pk_note}{sync_note}).")

    def ingest_all_tables(self, batch_size: int = 200, exclude: list | None = None,
                          max_chunk_chars: int = 800):
        """Auto-discovers every table in the database, ingests all of them,
        and cleans up vectors for any tables that were dropped or excluded."""
        self._require_sql()
        exclude = set(exclude or [])
        tables = [t for t in self.schema_reader.get_all_table_names() if t not in exclude]
        print(f"Found {len(tables)} tables: {tables}")
        for t in tables:
            self.ingest_table(t, batch_size=batch_size, max_chunk_chars=max_chunk_chars)

        active_tables = set(tables)
        existing_schemas = self.collection.get(where={"doc_type": "schema"}, include=["metadatas"])
        for meta in existing_schemas.get("metadatas", []):
            old_table = meta.get("source_table") if meta else None
            if old_table and old_table not in active_tables:
                self.collection.delete(where={"source_table": old_table})
                print(f"[SYNC] Removed vectors for dropped/excluded table '{old_table}'.")

    def query(self, query_text: str, n_results: int = 5, where: dict | None = None):
        total_docs = self.collection.count()
        if total_docs == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        safe_n = max(1, min(n_results, total_docs))
        return self.collection.query(query_texts=[query_text], n_results=safe_n, where=where)


# ----------------------------------------------------------------------
# 4b. VECTOR-ONLY RETRIEVAL (zero SQL connection at query time)
# ----------------------------------------------------------------------
class VectorRetriever:
    """
    Answers queries strictly from ChromaDB with ZERO SQL connection at query
    time (so deleting SQL rows or disconnecting/dropping SQL does not break QA).

    Combines:
      1. Semantic vector similarity search
      2. Exact ID/number/substring matching
      3. Fuzzy word matching (catches typos like 'Kishore Singh' -> 'Kishoree Singh')
      4. Full multi-chunk row reconstruction + pre-computed table schema/stats
    """

    def __init__(self, collection_name: str = "default_collection",
                 persist_dir: str = "./chroma_store",
                 embedding_fn=None, pipeline: "SQLToVectorDB | None" = None):
        if pipeline is not None:
            self.collection = pipeline.collection
        else:
            client = chromadb.PersistentClient(path=persist_dir)
            kwargs = {"name": collection_name}
            if embedding_fn is not None:
                kwargs["embedding_function"] = embedding_fn
            self.collection = client.get_or_create_collection(**kwargs)

    @staticmethod
    def _extract_tokens(query_text: str) -> tuple[list[str], list[str]]:
        """Returns `(exact_tokens, prefix_tokens)` for hybrid + fuzzy lookup."""
        tokens = []
        for quoted in re.findall(r"['\"]([^'\"]{2,})['\"]", query_text):
            tokens.append(quoted.strip())
        for word in re.findall(r"[A-Za-z0-9_./-]+", query_text):
            cleaned = word.strip(".,?!:;()[]{}")
            if not cleaned or cleaned.lower() in _STOPWORDS:
                continue
            if any(ch.isdigit() for ch in cleaned) or len(cleaned) >= 2:
                tokens.append(cleaned)

        seen = set()
        unique = []
        for tok in sorted(tokens, key=lambda t: (0 if any(c.isdigit() for c in t) else 1, -len(t))):
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                unique.append(tok)

        prefixes = []
        for tok in unique:
            if tok.isalpha() and len(tok) >= 5:
                pref = tok[:4]
                if pref.lower() not in seen:
                    prefixes.append(pref)
        return unique[:10], prefixes[:6]

    @staticmethod
    def _score_candidate(query_text: str, tokens: list[str], doc_text: str,
                         vector_score: float) -> float:
        score = vector_score * 2.0
        doc_low = doc_text.lower()
        q_clean = re.sub(r"[^a-z0-9\s]", " ", query_text.lower()).strip()
        if len(q_clean) >= 4 and q_clean in doc_low:
            score += 8.0

        doc_words = set(re.findall(r"[a-z0-9]+", doc_low))
        alpha_doc_words = [w for w in doc_words if w.isalpha() and len(w) >= 3]

        for tok in tokens:
            t_low = tok.lower()
            has_digit = any(ch.isdigit() for ch in t_low)
            if has_digit:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t_low)}(?![A-Za-z0-9_])", doc_low):
                    score += 7.0
                elif t_low in doc_low:
                    score += 2.5
                continue

            if t_low in doc_words or re.search(rf"\b{re.escape(t_low)}\b", doc_low):
                score += 4.5
            elif len(t_low) >= 4:
                best_ratio = 0.0
                for dw in alpha_doc_words:
                    if abs(len(dw) - len(t_low)) > 3:
                        continue
                    ratio = SequenceMatcher(None, t_low, dw).ratio()
                    if ratio > best_ratio:
                        best_ratio = ratio
                if best_ratio >= 0.78:
                    score += 3.5 * best_ratio
        return score

    @staticmethod
    def _merge_row_chunks(chunks: list[tuple[int, str]]) -> str:
        """Merges multi-chunk row parts back into one complete record text."""
        ordered = [txt for _, txt in sorted(chunks, key=lambda item: item[0])]
        if len(ordered) <= 1:
            return ordered[0] if ordered else ""
        merged_parts = []
        for idx, txt in enumerate(ordered):
            if idx == 0:
                merged_parts.append(re.sub(r"\s*\[part \d+/\d+\]:", ":", txt).rstrip("."))
            else:
                body = re.sub(r"^.*?\[part \d+/\d+\]:\s*", "", txt).rstrip(".")
                if body:
                    merged_parts.append(body)
        return ", ".join(merged_parts) + "."

    def _reconstruct_row(self, doc_id: str, doc_text: str, meta: dict) -> tuple[str, str, int]:
        row_id = meta.get("row_id")
        if not row_id:
            return doc_id, doc_text, 1
        try:
            res = self.collection.get(where={"row_id": row_id})
            ids = res.get("ids", [])
            docs = res.get("documents", [])
            metas = res.get("metadatas", [])
            if not docs:
                return row_id, doc_text, 1
            chunks = [((m or {}).get("chunk_index", 0), d) for _, d, m in zip(ids, docs, metas)]
            return row_id, self._merge_row_chunks(chunks), len(chunks)
        except Exception:
            return row_id, doc_text, 1

    def get_schema_context(self, query_text: str | None = None, n_tables: int = 8) -> list[dict]:
        """Reads table schemas and pre-computed aggregate stats from ChromaDB."""
        try:
            res = self.collection.get(where={"doc_type": "schema"})
            ids = res.get("ids", [])
            docs = res.get("documents", [])
            metas = res.get("metadatas", [])
            if not ids:
                return []
            if len(ids) > n_tables and query_text:
                qres = self.collection.query(
                    query_texts=[query_text],
                    n_results=n_tables,
                    where={"doc_type": "schema"},
                )
                docs = (qres.get("documents") or [[]])[0]
                metas = (qres.get("metadatas") or [[]])[0]
            return [
                {
                    "source_table": (m or {}).get("source_table", "unknown"),
                    "row_count": (m or {}).get("row_count"),
                    "summary": d,
                }
                for d, m in zip(docs, metas)
            ]
        except Exception:
            return []

    def search(self, query_text: str, n_results: int = 8, where: dict | None = None) -> list[dict]:
        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        tokens, prefixes = self._extract_tokens(query_text)
        candidates = {}  # doc_id -> (doc_text, meta, vector_score)

        # 1. Semantic vector search
        fetch_n = min(max(n_results * 6, 30), total_docs)
        qres = self.collection.query(query_texts=[query_text], n_results=fetch_n, where=where)
        q_ids = (qres.get("ids") or [[]])[0]
        q_docs = (qres.get("documents") or [[]])[0]
        q_metas = (qres.get("metadatas") or [[]])[0]
        q_dists = (qres.get("distances") or [[]])[0] or [0.5] * len(q_ids)
        for doc_id, doc, meta, dist in zip(q_ids, q_docs, q_metas, q_dists):
            vec_score = 1.0 / (1.0 + max(0.0, float(dist)))
            candidates[doc_id] = (doc, meta or {}, vec_score)

        # 2. Direct O(1) ID lookup for numeric/ID tokens (e.g. 'Record_ID 500' -> '<table>_500')
        schema_tables = [
            m.get("source_table")
            for m in (self.collection.get(where={"doc_type": "schema"}, include=["metadatas"]).get("metadatas") or [])
            if m and m.get("source_table")
        ]
        direct_ids = []
        for tok in tokens:
            for tbl in schema_tables:
                direct_ids.append(f"{tbl}_{tok}")
        if direct_ids:
            try:
                dres = self.collection.get(ids=direct_ids)
                for doc_id, doc, meta in zip(
                    dres.get("ids", []), dres.get("documents", []), dres.get("metadatas", [])
                ):
                    candidates[doc_id] = (doc, meta or {}, 1.0)
            except Exception:
                pass

        # 3. If collection fits comfortably in memory, inspect all row docs for
        #    guaranteed exact/fuzzy matching; otherwise use $contains + prefixes.
        if total_docs <= 10000:
            all_res = self.collection.get(where=where)
            for doc_id, doc, meta in zip(
                all_res.get("ids", []), all_res.get("documents", []), all_res.get("metadatas", [])
            ):
                if doc_id not in candidates:
                    candidates[doc_id] = (doc, meta or {}, 0.0)
        else:
            for tok in [*tokens, *prefixes]:
                try:
                    cres = self.collection.get(
                        where=where,
                        where_document={"$contains": tok},
                        limit=max(n_results * 10, 250),
                    )
                    for doc_id, doc, meta in zip(
                        cres.get("ids", []), cres.get("documents", []), cres.get("metadatas", [])
                    ):
                        if doc_id not in candidates:
                            candidates[doc_id] = (doc, meta or {}, 0.0)
                except Exception:
                    continue

        # 3. Score & deduplicate by row_id
        best_by_row = {}
        for doc_id, (doc, meta, vec_score) in candidates.items():
            if not meta or meta.get("doc_type") == "schema" or doc_id.startswith("__schema__"):
                continue
            row_id = meta.get("row_id") or doc_id
            score = self._score_candidate(query_text, tokens, doc, vec_score)
            prev = best_by_row.get(row_id)
            if prev is None or score > prev[0]:
                best_by_row[row_id] = (score, doc_id, doc, meta)

        ranked_rows = sorted(best_by_row.values(), key=lambda item: item[0], reverse=True)[:n_results]

        results = []
        for score, doc_id, doc, meta in ranked_rows:
            canon_id, full_text, chunk_count = self._reconstruct_row(doc_id, doc, meta)
            results.append({
                "row_id": canon_id,
                "source_table": meta.get("source_table", "unknown"),
                "text": full_text,
                "metadata": meta,
                "score": round(score, 4),
                "chunks_merged": chunk_count,
            })
        return results

    def get_all_schema_docs(self) -> list[dict]:
        """Returns ALL indexed schema documents (never capped at top-K)."""
        try:
            res = self.collection.get(where={"doc_type": "schema"})
            return [
                {
                    "source_table": (m or {}).get("source_table", "unknown"),
                    "row_count": (m or {}).get("row_count"),
                    "pk_columns": json.loads((m or {}).get("pk_columns", "[]")),
                    "summary": d,
                }
                for d, m in zip(res.get("documents", []), res.get("metadatas", []))
            ]
        except Exception:
            return []

    @staticmethod
    def _parse_schema_columns(summary: str) -> set[str]:
        """Extracts exact column names from a schema summary string."""
        m = re.search(r"columns=\[(.*?)\];", summary)
        if not m:
            return set()
        cols = set()
        for part in m.group(1).split(","):
            col_name = part.strip().split(" (")[0].strip()
            if col_name:
                cols.add(col_name)
        return cols

    def _validate_filters(self, table_name: str | None,
                          text_filters: list[dict] | None,
                          numeric_filters: list[dict] | None):
        """Strictly validates table, columns, operators, and values before scanning."""
        schemas = self.get_all_schema_docs()
        known_tables = {s["source_table"]: self._parse_schema_columns(s["summary"]) for s in schemas}

        if table_name is not None and schemas and table_name not in known_tables:
            raise ValueError(f"Unknown table '{table_name}'. Available tables: {sorted(known_tables.keys())}")

        allowed_cols = known_tables.get(table_name) if table_name else (
            set().union(*known_tables.values()) if known_tables else None
        )

        allowed_num_ops = {">", ">=", "<", "<=", "==", "=", "!="}
        allowed_txt_ops = {"==", "=", "!=", "contains", "icontains", "startswith"}

        for nf in (numeric_filters or []):
            if not isinstance(nf, dict):
                raise ValueError(f"Invalid numeric filter: {nf}")
            col = nf.get("column")
            op = str(nf.get("op", "")).strip()
            val = nf.get("value")
            if not col or op not in allowed_num_ops or val is None:
                raise ValueError(f"Invalid numeric filter specification: {nf}")
            if allowed_cols is not None and col not in allowed_cols:
                raise ValueError(f"Unknown column '{col}' in numeric filter.")
            try:
                Decimal(str(val))
            except (InvalidOperation, ValueError, TypeError):
                raise ValueError(f"Invalid numeric value '{val}' for column '{col}'.")

        for tf in (text_filters or []):
            if not isinstance(tf, dict):
                raise ValueError(f"Invalid text filter: {tf}")
            col = tf.get("column")
            op = str(tf.get("op", "")).strip().lower()
            val = tf.get("value")
            if not col or op not in allowed_txt_ops or val is None:
                raise ValueError(f"Invalid text filter specification: {tf}")
            if allowed_cols is not None and col not in allowed_cols:
                raise ValueError(f"Unknown column '{col}' in text filter.")

    def filter_rows(self, text_contains: list[str] | None = None,
                    numeric_filters: list[dict] | None = None,
                    text_filters: list[dict] | None = None,
                    table_name: str | None = None,
                    limit: int | None = None,
                    page_size: int = 500) -> dict:
        """Complete paginated structured filter across all ChromaDB rows (zero SQL).
        Returns `{'rows': [...], 'total_matched': N, 'total_scanned': M, 'is_complete': bool}`."""
        self._validate_filters(table_name, text_filters, numeric_filters)

        where = {"doc_type": "row"}
        if table_name:
            where = {"$and": [{"doc_type": "row"}, {"source_table": table_name}]}

        rows_by_id = {}
        offset = 0
        while True:
            res = self.collection.get(where=where, limit=page_size, offset=offset)
            ids = res.get("ids", [])
            if not ids:
                break
            docs = res.get("documents", [])
            metas = res.get("metadatas", [])
            for doc_id, doc, meta in zip(ids, docs, metas):
                m = meta or {}
                rid = m.get("row_id") or doc_id
                entry = rows_by_id.setdefault(
                    rid, {"chunks": [], "meta": m, "table": m.get("source_table", "unknown")}
                )
                entry["chunks"].append((m.get("chunk_index", 0), doc))
                if m.get("chunk_index", 0) == 0:
                    entry["meta"] = m
            if len(ids) < page_size:
                break
            offset += page_size

        text_terms = [t.strip().lower() for t in (text_contains or []) if t and t.strip()]
        num_filters = numeric_filters or []
        txt_filters = text_filters or []
        num_ops = {
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            "==": lambda a, b: a == b,
            "=": lambda a, b: a == b,
            "!=": lambda a, b: a != b,
        }

        matched = []
        for rid, entry in rows_by_id.items():
            full_text = self._merge_row_chunks(entry["chunks"])
            low_text = full_text.lower()
            if text_terms and not all(term in low_text for term in text_terms):
                continue

            meta = entry["meta"]
            ok = True
            for tf in txt_filters:
                col = tf["column"]
                op = str(tf["op"]).strip().lower()
                target = str(tf["value"])
                raw_val = meta.get(col)
                if raw_val is None or raw_val == "unknown":
                    ok = False
                    break
                s_val = str(raw_val)
                if op in ("==", "="):
                    ok = (s_val == target)
                elif op == "!=":
                    ok = (s_val != target)
                elif op == "contains":
                    ok = (target in s_val)
                elif op == "icontains":
                    ok = (target.lower() in s_val.lower())
                elif op == "startswith":
                    ok = s_val.lower().startswith(target.lower())
                if not ok:
                    break
            if not ok:
                continue

            for nf in num_filters:
                col = nf["column"]
                op_fn = num_ops[str(nf["op"]).strip()]
                target_dec = Decimal(str(nf["value"]))
                raw_val = meta.get(col)
                if raw_val is None or raw_val == "unknown":
                    ok = False
                    break
                try:
                    if not op_fn(Decimal(str(raw_val)), target_dec):
                        ok = False
                        break
                except (InvalidOperation, TypeError, ValueError):
                    ok = False
                    break
            if not ok:
                continue

            matched.append({
                "row_id": rid,
                "source_table": entry["table"],
                "text": full_text,
                "metadata": meta,
                "score": 1.0,
                "chunks_merged": len(entry["chunks"]),
            })

        total_matched = len(matched)
        is_complete = limit is None or total_matched <= limit
        out_rows = matched if limit is None else matched[:limit]
        return {
            "rows": out_rows,
            "total_matched": total_matched,
            "total_scanned": len(rows_by_id),
            "is_complete": is_complete,
        }

    @staticmethod
    def compute_aggregates(rows: list[dict], numeric_columns: list[str] | None = None,
                           group_by: str | None = None) -> dict:
        """Computes exact count, sum, avg, min, max, and group-by in Python using Decimal."""
        result = {"count": len(rows), "numeric": {}, "groups": {}}
        for col in (numeric_columns or []):
            vals = []
            for r in rows:
                raw = (r.get("metadata") or {}).get(col)
                if raw is None or raw == "unknown":
                    continue
                try:
                    vals.append(Decimal(str(raw)))
                except (InvalidOperation, ValueError):
                    continue
            if vals:
                total = sum(vals, Decimal("0"))
                avg = total / Decimal(len(vals))
                result["numeric"][col] = {
                    "count": len(vals),
                    "sum": str(total),
                    "avg": str(avg.quantize(Decimal("0.0001"))),
                    "min": str(min(vals)),
                    "max": str(max(vals)),
                }
        if group_by:
            counts = Counter()
            for r in rows:
                raw = (r.get("metadata") or {}).get(group_by)
                key = str(raw) if raw not in (None, "") else "unknown"
                counts[key] += 1
            result["groups"][group_by] = dict(counts)
        return result


# ----------------------------------------------------------------------
# 4c. LEGACY LIVE-SQL GROUNDED RETRIEVER (optional -- requires db_url)
# ----------------------------------------------------------------------
class GroundedRetriever:
    """
    THIS is the piece that makes "no wrong data mapping" an actual guarantee
    instead of a hope. Vector similarity search is approximate by design --
    it finds the row(s) MOST LIKELY to be relevant. It should never be the
    final source of a number you show a bank customer.

    Flow:
      1. Hybrid retrieval (exact keyword/ID match + vector similarity search)
         finds candidate row(s) reliably.
      2. Every candidate's primary key (or safe lookup columns when no PK
         exists) + source table is used to re-query the LIVE SQL table
         directly, including joined foreign-key tables so no relational
         context is lost.
      3. The answer is built from that fresh, authoritative row -- not from
         the embedded text, which could in principle be stale if the SQL
         data changed after the last ingestion run.

    This also means: if a row was deleted from SQL after being indexed, the
    re-fetch returns nothing and that candidate is correctly dropped instead
    of being presented as if it still existed.
    """

    def __init__(self, pipeline: "SQLToVectorDB"):
        pipeline._require_sql()
        self.pipeline = pipeline
        self.engine = pipeline.engine
        self.schema = pipeline.schema
        self.metadata = MetaData()
        self._table_plan_cache = {}

    def _get_table_plan(self, table_name: str):
        if table_name not in self._table_plan_cache:
            stmt, base_info, col_source, col_original_name = self.pipeline.join_builder.build(table_name)
            base_table = self.pipeline.join_builder.get_base_table(table_name)
            self._table_plan_cache[table_name] = (stmt, base_table, base_info, col_source, col_original_name)
        return self._table_plan_cache[table_name]

    def _resolve_filter_columns(self, base_table, pk_cols: list, metadata_row: dict) -> list[str]:
        if pk_cols:
            return pk_cols
        raw_lookup = metadata_row.get("lookup_columns")
        if raw_lookup:
            return json.loads(raw_lookup)
        # Backwards-compatible fallback for collections ingested without lookup_columns:
        # pick non-sensitive base-table columns present in metadata (never empty -> never unfiltered).
        inferred = []
        for col_name, val in metadata_row.items():
            if col_name in _RESERVED_META_KEYS or col_name not in base_table.c:
                continue
            if col_name in self.pipeline.sensitive_columns or val in (None, "unknown"):
                continue
            inferred.append(col_name)
        return inferred[:6]

    def _fetch_live_row(self, table_name: str, pk_cols: list, metadata_row: dict):
        stmt, base_table, _, col_source, col_original_name = self._get_table_plan(table_name)
        filter_cols = self._resolve_filter_columns(base_table, pk_cols, metadata_row)
        if not filter_cols:
            return None  # refuse unfiltered SELECT so we never return an arbitrary row

        filtered_stmt = stmt
        for col_name in filter_cols:
            if col_name not in metadata_row or col_name not in base_table.c:
                return None  # malformed metadata -- fail safe, don't guess
            raw_val = metadata_row[col_name]
            if raw_val == "unknown" and not pk_cols:
                filtered_stmt = filtered_stmt.where(base_table.c[col_name].is_(None))
            else:
                coerced = _coerce_sql_value(base_table.c[col_name], raw_val)
                filtered_stmt = filtered_stmt.where(base_table.c[col_name] == coerced)

        with self.engine.connect() as conn:
            result = conn.execute(filtered_stmt).first()
        if not result:
            return None

        raw_mapping = dict(result._mapping)
        live_row = {}
        for col_label, val in raw_mapping.items():
            if col_label in col_source:
                orig = col_original_name.get(col_label, col_label)
                live_row[f"{orig} ({col_source[col_label]})"] = val
            else:
                live_row[col_label] = val
        return live_row

    @staticmethod
    def _extract_search_tokens(query_text: str) -> list[str]:
        """Extracts high-signal exact tokens (IDs, dates, numbers, names) for
        hybrid exact+semantic matching."""
        tokens = []
        for quoted in re.findall(r"['\"]([^'\"]{2,})['\"]", query_text):
            tokens.append(quoted.strip())
        for word in re.findall(r"[A-Za-z0-9_./-]{2,}", query_text):
            cleaned = word.strip(".,?!:;()[]{}")
            if not cleaned or cleaned.lower() in _STOPWORDS:
                continue
            has_digit = any(ch.isdigit() for ch in cleaned)
            if has_digit or len(cleaned) >= 3:
                tokens.append(cleaned)
        # Prioritize tokens containing digits (IDs, dates, Record_IDs), then longest words.
        seen = set()
        unique = []
        for tok in sorted(tokens, key=lambda t: (0 if any(c.isdigit() for c in t) else 1, -len(t))):
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                unique.append(tok)
        return unique[:6]

    def _keyword_candidates(self, query_text: str, limit: int, total_docs: int, where: dict | None = None):
        candidates = []
        for token in self._extract_search_tokens(query_text):
            try:
                res = self.pipeline.collection.get(
                    where=where,
                    where_document={"$contains": token},
                    limit=limit + 1,
                )
            except Exception:
                continue
            ids = res.get("ids", [])
            # Skip non-selective tokens (e.g. a table/column word matching every row).
            if total_docs > limit and len(ids) > limit:
                continue
            for doc_id, doc, meta in zip(ids, res.get("documents", []), res.get("metadatas", [])):
                candidates.append((doc_id, doc, meta))
        return candidates

    def search_and_verify(self, query_text: str, n_results: int = 5, where: dict | None = None):
        total_docs = self.pipeline.collection.count()
        if total_docs == 0:
            return []

        # Over-fetch slightly so schema docs or duplicates don't crowd out row hits.
        fetch_n = min(max(n_results * 2, n_results), total_docs)
        raw = self.pipeline.query(query_text, n_results=fetch_n, where=where)

        combined = []
        seen_ids = set()

        # 1. Selective exact keyword/ID matches first so specific IDs/dates/names are never missed.
        for doc_id, doc, meta in self._keyword_candidates(
            query_text, limit=fetch_n, total_docs=total_docs, where=where
        ):
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                combined.append((doc_id, doc, meta))

        # 2. Semantic vector similarity matches.
        raw_ids = (raw.get("ids") or [[]])[0]
        raw_docs = (raw.get("documents") or [[]])[0]
        raw_metas = (raw.get("metadatas") or [[]])[0]
        for doc_id, doc, meta in zip(raw_ids, raw_docs, raw_metas):
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                combined.append((doc_id, doc, meta))

        verified = []
        seen_live_keys = set()
        for doc_id, doc, meta in combined:
            if not meta or meta.get("doc_type") == "schema" or doc_id.startswith("__schema__"):
                continue
            table_name = meta["source_table"]
            pk_cols = json.loads(meta["pk_columns"])
            live_row = self._fetch_live_row(table_name, pk_cols, meta)
            if live_row is not None:
                row_sig = (table_name, json.dumps(live_row, default=str, sort_keys=True))
                if row_sig in seen_live_keys:
                    continue
                seen_live_keys.add(row_sig)
            verified.append({
                "source_table": table_name,
                "matched_via_text": doc,         # why the vector search found this row
                "live_data": live_row,            # the AUTHORITATIVE current values -- use this, not `doc`
                "still_exists": live_row is not None,
            })
            if len(verified) >= n_results:
                break
        return verified

    def search_relevant_tables(self, query_text: str, n_tables: int = 5) -> list[str]:
        """Vector-searches indexed table schema summaries so multi-table
        databases route queries only to the relevant tables."""
        try:
            schema_docs = self.pipeline.collection.get(where={"doc_type": "schema"}, include=[])
            schema_count = len(schema_docs.get("ids", []))
            if schema_count == 0:
                return []
            raw = self.pipeline.collection.query(
                query_texts=[query_text],
                n_results=min(n_tables, schema_count),
                where={"doc_type": "schema"},
            )
            metas = (raw.get("metadatas") or [[]])[0]
            return [m["source_table"] for m in metas if m and m.get("source_table")]
        except Exception:
            return []


# ----------------------------------------------------------------------
# 5. MSSQL / SSMS CONNECTION STRING BUILDER
# ----------------------------------------------------------------------
def build_mssql_url(server: str, database: str,
                     username: str | None = None, password: str | None = None,
                     driver: str = "ODBC Driver 17 for SQL Server",
                     trusted_connection: bool = False) -> str:
    driver_param = driver.replace(" ", "+")
    if trusted_connection:
        return f"mssql+pyodbc://@{server}/{database}?driver={driver_param}&trusted_connection=yes"
    safe_user = quote_plus(username)
    safe_pass = quote_plus(password)
    return f"mssql+pyodbc://{safe_user}:{safe_pass}@{server}/{database}?driver={driver_param}"


# ----------------------------------------------------------------------
# 5b. ACCURACY EVALUATION HARNESS -- quantify retrieval quality for a pitch
# ----------------------------------------------------------------------
def evaluate_retrieval(pipeline: "SQLToVectorDB", test_cases: list, k: int = 3) -> dict:
    """
    Feeds known (question -> expected row id) pairs through the pipeline and
    reports Recall@k: the % of questions where the correct row was actually
    among the top-k vector search results.

    This is the number you put in front of a bank: e.g. "94% Recall@3 on a
    200-question validation set" is something a risk team can evaluate --
    "it works great" is not.

    test_cases: list of dicts like:
        {"question": "what is Prathamesh's salary", "expected_id": "employees_101"}
    """
    hits = 0
    details = []
    for case in test_cases:
        result = pipeline.query(case["question"], n_results=k)
        retrieved_ids = result["ids"][0]
        hit = case["expected_id"] in retrieved_ids
        hits += int(hit)
        details.append({
            "question": case["question"],
            "expected_id": case["expected_id"],
            "retrieved_ids": retrieved_ids,
            "hit": hit,
        })

    recall_at_k = hits / len(test_cases) if test_cases else 0.0
    return {"recall_at_k": recall_at_k, "k": k, "total_cases": len(test_cases),
            "hits": hits, "details": details}


# ----------------------------------------------------------------------
# 6. DEMO -- a genuinely complex sample schema to prove the pipeline works:
#    multi-level joins + self-reference + composite PK + many-to-many
# ----------------------------------------------------------------------
def _build_complex_sample_db(path: str = "complex_sample.db"):
    import sqlite3
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS employee_projects;
        DROP TABLE IF EXISTS employees;
        DROP TABLE IF EXISTS projects;
        DROP TABLE IF EXISTS departments;
        DROP TABLE IF EXISTS companies;

        CREATE TABLE companies (
            company_id INTEGER PRIMARY KEY,
            company_name TEXT
        );

        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT,
            company_id INTEGER,
            FOREIGN KEY (company_id) REFERENCES companies(company_id)
        );

        -- self-referencing FK: manager_id points to another employee
        -- account_number added here to test PII masking (banking use case)
        CREATE TABLE employees (
            emp_id INTEGER PRIMARY KEY,
            name TEXT,
            designation TEXT,
            salary INTEGER,
            account_number TEXT,
            dept_id INTEGER,
            manager_id INTEGER,
            FOREIGN KEY (dept_id) REFERENCES departments(dept_id),
            FOREIGN KEY (manager_id) REFERENCES employees(emp_id)
        );

        CREATE TABLE projects (
            project_id INTEGER PRIMARY KEY,
            project_name TEXT
        );

        -- many-to-many junction table with a COMPOSITE primary key
        CREATE TABLE employee_projects (
            emp_id INTEGER,
            project_id INTEGER,
            role TEXT,
            PRIMARY KEY (emp_id, project_id),
            FOREIGN KEY (emp_id) REFERENCES employees(emp_id),
            FOREIGN KEY (project_id) REFERENCES projects(project_id)
        );

        INSERT INTO companies VALUES (1, 'Acme Corp');
        INSERT INTO departments VALUES (1, 'Data Science', 1), (2, 'Marketing', 1);
        INSERT INTO employees VALUES
            (201, 'Kedar', 'Engineering Manager', 90000, '409812340201', 1, NULL),
            (101, 'Prathamesh', 'Data Analyst', 45000, '409812340101', 1, 201),
            (103, 'Aisha', 'Marketing Lead', 60000, '409812340103', 2, NULL);
        INSERT INTO projects VALUES (1, 'Churn Prediction'), (2, 'Invoice Automation');
        INSERT INTO employee_projects VALUES
            (101, 1, 'Lead Analyst'),
            (101, 2, 'Contributor'),
            (103, 2, 'Reviewer');
    """)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    # ================================================================
    # CONFIG
    # ================================================================
    USE_SAMPLE_DB = True   # <-- set False and configure DB_URL below for real use

    if USE_SAMPLE_DB:
        _build_complex_sample_db("complex_sample.db")
        DB_URL = "sqlite:///complex_sample.db"
    else:
        DB_URL = build_mssql_url(
            server="DESKTOP-ABC123\\SQLEXPRESS",
            database="YourDatabaseName",
            trusted_connection=True,
        )

    pipeline = SQLToVectorDB(
        db_url=DB_URL, collection_name="company_data", max_join_depth=2,
        sensitive_columns={"account_number"},   # <-- list every PII column here for a real bank deployment
    )

    pipeline.ingest_all_tables()

    print("\n--- Raw vector search text (note account_number is masked) ---")
    result = pipeline.query("what is Prathamesh's account number", n_results=1)
    for doc in result["documents"][0]:
        print(" -", doc)

    print("\n--- GROUNDED retrieval: live SQL re-fetch, not the embedded text ---")
    retriever = GroundedRetriever(pipeline)
    verified = retriever.search_and_verify("what is Prathamesh's account number", n_results=1)
    for v in verified:
        print(f" Matched via embedding text in '{v['source_table']}', "
              f"but answer comes from LIVE DB: {v['live_data']}")

    print("\n--- Accuracy evaluation (Recall@3) ---")
    test_cases = [
        {"question": "what is Prathamesh's salary", "expected_id": "employees_101"},
        {"question": "which department does Aisha work in", "expected_id": "employees_103"},
        {"question": "who manages Prathamesh", "expected_id": "employees_101"},
        {"question": "what projects is Prathamesh working on", "expected_id": "employee_projects_101_1"},
    ]
    eval_result = evaluate_retrieval(pipeline, test_cases, k=3)
    print(f" Recall@{eval_result['k']}: {eval_result['hits']}/{eval_result['total_cases']} "
          f"= {eval_result['recall_at_k']:.0%}")