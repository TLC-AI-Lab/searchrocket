"""lexical.py: the BM25 / exact-match leg.

WHY THIS EXISTS. Embeddings are a centroid of meaning. An IP address, a unit name,
a kernel flag or a function name has almost none, so the dense leg blurs it:
measured on a real corpus, vector search plus rerank returned zero literal hits for
queries like '192.0.2.17', 'pci=nocrs', 'nightly-backup.timer' or
'client_secret_post', all of which were in the index. BM25 over the SAME chunks
(SQLite FTS5, porter + unicode61) catches verbatim tokens. The rocket fuses the two
lists with reciprocal-rank fusion, then a cross-encoder reranks once.

STORAGE: <data_dir>/lexical.db  (WAL; one writer = ingest, many readers)
  docs      id, collection, content, meta json
  docs_fts  FTS5 external-content index over docs.content (triggers keep it in sync)

QUERY VARIANTS (in order; first hit-set wins its tier, later tiers fill):
  exact  the whole query as ONE phrase  ("nightly-backup.timer" -> nightly backup timer)
  all    every non-stopword chunk as a phrase, ANDed
  any    the same chunks ORed (bm25 rewards docs holding more of them)
Chunks are whitespace-split and QUOTED, so FTS5 tokenises them exactly as it did
the documents; no query-syntax injection is possible.

No silent failures: every failure prints and logs; a missing index is reported as
"unavailable", never as "no results".

Env: SEARCHROCKET_LEXICAL=0 disables the leg.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from . import config

logger = logging.getLogger("searchrocket.lexical")

ENABLED = os.environ.get("SEARCHROCKET_LEXICAL", "1") not in ("0", "false", "no")
DB_PATH = Path(config.load()["data_dir"]) / "lexical.db"
TOKENIZE = "porter unicode61 remove_diacritics 2"

_STOP = set("""a an and are as at be but by do does did for from how i in is it its of on
or that the this to was we what when where which who why will with you your our have has
had can could should would about into than then there these those over under vs me my us
""".split())

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS docs(
  rowid      INTEGER PRIMARY KEY,
  id         TEXT NOT NULL UNIQUE,
  collection TEXT NOT NULL,
  content    TEXT NOT NULL,
  meta       TEXT NOT NULL DEFAULT '{{}}'
);
CREATE INDEX IF NOT EXISTS docs_collection ON docs(collection);
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
  content, content='docs', content_rowid='rowid', tokenize='{TOKENIZE}'
);
CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
  INSERT INTO docs_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
  INSERT INTO docs_fts(docs_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
  INSERT INTO docs_fts(docs_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
  INSERT INTO docs_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TABLE IF NOT EXISTS state(k TEXT PRIMARY KEY, v TEXT);
"""

_UPSERT = ("INSERT INTO docs(id, collection, content, meta) VALUES (?,?,?,?) "
           "ON CONFLICT(id) DO UPDATE SET collection=excluded.collection, "
           "content=excluded.content, meta=excluded.meta")

_stats = {"searches": 0, "last_ms": 0.0, "failures": 0, "last_error": None}


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def _conn(readonly: bool = False) -> sqlite3.Connection:
    """A fresh connection per operation: cheap, and safe across threads."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if readonly:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=10)
    else:
        con = sqlite3.connect(str(DB_PATH), timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(_SCHEMA)
    con.execute("PRAGMA busy_timeout=10000")
    return con


def _set_state(con, k: str, v: Any) -> None:
    con.execute("INSERT INTO state(k, v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                (k, json.dumps(v, default=str)))


def _get_state(con, k: str, default=None):
    row = con.execute("SELECT v FROM state WHERE k=?", (k,)).fetchone()
    return json.loads(row[0]) if row else default


def set_state(k: str, v: Any) -> None:
    """Public state flag."""
    con = _conn()
    with con:
        _set_state(con, k, v)
    con.close()


def get_state(k: str, default=None):
    if not DB_PATH.exists():
        return default
    con = _conn(readonly=True)
    try:
        return _get_state(con, k, default)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Availability / stats
# ---------------------------------------------------------------------------

def available() -> tuple[bool, str]:
    """(ok, why). ok=False is reported by callers as 'lexical leg unavailable'."""
    if not ENABLED:
        return False, "disabled via RAG_LEXICAL=0"
    if not DB_PATH.exists():
        return False, f"index missing at {DB_PATH} (run: searchrocket ingest)"
    try:
        con = _conn(readonly=True)
        n = con.execute("SELECT count(*) FROM docs").fetchone()[0]
        built = _get_state(con, "built_at")
        con.close()
    except Exception as exc:
        return False, f"index unreadable: {type(exc).__name__}: {exc}"
    if n == 0:
        return False, "index is EMPTY (run: searchrocket ingest)"
    return True, f"{n} docs, built {built or 'unknown'}"


def stats() -> dict:
    out = dict(_stats)
    try:
        con = _conn(readonly=True)
        out["docs"] = con.execute("SELECT count(*) FROM docs").fetchone()[0]
        out["by_collection"] = dict(con.execute(
            "SELECT collection, count(*) FROM docs GROUP BY collection").fetchall())
        out["built_at"] = _get_state(con, "built_at")
        out["last_sync"] = _get_state(con, "last_sync")
        out["db_mb"] = round(DB_PATH.stat().st_size / 1e6, 1) if DB_PATH.exists() else 0
        con.close()
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------

def upsert(collection: str, ids: list[str], contents: list[str],
           metadatas: Optional[list[dict]] = None) -> int:
    """Index documents. Empty-content docs are skipped (the dense store skips
    them too, so the two legs stay equivalent)."""
    if not ENABLED:
        return 0
    metadatas = metadatas or [{}] * len(ids)
    # Secret redaction: the index must never hold a secret the source text carried.
    try:
        from . import redact as _rd
        contents, metadatas, _, _ = _rd.redact_batch(list(contents), list(metadatas),
                                                     tag=f"fts:{collection}")
    except Exception as exc:
        # An unfiltered write is worse than a failed one.
        raise RuntimeError(f"[LEX] redaction unavailable, refusing unfiltered upsert: {exc}") from exc
    rows = [(str(i), collection, c, json.dumps(m or {}, default=str))
            for i, c, m in zip(ids, contents, metadatas) if c]
    if not rows:
        return 0
    con = _conn()
    with con:
        con.executemany(_UPSERT, rows)
    con.close()
    return len(rows)


def delete_ids(ids: list[str]) -> int:
    if not ENABLED or not ids:
        return 0
    con = _conn()
    n = 0
    with con:
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            n += con.execute(
                f"DELETE FROM docs WHERE id IN ({','.join('?' * len(chunk))})", chunk).rowcount
    con.close()
    return n


def delete_collection(collection: str) -> int:
    if not ENABLED:
        return 0
    con = _conn()
    with con:
        n = con.execute("DELETE FROM docs WHERE collection=?", (collection,)).rowcount
    con.close()
    print(f"[LEX] dropped {n} FTS docs for collection '{collection}'")
    return n


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)   # what unicode61 keeps


def _chunks(query: str) -> list[str]:
    return [c for c in query.split() if _TOKEN_RE.search(c)]


def _phrase(chunk: str) -> str:
    return '"' + chunk.replace('"', '""') + '"'


def build_variants(query: str) -> list[tuple[str, str]]:
    """[(mode, fts5_match_string)] in precision order. Every chunk is quoted, so
    FTS5 tokenises it exactly like the indexed text -- no operator injection."""
    chunks = _chunks(query)
    if not chunks:
        return []
    variants: list[tuple[str, str]] = [("exact", _phrase(" ".join(chunks)))]
    content = [c for c in chunks if c.lower() not in _STOP] or chunks
    all_q = " AND ".join(_phrase(c) for c in content)
    any_q = " OR ".join(_phrase(c) for c in content)
    seen = {variants[0][1]}
    for mode, q in (("all", all_q), ("any", any_q)):
        if q not in seen:
            seen.add(q)
            variants.append((mode, q))
    return variants


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(query: str, collections: Optional[list[str]] = None,
           limit: int = 20, ts_window: Optional[tuple[str, str]] = None) -> list[dict]:
    """BM25 search. Returns dicts: id, collection, content, metadata, bm25,
    lex_mode (exact|all|any), lex_rank. Raises RuntimeError when unavailable
    so the caller can say so -- it never returns [] to mean 'broken'."""
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    variants = build_variants(query)
    if not variants:
        return []
    _stats["searches"] += 1
    t0 = time.monotonic()
    sql = ("SELECT d.id, d.collection, d.content, d.meta, bm25(docs_fts) AS r "
           "FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid "
           "WHERE docs_fts MATCH ?")
    params_tail: list[Any] = []
    if collections:
        sql += f" AND d.collection IN ({','.join('?' * len(collections))})"
        params_tail = list(collections)
    if ts_window:
        # docs carry ts (conversations) or created_at; undated docs are NOT excluded --
        # a date filter must narrow chats, not hide skills/registry that have no date.
        sql += (" AND (coalesce(json_extract(d.meta,'$.ts'), json_extract(d.meta,'$.created_at'), '') = ''"
                " OR substr(coalesce(json_extract(d.meta,'$.ts'), json_extract(d.meta,'$.created_at')),1,10) BETWEEN ? AND ?)")
        params_tail += [ts_window[0], ts_window[1]]
    sql += " ORDER BY r LIMIT ?"

    out: list[dict] = []
    seen: set[str] = set()
    con = _conn(readonly=True)
    try:
        for mode, match in variants:
            try:
                rows = con.execute(sql, [match] + params_tail + [limit]).fetchall()
            except sqlite3.OperationalError as exc:
                # A malformed MATCH is a bug in build_variants, not a miss.
                _stats["failures"] += 1
                _stats["last_error"] = f"{mode}: {exc}"
                print(f"[LEX] MATCH error on variant '{mode}' ({exc}) -- skipped")
                logger.error("[LEX] MATCH error on variant %s: %s", mode, exc)
                continue
            for id_, col, content, meta, r in rows:
                if id_ in seen:
                    continue
                seen.add(id_)
                try:
                    md = json.loads(meta) if meta else {}
                except Exception:
                    md = {}
                out.append({"id": id_, "collection": col, "content": content,
                            "metadata": md, "bm25": round(-float(r), 4),
                            "lex_mode": mode})
            if len(out) >= limit:
                break
    finally:
        con.close()
    for i, o in enumerate(out[:limit]):
        o["lex_rank"] = i + 1
    _stats["last_ms"] = round((time.monotonic() - t0) * 1000, 1)
    return out[:limit]


def count_exact(phrase: str, collections: Optional[list[str]] = None) -> int:
    """How many docs contain `phrase` verbatim (the whole thing as one FTS phrase).
    0 here is EVIDENCE of absence in the indexed corpus -- dense 0 is not."""
    chunks = _chunks(phrase)
    if not chunks:
        return 0
    sql = "SELECT count(*) FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid WHERE docs_fts MATCH ?"
    params: list[Any] = [_phrase(" ".join(chunks))]
    if collections:
        sql += f" AND d.collection IN ({','.join('?' * len(collections))})"
        params += list(collections)
    con = _conn(readonly=True)
    try:
        return int(con.execute(sql, params).fetchone()[0])
    except sqlite3.OperationalError:
        return 0
    finally:
        con.close()


def ids_with_prefix(prefix: str, limit: int = 20000) -> list[str]:
    con = _conn(readonly=True)
    try:
        return [r[0] for r in con.execute(
            "SELECT id FROM docs WHERE id >= ? AND id < ? LIMIT ?",
            (prefix, prefix + "\uffff", limit))]
    finally:
        con.close()


def get_doc(id_: str) -> Optional[dict]:
    con = _conn(readonly=True)
    try:
        row = con.execute("SELECT id, collection, content, meta FROM docs WHERE id=?", (id_,)).fetchone()
    finally:
        con.close()
    if not row:
        return None
    try:
        md = json.loads(row[3]) if row[3] else {}
    except Exception:
        md = {}
    return {"id": row[0], "collection": row[1], "content": row[2], "metadata": md}
