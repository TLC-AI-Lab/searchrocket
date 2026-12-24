"""dense.py: the embedding leg, and the hybrid (dense + BM25) query the rocket's main lanes use.

Vectors live in <data_dir>/dense.db (SQLite, one row per chunk, float32 blob) and are
searched brute-force by cosine similarity. That is plenty for a personal corpus (tens of
thousands of chunks); swap in a vector database behind the same two functions if you
outgrow it.

Embeddings come from one configurable endpoint (embed:):
  api: openai   POST {endpoint}/embeddings        (OpenAI-compatible servers, LM Studio, vLLM...)
  api: ollama   POST {endpoint}/api/embed
  api: local    sentence-transformers model loaded in-process (no endpoint needed)
No embedder configured = the dense leg is off, and every hybrid lane runs BM25-only and
says so. Nothing pretends.
"""
from __future__ import annotations

import math
import sqlite3
import struct
from pathlib import Path
from typing import Optional

from . import config
from . import lexical as lx

_cfg = config.section("embed")
API = (_cfg.get("api") or "openai").lower()
ENDPOINT = (_cfg.get("endpoint") or "").rstrip("/") or None
MODEL = _cfg.get("model") or None
DB_PATH = Path(config.load()["data_dir"]) / "dense.db"
RRF_K = 60.0
_local_model = None


def available() -> tuple[bool, str]:
    if not MODEL:
        return False, "no embedder configured (embed.model)"
    if API in ("openai", "ollama") and not ENDPOINT:
        return False, "embed.endpoint not set"
    if API == "local":
        try:
            import sentence_transformers  # noqa: F401
        except Exception as exc:
            return False, f"sentence_transformers unavailable: {exc}"
    return True, f"{MODEL} via {API}"


def embed(texts: list[str]) -> list[list[float]]:
    global _local_model
    import requests
    if API == "local":
        if _local_model is None:
            from sentence_transformers import SentenceTransformer
            _local_model = SentenceTransformer(MODEL)
        return [list(map(float, v)) for v in _local_model.encode(texts)]
    headers = {"Content-Type": "application/json"}
    key = config.api_key(_cfg)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if API == "ollama":
        r = requests.post(f"{ENDPOINT}/api/embed", json={"model": MODEL, "input": texts},
                          headers=headers, timeout=120)
        r.raise_for_status()
        return r.json()["embeddings"]
    r = requests.post(f"{ENDPOINT}/embeddings", json={"model": MODEL, "input": texts},
                      headers=headers, timeout=120)
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS vec(id TEXT PRIMARY KEY, collection TEXT NOT NULL, v BLOB NOT NULL)")
    return con


def _pack(v: list[float]) -> bytes:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return struct.pack(f"{len(v)}f", *[x / n for x in v])


def _unpack(b: bytes) -> tuple[float, ...]:
    return struct.unpack(f"{len(b) // 4}f", b)


def upsert(collection: str, ids: list[str], contents: list[str], batch: int = 32) -> int:
    ok, why = available()
    if not ok:
        return 0
    con = _conn()
    n = 0
    for i in range(0, len(ids), batch):
        chunk = [(d, c) for d, c in zip(ids[i:i + batch], contents[i:i + batch]) if c]
        if not chunk:
            continue
        vecs = embed([c for _, c in chunk])
        with con:
            con.executemany("INSERT OR REPLACE INTO vec(id, collection, v) VALUES (?,?,?)",
                            [(d, collection, _pack(v)) for (d, _), v in zip(chunk, vecs)])
        n += len(chunk)
    con.close()
    return n


def delete_collection(collection: str) -> int:
    if not DB_PATH.exists():
        return 0
    con = _conn()
    with con:
        n = con.execute("DELETE FROM vec WHERE collection=?", (collection,)).rowcount
    con.close()
    return n


def search(query: str, collections: Optional[list[str]] = None, limit: int = 30) -> list[dict]:
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    if not DB_PATH.exists():
        return []
    q = _unpack(_pack(embed([query])[0]))
    con = _conn()
    sql, params = "SELECT id, collection, v FROM vec", []
    if collections:
        sql += f" WHERE collection IN ({','.join('?' * len(collections))})"
        params = list(collections)
    scored = []
    for id_, col, b in con.execute(sql, params):
        v = _unpack(b)
        if len(v) != len(q):
            continue
        scored.append((sum(a * b_ for a, b_ in zip(q, v)), id_))
    con.close()
    scored.sort(reverse=True)
    out = []
    for rank, (s, id_) in enumerate(scored[:limit], 1):
        doc = lx.get_doc(id_)
        if doc:
            doc.update(vector_score=round(s, 4), vec_rank=rank)
            out.append(doc)
    return out


class Router:
    """Hybrid query = dense + BM25, fused by reciprocal rank. Same dict shape everywhere:
    id, collection, content, metadata, score (+ vector_score / bm25 / lex_mode)."""

    def __init__(self):
        self.last_note = ""

    def query(self, text: str, collections: Optional[list[str]] = None, top_k: int = 30,
              min_score: float = 0.0, rerank: bool = False, graph_expand: bool = False) -> list[dict]:
        lists, notes = [], []
        ok, why = available()
        if ok:
            try:
                lists.append(search(text, collections, limit=top_k))
            except Exception as exc:
                notes.append(f"dense FAILED {type(exc).__name__}: {exc}")
                print(f"[DENSE] query failed: {exc}")
        else:
            notes.append(f"dense off: {why}")
        try:
            lists.append(lx.search(text, collections, limit=top_k))
        except Exception as exc:
            notes.append(f"bm25 FAILED {exc}")
        self.last_note = "; ".join(notes)
        by_id: dict[str, dict] = {}
        for L in lists:
            for rank, r in enumerate(L):
                e = by_id.setdefault(r["id"], dict(r, score=0.0))
                for k in ("vector_score", "vec_rank", "bm25", "lex_mode", "lex_rank"):
                    if r.get(k) is not None:
                        e[k] = r[k]
                e["score"] += 1.0 / (RRF_K + rank + 1)
        res = sorted(by_id.values(), key=lambda r: r["score"], reverse=True)
        return [r for r in res if r["score"] >= min_score][:top_k]

    def _graph_expand(self, seeds: list[dict], seen: set) -> list[dict]:
        """One hop over links a document declares in metadata (out_links / in_links:
        space-separated ids). Notes that link to each other are evidence for each other."""
        out = []
        for s in seeds:
            md = s.get("metadata") or {}
            for nid in ((md.get("out_links") or "") + " " + (md.get("in_links") or "")).split():
                if nid in seen:
                    continue
                doc = lx.get_doc(nid)
                if doc:
                    seen.add(nid)
                    doc["score"] = 0.0
                    out.append(doc)
        return out[:10]


_router: Router | None = None


def get_router() -> Router:
    global _router
    if _router is None:
        _router = Router()
    return _router

