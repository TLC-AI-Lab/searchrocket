"""rerank.py: one cross-encoder pass over the fused candidate pool.

Vector similarity ranks by embedding proximity, which is a weak proxy for "answers
this question". A cross-encoder scores (query, document) jointly and reorders the pool.

Measured on a small 8-query eval over a real personal corpus, pool of 30, MRR of the
known-correct document:

    baseline (vector only)              0.812
    ms-marco-MiniLM-L-6-v2              0.854   <- regressed one case
    ms-marco-MiniLM-L-12-v2             0.938
    BAAI/bge-reranker-base              1.000   <- no regressions

8 queries is a small sample and the gaps are near noise; what held is that every
reranker beat the baseline and bge led consistently. Measure on your own corpus.

DEVICE: CPU by default (about 1.5 s for 20 candidates). Set rerank.device: cuda in
the config when a GPU is actually free.

If reranking fails it says so loudly and returns the original order. It never returns
unreranked results as though they were ranked. Without sentence-transformers installed
the rocket still runs; its report says "rerank unavailable".

Config (rerank:): enabled, model, device, candidates, maxlen.
Env SEARCHROCKET_RERANK=0 disables it.
"""

from __future__ import annotations

import logging
import os
import time

from . import config

logger = logging.getLogger("searchrocket.rerank")

_cfg = config.section("rerank")
ENABLED = bool(_cfg.get("enabled", True)) and os.environ.get("SEARCHROCKET_RERANK", "1") not in ("0", "false", "no")
MODEL = _cfg.get("model") or "BAAI/bge-reranker-base"
CANDIDATES = int(_cfg.get("candidates") or 20)
MAXLEN = int(_cfg.get("maxlen") or 256)
DEVICE = _cfg.get("device") or "cpu"

_model = None
_load_error = None
_stats = {"calls": 0, "reranked": 0, "failures": 0, "last_ms": 0.0, "last_error": None}


def available() -> tuple[bool, str]:
    """Report whether reranking can run, and why not if it cannot."""
    if not ENABLED:
        return False, "disabled (config rerank.enabled or SEARCHROCKET_RERANK=0)"
    if _load_error:
        return False, f"model load failed: {_load_error}"
    try:
        import sentence_transformers  # noqa: F401
    except Exception as exc:
        return False, f"sentence_transformers unavailable: {exc}"
    state = "loaded" if _model is not None else "not yet loaded (lazy)"
    return True, f"{MODEL} on {DEVICE}, {state}, top-{CANDIDATES} @ maxlen {MAXLEN}"


def _get_model():
    global _model, _load_error
    if _model is not None:
        return _model
    if _load_error is not None:
        raise RuntimeError(f"reranker previously failed to load: {_load_error}")
    try:
        from sentence_transformers import CrossEncoder
        t0 = time.monotonic()
        _model = CrossEncoder(MODEL, device=DEVICE, max_length=MAXLEN)
        msg = (f"[RERANK] loaded {MODEL} on {DEVICE} "
               f"in {time.monotonic()-t0:.1f}s (maxlen={MAXLEN})")
        print(msg)
        logger.info(msg)
        return _model
    except Exception as exc:
        _load_error = str(exc)
        raise


def stats() -> dict:
    return dict(_stats)


def rerank(query: str, results: list[dict], top_k: int | None = None,
           candidates: int | None = None) -> list[dict]:
    """Reorder `results` by cross-encoder relevance to `query`.

    Each result gains `rerank_score` and `vector_rank`. Only the first
    CANDIDATES entries are rescored (the tail is already low-signal and
    rescoring it costs latency for no measured gain); the tail keeps its
    vector order and is appended after the reranked head.

    On ANY failure: logs loudly, records it in stats(), returns the input
    order unchanged. Never raises into the query path.
    """
    _stats["calls"] += 1
    if not results:
        return results
    ok, why = available()
    if not ok:
        # Not an error -- but never let a caller assume reranking happened.
        logger.debug("[RERANK] skipped: %s", why)
        return results

    n_cand = candidates or CANDIDATES
    head = results[:n_cand]
    tail = results[n_cand:]
    try:
        model = _get_model()
        pairs = [(query, r.get("content") or "") for r in head]
        t0 = time.monotonic()
        scores = model.predict(pairs)
        ms = (time.monotonic() - t0) * 1000
        _stats["last_ms"] = round(ms, 1)

        for i, r in enumerate(head):
            r["vector_rank"] = i + 1
            r["rerank_score"] = round(float(scores[i]), 4)
        head.sort(key=lambda r: r["rerank_score"], reverse=True)

        _stats["reranked"] += len(head)
        moved = sum(1 for new_i, r in enumerate(head) if r["vector_rank"] != new_i + 1)
        print(f"[RERANK] {len(head)} candidates in {ms:.0f}ms "
              f"({moved} reordered) via {MODEL}")
        out = head + tail
        return out[:top_k] if top_k else out
    except Exception as exc:
        _stats["failures"] += 1
        _stats["last_error"] = f"{type(exc).__name__}: {exc}"
        msg = (f"[RERANK] FAILED ({type(exc).__name__}: {exc}) -- returning "
               f"VECTOR-ONLY order. Results are NOT reranked.")
        print(msg)
        logger.error(msg)
        return results
