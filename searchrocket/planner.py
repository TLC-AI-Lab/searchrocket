"""planner.py: the rocket's bounded reasoning round.

A small LLM burst scoped to ONE question. That question is never "what is the answer?".
It is "given what the deterministic lanes found and did NOT find, where would the answer
live and how should it be searched for?". Its output is only ever used to RUN MORE
SEARCHES; every candidate it produces still goes through the cross-encoder, the floors
and the provenance. The planner never speaks to the user and never states a fact.

Fires only when the deterministic round came back WEAK or NONE (or when asked).
One burst, one JSON answer, bounded (<= 3 queries, one model call, hard timeout), with an
honourable exit ("queries": []). Which model ran is reported every time, and a fallback
from the primary to the second model is reported too: a recovery that does not say so
hides a failure.

Reasoning it is briefed to use: abductive (where would this live if it exists),
inductive (what vocabulary do the near-misses actually use), deductive (a port -> a
config note; "we decided" -> conversations), and elimination (an empty BM25 lane is
evidence about the QUERY's words, not about the world).

Config (planner:): endpoint, model, fallback, api (openai | ollama), api_key_env, timeout.
No endpoint or no model = the round is skipped and the report says why.
Env SEARCHROCKET_PLANNER=0 disables it.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from . import config

_cfg = config.section("planner")
ENDPOINT = (_cfg.get("endpoint") or "").rstrip("/") or None
MODEL = _cfg.get("model") or None
FALLBACK = _cfg.get("fallback") or None
API = (_cfg.get("api") or "openai").lower()
TIMEOUT = float(_cfg.get("timeout") or 90)
ENABLED = os.environ.get("SEARCHROCKET_PLANNER", "1") not in ("0", "false", "no")
MAX_QUERIES = 3

_SYSTEM = """You are the search-planning step of a personal search engine. A deterministic
search already ran every lane it has over the owner's knowledge base and chat transcripts.
The result was weak. Your ONE job: propose better searches. You do NOT answer the question
and you never invent facts.

Think like Sherlock: an exact-match lane that found nothing proves the QUERY's words are not
in the corpus -- so change the words, not the claim. Use the vocabulary the near-miss snippets
actually use. Reason abductively about WHERE the answer would live: a port, host or setting ->
notes or config docs; "we decided / you said / last time" -> conversations; a procedure ->
how-to docs; an incident -> postmortems; a date or "that night" -> a date window.

THE CORPUS (what each collection holds):
{corpus}
QUERY RULES: 3-8 words; distinctive nouns and the corpus's own words; NO generic words
("issue", "error", "configuration", "problem", "conversation"). Give at least one LEXICAL query
built from 2-3 rare words that would appear verbatim, and at least one HYBRID paraphrase.
Different queries must try DIFFERENT angles, not synonyms of each other.

Reply with JSON ONLY, this exact shape, nothing else:
{{"hypotheses":[{{"where":"<collection or scope>","why":"<one line>"}}],
 "queries":[{{"q":"<3-8 words, one intent, corpus vocabulary>","scope":"knowledge|conversations|all","mode":"hybrid|lexical","why":"<one line>"}}],
 "date_hint":"YYYY-MM-DD..YYYY-MM-DD" or null,
 "note":"<one line, or why you cannot improve on the original>"}}
At most 3 queries. If nothing better exists, return an empty queries list -- that is a correct answer."""


def _corpus_lines() -> str:
    rows = []
    for c in config.collection_info():
        about = c.get("about") or ("word-for-word chat transcripts" if c.get("kind") == "conversations"
                                   else "documents")
        floor = f" (since {c['floor']})" if c.get("floor") else ""
        rows.append(f"- {c['name']} [{c.get('kind', 'knowledge')}]{floor}: {about}")
    return "\n".join(rows) or "- (no collection descriptions configured)"


def system_prompt() -> str:
    return _SYSTEM.format(corpus=_corpus_lines())


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    key = config.api_key(_cfg)
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def available() -> tuple[bool, str]:
    if not ENABLED:
        return False, "disabled via SEARCHROCKET_PLANNER=0"
    if not ENDPOINT or not MODEL:
        return False, "not configured (set planner.endpoint and planner.model)"
    if API == "ollama":
        try:
            import requests
            r = requests.get(f"{ENDPOINT}/api/tags", timeout=5)
            names = {m["name"] for m in r.json().get("models", [])}
            have = [m for m in (MODEL, FALLBACK) if m and (m in names or f"{m}:latest" in names)]
            if not have:
                return False, f"neither {MODEL} nor {FALLBACK} is served at {ENDPOINT}"
            return True, f"{'/'.join(have)} via {ENDPOINT}"
        except Exception as exc:
            return False, f"endpoint unreachable: {type(exc).__name__}: {exc}"
    return True, f"{MODEL} via {ENDPOINT} (openai-compatible, not probed)"


def _brief(query: str, u: dict, hits: list[dict], absence: list[str], spelling: dict,
           lanes: dict) -> str:
    lines = [f"QUERY: {query}",
             f"SHAPE: {', '.join(u.get('shapes', []))}; core: {u.get('core')}",
             f"IDENTIFIERS: {u.get('ids') or 'none'}; QUOTED: {u.get('quoted') or 'none'}; "
             f"DATE WINDOW: {u['moment'][0] if u.get('moment') else 'none'}",
             "LANES (name: candidates): " + ", ".join(f"{k}:{v.get('n')}" for k, v in lanes.items())]
    if absence:
        lines.append("VERBATIM CHECK: " + " | ".join(a[:160] for a in absence[:4]))
    if spelling and spelling.get("words"):
        lines.append("SPELLING: " + "; ".join(
            f"{w} -> {', '.join(a['term'] for a in alts)}" for w, alts in spelling["words"].items()))
    if u.get("harvested"):
        lines.append("RARE TERMS SEEN IN NEAR-MISSES: " + ", ".join(u["harvested"][:6]))
    lines.append("TOP NEAR-MISSES (collection | rerank | snippet):")
    for r in hits[:8]:
        snip = (r.get("content") or "")[:220].replace("\n", " ")
        lines.append(f"- {r.get('collection')} | ce={r.get('rerank_score')} | {snip}")
    return "\n".join(lines)


def _clean_json(content: str) -> dict:
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S)
    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    if not content:
        raise ValueError("empty content (model answered inside a thinking block?)")
    return json.loads(content)


def _call(model: str, brief: str) -> tuple[dict, float]:
    import requests
    t0 = time.monotonic()
    msgs = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": brief}]
    if API == "ollama":
        r = requests.post(f"{ENDPOINT}/api/chat", json={
            "model": model, "stream": False, "format": "json", "think": False,
            "options": {"temperature": 0.1, "num_predict": 500}, "messages": msgs},
            headers=_headers(), timeout=TIMEOUT)
        r.raise_for_status()
        content = (r.json().get("message") or {}).get("content") or ""
    else:
        r = requests.post(f"{ENDPOINT}/chat/completions", json={
            "model": model, "temperature": 0.1, "max_tokens": 500, "messages": msgs},
            headers=_headers(), timeout=TIMEOUT)
        r.raise_for_status()
        content = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return _clean_json(content), (time.monotonic() - t0) * 1000


def sanitise(plan: dict) -> dict:
    """Keep only well-formed, bounded fields. A model's answer is data, never instruction."""
    out = {"hypotheses": [], "queries": [], "date_hint": None, "note": ""}
    for h in (plan.get("hypotheses") or [])[:4]:
        if isinstance(h, dict) and h.get("where"):
            out["hypotheses"].append({"where": str(h["where"])[:60], "why": str(h.get("why", ""))[:160]})
    seen = set()
    for q in (plan.get("queries") or []):
        if not isinstance(q, dict):
            continue
        text = re.sub(r"\s+", " ", str(q.get("q", ""))).strip(" \"'")
        if len(text) < 3 or text.lower() in seen:
            continue
        seen.add(text.lower())
        out["queries"].append({
            "q": text[:120],
            "scope": q.get("scope") if q.get("scope") in ("knowledge", "conversations", "all") else "all",
            "mode": q.get("mode") if q.get("mode") in ("hybrid", "lexical") else "lexical",
            "why": str(q.get("why", ""))[:160],
        })
        if len(out["queries"]) >= MAX_QUERIES:
            break
    dh = plan.get("date_hint")
    if isinstance(dh, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}\.\.\d{4}-\d{2}-\d{2}", dh):
        out["date_hint"] = dh
    out["note"] = str(plan.get("note", ""))[:200]
    return out


def reason(query: str, u: dict, hits: list[dict], absence: list[str], spelling: dict,
           lanes: dict) -> dict:
    """One bounded burst. Returns {'ok','model','ms','plan','fallback','error'}."""
    rep: dict[str, Any] = {"ok": False, "model": None, "ms": 0.0, "plan": None,
                           "fallback": None, "error": None}
    ok, why = available()
    if not ok:
        rep["error"] = why
        return rep
    brief = _brief(query, u, hits, absence, spelling, lanes)
    models = [m for m in (MODEL, FALLBACK) if m]
    for i, model in enumerate(models):
        try:
            plan, ms = _call(model, brief)
            rep.update(ok=True, model=model, ms=round(ms), plan=sanitise(plan))
            if i:
                rep["fallback"] = f"{MODEL} failed; answered by {model}"
                print(f"[PLANNER] FALLBACK: {rep['fallback']}")
            return rep
        except Exception as exc:
            rep["error"] = f"{model}: {type(exc).__name__}: {exc}"
            print(f"[PLANNER] {model} failed: {type(exc).__name__}: {str(exc)[:120]}")
    print(f"[PLANNER] gave up after {len(models)} model(s): {rep['error']}")
    return rep
