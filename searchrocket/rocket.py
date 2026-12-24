"""rocket.py: the search ROCKET.

A search ENGINE runs one method. The rocket fires every APPLICABLE lane at once, fuses
the candidates, reranks ONCE, applies floors, reasons over what came back (abductive,
inductive, elimination -- deterministically), and answers with an EVIDENCE THREAD plus
a full launch log.

Stages
  S0 UNDERSTAND  shape in {concept, chat, exact-id, moment, code} (multi-label) · anchors
                 (identifiers, quoted phrases, date window) · core query (recall filler stripped)
  S1 FAN-OUT     parallel lanes, each with a timeout, each logged:
                   knowledge   hybrid dense+BM25 over the knowledge collections
                   chats       hybrid over the conversation collections (always -- the usual miss)
                   verbatim    BM25 exact phrase per identifier/quoted phrase, ALL collections
                   phonetic /  the index's own vocabulary as a spell-checker (fuzzy.py)
                   trigram
                   timeline    a dated markdown log, sliced by the date window or grepped (optional)
                   codex       entity cards from a small SQLite table (optional)
                   codegrep    ripgrep -F over configured folders for identifiers (optional)
                   graph       1-hop expansion over links the top documents declare
  S2 FUSE        weighted RRF across lanes -> ONE cross-encoder rerank -> exact-phrase floor ->
                 moment floor -> superseded demotion -> top_k
  S3 REASON      inductive: harvest the corpus's own vocabulary from round-1 hits, one bounded
                 re-query · elimination: BM25 absence is EVIDENCE ("X occurs verbatim in no
                 indexed doc"), dense absence is not · confidence from lane agreement ·
                 planner round (planner.py) only when the verdict is weak
  S4 ANSWER      evidence thread per hit: provenance, timestamp, conversation neighbours
                 (before/after in the same conversation), timeline weld, linked notes
  S5 LOG         one JSON line per launch in <data_dir>/launches.jsonl; record_miss() appends
                 (query -> where the answer really was) to miss_ledger.jsonl so the eval set
                 grows from real misses

No silent failures: a lane that fails or is switched off says so in the launch log.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import re
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from . import config
from . import lexical as lx

logger = logging.getLogger("searchrocket.rocket")

_cfg = config.load()
_lanes = config.section("lanes")
_tune = config.section("tuning")
_DATA = Path(_cfg["data_dir"])
TIMELINE = Path(_lanes["timeline"]).expanduser() if _lanes.get("timeline") else None
CODEX_DB = Path(_lanes["codex"]).expanduser() if _lanes.get("codex") else None
GREP_ROOTS = [Path(p).expanduser() for p in (_lanes.get("codegrep") or [])]
LOG = _DATA / "launches.jsonl"
MISS_LEDGER = _DATA / "miss_ledger.jsonl"
CONV_COLLECTIONS = config.collections("conversations")
# earliest event in each conversation record -- "first" means "earliest in the record"
CORPUS_FLOORS = config.floors()
LANE_TIMEOUT = float(_tune.get("lane_timeout") or 25)
POOL = int(_tune.get("pool") or 30)
RRF_K = 60.0
TOOL_WEIGHT = float(_tune.get("tool_weight") or 0.75)
# The cross-encoder alone used to order the final list. On a vague query it scores every
# candidate ~0.01-0.03 (noise), so a note that two lanes agreed on lost to a random chat
# chunk and the fusion evidence was thrown away. The final order key is ce + BLEND * rrf_norm
# (rrf_norm = fused RRF score scaled to 0..1). A confident CE (0.7+) still dominates; a
# noise-level CE is decided by lane consensus. rerank_score itself is untouched (confidence
# and the planner floor read it).
RRF_BLEND = float(_tune.get("rrf_blend") if _tune.get("rrf_blend") is not None else 0.15)

# Generated index pages (a table of contents listing hundreds of notes' summary lines) get
# rated near 1.0 by the cross-encoder on almost any topic, and displace the note they merely
# point at. They stay retrievable, just down-weighted. Configure their id prefixes in
# tuning.pointer_prefixes.
POINTER_WEIGHT = float(_tune.get("pointer_weight") if _tune.get("pointer_weight") is not None else 0.6)
_PTR = [re.escape(p) for p in (_tune.get("pointer_prefixes") or [])]
_POINTER_RE = re.compile("^(?:" + "|".join(_PTR) + ")") if _PTR else None


def is_tool_output(md: Optional[dict]) -> bool:
    """Chat chunks that are tool output (not something a person said) weigh less."""
    md = md or {}
    return str(md.get("role", "")).lower() in ("tool", "tool_result", "function") or bool(md.get("tool_output"))


def _is_pointer(r: dict) -> bool:
    return bool(_POINTER_RE and _POINTER_RE.match(str(r.get("id", ""))))


def _order_key(r: dict) -> float:
    ce = r.get("rerank_score")
    return (ce if ce is not None else -1.0) + (RRF_BLEND * (r.get("rrf_norm") or 0.0) if ce is not None else 0.0)
LANE_WEIGHT = {"knowledge": 1.0, "chats": 1.0, "verbatim": 1.5, "harvest": 0.7,
               "graph": 0.8, "timeline": 0.0, "codex": 0.0, "codegrep": 0.0,
               "phonetic": 0.9, "trigram": 0.8, "corrected": 1.0}

# --------------------------------------------------------------------------
# S0 — understand
# --------------------------------------------------------------------------
_CHAT_RE = re.compile(
    r"\b(did we|have we|do we (?:have|know|still)|you (?:said|told|mentioned|wrote|suggested)|"
    r"we (?:said|decided|talked|discussed|agreed|chose|settled)|last time|remember when|i told you|"
    r"in (?:the|our|that|a) (?:chat|conversation|thread|session)|conversation|earlier today|"
    r"the other day|that night|what did (?:i|you|we) say)\b", re.I)
_CODE_RE = re.compile(
    r"\b(function|class|def|import|traceback|stack ?trace|exception|error message|bug in|"
    r"line \d+|regex|endpoint|route|handler|systemd unit|cron(?:tab)?)\b"
    r"|\.(py|js|ts|sh|json|yaml|yml|toml|html|css)\b", re.I)
_ID_RE = re.compile(r"""(?x)
    \b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b
  | \b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b
  | (?<![\w])(?:~|/|[A-Za-z]:\\)[\w./\\-]{3,}
  | \b[\w-]+\.(?:py|js|ts|sh|json|md|yaml|yml|toml|service|timer|conf|db|jsonl|log)\b
  | \b[A-Za-z]\w*(?:_\w+)+\b
  | \b[A-Za-z]\w*(?:-\w+)+\b
  | \b\w+=[^\s,;]+
  | (?<!\w):\d{4,5}\b
""")
_QUOTE_RE = re.compile(r'"([^"]{3,80})"|`([^`]{2,80})`')
_LEAD_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|so|hi)[,\s]+)?"
    r"(?:(?:what|where|when|how|which|who)\s+)?"
    r"(?:(?:does|did|do|is|was|were|have|has|had|can|could|would|should)\b)?\s*"
    r"(?:we|you|i|it)?\s*(?:ever|already|still|even)?\s*"
    r"(?:know|remember|recall|have|say|said|decide|decided|discuss|discussed|talk|talked|"
    r"mention|mentioned|find|set up|setup|build|built|document|documented|record|recorded|"
    r"figure out|figured out|tell me|show me|look up|search|pull up|dig up)?\s*"
    r"(?:(?:anything|something|any|about|of|on|that|the|our|my|where|what|if|whether|ever)\b\s*){0,3}", re.I)
_STOP = set("""a an and are as at be but by do does did for from how i in is it its of on or that
the this to was we what when where which who why will with you your our have has had can could
should would about into than then there these those over under vs me my us ever any anything
still even just really also too very like thing things stuff something""".split())
_MONTHS = {m: i for i, m in enumerate(
    ["", "january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"])}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items()) if m})


def _content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", text) if w.lower() not in _STOP]


def parse_moment(q: str, today: Optional[_dt.date] = None):
    """(label, from_iso, to_iso) or None. Deterministic date math only."""
    low = q.lower()
    today = today or _dt.date.today()
    D = _dt.timedelta
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", low)
    if m:
        d = _dt.date.fromisoformat(m.group(1))
        return (f"day {d}", (d - D(1)).isoformat(), (d + D(1)).isoformat())
    m = re.search(r"\b(\d{4})-(\d{2})\b(?!-\d)", low)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        end = (_dt.date(y + (mo == 12), (mo % 12) + 1, 1) - D(1))
        return (f"month {y}-{mo:02d}", f"{y}-{mo:02d}-01", end.isoformat())
    m = re.search(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
                  r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
                  r"(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s+(\d{4}))?\b", low)
    if m and m.group(1) == "may" and not (m.group(2) or m.group(3)):
        m = None   # "we may want" is not a date; "may 5" / "may 2026" is
    if m and m.group(1)[:3] in _MONTHS:
        mo = _MONTHS[m.group(1)[:3]]
        y = int(m.group(3)) if m.group(3) else (today.year if mo <= today.month else today.year - 1)
        if m.group(2):
            try:
                d = _dt.date(y, mo, int(m.group(2)))
                return (f"day {d}", (d - D(1)).isoformat(), (d + D(1)).isoformat())
            except ValueError:
                pass
        end = (_dt.date(y + (mo == 12), (mo % 12) + 1, 1) - D(1))
        return (f"month {y}-{mo:02d}", f"{y}-{mo:02d}-01", end.isoformat())
    if re.search(r"\byesterday\b", low):
        d = today - D(1)
        return ("yesterday", d.isoformat(), d.isoformat())
    if re.search(r"\b(?:today|earlier today|tonight)\b", low):
        return ("today", today.isoformat(), today.isoformat())
    m = re.search(r"\b(\d{1,2})\s+days?\s+ago\b", low)
    if m:
        d = today - D(int(m.group(1)))
        return (f"{m.group(1)} days ago", (d - D(1)).isoformat(), (d + D(1)).isoformat())
    m = re.search(r"\b(?:last|past)\s+(\d{1,2})\s+days\b", low)
    if m:
        return (f"last {m.group(1)} days", (today - D(int(m.group(1)))).isoformat(), today.isoformat())
    if re.search(r"\b(?:last|past|this)\s+week\b", low):
        return ("last week", (today - D(7)).isoformat(), today.isoformat())
    if re.search(r"\b(?:last|past)\s+month\b", low):
        first = today.replace(day=1)
        prev = first - D(1)
        return (f"last month {prev:%Y-%m}", prev.replace(day=1).isoformat(), prev.isoformat())
    if re.search(r"\bthis\s+month\b", low):
        return ("this month", today.replace(day=1).isoformat(), today.isoformat())
    return None


def understand(query: str) -> dict:
    q = query.strip()
    quoted = [x for tup in _QUOTE_RE.findall(q) for x in tup if x]
    ids = []
    for m in _ID_RE.finditer(q):
        tok = m.group(0).strip("`'\".,;:()")
        if len(tok) >= 3 and tok not in ids and tok.lower() not in _STOP:
            ids.append(tok)
    ids = [i for i in ids if i not in quoted][:6]
    moment = parse_moment(q)
    shapes = []
    if ids or quoted:
        shapes.append("exact-id")
    if _CHAT_RE.search(q):
        shapes.append("chat")
    if moment:
        shapes.append("moment")
    if _CODE_RE.search(q):
        shapes.append("code")
    if not shapes or ("moment" in shapes and len(shapes) == 1):
        shapes.append("concept")
    core = _LEAD_RE.sub("", q, count=1).strip(" ?!.")
    if len(core) < 3:
        core = q
    words = _content_words(core)
    return {"query": q, "core": core, "shapes": shapes, "ids": ids, "quoted": quoted,
            "moment": moment, "words": words}


# --------------------------------------------------------------------------
# S1 — lanes (each returns (candidates, note); candidates share the router's dict shape)
# --------------------------------------------------------------------------

def _lex_to_cand(l: dict, lane: str) -> dict:
    return {"id": l["id"], "collection": l["collection"], "content": l["content"],
            "metadata": l.get("metadata") or {}, "lex_mode": l.get("lex_mode"),
            "bm25": l.get("bm25"), "via": lane, "score": 0.0}


def _timed(fn, *a, **kw):
    """Run a lane and return (result, note, ms) -- measured INSIDE the thread,
    not from when the collector happened to look."""
    t = time.monotonic()
    res, note = fn(*a, **kw)
    return res, note, round((time.monotonic() - t) * 1000)


def lane_hybrid(router, core: str, collections: list[str], pool: int, lane: str):
    res = router.query(core, collections=collections, top_k=pool, min_score=0.0,
                       rerank=False, graph_expand=False)
    for r in res:
        r["via"] = lane
    return res, f"{len(res)} cand"


def lane_verbatim(lx, terms: list[str], all_cols: list[str], ts_window=None):
    out, notes = [], []
    for t in terms[:6]:
        hits = lx.search(t, all_cols, limit=10, ts_window=ts_window)
        hits = [h for h in hits if h.get("lex_mode") == "exact"]
        notes.append(f"`{t}`={len(hits)}")
        for h in hits:
            c = _lex_to_cand(h, "verbatim")
            c["verbatim_of"] = t
            out.append(c)
    return out, " ".join(notes) if notes else "no anchors"


def _load_timeline() -> list[tuple[str, list[str]]]:
    days, cur, buf = [], None, []
    if TIMELINE is None:
        return days
    try:
        text = TIMELINE.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return days
    for line in text.splitlines():
        m = re.match(r"^## (\d{4}-\d{2}-\d{2})\s*$", line)
        if m:
            if cur:
                days.append((cur, buf))
            cur, buf = m.group(1), []
        elif cur and line.startswith("- "):
            buf.append(line)
    if cur:
        days.append((cur, buf))
    return days


def lane_fuzzy(lx, exp: dict, core: str, all_cols: list[str], how: str, ts_window=None):
    """phase 2.5: BM25 over the core with each word swapped for its phonetic (or trigram)
    alternative. One query per (word, alt), bounded; every candidate says which spelling
    it was found under."""
    out, notes, n_q = [], [], 0
    for w, alts in exp.get("words", {}).items():
        for a in [x for x in alts if x["how"] == how][:2]:
            if n_q >= 4:
                break
            q = re.sub(rf"\b{re.escape(w)}\b", a["term"], core, flags=re.I)
            n_q += 1
            hits = lx.search(q, all_cols, limit=8, ts_window=ts_window)
            notes.append(f"{w}→{a['term']}={len(hits)}")
            for h in hits:
                c = _lex_to_cand(h, how)
                c["spelling"] = f"{w}→{a['term']}"
                out.append(c)
    return out, (" ".join(notes) if notes else "no alternatives")




def lane_timeline(u: dict, max_lines: int = 30):
    days = _load_timeline()
    if not days:
        return [], ("timeline lane off (lanes.timeline not set)" if TIMELINE is None
                    else f"timeline file missing or empty: {TIMELINE}")
    out = []
    mom = u["moment"]
    # Term choice: identifiers + quoted phrases + the two RAREST known content words
    # (corpus df from the vocab). "Longest word" picked generic ones ("backend") and
    # grepped 41 unrelated timeline lines (2026-09-06). Unknown words (df=0, likely
    # misspelled) are skipped here; the spelling lanes handle those.
    _rare = []
    try:
        from . import fuzzy as _fz
        _con = lx.DB_PATH.exists() and lx._conn(readonly=True)
        if _con:
            _cands = [(_fz._df(_con, w.lower()), w.lower()) for w in u.get("tl_words", u["words"]) if len(w) >= 5]
            _con.close()
            _rare = [w for d, w in sorted(_cands) if d > 0][:2]
    except Exception:
        _rare = []
    if not _rare:
        _rare = [w.lower() for w in sorted(u["words"], key=len, reverse=True)[:2]]
    terms = [w.lower() for w in (u["ids"] + u["quoted"])] + _rare
    if mom:
        _, d0, d1 = mom
        for date, lines in days:
            if d0 <= date <= d1:
                sel = lines
                if len(lines) > 12 and terms:
                    sel = [l for l in lines if any(t in l.lower() for t in terms)] or lines[:12]
                out.append(f"## {date}")
                out.extend(sel[:14])
        note = f"window {d0}..{d1}"
    else:
        if not terms:
            return [], "no terms"
        for date, lines in days:
            sel = [l for l in lines if any(t in l.lower() for t in terms if len(t) >= 4)]
            if sel:
                out.append(f"## {date}")
                out.extend(sel[:4])
        note = "term grep " + ", ".join(terms[:3])
    return out[:max_lines], f"{note}: {len(out)} lines"


def lane_codex(u: dict):
    if CODEX_DB is None:
        return [], "entity-card lane off (lanes.codex not set)"
    if not CODEX_DB.exists():
        return [], f"entity-card db missing: {CODEX_DB}"
    names = set()
    for w in u["words"] + u["ids"]:
        names.add(w.lower())
        names.add(w.lower().replace("-", "_"))
        names.add(w.lower().replace(" ", "_"))
    if not names:
        return [], "no words"
    try:
        con = sqlite3.connect(f"file:{CODEX_DB}?mode=ro", uri=True)
        qs = ",".join("?" * len(names))
        rows = con.execute(f"SELECT name, etype, card FROM entities WHERE lower(name) IN ({qs}) LIMIT 4",
                           list(names)).fetchall()
        con.close()
    except Exception as exc:
        return [], f"codex error {exc}"
    return [{"name": n, "etype": e, "card": (c or "")[:320]} for n, e, c in rows], f"{len(rows)} card(s)"


def lane_codegrep(terms: list[str]):
    roots = [str(p) for p in GREP_ROOTS if p.exists()]
    if not roots:
        return [], "code grep lane off (lanes.codegrep not set or paths missing)"
    out = []
    for t in terms[:3]:
        cmd = ["rg", "-n", "-F", "-i", "--max-count", "2", "--max-columns", "180",
               "-g", "!*.bak*", "-g", "!*.pyc", "-g", "!__pycache__", "-g", "!*.log", "-g", "!*.jsonl",
               t] + roots
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            for line in r.stdout.splitlines()[:6]:
                out.append(line.replace(str(Path.home()), "~"))
        except Exception as exc:
            out.append(f"(rg failed for {t}: {exc})")
    return out[:10], f"{len(out)} line(s)"


# --------------------------------------------------------------------------
# S2 — fuse
# --------------------------------------------------------------------------

def fuse(lanes: dict[str, list[dict]], chat_shape: bool) -> list[dict]:
    by_id: dict[str, dict] = {}
    for lane, cands in lanes.items():
        w = LANE_WEIGHT.get(lane, 1.0)
        if lane == "chats" and chat_shape:
            w += 0.3
        for rank, c in enumerate(cands):
            if not c.get("id"):
                continue
            entry = by_id.get(c["id"])
            if entry is None:
                entry = dict(c)
                entry["rrf"] = 0.0
                entry["lanes"] = []
                entry["lane_ranks"] = {}
                md = c.get("metadata") or {}
                if md.get("superseded") and entry.get("superseded") is None:
                    entry["superseded"] = True           # a newer note replaces this one
                    entry["superseded_by"] = md.get("superseded_by")
                by_id[c["id"]] = entry
            entry["rrf"] += w / (RRF_K + rank + 1)
            if lane not in entry["lanes"]:
                entry["lanes"].append(lane)
            entry["lane_ranks"][lane] = rank + 1
            for k in ("lex_mode", "verbatim_of", "vector_score", "vec_rank", "lex_rank", "superseded", "superseded_by", "spelling"):
                if c.get(k) is not None and entry.get(k) is None:
                    entry[k] = c[k]
    fused = sorted(by_id.values(), key=lambda r: r["rrf"], reverse=True)
    top = fused[0]["rrf"] if fused else 0.0
    for r in fused:
        r["score"] = round(r["rrf"] / top, 4) if top else 0.0
        r["rrf_norm"] = r["score"]
    return fused


def _ts_of(r: dict) -> str:
    md = r.get("metadata") or {}
    return str(md.get("ts") or md.get("created_at") or "")[:10]


def floors(results: list[dict], top_k: int, moment, notes: list[str]) -> list[dict]:
    if len(results) <= top_k:
        return results
    head, tail = results[:top_k], results[top_k:]
    # exact-phrase floor: guarantee up to 2 verbatim hits
    _derived = ("harvest", "planner", "phonetic", "trigram")
    exact_ids = {r["id"] for r in results
                 if r.get("verbatim_of")
                 or (r.get("lex_mode") == "exact" and r.get("via") not in _derived
                     and not any(l in _derived for l in (r.get("lanes") or [])[:1]))}
    if exact_ids:
        in_head = sum(1 for r in head if r["id"] in exact_ids)
        want = min(2, len(exact_ids), top_k)
        missing = [r for r in tail if r["id"] in exact_ids and not r.get("superseded")][:max(0, want - in_head)]
        if missing:
            n = len(missing)
            drop = set()
            for r in reversed(head):
                if n and r["id"] not in exact_ids:
                    drop.add(r["id"]); n -= 1
            head = [r for r in head if r["id"] not in drop] + missing
            for r in missing:
                r["promoted"] = "exact floor"
            notes.append(f"exact floor promoted {len(missing)}")
    # moment floor: guarantee ≥1 hit inside the window when one exists in the pool
    if moment:
        _, d0, d1 = moment
        inwin = lambda r: d0 <= _ts_of(r) <= d1 if _ts_of(r) else False
        if not any(inwin(r) for r in head):
            cand = next((r for r in tail if inwin(r)), None)
            if cand:
                victim = next((r for r in reversed(head) if not r.get("promoted")), None)
                if victim:
                    head = [r for r in head if r is not victim] + [cand]
                    cand["promoted"] = "moment floor"
                    notes.append("moment floor promoted 1")
    head_ids = {r["id"] for r in head}
    return head + [r for r in results if r["id"] not in head_ids]


# --------------------------------------------------------------------------
# S3 — reason (deterministic)
# --------------------------------------------------------------------------

_HARVEST_NOISE = re.compile(r"^(?:mcp__|tool_(?:use|result)|toolu_|bash|python3?|"
                            r"home/|/home|c:\\|users?/|exec|action=|lang=)", re.I)


def harvest_terms(hits: list[dict], u: dict, n: int = 2) -> list[str]:
    """Inductive: the corpus's own vocabulary. Identifier-shaped or Capitalised tokens
    that recur across the top hits and are NOT in the query."""
    qlow = u["query"].lower()
    freq: dict[str, int] = {}
    for h in hits[:5]:
        seen = set()
        text = re.sub(r"\[REDACTED:[^\]]*\]", " ", h.get("content") or "")   # never harvest a redaction marker
        for tok in _ID_RE.findall(text):
            tok = tok.strip("`'\".,;:()")
            if len(tok) < 5 or tok.lower() in qlow or tok.lower() in _STOP:
                continue
            if re.fullmatch(r"[\d.:]+", tok) or _HARVEST_NOISE.match(tok):
                continue
            if len(tok) > 40 or re.search(r'[<>="|&?%{}]', tok):
                continue   # markup / URL query garbage from tool results
            seen.add(tok)
        for tok in seen:
            freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    return [t for t, c in ranked if c >= 2][:n] or [t for t, _ in ranked[:1]]


def absence_statements(lx, u: dict, all_cols: list[str], total_docs: int) -> list[str]:
    out = []
    for t in (u["ids"] + u["quoted"])[:6]:
        n = lx.count_exact(t, all_cols)
        if n == 0:
            floors_txt = ", ".join(f"{k}≥{v}" for k, v in CORPUS_FLOORS.items())
            out.append(f"`{t}` occurs verbatim in NO indexed doc ({total_docs:,} docs, "
                       f"{len(all_cols)} collections" + (f"; record floors {floors_txt}" if floors_txt else "") + "). "
                       f"BM25 absence is evidence; try a different spelling/alias, or it was never written down.")
        else:
            out.append(f"`{t}` occurs verbatim in {n} indexed doc(s)")
    return out


def confidence(final: list[dict], lanes_ran: dict) -> tuple[str, str]:
    if not final:
        return "none", "no lane returned a candidate"
    top = final[0]
    ce = top.get("rerank_score")
    agree = len(top.get("lanes", []))
    if (ce is not None and ce >= 0.7 and agree >= 2) or top.get("verbatim_of"):
        return "strong", f"top hit: rerank {ce}, {agree} lane(s) agree{', verbatim match' if top.get('verbatim_of') else ''}"
    if (ce is not None and ce >= 0.4) or agree >= 2:
        return "moderate", f"top hit: rerank {ce}, {agree} lane(s) agree"
    empty = [k for k, v in lanes_ran.items() if v.get("n") == 0]
    return "weak", f"top rerank {ce}, {agree} lane(s); empty lanes: {empty or 'none'} — reshape the query (vocabulary, scope, or date)"


# --------------------------------------------------------------------------
# S4 — evidence thread helpers
# --------------------------------------------------------------------------

def _neighbours(lx, r: dict) -> list[tuple[str, str]]:
    """(before, after) messages in the same conversation. Conversation chunk ids follow
    the scheme '<conversation id>::<message number>' (the ingest command writes them)."""
    id_ = r.get("id") or ""
    m = re.match(r"(.+)::(\d+)$", id_)
    if not m:
        return []
    prefix, line = f"{m.group(1)}::", int(m.group(2))
    try:
        ids = lx.ids_with_prefix(prefix)
    except Exception:
        return []
    others = sorted((int(i.rsplit("::", 1)[1]), i) for i in ids
                    if i != id_ and i.rsplit("::", 1)[1].isdigit())
    before = [i for k, i in others if k < line][-1:]
    after = [i for k, i in others if k > line][:1]
    out = []
    for tag, lst in (("before", before), ("after", after)):
        for i in lst:
            doc = lx.get_doc(i)
            if doc:
                out.append((tag, doc["content"][:150].replace("\n", " ")))
    return out


def _timeline_weld(r: dict, tl_days) -> Optional[str]:
    md = r.get("metadata") or {}
    sid = str(md.get("session_id") or md.get("conversation_id") or "")
    if len(sid) < 8:
        return None
    key = sid[:8]
    fallback = None
    for date, lines in tl_days:
        for l in lines:
            if key in l:
                if "session " + key in l:
                    return f"{date} · {l[:150]}"
                fallback = fallback or f"{date} · {l[:150]} (memory born in this session)"
    return fallback


def _title(r: dict) -> str:
    md = r.get("metadata") or {}
    return (md.get("name") or md.get("title") or md.get("filename") or md.get("ki_name")
            or md.get("section_title") or r.get("id", "untitled"))


# --------------------------------------------------------------------------
# launch
# --------------------------------------------------------------------------

def launch(query: str, top_k: int = 8, scope: Optional[str] = None,
           window: Optional[tuple[str, str]] = None, reason: str = "auto") -> dict:
    from . import lexical as lx
    from . import rerank as rr
    from .dense import get_router
    t0 = time.monotonic()
    u = understand(query)
    if window:
        u["moment"] = (f"window {window[0]}..{window[1]}", window[0], window[1])
        if "moment" not in u["shapes"]:
            u["shapes"].append("moment")
    router = get_router()
    all_cols = config.collections() or sorted(lx.stats().get("by_collection", {}))
    # Without a config, a collection ingested from .jsonl chat files counts as conversations.
    conv_names = CONV_COLLECTIONS or [c for c in all_cols if lx.get_state(f"kind:{c}") == "conversations"]
    know_cols = [c for c in all_cols if c not in conv_names]
    conv_cols = [c for c in conv_names if c in all_cols]
    if scope == "conversations":
        know_cols = []
    elif scope == "knowledge":
        conv_cols = []
    lanes_ran: dict[str, dict] = {}
    lanes: dict[str, list[dict]] = {}
    side: dict[str, Any] = {}
    ts_window = (u["moment"][1], u["moment"][2]) if u["moment"] else None

    # --- phase 2.5: spelling against the corpus's own vocabulary (never the query's ids)
    exp = {"words": {}, "corrections": {}, "variants": {}, "corrected": u["core"], "note": ""}
    try:
        from . import fuzzy as _fz
        _prot = set()
        for tok in u["ids"] + u["quoted"]:
            _prot.update(re.findall(r"[a-z]{4,}", tok.lower()))
        exp = _fz.expand(u["core"], protected=_prot)
    except Exception as _exc:
        exp["note"] = f"fuzzy failed: {type(_exc).__name__}: {_exc}"
    rerank_core = exp["corrected"] if exp.get("corrections") else u["core"]
    u["tl_words"] = _content_words(rerank_core)

    jobs = {}
    with ThreadPoolExecutor(max_workers=7) as ex:
        if know_cols:
            jobs["knowledge"] = ex.submit(_timed, lane_hybrid, router, u["core"], know_cols, POOL, "knowledge")
        if conv_cols:
            jobs["chats"] = ex.submit(_timed, lane_hybrid, router, u["core"], conv_cols, POOL, "chats")
        if u["ids"] or u["quoted"]:
            jobs["verbatim"] = ex.submit(_timed, lane_verbatim, lx, u["ids"] + u["quoted"], all_cols, ts_window)
            if "exact-id" in u["shapes"] or "code" in u["shapes"]:
                jobs["codegrep"] = ex.submit(_timed, lane_codegrep, u["ids"] + u["quoted"])
        jobs["timeline"] = ex.submit(_timed, lane_timeline, u)
        jobs["codex"] = ex.submit(_timed, lane_codex, u)
        if exp.get("words"):
            if any(a["how"] == "phonetic" for alts in exp["words"].values() for a in alts):
                jobs["phonetic"] = ex.submit(_timed, lane_fuzzy, lx, exp, u["core"], all_cols, "phonetic", ts_window)
            if any(a["how"] == "trigram" for alts in exp["words"].values() for a in alts):
                jobs["trigram"] = ex.submit(_timed, lane_fuzzy, lx, exp, u["core"], all_cols, "trigram", ts_window)
        if exp.get("corrections") and (know_cols or conv_cols):
            jobs["corrected"] = ex.submit(_timed, lane_hybrid, router, exp["corrected"],
                                          (know_cols + conv_cols), POOL, "corrected")
        for name, fut in jobs.items():
            t1 = time.monotonic()
            try:
                res, note, ms = fut.result(timeout=LANE_TIMEOUT)
                if name in ("timeline", "codex", "codegrep"):
                    side[name] = res
                else:
                    lanes[name] = res
                lanes_ran[name] = {"n": len(res), "ms": ms, "note": note}
            except Exception as exc:
                lanes_ran[name] = {"n": 0, "ms": round((time.monotonic() - t1) * 1000),
                                   "note": f"FAILED {type(exc).__name__}: {exc}"}
                logger.error("[ROCKET] lane %s failed: %s", name, exc)

    # graph expansion of the top memory hits (needs the reranker to be comparable)
    try:
        seeds = [r for r in fuse(lanes, "chat" in u["shapes"])[:8]
                 if (r.get("metadata") or {}).get("out_links") or (r.get("metadata") or {}).get("in_links")][:3]
        if seeds and rr.available()[0]:
            seen = {r["id"] for L in lanes.values() for r in L}
            extra = router._graph_expand(seeds, seen)
            if extra:
                for e in extra:
                    e["via"] = "graph"
                lanes["graph"] = extra
            lanes_ran["graph"] = {"n": len(extra), "ms": 0, "note": f"from {len(seeds)} memory seed(s)"}
    except Exception as exc:
        lanes_ran["graph"] = {"n": 0, "ms": 0, "note": f"FAILED {exc}"}

    fused = fuse(lanes, "chat" in u["shapes"])

    # S3 inductive round: harvest vocabulary, one bounded lexical re-query
    harvested = harvest_terms(fused, u)
    if harvested:
        core_word = max(u["words"], key=len) if u["words"] else ""
        hv = []
        for h in harvested:
            q2 = f"{core_word} {h}".strip()
            for l in lx.search(q2, all_cols, limit=8, ts_window=ts_window):
                c = _lex_to_cand(l, "harvest"); c["harvest_q"] = q2; hv.append(c)
        lanes["harvest"] = hv
        lanes_ran["harvest"] = {"n": len(hv), "ms": 0, "note": "terms " + ", ".join(harvested)}
        fused = fuse(lanes, "chat" in u["shapes"])

    pool = fused[:POOL]
    notes: list[str] = []
    did_rerank = False
    ok, why = rr.available()
    if ok and pool:
        pool = rr.rerank(rerank_core, pool, candidates=len(pool))
        did_rerank = pool and pool[0].get("rerank_score") is not None
        if not did_rerank:
            notes.append(f"rerank did not run: {rr.stats().get('last_error')}")
    else:
        notes.append(f"rerank unavailable: {why}")
    # Utterance weight: tool output in a chat transcript is not something a person said.
    if did_rerank:
        _ito = is_tool_output
        _n_tool = 0
        for _r in pool:
            if _r.get("rerank_score") is not None and _ito(_r.get("metadata")) and not _r.get("tool_demoted"):
                _r["rerank_score"] = round(_r["rerank_score"] * TOOL_WEIGHT, 4)
                _r["tool_demoted"] = True
                _n_tool += 1
        if _n_tool:
            pool.sort(key=_order_key, reverse=True)
            notes.append(f"utterance weight: {_n_tool} tool-output doc(s) x{TOOL_WEIGHT}")
        if POINTER_WEIGHT < 1.0:
            _n_ptr = 0
            for _r in pool:
                if _r.get("rerank_score") is not None and _is_pointer(_r) and not _r.get("pointer_demoted"):
                    _r["rerank_score"] = round(_r["rerank_score"] * POINTER_WEIGHT, 4)
                    _r["pointer_demoted"] = True
                    _n_ptr += 1
            if _n_ptr:
                pool.sort(key=_order_key, reverse=True)
                notes.append(f"pointer weight: {_n_ptr} index-page doc(s) x{POINTER_WEIGHT}")
        if RRF_BLEND > 0:
            pool.sort(key=_order_key, reverse=True)
            notes.append(f"order = ce + {RRF_BLEND} x rrf_norm (lane consensus)")

    pool = floors(pool, top_k, u["moment"], notes)
    if any(r.get("superseded") for r in pool):
        pool.sort(key=lambda r: 1 if r.get("superseded") else 0)
        notes.append("superseded docs demoted")
    final = pool[:top_k]

    total_docs = sum(v for v in lx.stats().get("by_collection", {}).values())
    absence = absence_statements(lx, u, all_cols, total_docs)
    verdict, vwhy = confidence(final, lanes_ran)

    # --- S3b: bounded planner round ---------------------------------------------
    # Only when the deterministic round is WEAK/NONE (or reason="on"). The planner
    # proposes searches; it never answers. Its candidates are reranked with the
    # same cross-encoder and merged on that score, then the floors re-apply.
    planner = None
    reason = (reason or "auto").lower()
    # Trigger on CONFIDENCE, not only on the verdict label: several lanes agreeing on
    # something irrelevant is not an answer, so a low top rerank score also fires the round.
    _top_ce = (final[0].get("rerank_score") if final else None)
    _unconfident = verdict in ("weak", "none") or (_top_ce is not None and _top_ce < 0.4)
    if reason == "on" or (reason == "auto" and _unconfident):
        try:
            from . import planner as _planner
            u["harvested"] = harvested
            planner = _planner.reason(u["query"], u, pool[:8], absence, exp, lanes_ran)
            added: list[dict] = []
            if planner.get("ok") and planner["plan"]["queries"]:
                seen = {r["id"] for r in pool}
                _by_id = {r["id"]: r for r in pool}
                confirmed: list[dict] = []   # pool docs a planner lexical query re-found: confirmation, not a dup
                planner_found: dict[str, list[dict]] = {}   # per planner lexical query -> (cand, lex_mode) it found
                scope_cols = {"knowledge": know_cols or all_cols, "conversations": conv_cols or conv_names,
                              "all": all_cols}
                for q in planner["plan"]["queries"]:
                    cols = scope_cols.get(q["scope"], all_cols)
                    try:
                        if q["mode"] == "hybrid":
                            cands, _ = lane_hybrid(router, q["q"], cols, 15, "planner")
                        else:
                            cands = [_lex_to_cand(h, "planner") for h in lx.search(q["q"], cols, limit=15, ts_window=ts_window)]
                    except Exception as _exc:
                        print(f"[PLANNER] query {q['q']!r} failed: {type(_exc).__name__}: {_exc}")
                        cands = []
                    q["found"] = len(cands)
                    for c in cands:
                        if c["id"] in seen:
                            _p = _by_id.get(c["id"])
                            if _p is not None and q["mode"] == "lexical" and c.get("lex_mode") in ("exact", "all"):
                                planner_found.setdefault(q["q"], []).append((_p, c["lex_mode"]))
                                if not _p.get("planner_q"):
                                    _p["planner_q"], _p["planner_mode"], _p["planner_lex_mode"] = q["q"], "lexical", c["lex_mode"]
                                    if "planner" not in (_p.get("lanes") or []):
                                        _p.setdefault("lanes", []).append("planner")
                                    confirmed.append(_p)
                            continue
                        seen.add(c["id"])
                        if q["mode"] == "lexical" and c.get("lex_mode") in ("exact", "all"):
                            planner_found.setdefault(q["q"], []).append((c, c["lex_mode"]))
                        c.update({"lanes": ["planner"], "lane_ranks": {"planner": len(added) + 1},
                                  "planner_q": q["q"], "planner_mode": q["mode"], "via": "planner", "rrf": 0.0})
                        added.append(c)
                planner["added"] = len(added)
                planner["confirmed"] = len(confirmed)
                if added or confirmed:
                    if rr.available()[0]:
                        added = rr.rerank(rerank_core, added, candidates=len(added))
                    for c in added:
                        c["score"] = round(float(c.get("rerank_score") or 0.0), 4)
                    merged = list(final) + added
                    merged.sort(key=_order_key, reverse=True)
                    final = floors(merged, top_k, u["moment"], notes)[:top_k]
                    # Planner floor: a candidate that contains EVERY word of a planner lexical
                    # query (lex_mode exact/all) is the round's strongest evidence -- the
                    # cross-encoder scores vague queries near zero for everything, so up to 2
                    # get a guaranteed slot. One candidate per query, exact phrase before
                    # all-words, pointer pages excluded. They displace the weakest results,
                    # never the strongest.
                    _in = {r["id"] for r in final}
                    # One promotion per planner lexical query: prefer the doc whose NAME is the
                    # query (a slug hit), then an exact-phrase hit, then all-words, then rerank.
                    _bf, _taken = [], set()
                    for _q, _lst in planner_found.items():
                        # a doc already confident (rerank >= 0.3) needs no floor; one sitting low in
                        # `final` (or absent) is exactly what the floor is for -> it gets MOVED up
                        _opts = [(c, lm) for c, lm in _lst if c["id"] not in _taken
                                 and (c.get("rerank_score") or 0.0) < 0.3
                                 and not _is_pointer(c)]
                        if not _opts:
                            continue
                        _opts.sort(key=lambda t: (
                            str((t[0].get("metadata") or {}).get("name", "")).lower() != _q.lower(),
                            t[1] != "exact", -(t[0].get("rerank_score") or 0.0)))
                        c = _opts[0][0]
                        c["promoted"] = "planner floor"; c["planner_q"] = _q; c["lex_mode"] = _opts[0][1]
                        _taken.add(c["id"]); _bf.append(c)
                        if len(_bf) == 2:
                            break
                    if _bf:
                        # Placement: after every CONFIDENT hit (rerank >= 0.3), before the
                        # low-confidence tail. On a vague query (everything < 0.3) that is
                        # the top; on a strong query the confident hits stay ahead.
                        _bf_ids = {c["id"] for c in _bf}
                        _strong = [r for r in final if (r.get("rerank_score") or 0.0) >= 0.3 and r["id"] not in _bf_ids]
                        _rest = [r for r in final if (r.get("rerank_score") or 0.0) < 0.3 and r["id"] not in _bf_ids]
                        final = (_strong + _bf + _rest)[:top_k]
                        notes.append(f"planner floor promoted {len(_bf)} (after {len(_strong)} confident hit(s))")
                    planner["survived"] = sum(1 for r in final if r.get("via") == "planner")
                    planner["verdict_before"] = verdict
                    verdict, vwhy = confidence(final, lanes_ran)
                    vwhy += " (after planner round)"
                else:
                    planner["survived"] = 0
            lanes_ran["planner"] = {"n": planner.get("added", 0), "ms": planner.get("ms", 0),
                                "note": (planner.get("model") or "not run") + (" FALLBACK" if planner.get("fallback") else "")
                                        + (f"; {planner['error'][:80]}" if planner.get("error") and not planner.get("ok") else "")}
        except Exception as _exc:
            print(f"[PLANNER] round failed: {type(_exc).__name__}: {_exc}")
            lanes_ran["planner"] = {"n": 0, "ms": 0, "note": f"FAILED {type(_exc).__name__}"}
    tl_days = _load_timeline() if any(r["collection"] in conv_names for r in final) else []
    for r in final:
        if r["collection"] in conv_names:
            r["neighbours"] = _neighbours(lx, r)
            r["weld"] = _timeline_weld(r, tl_days)
        md = r.get("metadata") or {}
        rel = ((md.get("out_links") or "") + " " + (md.get("in_links") or "")).split()
        if rel:
            r["related"] = list(dict.fromkeys(rel))[:6]

    report = {
        "query": u["query"], "core": u["core"], "shapes": u["shapes"], "ids": u["ids"],
        "quoted": u["quoted"], "moment": u["moment"], "lanes": lanes_ran, "fused": len(fused),
        "reranked": bool(did_rerank), "notes": notes, "harvested": harvested,
        "verdict": verdict, "verdict_why": vwhy, "absence": absence, "side": side,
        "spelling": exp, "planner": planner, "reason_mode": reason,
        "results": final, "ms": round((time.monotonic() - t0) * 1000),
    }
    _log(report)
    return report


def _log(report: dict) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in report.items() if k not in ("results", "side")}
        slim["top"] = [{"id": r["id"], "collection": r["collection"], "lanes": r.get("lanes"),
                        "ce": r.get("rerank_score"), "promoted": r.get("promoted")}
                       for r in report["results"][:5]]
        slim["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(slim, default=str) + "\n")
    except Exception as exc:
        print(f"[ROCKET] launch log FAILED: {exc}")
        logger.error("[ROCKET] launch log failed: %s", exc)


def record_miss(query: str, location: str, note: str = "") -> str:
    """The MISS LEDGER: when the human supplies where the answer actually was,
    record (query -> location) so the eval set grows from real misses."""
    MISS_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "query": query, "location": location, "note": note}
    with open(MISS_LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    n = sum(1 for _ in open(MISS_LEDGER, encoding="utf-8"))
    return f"recorded miss #{n}: {query!r} -> {location!r}"


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------

def render(rep: dict, top_k: int) -> str:
    L = [f'=== 🚀 ROCKET: "{rep["query"]}" ===',
         f"Shape: {', '.join(rep['shapes'])} · core: \"{rep['core']}\""
         + (f" · ids: {rep['ids']}" if rep['ids'] else "")
         + (f" · quoted: {rep['quoted']}" if rep['quoted'] else "")
         + (f" · moment: {rep['moment'][0]} [{rep['moment'][1]}..{rep['moment'][2]}]" if rep['moment'] else ""),
         "Lanes:  " + " | ".join(f"{k}:{v['n']} ({v['ms']}ms{'; ' + v['note'] if v.get('note') else ''})"
                                 for k, v in rep["lanes"].items()),
         f"Fusion: {rep['fused']} candidates → {'reranked' if rep['reranked'] else 'NOT reranked'}"
         + (f" · {'; '.join(rep['notes'])}" if rep["notes"] else "")
         + (f" · harvested: {rep['harvested']}" if rep["harvested"] else ""),
         f"Verdict: {rep['verdict'].upper()} — {rep['verdict_why']}"]
    _sp = rep.get("spelling") or {}
    if _sp.get("words"):
        from . import fuzzy as _fz
        L.append("Spelling: " + _fz.describe(_sp)
                 + (f" ⇒ searched as \"{_sp['corrected']}\"" if _sp.get("corrections") else ""))
    elif _sp.get("note"):
        L.append(f"Spelling: {_sp['note']}")
    _b = rep.get("planner")
    if _b:
        if _b.get("ok"):
            _p = _b["plan"]
            L.append(f"Planner round ({_b['model']}{' FALLBACK' if _b.get('fallback') else ''}, {_b['ms']} ms): "
                     + ("; ".join(f"{h['where']} — {h['why']}" for h in _p["hypotheses"]) or "no hypothesis"))
            for q in _p["queries"]:
                L.append(f"   ↪ \"{q['q']}\" [{q['scope']}/{q['mode']}] found {q.get('found', 0)} — {q['why']}")
            L.append(f"   ⇒ added {_b.get('added', 0)}, survived into top-{top_k}: {_b.get('survived', 0)}"
                     + (f", verdict {_b['verdict_before']} → {rep['verdict']}" if _b.get("verdict_before") else "")
                     + (f" · note: {_p['note']}" if _p.get("note") else ""))
        else:
            L.append(f"Planner round: not run — {_b.get('error')}")
    elif rep.get("reason_mode") == "auto":
        L.append("Planner round: not needed (top hit is confident); force with --reason on")
    L.append("")
    if not rep["results"]:
        L.append("No candidates from any lane.")
    for i, r in enumerate(rep["results"], 1):
        prov = [f"{ln}#{r['lane_ranks'].get(ln)}" if r.get("lane_ranks", {}).get(ln) else ln
                for ln in r.get("lanes", []) if not (ln == "planner" and r.get("planner_q"))]
        if r.get("verbatim_of"):
            prov.append(f"verbatim `{r['verbatim_of']}`")
        if r.get("spelling"):
            prov.append(f"as {r['spelling']}")
        if r.get("planner_q"):
            prov.append(f"planner \"{r['planner_q'][:40]}\"")
        if r.get("promoted"):
            prov.append(r["promoted"])
        if r.get("superseded"):
            prov.append("SUPERSEDED")
        ce = r.get("rerank_score")
        ts = _ts_of(r)
        L.append(f"[{i}] ({r.get('score', 0):.2f}{f' | ce {ce:.2f}' if ce is not None else ''}) "
                 f"<{' '.join(prov)}> [{r['collection']}] {_title(r)}{f' · {ts}' if ts else ''}")
        L.append("    " + (r.get("content") or "")[:220].replace("\n", " ").strip())
        for tag, txt in r.get("neighbours") or []:
            L.append(f"    ↳ {tag}: {txt}")
        if r.get("weld"):
            L.append(f"    ⇄ timeline: {r['weld']}")
        if r.get("related"):
            L.append("    ↔ related: " + " ".join(f"[[{n}]]" for n in r["related"]))
        L.append("")
    if rep["absence"]:
        L.append("Verbatim check: " + " · ".join(rep["absence"]))
    side = rep.get("side") or {}
    if side.get("timeline"):
        L.append("Timeline slice:")
        L.extend("  " + l[:170] for l in side["timeline"][:18])
    if side.get("codex"):
        L.append("Entity cards: " + " · ".join(f"{c['name']} ({c['etype']}): {c['card'][:140]}" for c in side["codex"]))
    if side.get("codegrep"):
        L.append("Code grep:")
        L.extend("  " + l for l in side["codegrep"][:8])
    L.append(f"— {rep['ms']} ms · launch logged to {LOG}")
    return "\n".join(L)
