"""fuzzy.py: phonetic + trigram lanes, using the index's own vocabulary as the spell-checker.

WHY: people type phonetically and make typos ("phenetic", "simotaniously", "injestion"),
and voice transcripts misspell back. Dense embeddings shrug at that; BM25 does not -- a
misspelled token never matches. The documents are NEVER rewritten. Instead:

  vocab      every alphabetic term (>=4 letters) in the FTS corpus, with document
             frequency (df) and its metaphone key, in lexical.db
  vocab_tri  an FTS5 *trigram* table over those terms

Two lanes, both deterministic, both explainable:
  phonetic   query word -> same metaphone key in vocab  ("phenetic" FNTK -> "phonetic")
  trigram    query word -> shared trigrams (bm25 over an OR of its trigrams) re-scored by
             Damerau-Levenshtein / Jaro-Winkler  ("simotaniously" -> "simultaneously")

Both directions are covered without touching a document:
  - the QUERY is misspelled: the word has df=0 -> corrections replace it (corrected core)
  - the DOCUMENT is misspelled: the query word exists, but same-key/near variants with
    df>0 exist too ("phonetic" -> also "phenetic") -> variants are OR-expanded

Guards: identifiers/paths/quoted strings are never touched (the rocket strips those before
calling expand); stopwords skipped; at most 3 alternatives per word; every alternative
carries (df, method, distance) so the answer can SHOW the correction, not just apply it.

Build the vocabulary after ingesting: `searchrocket build-vocab`.
"""
from __future__ import annotations

import re
import sqlite3
import time
from typing import Optional

from . import lexical as lx

try:
    import jellyfish as _jf
    JELLY = True
except Exception as _exc:          # reported, never hidden
    _jf = None
    JELLY = False
    _JELLY_WHY = f"{type(_exc).__name__}: {_exc}"

_TERM_RE = re.compile(r"[a-z]{4,}")
_STOP = lx._STOP | set("""this that with from have were will your they them then than also just
into over more some what when where which while about would could should there their these
those been being does done make made take took very much many most such only same other
another every each both either neither because before after again still already""".split())
MAX_ALTS = 3
MIN_DF = 1
WELL_ATTESTED = 100      # a query word with df >= this is assumed spelled right: no variants
CORRECT_RATIO = 10       # a known word is still "probably misspelled" if a variant is 10x more common
_SUFFIXES = ("ing", "ed", "es", "s", "er", "ers", "ly")


def _same_stem(a: str, b: str) -> bool:
    """BM25 already conflates inflections via porter; a variant that is only an
    inflection adds nothing and reads as noise."""
    for x, y in ((a, b), (b, a)):
        for suf in _SUFFIXES:
            if x == y + suf or (y.endswith("e") and x == y[:-1] + suf):
                return True
    return False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS vocab(
  term TEXT PRIMARY KEY,
  df   INTEGER NOT NULL,
  meta TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS vocab_meta ON vocab(meta);
CREATE INDEX IF NOT EXISTS vocab_df ON vocab(df);
CREATE VIRTUAL TABLE IF NOT EXISTS vocab_tri USING fts5(term, tokenize='trigram');
"""


def available() -> tuple[bool, str]:
    if not JELLY:
        return False, f"jellyfish unavailable: {_JELLY_WHY}"
    if not lx.DB_PATH.exists():
        return False, "lexical index missing"
    try:
        con = lx._conn(readonly=True)
        n = con.execute("SELECT count(*) FROM vocab").fetchone()[0]
        built = lx._get_state(con, "vocab_built_at")
        con.close()
    except Exception as exc:
        return False, f"vocab missing/unreadable ({type(exc).__name__}) -- run: searchrocket build-vocab"
    if n == 0:
        return False, "vocab EMPTY -- run: searchrocket build-vocab"
    return True, f"{n} terms, built {built or 'unknown'}"


def stats() -> dict:
    ok, why = available()
    return {"available": ok, "why": why}


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def build(page: int = 5000) -> dict:
    """Full vocabulary rebuild from the FTS docs table (df per term, metaphone key)."""
    if not JELLY:
        raise RuntimeError(_JELLY_WHY)
    t0 = time.monotonic()
    con = lx._conn()
    con.executescript(_SCHEMA)
    df: dict[str, int] = {}
    total = con.execute("SELECT count(*) FROM docs").fetchone()[0]
    last = 0
    n = 0
    while True:
        rows = con.execute("SELECT rowid, content FROM docs WHERE rowid > ? ORDER BY rowid LIMIT ?",
                           (last, page)).fetchall()
        if not rows:
            break
        for rid, content in rows:
            last = rid
            # JSON-escaped newlines/tabs inside tool text glue an "n"/"t" onto the next
            # word ("\nsearch" -> "nsearch"); strip the escapes before tokenising.
            for w in set(_TERM_RE.findall(content.replace("\\n", " ").replace("\\t", " ").lower())):
                df[w] = df.get(w, 0) + 1
        n += len(rows)
        if n % 50000 < page:
            print(f"[FUZZY] scanned {n}/{total} docs, {len(df)} terms", flush=True)
    rows = [(t, c, _jf.metaphone(t) or "") for t, c in df.items()]
    with con:
        con.execute("DELETE FROM vocab")
        con.execute("DELETE FROM vocab_tri")
        con.executemany("INSERT INTO vocab(term, df, meta) VALUES (?,?,?)", rows)
        con.executemany("INSERT INTO vocab_tri(term) VALUES (?)", [(t,) for t, _, _ in rows])
        con.execute("INSERT INTO vocab_tri(vocab_tri) VALUES ('optimize')")
        lx._set_state(con, "vocab_built_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        lx._set_state(con, "vocab_docs", n)
    con.close()
    rep = {"docs": n, "terms": len(rows), "s": round(time.monotonic() - t0, 1)}
    print(f"[FUZZY] vocab DONE {rep}", flush=True)
    return rep


# --------------------------------------------------------------------------
# expand
# --------------------------------------------------------------------------

def _df(con, term: str) -> int:
    row = con.execute("SELECT df FROM vocab WHERE term=?", (term,)).fetchone()
    return int(row[0]) if row else 0


def _phonetic(con, word: str, limit: int = 12) -> list[tuple[str, int]]:
    code = _jf.metaphone(word) or ""
    if not code:
        return []
    return [(t, int(d)) for t, d in con.execute(
        "SELECT term, df FROM vocab WHERE meta=? AND term<>? ORDER BY df DESC LIMIT ?",
        (code, word, limit))]


def _trigram(con, word: str, limit: int = 30) -> list[tuple[str, int]]:
    tris = sorted({word[i:i + 3] for i in range(len(word) - 2)})
    if not tris:
        return []
    q = " OR ".join('"' + t.replace('"', '""') + '"' for t in tris)
    try:
        rows = con.execute(
            "SELECT v.term, v.df FROM vocab_tri t JOIN vocab v ON v.term = t.term "
            "WHERE vocab_tri MATCH ? AND v.term<>? ORDER BY bm25(vocab_tri) LIMIT ?",
            (q, word, limit)).fetchall()
    except sqlite3.OperationalError as exc:
        print(f"[FUZZY] trigram MATCH error for {word!r}: {exc}")
        return []
    return [(t, int(d)) for t, d in rows]


def _close(a: str, b: str) -> tuple[bool, int, float]:
    dl = _jf.damerau_levenshtein_distance(a, b)
    jw = _jf.jaro_winkler_similarity(a, b)
    lim = 1 if len(a) <= 5 else (2 if len(a) <= 8 else 3)
    return (dl <= lim or jw >= 0.90), dl, jw


def expand(query: str, protected: Optional[set[str]] = None) -> dict:
    """{'words': {w: [{'term','df','how','dl','jw'}...]}, 'corrections': {w: best}, 'variants': {w:[...]},
        'corrected': <query with df=0 words replaced>, 'note': str}"""
    ok, why = available()
    if not ok:
        return {"words": {}, "corrections": {}, "variants": {}, "corrected": query, "note": f"fuzzy unavailable: {why}"}
    protected = {p.lower() for p in (protected or set())}
    con = lx._conn(readonly=True)
    words: dict[str, list[dict]] = {}
    corrections: dict[str, str] = {}
    variants: dict[str, list[str]] = {}
    try:
        for w in dict.fromkeys(_TERM_RE.findall(query.lower())):
            if w in _STOP or w in protected:
                continue
            df = _df(con, w)
            if df >= WELL_ATTESTED:
                continue          # well-attested spelling: nothing to correct or expand
            seen: dict[str, dict] = {}
            for t, d in _phonetic(con, w):
                if d < MIN_DF or _same_stem(w, t):
                    continue
                close, dl, jw = _close(w, t)
                # same sound is enough for a CORRECTION of an unknown word; for a VARIANT
                # of a known word it must also be close in spelling (avoid homophones)
                if df == 0 or close:
                    seen[t] = {"term": t, "df": d, "how": "phonetic", "dl": dl, "jw": round(jw, 2)}
            for t, d in _trigram(con, w):
                if d < MIN_DF or t in seen or _same_stem(w, t):
                    continue
                close, dl, jw = _close(w, t)
                if close and (df == 0 or dl <= 1):
                    seen[t] = {"term": t, "df": d, "how": "trigram", "dl": dl, "jw": round(jw, 2)}
            if not seen:
                continue
            # phonetic match outranks a trigram match at equal edit distance
            alts = sorted(seen.values(), key=lambda a: (a["dl"], a["how"] != "phonetic", -a["df"]))[:MAX_ALTS]
            words[w] = alts
            best = alts[0]
            if df == 0 or (best["df"] >= CORRECT_RATIO * max(df, 1) and df < WELL_ATTESTED // 2):
                corrections[w] = best["term"]      # the query word is the misspelling
            else:
                variants[w] = [a["term"] for a in alts]   # the corpus holds misspellings of it
    finally:
        con.close()
    corrected = query
    for w, t in corrections.items():
        corrected = re.sub(rf"\b{re.escape(w)}\b", t, corrected, flags=re.I)
    return {"words": words, "corrections": corrections, "variants": variants,
            "corrected": corrected, "note": ""}


def describe(exp: dict) -> str:
    parts = []
    for w, alts in exp.get("words", {}).items():
        kind = "→" if w in exp.get("corrections", {}) else "≈"
        parts.append(f"{w} {kind} " + ", ".join(f"{a['term']} ({a['df']} docs, {a['how']})" for a in alts))
    return " · ".join(parts)
