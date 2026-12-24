"""ingest.py: put files into a collection (BM25 index + optional embeddings), redacted first.

Inputs:
  *.md / *.txt   notes and documents. Split on headings, then into ~1200-character
                 chunks. Chunk id: '<file stem>#<n>'. An optional front-matter block
                 (--- ... ---) may carry `date:`, `title:` and `superseded_by:`.
                 [[other-note]] links become graph links to 'other-note#0'.
  *.jsonl        chat transcripts, one message per line:
                 {"conversation": "...", "n": 12, "role": "user|assistant|tool",
                  "text": "...", "ts": "2026-03-02T21:14:00"}
                 Message id: '<conversation>::<n>', so the rocket can show the message
                 before and after each hit.

Every chunk passes through redact.redact() before it is indexed or embedded.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import dense, lexical, redact

CHUNK = 1200
_FM = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_LINK = re.compile(r"\[\[([^\]|#]+)")


def _front_matter(text: str) -> tuple[dict, str]:
    m = _FM.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"\'')
    return meta, text[m.end():]


def _chunks(text: str) -> list[tuple[str, str]]:
    """[(section title, chunk text)]."""
    out, title, buf = [], "", []

    def flush():
        body = "\n".join(buf).strip()
        while body:
            out.append((title, body[:CHUNK]))
            body = body[CHUNK:]

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            buf = [line]
            title = line.lstrip("# ").strip()
        else:
            buf.append(line)
    flush()
    return out


def docs_from_markdown(path: Path) -> list[tuple[str, str, dict]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    fm, body = _front_matter(raw)
    links = " ".join(dict.fromkeys(f"{l.strip()}#0" for l in _LINK.findall(body)))
    out = []
    for n, (title, text) in enumerate(_chunks(body)):
        md = {"source": path.name, "name": fm.get("title") or path.stem, "section_title": title}
        if fm.get("date"):
            md["created_at"] = fm["date"]
        if fm.get("superseded_by"):
            md["superseded"] = True
            md["superseded_by"] = fm["superseded_by"]
        if links and n == 0:
            md["out_links"] = links
        out.append((f"{path.stem}#{n}", text, md))
    return out


def docs_from_jsonl(path: Path) -> list[tuple[str, str, dict]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        conv = str(row.get("conversation") or path.stem)
        n = int(row.get("n", i))
        md = {"source": path.name, "session_id": conv, "role": row.get("role", ""),
              "ts": row.get("ts", ""), "name": f"{conv} #{n}"}
        out.append((f"{conv}::{n}", str(row.get("text", "")), md))
    return out


def ingest(collection: str, paths: list[str | Path]) -> dict:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(x for x in p.rglob("*") if x.suffix in (".md", ".txt", ".jsonl"))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    docs: list[tuple[str, str, dict]] = []
    for f in files:
        docs += docs_from_jsonl(f) if f.suffix == ".jsonl" else docs_from_markdown(f)
    ids = [d[0] for d in docs]
    contents, metas, found, touched = redact.redact_batch([d[1] for d in docs], [d[2] for d in docs],
                                                         tag=f"ingest:{collection}")
    n_lex = lexical.upsert(collection, ids, contents, metas)
    lexical.set_state("built_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    kind = "conversations" if files and all(f.suffix == ".jsonl" for f in files) else "knowledge"
    lexical.set_state(f"kind:{collection}", kind)
    ok, why = dense.available()
    n_vec = dense.upsert(collection, ids, contents) if ok else 0
    return {"collection": collection, "files": len(files), "chunks": len(docs), "bm25": n_lex,
            "embedded": n_vec, "dense": why, "redacted": found}
