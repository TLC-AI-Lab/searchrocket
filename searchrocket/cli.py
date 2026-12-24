"""Command line: searchrocket ingest | search | build-vocab | stats | miss | demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parent / "demo"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="searchrocket", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="index files into a collection")
    p.add_argument("collection")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("search", help="launch the rocket")
    p.add_argument("query", nargs="+")
    p.add_argument("-k", "--top-k", type=int, default=5)
    p.add_argument("--scope", choices=["knowledge", "conversations"])
    p.add_argument("--window", help="YYYY-MM-DD..YYYY-MM-DD")
    p.add_argument("--reason", choices=["auto", "on", "off"], default="auto",
                   help="planner round: auto = only when the result is weak")
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    sub.add_parser("build-vocab", help="rebuild the spelling vocabulary from the index")
    sub.add_parser("stats", help="index and lane status")
    p = sub.add_parser("miss", help="record where the answer to a query really was")
    p.add_argument("query")
    p.add_argument("location")
    p.add_argument("--note", default="")
    sub.add_parser("demo", help="ingest the bundled synthetic demo corpus")
    a = ap.parse_args(argv)

    if a.cmd == "ingest":
        from .ingest import ingest
        print(json.dumps(ingest(a.collection, a.paths), indent=1))
        return 0
    if a.cmd == "demo":
        from .ingest import ingest
        from . import fuzzy
        print(json.dumps(ingest("notes", [DEMO / "notes"]), indent=1))
        print(json.dumps(ingest("chats", [DEMO / "chats"]), indent=1))
        if fuzzy.JELLY:
            print(json.dumps(fuzzy.build(), indent=1))
        return 0
    if a.cmd == "build-vocab":
        from . import fuzzy
        print(json.dumps(fuzzy.build(), indent=1))
        return 0
    if a.cmd == "stats":
        from . import dense, fuzzy, lexical, planner, rerank
        out = {"lexical": lexical.available(), "dense": dense.available(),
               "fuzzy": fuzzy.available(), "rerank": rerank.available(),
               "planner": planner.available(), "docs": lexical.stats().get("by_collection")}
        print(json.dumps(out, indent=1, default=str))
        return 0
    if a.cmd == "miss":
        from .rocket import record_miss
        print(record_miss(a.query, a.location, a.note))
        return 0
    from . import lexical
    ok, why = lexical.available()
    if not ok:
        print(f"index unavailable: {why}", file=sys.stderr)
        return 2
    from .rocket import launch, render
    window = tuple(a.window.split("..")) if a.window else None
    rep = launch(" ".join(a.query), top_k=a.top_k, scope=a.scope, window=window, reason=a.reason)
    print(json.dumps(rep, indent=1, default=str) if a.json else render(rep, a.top_k))
    return 0


def _entry() -> None:
    sys.exit(main())


if __name__ == "__main__":
    _entry()
