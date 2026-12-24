"""Ingest, BM25, spelling, neighbours, absence, and the synthetic eval seed."""
from searchrocket import fuzzy, lexical, rocket


def test_ingest_counts(corpus):
    notes, chats = corpus
    assert notes["chunks"] == notes["bm25"] >= 7
    assert chats["chunks"] == chats["bm25"] == 9


def test_secrets_never_reach_the_index(corpus):
    hits = lexical.search("router admin login", ["chats"])
    text = " ".join(h["content"] for h in hits)
    assert "ExampleOnly123" not in text and "sk-example" not in text
    assert "[REDACTED:Password_KV:" in text


def test_lexical_modes_and_injection_safety(corpus):
    exact = lexical.search("nightly-backup.timer", ["notes"])
    assert exact and exact[0]["lex_mode"] == "exact" and exact[0]["id"] == "nightly-backup#0"
    assert lexical.search('restic" OR "zzz', ["notes"]) is not None   # quoted, never a syntax error


def test_count_exact_and_absence(corpus):
    assert lexical.count_exact("192.0.2.17") == 4
    u = rocket.understand("where is `frobnicate-9000` configured")
    out = rocket.absence_statements(lexical, u, ["notes", "chats"], 16)
    assert "NO indexed doc" in out[0] and "chats≥2025-10-01" in out[0]
    u2 = rocket.understand("the `192.0.2.17` box")
    assert rocket.absence_statements(lexical, u2, ["notes", "chats"], 16) == ["`192.0.2.17` occurs verbatim in 4 indexed doc(s)"]


def test_fuzzy_corrects_from_corpus_vocabulary(corpus):
    e = fuzzy.expand("fonetic search")            # "fonetic" occurs once in the corpus: a variant
    assert "phonetic" in e["variants"]["fonetic"]
    e = fuzzy.expand("simultanously typed")       # occurs nowhere: corrected from the vocabulary
    assert e["corrections"] == {"simultanously": "simultaneously"}
    assert e["corrected"] == "simultaneously typed"


def test_neighbours(corpus):
    r = {"id": "c-2026-03-14::2", "collection": "chats"}
    tags = [t for t, _ in rocket._neighbours(lexical, r)]
    assert tags == ["before", "after"]


SEED = [   # synthetic eval seed: (query, id that must be in the top 3)
    ("did we ever move DNS off the router", "c-2026-03-14::"),
    ("where does the nightly backup go, 192.0.2.17", "nightly-backup#0"),
    ("fonetic search by sound", "phonetic-search#0"),
    ("snaprev", "old-backup-folder-notes#0"),
    ("restore drill photo folder glob", "restore-drill#0"),
]


def test_eval_seed_top3(corpus):
    hits = 0
    for q, want in SEED:
        rep = rocket.launch(q, top_k=3, reason="off")
        if any(r["id"].startswith(want) for r in rep["results"]):
            hits += 1
    assert hits == len(SEED)


def test_superseded_note_demoted(corpus):
    rep = rocket.launch("home router DNS", top_k=8, reason="off")
    ids = [r["id"] for r in rep["results"]]
    assert ids.index("router-dns-v2#0") < ids.index("router-dns#0")


def test_pointer_page_detected():
    assert rocket._is_pointer({"id": "INDEX#0"}) and not rocket._is_pointer({"id": "restore-drill#0"})


def test_launch_logs_and_reports_off_lanes(corpus):
    rep = rocket.launch("snaprev", top_k=3, reason="on")
    assert "not configured" in rep["lanes"]["planner"]["note"]
    assert "off" in rep["lanes"]["timeline"]["note"]
    assert rocket.LOG.exists()


def test_ingest_records_collection_kind(corpus):
    assert lexical.get_state("kind:chats") == "conversations"
    assert lexical.get_state("kind:notes") == "knowledge"
