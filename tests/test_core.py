"""The deterministic heart: understand, fuse, floors, absence, confidence, harvest."""
import datetime as dt

from searchrocket import rocket


def test_understand_shapes_and_anchors():
    u = rocket.understand('did we ever set "nightly-backup.timer" on 192.0.2.17?')
    assert "exact-id" in u["shapes"] and "chat" in u["shapes"]
    assert "192.0.2.17" in u["ids"]
    assert u["quoted"] == ["nightly-backup.timer"]


def test_understand_concept_default_and_lead_strip():
    assert rocket.understand("phonetic search ideas")["shapes"] == ["concept"]
    assert rocket.understand("what do we know about phonetic search")["core"] == "phonetic search"
    assert rocket.understand("where does the backup go")["core"] == "backup go"   # "does" is not "do" + "es"


def test_parse_moment():
    today = dt.date(2026, 3, 20)
    assert rocket.parse_moment("on 2026-03-14", today)[1:] == ("2026-03-13", "2026-03-15")
    assert rocket.parse_moment("yesterday", today)[1:] == ("2026-03-19", "2026-03-19")
    assert rocket.parse_moment("back in march", today)[1:] == ("2026-03-01", "2026-03-31")
    assert rocket.parse_moment("we may want this", today) is None


def _c(id_, **kw):
    return dict({"id": id_, "collection": "notes", "content": id_, "metadata": {}}, **kw)


def test_fuse_rewards_agreement_and_weights():
    lanes = {"knowledge": [_c("a"), _c("b")], "chats": [_c("b")], "verbatim": [_c("c")]}
    fused = rocket.fuse(lanes, chat_shape=False)
    ids = [r["id"] for r in fused]
    assert ids[0] == "b"                      # two lanes agree
    assert set(fused[0]["lanes"]) == {"knowledge", "chats"}
    assert ids.index("c") < ids.index("a")    # verbatim weighs 1.5 vs 1.0 at the same rank
    assert fused[0]["score"] == 1.0


def test_fuse_chat_shape_boosts_chats():
    lanes = {"knowledge": [_c("k")], "chats": [_c("m")]}
    assert rocket.fuse(lanes, chat_shape=True)[0]["id"] == "m"


def test_exact_floor_promotes_verbatim_from_tail():
    res = [_c(f"r{i}") for i in range(6)] + [_c("v", verbatim_of="x")]
    notes = []
    out = rocket.floors(res, 3, None, notes)
    assert "v" in [r["id"] for r in out[:3]]
    assert out[[r["id"] for r in out].index("v")]["promoted"] == "exact floor"
    assert any("exact floor" in n for n in notes)


def test_moment_floor_promotes_in_window():
    res = [_c(f"r{i}", metadata={"ts": "2025-01-01"}) for i in range(5)] + [_c("w", metadata={"ts": "2026-03-14"})]
    out = rocket.floors(res, 3, ("day", "2026-03-13", "2026-03-15"), [])
    assert "w" in [r["id"] for r in out[:3]]


def test_floors_noop_when_short():
    res = [_c("a"), _c("b")]
    assert rocket.floors(res, 5, None, []) == res


def test_confidence_levels():
    assert rocket.confidence([], {})[0] == "none"
    assert rocket.confidence([{"rerank_score": 0.9, "lanes": ["a", "b"]}], {})[0] == "strong"
    assert rocket.confidence([{"rerank_score": None, "lanes": ["a"], "verbatim_of": "x"}], {})[0] == "strong"
    assert rocket.confidence([{"rerank_score": 0.5, "lanes": ["a"]}], {})[0] == "moderate"
    assert rocket.confidence([{"rerank_score": 0.1, "lanes": ["a"]}], {"x": {"n": 0}})[0] == "weak"


def test_harvest_ignores_redaction_markers():
    u = rocket.understand("router login")
    hits = [{"content": "key [REDACTED:Stripe_Secret_Key:0123456789] snaprev_tool here"},
            {"content": "[REDACTED:Stripe_Secret_Key:0123456789] and snaprev_tool again"}]
    got = rocket.harvest_terms(hits, u)
    assert got == ["snaprev_tool"]
