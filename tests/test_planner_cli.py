from searchrocket import cli, planner


def test_planner_unconfigured_is_honest():
    ok, why = planner.available()
    assert not ok and "not configured" in why
    rep = planner.reason("q", {"shapes": []}, [], [], {}, {})
    assert rep["ok"] is False and "not configured" in rep["error"]


def test_sanitise_bounds_model_output():
    plan = {"hypotheses": [{"where": "x" * 200, "why": "y"}],
            "queries": [{"q": "  a  b  c ", "scope": "evil", "mode": "drop table"},
                        {"q": "a b c"}, {"q": "d e f"}, {"q": "g h i"}, {"q": "j k l"}],
            "date_hint": "next tuesday", "note": "n"}
    out = planner.sanitise(plan)
    assert len(out["queries"]) == 3
    assert out["queries"][0] == {"q": "a b c", "scope": "all", "mode": "lexical", "why": ""}
    assert out["date_hint"] is None and len(out["hypotheses"][0]["where"]) == 60


def test_system_prompt_lists_configured_collections():
    p = planner.system_prompt()
    assert "- notes [knowledge]: demo notes" in p and "chats [conversations] (since 2025-10-01)" in p


def test_cli_search(corpus, capsys):
    assert cli.main(["search", "nightly", "backup", "-k", "2", "--reason", "off"]) == 0
    out = capsys.readouterr().out
    assert "ROCKET" in out and "nightly-backup" in out


def test_cli_miss(corpus, capsys):
    assert cli.main(["miss", "the undo script", "old-backup-folder-notes#0"]) == 0
    assert "recorded miss #1" in capsys.readouterr().out
