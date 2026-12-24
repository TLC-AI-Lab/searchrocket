from searchrocket import redact


def test_known_shapes_redacted_with_fingerprint():
    tok = "ghp_" + "A" * 36
    out, hits = redact.redact(f"token {tok} end")
    assert tok not in out and hits == {"GitHub_Token": 1}
    assert f"[REDACTED:GitHub_Token:{redact.fingerprint(tok)}]" in out


def test_idempotent():
    once, _ = redact.redact("sk-" + "b" * 30)
    twice, hits = redact.redact(once)
    assert once == twice and hits == {}


def test_token_start_guard():
    text = "task-" + "c" * 30
    assert redact.redact(text)[0] == text


def test_escaped_newline_counts_as_start():
    out, hits = redact.redact('{"t": "line\\nsk-' + "d" * 30 + '"}')
    assert hits.get("OpenAI_OpenRouter_Key") == 1


def test_password_kv_masks_value_not_placeholder():
    out, hits = redact.redact("password=hunter22 and passwd=$SECRET")
    assert "hunter22" not in out and "password=" in out
    assert "$SECRET" in out and hits == {"Password_KV": 1}


def test_batch_redacts_metadata():
    c, m, total, touched = redact.redact_batch(["ok"], [{"note": "sk-" + "e" * 30}])
    assert "REDACTED" in m[0]["note"] and touched == 0 and total["OpenAI_OpenRouter_Key"] == 1
