"""redact.py: secret redaction on every ingest path.

WHY: a search index is a second copy of your text. A scrubber that cleans the source
files never touches the copy that was already embedded or indexed, and chat transcripts
routinely hold pasted API keys and bot tokens. So every document passes through
redact() before it is embedded or indexed. A match is replaced with
[REDACTED:<Label>:<sha256[:10]>]: the fingerprint keeps "same secret, different
places" correlatable without ever storing the value. Metadata string values are
redacted too.

A scrubber only removes what it can NAME: add a pattern here when a new key shape
appears. Redaction never fails silently: a regex error raises at import (so an ingest
cannot start unfiltered), and every batch that redacts anything prints one line with
a count per label.
"""
from __future__ import annotations

import hashlib
import re

# (regex, label)
SECRET_PATTERNS: list[tuple[str, str]] = [
    # (?<![A-Za-z0-9]) = the prefix must start a token. Without it "sk-" matches inside
    # "task-…", "ask-…", "desk-…" and mangles legitimate text.
    (r"(?<![A-Za-z0-9])sk-ant-[a-zA-Z0-9\-]{20,}", "Anthropic_Key"),          # before the generic sk- rule
    (r"(?<![A-Za-z0-9])sk-[a-zA-Z0-9_\-]{20,}", "OpenAI_OpenRouter_Key"),
    (r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}", "AWS_Access_Key"),
    (r"(?<![A-Za-z0-9])ghp_[a-zA-Z0-9]{36}", "GitHub_Token"),
    (r"(?<![A-Za-z0-9])ghs_[a-zA-Z0-9]{36}", "GitHub_Server_Token"),
    (r"(?<![A-Za-z0-9])xoxb-[0-9\-a-zA-Z]{50,}", "Slack_Bot_Token"),
    # Real Tavily keys contain hyphens (tvly-dev-xxxxx-xxxx); an alnum-only class would
    # stop at the first one and never match.
    (r"(?<![A-Za-z0-9])tvly-[A-Za-z0-9_-]{20,}", "Tavily_Key"),
    # Two Telegram patterns. A single generic form also matches a DATE followed by a colon
    # (e.g. a "20260909:" id), so real tokens (which start ":AA") get the specific rule and
    # the generic fallback excludes YYYYMMDD: prefixes.
    (r"(?<![0-9])[0-9]{8,12}:AA[A-Za-z0-9_-]{33}(?![A-Za-z0-9_-])", "Telegram_Bot_Token"),
    (r"(?<![0-9])(?!(?:19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01]):)"
     r"[0-9]{8,12}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])", "Telegram_Bot_Token"),
    (r"(?<![A-Za-z0-9])pk_live_[a-zA-Z0-9]{24,}", "Stripe_Publishable_Key"),
    (r"(?<![A-Za-z0-9])sk_live_[a-zA-Z0-9]{24,}", "Stripe_Secret_Key"),
    (r"(?<![A-Za-z0-9])rk_live_[a-zA-Z0-9]{24,}", "Stripe_Restricted_Key"),
    (r"(?<![A-Za-z0-9])whsec_[a-zA-Z0-9]{24,}", "Stripe_Webhook_Secret"),
    # A Notion integration token in a config header string.
    (r"(?<![A-Za-z0-9])ntn_[A-Za-z0-9]{40,}", "Notion_Token"),
    (r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{35}", "Google_API_Key"),
    (r"(?<![A-Za-z0-9])gh[pousr]_[a-zA-Z0-9]{36,}", "GitHub_Token_Generic"),
    (r"(?<=secret \")[A-Za-z0-9+/]{43}=(?=\")", "TSIG_Key"),          # BIND key block
    (r"(?<=key )[A-Za-z0-9+/]{43}=(?![A-Za-z0-9+/=])", "TSIG_Key"),     # Caddy rfc2136 `key <b64>`
    (r"(?<![A-Za-z0-9])hmac-sha(?:1|224|256|384|512):[A-Za-z0-9._-]+:[A-Za-z0-9+/]{27,86}={0,2}", "TSIG_Key"),   # nsupdate -y alg:name:secret
]
# TOKEN-START GUARD, ESCAPE-AWARE.
# `(?<![A-Za-z0-9])` stops "sk-" matching inside "task-/ask-/desk-". But in JSON/JSONL a
# newline is stored as the TWO characters backslash + "n", so a key pasted on its own line
# is preceded by the letter "n" -- an alphanumeric -- and the guard would silently block
# the match. Key-at-start-of-line is the NORMAL shape in chat transcripts. So a literal
# escape (\n, \r, \t) also counts as a token start. This cannot revive the task-/ask-
# problem: those are preceded by a letter, not a backslash. Each alternative is a
# fixed-width lookbehind, which Python's re requires.
_ESC_START = r"(?:(?<=\\n)|(?<=\\r)|(?<=\\t)|(?<![A-Za-z0-9]))"
_PLAIN_START = r"(?<![A-Za-z0-9])"


def _escape_aware(pattern: str) -> str:
    """Widen the token-start guard so a literal escape also counts as a boundary.

    IDEMPOTENT: _ESC_START itself ENDS with the plain guard as its last alternative, so a
    second pass would nest the group instead of no-opping. Detect and skip.
    """
    if "(?<=\\\\n)" in pattern:
        return pattern
    return pattern.replace(_PLAIN_START, _ESC_START)


# Widen the exported list itself, so any consumer that imports SECRET_PATTERNS raw and
# compiles it gets the same guard.
SECRET_PATTERNS = [(_escape_aware(p), label) for p, label in SECRET_PATTERNS]

_COMPILED: list[tuple[re.Pattern, str]] = [
    (re.compile(_escape_aware(p)), label) for p, label in SECRET_PATTERNS
]
_ALREADY = re.compile(r"\[REDACTED:[A-Za-z_]+:[0-9a-f]{10}\]")

# KEY=VALUE PASSWORDS. `password=hunter2` / `passwd: x` have no fixed shape, so no token
# rule above can name them. Masked by redact()/scan() only, value only (the key name stays
# readable). Kept out of SECRET_PATTERNS on purpose: a shape-less rule there would trip a
# commit gate on ordinary code such as `password=os.environ[...]`.
_KV_SECRET = re.compile(
    r"(?i)(?<![A-Za-z0-9])((?:db_|admin_|root_|user_)?(?:password|passwd|passphrase|pwd|pass))"
    r"((?:\\?[\"'])?\s*[:=]\s*)(?:\\?[\"'])?([^\s\"'\\,;&]{3,})"
)


def _kv_value_ok(v: str) -> bool:
    """A value worth masking: not already a marker, not an obvious variable/placeholder reference."""
    return not (v.startswith("[REDACTED") or v.startswith(("$", "<", "{", "%(", "os.", "None", "null")))


def fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8", "replace")).hexdigest()[:10]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """(redacted_text, {label: count}). Idempotent: an already-redacted marker is left alone."""
    if not text:
        return text, {}
    hits: dict[str, int] = {}
    out = text
    for rx, label in _COMPILED:
        def _sub(m, _label=label):
            hits[_label] = hits.get(_label, 0) + 1
            return f"[REDACTED:{_label}:{fingerprint(m.group(0))}]"
        out = rx.sub(_sub, out)

    def _kv(m):
        v = m.group(3)
        if not _kv_value_ok(v):
            return m.group(0)
        hits["Password_KV"] = hits.get("Password_KV", 0) + 1
        return m.group(0)[: m.start(3) - m.start(0)] + f"[REDACTED:Password_KV:{fingerprint(v)}]"
    out = _KV_SECRET.sub(_kv, out)
    return out, hits


def scan(text: str) -> dict[str, int]:
    """{label: count} without modifying (for audits)."""
    if not text:
        return {}
    found: dict[str, int] = {}
    for rx, label in _COMPILED:
        n = len(rx.findall(text))
        if n:
            found[label] = n
    n = sum(1 for m in _KV_SECRET.finditer(text) if _kv_value_ok(m.group(3)))
    if n:
        found["Password_KV"] = n
    return found


def redact_meta(meta: dict) -> tuple[dict, dict[str, int]]:
    """Redact string values in a metadata dict (keys untouched)."""
    if not meta:
        return meta, {}
    total: dict[str, int] = {}
    out = {}
    for k, v in meta.items():
        if isinstance(v, str):
            v2, h = redact(v)
            for lab, n in h.items():
                total[lab] = total.get(lab, 0) + n
            out[k] = v2
        else:
            out[k] = v
    return out, total


def redact_batch(contents: list[str], metadatas: list[dict] | None = None,
                 tag: str = "") -> tuple[list[str], list[dict] | None, dict[str, int], int]:
    """Redact a batch. Returns (contents, metadatas, {label: count}, docs_touched).
    Prints ONE loud line when anything was redacted (never per-doc noise, never silent)."""
    total: dict[str, int] = {}
    touched = 0
    new_c: list[str] = []
    for c in contents:
        c2, h = redact(c)
        if h:
            touched += 1
            for lab, n in h.items():
                total[lab] = total.get(lab, 0) + n
        new_c.append(c2)
    new_m = None
    if metadatas is not None:
        new_m = []
        for m in metadatas:
            m2, h = redact_meta(m or {})
            if h:
                for lab, n in h.items():
                    total[lab] = total.get(lab, 0) + n
            new_m.append(m2)
    if total:
        print(f"[REDACT]{(' ' + tag) if tag else ''} {sum(total.values())} secret(s) in "
              f"{touched} doc(s): " + ", ".join(f"{k} x{v}" for k, v in sorted(total.items())),
              flush=True)
    return new_c, new_m, total, touched
