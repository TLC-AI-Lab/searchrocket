"""Configuration: one YAML file, every value optional.

Lookup order for the file: $SEARCHROCKET_CONFIG, ./searchrocket.yaml,
$XDG_CONFIG_HOME/searchrocket/config.yaml. No file at all is fine: the defaults
give a lexical-only engine with a data folder under $XDG_DATA_HOME/searchrocket.

See config.example.yaml for every key with a comment.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "data_dir": None,              # default: $XDG_DATA_HOME/searchrocket
    "collections": [],             # [{name, kind: knowledge|conversations, about, floor}]
    "embed": {"endpoint": None, "model": None, "api": "openai", "api_key_env": None},
    "rerank": {"enabled": True, "model": "BAAI/bge-reranker-base", "device": "cpu",
               "candidates": 20, "maxlen": 256},
    "planner": {"endpoint": None, "model": None, "fallback": None, "api": "openai",
                "api_key_env": None, "timeout": 90},
    "lanes": {"timeline": None, "codex": None, "codegrep": []},
    "tuning": {"lane_timeout": 25, "pool": 30, "rrf_blend": 0.15, "tool_weight": 0.75,
               "pointer_weight": 0.6, "pointer_prefixes": []},
}

_cache: dict[str, Any] | None = None


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def config_path() -> Path | None:
    env = os.environ.get("SEARCHROCKET_CONFIG")
    if env:
        return Path(env).expanduser()
    local = Path("searchrocket.yaml")
    if local.exists():
        return local
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    p = xdg / "searchrocket" / "config.yaml"
    return p if p.exists() else None


def load(reload: bool = False) -> dict:
    global _cache
    if _cache is not None and not reload:
        return _cache
    cfg = dict(DEFAULTS)
    p = config_path()
    if p is not None:
        import yaml
        with open(p, encoding="utf-8") as fh:
            cfg = _merge(DEFAULTS, yaml.safe_load(fh) or {})
    if not cfg.get("data_dir"):
        xdg = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        cfg["data_dir"] = str(xdg / "searchrocket")
    cfg["data_dir"] = str(Path(os.path.expandvars(str(cfg["data_dir"]))).expanduser())
    _cache = cfg
    return cfg


def data_dir() -> Path:
    d = Path(load()["data_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def collections(kind: str | None = None) -> list[str]:
    cols = load().get("collections") or []
    return [c["name"] for c in cols if kind is None or c.get("kind", "knowledge") == kind]


def collection_info() -> list[dict]:
    return list(load().get("collections") or [])


def floors() -> dict[str, str]:
    """Earliest date each conversation record covers: 'first time we said X' means first in the record."""
    return {c["name"]: str(c["floor"]) for c in collection_info() if c.get("floor")}


def section(name: str) -> dict:
    return dict(load().get(name) or {})


def api_key(sec: dict) -> str | None:
    env = sec.get("api_key_env")
    return os.environ.get(env) if env else None
