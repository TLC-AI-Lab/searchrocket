"""Every test runs against a throwaway data folder with the bundled demo corpus.
The config is set BEFORE searchrocket is imported, because modules read it at import."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="searchrocket-test-"))
_CFG = _TMP / "config.yaml"
_CFG.write_text(f"""data_dir: {_TMP / 'data'}
collections:
  - {{name: notes, kind: knowledge, about: demo notes}}
  - {{name: chats, kind: conversations, about: demo chats, floor: 2025-10-01}}
rerank: {{enabled: false}}
tuning: {{pointer_prefixes: ["INDEX#"]}}
""")
os.environ["SEARCHROCKET_CONFIG"] = str(_CFG)
os.environ.pop("SEARCHROCKET_PLANNER", None)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def corpus():
    from searchrocket import fuzzy
    from searchrocket.ingest import ingest
    demo = ROOT / "searchrocket" / "demo"
    a = ingest("notes", [demo / "notes"])
    b = ingest("chats", [demo / "chats"])
    fuzzy.build()
    return a, b
