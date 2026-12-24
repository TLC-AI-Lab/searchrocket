# Search Rocket

Personal search that fires every retrieval method at once, fuses the results, reranks
once, and treats what it did **not** find as evidence.

A search engine runs one method. Most "RAG" setups run one embedding lookup and hope.
That misses the things you actually go looking for in your own notes and chat history:

- an IP address, a unit name, a config flag or a function name (embeddings blur those;
  exact match catches them),
- something said in a conversation months ago, not written up as a note,
- a word you misspelled, or that a voice transcript misspelled for you,
- an idea you only remember vaguely, filed under words you no longer use.

The rocket runs all of these as parallel lanes, then shows its work: which lanes ran,
what each found, which were switched off and why, and how confident the result is.

## What it does

```
S0 UNDERSTAND  is this a concept, a chat recall, an exact identifier, a moment in time, code?
S1 FAN-OUT     parallel lanes, each timed and logged:
                 knowledge   hybrid dense + BM25 over your notes
                 chats       hybrid over your chat transcripts (always: the usual miss)
                 verbatim    exact-phrase BM25 for every identifier or quoted phrase
                 phonetic    your index's own vocabulary as a spell-checker
                 trigram       ("fonetic" -> "phonetic", "simotaniously" -> "simultaneously")
                 graph       one hop over links your notes declare ([[other-note]])
                 timeline / entity cards / code grep   (optional side lanes)
S2 FUSE        weighted reciprocal-rank fusion -> ONE cross-encoder rerank -> floors:
                 an exact-phrase hit and an in-window hit are guaranteed a slot;
                 superseded notes sink below the note that replaced them
S3 REASON      harvest the corpus's own vocabulary from the near-misses and re-query once;
               "X occurs verbatim in NO indexed doc" is reported as evidence;
               if the result is still weak, one small LLM call (the planner) proposes
               better searches -- it never answers, its finds go through the same rerank
S4 ANSWER      each hit with provenance (which lanes, which rank), timestamp, the chat
               message before and after it, and linked notes
S5 LOG         one JSON line per launch; `searchrocket miss` records where the answer
               really was, so your eval set grows from real misses
```

Secrets are redacted on the way in (API keys, bot tokens, `password=...`), replaced by a
short fingerprint so the same secret can still be correlated across documents.

## The story it was built for

A design for a small "undo for config changes" script was talked through in a late-night
chat, named, and never built. Two months later nobody remembered its name. The only
written copy sat in a scrap file copied out of an old backup drive.

A plain vector search for "that undo thing for config edits" scored everything as noise.
The rocket's chat lane surfaced the original conversation, the near-miss vocabulary
("roll back", "timestamp", "restore") fed the planner, and the planner's lexical queries
led to the scrap file with the script's name in it. The bundled demo corpus holds a
miniature version: `searchrocket search "that undo thing for config edits we talked about once"`
brings back the original chat (with the messages around it) and the scrap file, although
neither contains the words "undo" or "edits".

## Install

```
python3 -m venv .venv && . .venv/bin/activate
pip install .                 # core: BM25, spelling lanes, fusion, floors, redaction
pip install ".[rerank]"       # adds the cross-encoder (sentence-transformers, pulls in torch)
```

Python 3.10+. SQLite with FTS5 (standard in Python's bundled sqlite).

## Try it

```
searchrocket demo                                   # ingest the bundled synthetic corpus
searchrocket search "did we ever move DNS off the router"
searchrocket search "where does the backup go, 192.0.2.17"
searchrocket search "fonetic search by sound"
searchrocket stats                                  # which legs are on, and why not
```

## Your own data

```
searchrocket ingest notes ~/notes                   # .md / .txt, split on headings
searchrocket ingest chats ~/exports/chats           # .jsonl, one message per line
searchrocket build-vocab                            # refresh the spelling vocabulary
searchrocket search "what did we decide about the NAS"
searchrocket miss "the undo script" old-backup-folder-notes#0
```

Chat lines look like
`{"conversation": "c-2026-03-14", "n": 2, "role": "assistant", "text": "...", "ts": "2026-03-14T19:12:00"}`.
Notes may start with a front-matter block carrying `date:`, `title:` and `superseded_by:`.

## Configure

Copy `config.example.yaml` to `./searchrocket.yaml` (or `~/.config/searchrocket/config.yaml`,
or point `SEARCHROCKET_CONFIG` at it). Everything is optional:

- **collections**: names, `kind: knowledge | conversations`, a one-line `about` the planner
  reads, and an optional `floor` date for conversation records.
- **embed**: any OpenAI-compatible or Ollama embeddings endpoint, or a local
  sentence-transformers model. Empty = BM25-only, and every report says so.
- **rerank**: cross-encoder model and device. Off or missing = "rerank unavailable" in the report.
- **planner**: any OpenAI-compatible or Ollama chat endpoint, a model and an optional fallback.
  Empty = the round is skipped and the report says why. The fallback is always reported.
- **lanes**: optional timeline file, entity-card SQLite file, folders to code-grep.

API keys are never written in the config: give the *name* of an environment variable
in `api_key_env`.

## Tests

```
pip install ".[test]"
pytest -q tests
```

The tests run against the demo corpus in a throwaway folder, with no network and no
models. They include a small synthetic eval seed (queries with the document that must
come back in the top 3).

## Honest limits

- The dense store is brute-force cosine over SQLite. Fine for a personal corpus (tens of
  thousands of chunks); beyond that, put a vector database behind `dense.py`.
- The spelling lanes learn from your corpus. On a tiny corpus they can "correct" a real
  word to a rarer one; the report always shows the correction it applied.
- The reranker numbers quoted in `rerank.py` come from an 8-query eval. Measure on your data.

## License

Apache-2.0. See LICENSE.
