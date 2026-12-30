# JEE Lens

[![ci](https://github.com/reddy-25/jee-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/jee-lens/actions/workflows/ci.yml)

Photograph a JEE question and get a verified solution, explained with citations to the exact NCERT page
it depends on. JEE Lens is a multimodal RAG over the NCERT class 11 and 12 Physics, Chemistry and Maths
textbooks and past JEE papers.

```
photo ─► reader (VLM → LaTeX) ─► researcher (hybrid search) ─► subject solver (+ SymPy / pint / RDKit)
                                                                    │            ▲
                                                                    ▼   fail     │
                                                                verifier ────────┘
                                                                    │ pass
                                                                    ▼
                                                    explainer (citations checked against real pages)

 corpus fetch ─► MinIO ─► Redis queue ─► worker: PDF → pages → chunks → nomic-embed-text ─► Postgres
                                                  papers → per-question records + answer keys   (pgvector + FTS)
 /search = pgvector ∪ Postgres full-text → RRF (k=60) → optional cross-encoder → chunks with citations
```

Design (HLD + LLD + milestones): [docs/DESIGN.md](docs/DESIGN.md). Corpus sources and gaps:
[corpus/README.md](corpus/README.md).

## Run it

Needs Docker and [Ollama](https://ollama.com) on the host with `nomic-embed-text` pulled.

```bash
cp .env.example .env && docker compose up -d      # postgres :8432, redis :8479, minio :8490, api :8401
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/jee-lens fetch                           # official sources → MinIO + corpus/manifest.json
.venv/bin/jee-lens register                        # manifest → documents table
.venv/bin/jee-lens ingest                          # enqueue; the compose worker processes the jobs
curl 'localhost:8401/search?q=range+of+a+projectile&subject=physics'
```

`jee-lens ingest --sync` runs ingestion in-process instead of through the queue.

| Endpoint | |
|---|---|
| `GET/POST /search` | Hybrid search with `subject`, `class_level`, `chapter`, `kind` filters; `mode=hybrid\|dense\|sparse` |
| `GET /documents`, `/documents/{doc_id}` | Corpus catalog by exam, subject, class, year, kind, status |
| `GET /questions`, `/questions/{id}`, `/questions/stats` | Past-paper questions by exam, year, paper, session, subject, type |
| `POST /ingestion/register`, `/ingestion/pending`, `/ingestion/documents/{doc_id}` | Load manifest, enqueue jobs |
| `GET /health`, `/ready` | Liveness and dependency readiness |

## Status

Milestone 1 of 5: design, corpus, ingestion and hybrid search. Solving, verification and evals are next.
See [docs/DESIGN.md](docs/DESIGN.md#3-milestones).

<!-- STATUS:START -->
<!-- STATUS:END -->

## Copyright

The NCERT books and JEE papers are copyrighted by their publishers and are not in this repository. The
fetcher downloads them from the official websites into your own local object store. Only the scripts,
the source list and a metadata manifest (with sha256 checksums) are committed.

## Development

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy app
JEE_TEST_DATABASE_URL=postgresql://jee:jee@localhost:8432/jee_lens_test .venv/bin/pytest
```
