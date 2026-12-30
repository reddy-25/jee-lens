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
**Indexed so far** (2026-12-30, Mac M3 Pro, CPU parsing, Ollama `nomic-embed-text` on the host):

| | |
|---|---|
| NCERT | Class 11 Physics Part I + II and Chemistry Part I: 20 chapters, 496 pages, 871 chunks (text, worked examples, summaries, exercises), each with chapter, section and printed page number. The other 8 books are in the manifest's source list but ncert.nic.in stopped responding mid-fetch; `jee-lens fetch --only ncert` resumes them. |
| JEE (Advanced) | 40 papers stored (2007 to 2026). 790 per-question records from 2017, 2018 (physics and chemistry only), 2021 to 2026, with section, type, marking scheme (incl. partial marks) and options. 235 carry a JEEBench gold answer (2017 to 2023). Scanned papers (2013, 2015, 2016, 2019), 2007 to 2014 and 2020 need the VLM reader; 2022 has 5 image-only pages. Page images are rendered at ingestion when page rendering is on. |
| JEE (Main) | 20 B.E./B.Tech papers from NTA. 1,422 question records with NTA question and option ids; 1,375 joined to NTA final answer keys. One NTA PDF (28 Jan 2025 shift 1) has a broken xref table and yields 2 questions. |

**Retrieval check**: 90 NCERT exercise questions (5 per chapter, 18 chapters) used as queries; a hit is a
non-exercise chunk from the question's own chapter. Subject filter on, no reranker.

| mode | recall@1 | recall@5 | recall@10 | MRR | p50 / p95 latency |
|---|---|---|---|---|---|
| sparse (Postgres FTS) | 0.511 | 0.800 | 0.889 | 0.636 | 27 / 70 ms |
| dense (pgvector HNSW) | 0.722 | 0.944 | 0.967 | 0.816 | 57 / 107 ms |
| hybrid (RRF, k=60) | **0.789** | **0.956** | **0.989** | **0.850** | 81 / 158 ms |

Reproduce with `jee-lens eval-retrieval --per-chapter 5`.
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
