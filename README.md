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

Solving needs `qwen3:4b`, `qwen3-vl:4b` and `gemma3:4b` in Ollama:

```bash
.venv/bin/jee-lens solve --text "A ball is thrown at 20 m/s at 30° (g = 10 m/s²). Range in m? (A) 20 (B) 20√3 (C) 40 (D) 40√3"
.venv/bin/jee-lens solve --image question.jpg              # photo → reader (VLM) → ... → explainer
curl -s localhost:8401/solve -H 'content-type: application/json' -d '{"text": "...", "subject": "physics"}'
curl -s localhost:8401/solve/upload -F image=@question.jpg
```

| Endpoint | |
|---|---|
| `GET/POST /search` | Hybrid search with `subject`, `class_level`, `chapter`, `kind` filters; `mode=hybrid\|dense\|sparse` |
| `GET /documents`, `/documents/{doc_id}` | Corpus catalog by exam, subject, class, year, kind, status |
| `GET /questions`, `/questions/{id}`, `/questions/stats` | Past-paper questions by exam, year, paper, session, subject, type |
| `POST /ingestion/register`, `/ingestion/pending`, `/ingestion/documents/{doc_id}` | Load manifest, enqueue jobs |
| `POST /solve`, `/solve/upload`, `/solve/stream` | Solve from text or a photo; `stream` sends one server-sent event per agent step |
| `GET /solve/runs/{id}`, `/pages/{doc_id}/{page}/image` | Stored solve run (steps, tokens, citations); cited page image |
| `GET /health`, `/ready` | Liveness and dependency readiness |

## Status

Milestones 1-2 of 5 done: corpus, ingestion, hybrid search, and the solve path (reader, researcher,
subject solvers with SymPy / pint / RDKit tools, verifier loop, explainer with checked citations).
Evals, the MCP server and the UI are next. Dated log with numbers and decisions: [docs/PROGRESS.md](docs/PROGRESS.md).

<!-- STATUS:START -->
**Indexed** (2026-12-31, Mac M3 Pro, CPU parsing, Ollama `nomic-embed-text` on the host):

| | |
|---|---|
| NCERT | All 11 books (Physics, Chemistry, Maths, class 11 and 12): 74 chapters, 1,923 pages, 3,256 chunks (text, worked examples, summaries, exercises), each with chapter, section and printed page number. |
| JEE (Advanced) | 40 papers stored (2007 to 2026). 790 per-question records from 2017, 2018 (physics and chemistry only), 2021 to 2026, with section, type, marking scheme (incl. partial marks) and options. 235 carry a JEEBench gold answer (2017 to 2023). 2024 to 2026 have no public answer key, so they are not scored. Scanned papers (2013, 2015, 2016, 2019), 2007 to 2014 and 2020 need the VLM reader; 2022 has 5 image-only pages. Page images are rendered at ingestion when page rendering is on. |
| JEE (Main) | 20 B.E./B.Tech papers from NTA. 1,422 question records with NTA question and option ids; 1,375 joined to NTA final answer keys. One NTA PDF (28 Jan 2025 shift 1) has a broken xref table and yields 2 questions. |

**Retrieval check** (2026-12-30, on the first 20 chapters; re-run on the full set in milestone 3): 90 NCERT
exercise questions (5 per chapter, 18 chapters) used as queries; a hit is a non-exercise chunk from the
question's own chapter. Subject filter on, no reranker.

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
