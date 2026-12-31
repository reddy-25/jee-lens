# JEE Lens

[![ci](https://github.com/reddy-25/jee-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/jee-lens/actions/workflows/ci.yml)

Photograph a JEE question and get a verified solution, explained with citations to the exact NCERT page
it depends on. JEE Lens is a multimodal RAG over the NCERT class 11 and 12 Physics, Chemistry and Maths
textbooks and past JEE papers.

```
photo ─► reader (VLM → LaTeX) ─► researcher (dense search) ─► subject solver (+ SymPy / pint / RDKit)
                                                                    │            ▲
                                                                    ▼   fail     │
                                                                verifier ────────┘
                                                                    │ pass
                                                                    ▼
                                                    explainer (citations checked against real pages)

 corpus fetch ─► MinIO ─► Redis queue ─► worker: PDF → pages → chunks → nomic-embed-text ─► Postgres
                                                  papers → per-question records + answer keys   (pgvector + FTS)
 /search = pgvector ∪ Postgres full-text → weighted RRF (k=60) → optional cross-encoder → chunks with citations
 MCP server (stdio / HTTP :8402) = the solver tools + solve_question + select_tools (embedding tool selection)
```

![JEE Lens UI: agent steps, verified answer, explanation and checked NCERT citations](docs/img/ui.png)

*A question written for this project, solved locally (qwen3-vl:4b, qwen3:4b, gemma3:4b on a laptop): the
classifier said maths, retrieval overruled it to physics, the physics solver and the blind verifier agreed on
B, and of three citations the one quoting NCERT verbatim is kept while the other two are struck out.*

Design (HLD + LLD + milestones): [docs/DESIGN.md](docs/DESIGN.md). Corpus sources and gaps:
[corpus/README.md](corpus/README.md).

## Run it

Needs Docker, [Ollama](https://ollama.com) on the host with `nomic-embed-text` pulled (embeddings stay local),
and an OpenAI-compatible model gateway for the agents. The default is a LiteLLM proxy on `localhost:8090`
that routes each model name to a free hosted provider:

| Agent | Model (gateway name) | Provider |
|---|---|---|
| reader (photo → LaTeX) | `gemini-flash` | Gemini (vision) |
| classifier | `gpt-oss-20b` | Groq, falls back to Cloudflare |
| subject solvers | `gpt-oss-120b` | Groq, falls back to Cloudflare |
| verifier | `qwen3.8-27b` | Groq, falls back to Cloudflare |
| explainer | `llama-3.3-70b` | Cloudflare Workers AI |

```bash
cp .env.example .env      # then set JEE_LLM_API_KEY to your gateway key (.env is gitignored)
docker compose up -d      # postgres :8432, redis :8479, minio :8490, api :8401
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/jee-lens fetch                           # official sources → MinIO + corpus/manifest.json
.venv/bin/jee-lens register                        # manifest → documents table
.venv/bin/jee-lens ingest                          # enqueue; the compose worker processes the jobs
curl 'localhost:8401/search?q=range+of+a+projectile&subject=physics'
```

Gemini's free tier allows only about 20 requests a day per model, so `gemini-flash` reads about 20 photos a
day; after that set `JEE_READER_MODEL=local-qwen3-vl-4b` (local VLM through the same gateway). Evals do not
need it: JEEBench input is text and paper questions are VLM-read once and cached.

`jee-lens ingest --sync` runs ingestion in-process instead of through the queue. Any OpenAI-compatible
endpoint works (set `JEE_LLM_URL` and the `JEE_*_MODEL` names). Fully local instead: `JEE_LLM_BACKEND=ollama`
with `JEE_READER_MODEL=qwen3-vl:4b`, `JEE_CLASSIFIER_MODEL`/`JEE_SOLVER_MODEL`/`JEE_VERIFIER_MODEL=qwen3:4b`
and `JEE_EXPLAINER_MODEL=gemma3:4b` pulled in Ollama (how the local baselines below were measured).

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
| `GET /ui/` | Demo UI: question or photo, live agent steps, answer, explanation, citations that open the NCERT page |

### MCP server

The solver's tools (SymPy, units, dimensions, CODATA constants, elements, RDKit molecules, textbook search,
past-paper lookup), the whole pipeline (`solve_question`) and `select_tools` (ranks the tools for a task by
embedding similarity, so a client loads only the top-k schemas) over MCP:

```bash
.venv/bin/jee-lens mcp                      # stdio
docker compose up -d mcp                    # streamable HTTP at http://localhost:8402/mcp
.venv/bin/jee-lens mcp-demo "de Broglie wavelength of an electron accelerated through 150 V, in nm?"
```

```json
{ "mcpServers": { "jee-lens": {
    "command": "/path/to/jee-lens/.venv/bin/jee-lens", "args": ["mcp"],
    "env": { "JEE_DATABASE_URL": "postgresql://jee:jee@localhost:8432/jee_lens" } } } }
```

### Evals

```bash
.venv/bin/jee-lens eval --name jb12-full --source jeebench --per-subject 4 --config full   # resumable
.venv/bin/jee-lens eval --name main-full --exam jee_main --year 2025 --exam-date 2025-04-02 --shift 1 --input vlm
.venv/bin/jee-lens eval-report --name jb12-full           # → evals/results/jb12-full.json
.venv/bin/jee-lens eval-tools                             # tool-selection recall@k and schema tokens
.venv/bin/python scripts/eval_driver.py scripts/eval_plan.txt   # the local plan, in chunks
.venv/bin/python scripts/eval_driver.py --hosted scripts/eval_plan_hosted.txt   # through the gateway
```

## Status

All five milestones are built: corpus and ingestion, hybrid search, the solve path (reader, researcher,
subject solvers with SymPy / pint / RDKit tools, verifier loop, explainer with checked citations), evals,
the MCP server with tool selection, and the UI. Write-up: [docs/writeup.md](docs/writeup.md). Dated log with numbers and decisions: [docs/PROGRESS.md](docs/PROGRESS.md).

<!-- STATUS:START -->
**Indexed** (2026-12-31, Mac M3 Pro, CPU parsing, Ollama `nomic-embed-text` on the host):

| | |
|---|---|
| NCERT | All 11 books (Physics, Chemistry, Maths, class 11 and 12): 74 chapters, 1,923 pages, 3,256 chunks (text, worked examples, summaries, exercises), each with chapter, section and printed page number. |
| JEE (Advanced) | 40 papers stored (2007 to 2026). 790 per-question records from 2017, 2018 (physics and chemistry only), 2021 to 2026, with section, type, marking scheme (incl. partial marks) and options. 235 carry a JEEBench gold answer (2017 to 2023). 2024 to 2026 have no public answer key, so they are not scored. Scanned papers (2013, 2015, 2016, 2019), 2007 to 2014 and 2020 need the VLM reader; 2022 has 5 image-only pages. Page images are rendered at ingestion when page rendering is on. |
| JEE (Main) | 20 B.E./B.Tech papers from NTA. 1,422 question records with NTA question and option ids; 1,375 joined to NTA final answer keys. One NTA PDF (28 Jan 2025 shift 1) has a broken xref table and yields 2 questions. |

**Retrieval check** (2026-12-31, full corpus): 240 NCERT exercise questions from 55 chapters used as
queries; a hit is a non-exercise chunk from the question's own chapter. Subject filter on, no reranker.

| mode | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| sparse (Postgres FTS) | 0.408 | 0.679 | 0.804 | 0.532 |
| dense (pgvector HNSW) | **0.733** | **0.908** | 0.946 | **0.811** |
| hybrid (RRF, k=60, equal weights) | 0.708 | 0.858 | 0.929 | 0.778 |
| hybrid, sparse weight 0.5 (the `/search` default) | 0.721 | 0.879 | 0.950 | 0.794 |

On the first 20 chapters (M1) hybrid won (recall@5 0.956 vs 0.944 dense). On the full corpus keyword search
confuses chapters that share vocabulary and is weak on maths (recall@5 0.27), so the researcher agent uses
dense search. The weights were picked on these same queries. Reproduce with `jee-lens eval-retrieval`.

**Evals** (M3; 12 JEE (Advanced) questions from JEEBench, 4 per subject, JEE (Advanced) 2023 marking, max 42;
local 4B models; details and caveats in [docs/PROGRESS.md](docs/PROGRESS.md)):

| config | score | correct |
|---|---|---|
| one model call | 25 | 7/12 |
| + NCERT retrieval | **36** | 10/12 |
| + tools offered (never called) | 35 | 10/12 |
| + subject specialists | 29 | 8/12 |
| + verifier, 1 re-solve | 23 | 8/12 |

**Hosted models through the shared LiteLLM gateway** (2026-12-31, same 12 questions; solver `gpt-oss-120b`
served by Groq and, after Groq's 100-requests/day cap, by its Cloudflare twin; verifier `qwen3.8-27b` on Groq;
each result row records the provider:model that answered). The free daily quotas (Groq and Cloudflare) ran
out during the ladder, so three rows are partial and are compared with the local run on the same questions:

| config | local 4B, n=12 (/42) | hosted (n) | local 4B on the same n |
|---|---|---|---|
| one model call | 25 | **21/21** (6) | 18/21 |
| + NCERT retrieval | 36 | 35/42 (12) | 36/42 |
| + tools offered | 35 | **14/14** (4; 6 tool calls) | 10/14 |
| + subject specialists | 29 | not run yet (0) | – |
| + verifier, 1 re-solve | 23 | **42/42** (12; Groq API direct) | 23/42 |

The full system went from 23 to 42 of 42 (12/12) and from a median of 294 s to 64 s per question. The hosted
solver calls tools (6 calls on 4 questions; the local 4B model made none in 36 offers). The only `rag` miss
that is not an error is one physics numerical; the other hit the token cap. Still to run on the hosted setup
(resumable, `scripts/eval_plan_hosted.txt`): the rest of the ladder, JEE (Advanced) 2023 Paper 1 and the whole
JEE (Main) 2 April 2025 shift 1 paper.

With 12 questions, ±1 question (3–4 marks) is noise. The verifier, the same 4B model, turned two correct answers
wrong once its answer was fed back to the solver. Citation check: 33 of 61 explainer quotes (54 %) were found
verbatim on the cited page. Scanned paper (JEE (Advanced) 2019 P1) read by the VLM: 48 of 54 questions.
Whole JEE (Main) paper from VLM transcriptions (2 April 2025 shift 1, NTA key and marking), local 4B models:
partial, 15 of 75 questions (chemistry Q51–65), 46/60; stopped on purpose to move to hosted models.

**Tool selection** (M4): 52 labelled requests, 9 tools, nomic-embed-text: recall@1 0.750, recall@3 0.923,
MRR 0.849. Sending the top 3 schemas instead of all 9 costs 486 instead of 1,220 prompt tokens (−60 %,
measured with qwen3:4b's `prompt_eval_count`).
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
