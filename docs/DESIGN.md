# JEE Lens: design

A student photographs a JEE question. JEE Lens reads it, retrieves the NCERT material it depends on,
solves it with subject-specialist solvers and tools, verifies the answer independently, and explains it
with citations (NCERT book, chapter, page) that are checked against the real page.

Status: all five milestones are built (corpus, ingestion and search; solve path; evals; MCP server; UI). The
whole-paper JEE (Main) eval was still running in chunks at the time of writing. See docs/PROGRESS.md for the
dated log, the numbers and what is left, and docs/writeup.md for the summary.

---

## 1. High-level design

### 1.1 Components

```
                       ┌──────────────────────── sync API (FastAPI :8401) ────────────────────────┐
 photo / text  ──────► │ /solve ─► Orchestrator (LangGraph) ─► reader ─► researcher ─► solver(s)  │
                       │                                   ▲            │            │           │
                       │                                   └─ verifier ◄┘◄───────────┘           │
                       │                                         │ pass                          │
                       │                                         ▼                               │
                       │                                     explainer ─► answer + citations     │
                       │ /search  /documents  /questions  /ingestion/*  /health  /ready          │
                       └───────┬───────────────┬────────────────┬──────────────────┬──────────────┘
                               │               │                │                  │
                     Postgres + pgvector    Redis (RQ)       MinIO (S3)     LiteLLM gateway (:8090)
                     docs, pages, chunks,   ingestion        PDFs, page     gemini-flash, gpt-oss-120b/20b,
                     questions, jobs,       queue            images         qwen3.8-27b, llama-3.3-70b;
                     runs, evals                                            Ollama: nomic-embed-text
                               ▲               │
                               └── workers ◄───┘   (PDF → pages → chunks → embeddings; paper parsing;
                                                    VLM captioning; eval runs)
                       MCP server (stdio/HTTP): search_textbook, read_image, sympy_solve, unit_convert,
                       constants, periodic_table, past_paper_lookup, solve_question
```

| Component | Responsibility |
|---|---|
| API (FastAPI) | Sync request/response: solve, search, catalog, enqueue ingestion. Stateless; scale horizontally. |
| Orchestrator | LangGraph state machine with a mostly fixed flow; branches only for routing and verification retries. Enforces budgets. |
| Subagents | reader, researcher, solver (per subject), verifier, explainer. Each is a node with its own prompt, model and tools. |
| Workers (RQ on Redis) | Everything slow or bursty: ingestion, VLM page captioning, embedding backfills, eval runs. |
| Postgres + pgvector | Single store for metadata, text, vectors (HNSW) and full-text (tsvector/GIN). One system to back up and reason about. |
| MinIO | Original PDFs and rendered page images (local S3; any S3 in production). |
| Model gateway | The shared LiteLLM gateway (default since 2026-12-31) in front of free hosted models (Groq with Cloudflare fallback, Gemini, Cloudflare) and local Ollama; per-agent model choice is configuration, not code. Direct Ollama stays as a backend option. See §2.11. |
| MCP server | Exposes the same tools to external agents and to our own orchestrator; the whole solver is also a tool. |
| OpenTelemetry | One trace per request/job; spans per agent step, tool call, retrieval and model call, with token counts. |

### 1.2 Data flow

Ingestion (async): `corpus fetch` downloads from official sources → sha256 → MinIO + `corpus/manifest.json`
→ `register` upserts `documents` → enqueue one job per document → worker: PDF → pages (text + JPEG) →
NCERT chapters: structure-aware chunks → embeddings → `chunks` (vector + tsvector); papers: per-question
records with marking scheme and official answers → `questions`.

Solve (sync, target): image → **reader** (VLM) → `{latex, options, diagram_desc, qtype, subject, chapter_guess}`
→ **researcher** (hybrid search filtered by subject/chapter guess) → evidence with citations → **router**
picks the subject solver → **solver** (tools: SymPy, pint, constants, RDKit) → candidate answer + working →
**verifier** (independent method, unit/format checks) → pass: **explainer**; fail: back to solver with the
reason (max 2 re-solves) → explanation whose every citation is re-checked against `pages.text`.

### 1.3 Sync API vs background workers

| Sync (request path, p95 target) | Background (RQ) |
|---|---|
| `/search` (< 300 ms without reranker) | PDF parsing, page rendering, chunking, embedding |
| `/documents`, `/questions` (< 50 ms) | VLM captioning of figures / equation-dense pages |
| `/solve` streaming (budgeted, ≤ 60 s local) | Whole-paper eval runs and ablations |
| enqueue endpoints (return 202 + job id) | Re-index after a parser or embedding-model change |

### 1.4 Failure handling

- **Budgets** on every solve: max 2 re-solves, token/cost cap, wall-clock timeout. Hitting any of them
  returns the best candidate marked `verified=false` ("couldn't verify") instead of an error.
- **Ingestion jobs** are idempotent (pages/chunks/questions for a document are replaced in one transaction),
  retried by RQ (2 retries, 30 s / 120 s backoff), and recorded in `ingestion_jobs` with status and error.
  A document whose sha256 changes is re-ingested; an unchanged one is skipped.
- **Corrupt sources**: unreadable PDF pages are recorded per page (`unreadable_pages`) rather than failing
  the document. Downloads resume with HTTP Range and back off on errors.
- **Degraded dependencies**: reranker down → fused order is returned; Ollama down → `/ready` reports it,
  dense search fails with 503 while sparse-only search keeps working; Postgres/Redis/S3 down → `/ready` 503.
- **Errors** are typed (`NotFoundError`→404, `ValidationError`→422, `DependencyError`→503) and logged as
  structured JSON with the trace id.
- **Hosted models**: 429/503 are retried after `retry-after`; Groq's 400 `tool_use_failed` gets one retry
  with a note. A provider that is still out of quota or down raises `ProviderUnavailableError`: a solve
  fails with 503, and an eval stops, keeps what finished and resumes by name later (the item is not scored 0).

### 1.5 Scaling

- API and workers are stateless; scale replicas independently. Ingestion parallelism = number of workers.
- Corpus size is small (≈ 3k textbook pages, ≈ 10k chunks, a few thousand questions); one Postgres with
  HNSW handles it with large headroom. Beyond ~5M chunks: partition `chunks` by subject or move vectors
  to a dedicated store behind the same `ChunkSearchRepository` interface.
- The expensive part is model inference. It sits behind the gateway, so local models can be swapped for
  hosted ones per agent, and solve requests can be queued with backpressure when GPUs are saturated.
- Caching: query embeddings (LRU), retrieval results per (query, filters), and solver results per
  normalised question hash.

---

## 2. Low-level design

### 2.1 Layers

```
app/
  controllers/   FastAPI routers. Parse/validate HTTP, call one service, map errors. No SQL, no business logic.
  services/      Use cases: SearchService, IngestionService, CatalogService; adapters for S3, embeddings, reranker.
  repositories/  Protocol interfaces (interfaces.py) + Postgres implementations (postgres/). Only place with SQL.
  models/        Pydantic: domain models (domain.py) and the corpus manifest schema (manifest.py).
  pipeline/      Pure, testable transforms: ingestion (pdf_extract, text, chunker), papers (parsers,
                 answer keys), retrieval (RRF). No I/O.
  workers/       RQ queue adapter and job entry points.
  corpus/        Downloader and corpus fetcher (official sources → MinIO + manifest).
  core/          Settings (pydantic-settings), logging, telemetry, errors, DI container (composition root).
```

Dependencies point inwards: controllers → services → repositories/pipeline → models. The container in
`core/container.py` is the only place that constructs concrete classes; everything else receives its
collaborators through the constructor.

### 2.2 Key interfaces

```python
class Embedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...

class ChunkSearchRepository(Protocol):
    async def dense(self, embedding: list[float], filters: SearchFilters, limit: int) -> list[int]: ...
    async def sparse(self, query: str, filters: SearchFilters, limit: int) -> list[int]: ...
    async def hydrate(self, chunk_ids: Sequence[int]) -> dict[int, ScoredChunk]: ...

class Reranker(Protocol):            # NoopReranker | TeiReranker (cross-encoder via TEI /rerank)
    async def scores(self, query: str, passages: Sequence[str]) -> list[float]: ...

class ObjectStore(Protocol):         # MinioStore
    def put_file(self, key: str, path: Path, sha256: str, content_type: str) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...

# Milestone 2+
class Agent(Protocol):               # reader, researcher, solver[subject], verifier, explainer
    async def run(self, state: SolveState, budget: Budget) -> SolveState: ...
class Tool(Protocol):                # also exported through MCP
    name: str; schema: dict; embedding: list[float]
    async def __call__(self, **kwargs) -> ToolResult: ...
```

### 2.3 Data model (Postgres)

| Table | Key columns | Notes |
|---|---|---|
| `documents` | `doc_id` (unique), `kind`, `exam`, `year`, `session`, `shift`, `paper`, `exam_date`, `subject`, `class_level`, `book_title`, `part`, `chapter_number`, `chapter_title`, `source_url`, `s3_key`, `sha256`, `status`, `ingested_sha256` | Mirrors the manifest; `status` ∈ registered/queued/processing/ingested/failed. |
| `pages` | (`document_id`, `page_number`), `page_label`, `text`, `image_s3_key` | `page_number` = PDF index, `page_label` = printed page number. Used for citation checks and page-image retrieval. |
| `chunks` | `id`, `document_id`, `ordinal`, `kind` (text/worked_example/exercise/summary), `section_path[]`, `heading`, `page_start/end`, `page_label_start/end`, `content`, `embedding vector(768)`, `tsv` (generated) | HNSW (`vector_cosine_ops`) + GIN on `tsv`; heading weighted A, body B. |
| `questions` | `document_id`, `exam`, `year`, `paper`/`session`/`shift`, `number`, `external_id` (NTA id), `subject`, `section`, `qtype`, `marks_correct`, `marks_wrong`, `partial_marking`, `text`, `options` jsonb, `answer` jsonb, `answer_source`, `page_numbers[]`, `image_s3_keys[]`, `needs_vision` | Unique (`document_id`, `subject`, `number`). |
| `ingestion_jobs` | `document_id`, `status`, `stats` jsonb, `error`, timestamps | One row per enqueue. |
| `solve_runs` | config, input kind, problem, answer, verified, stop reason, attempts, verdicts, evidence, explanation, per-agent steps, prompt/completion tokens, seconds, trace id | One row per solve (migration 0002). |
| `eval_runs`, `eval_results` | run name + config; per item: predicted, gold, verified, marks, max marks, seconds, tokens, detail | Resumable: items already scored for a run name are skipped. |

### 2.4 Corpus metadata and object layout

Manifest entry (`corpus/manifest.json`, schema in `app/models/manifest.py`): `doc_id, kind, exam, year,
session, shift, paper, exam_date, language, subject, class_level, book_title, book_code, part,
chapter_number, chapter_title, source_url, source_member, s3_key, sha256, size_bytes, page_count,
content_type, license, retrieved_at`.

```
ncert/class-11/physics/part-1/ch-03.pdf        ncert/class-11/maths/ch-05.pdf (single-part book)
ncert/class-12/chemistry/part-2/answers.pdf    jee-advanced/2023/paper-1/questions.pdf
jee-main/2025/session-2/2025-04-03-shift-1/questions.pdf
jee-main/2025/session-2/final-answer-key.pdf   jeebench/data.zip
pages/<doc_id>/p-0001.jpg                      (rendered page images)
```

### 2.5 API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/ready` | Liveness; readiness checks Postgres, Redis, S3 (and reports Ollama). |
| GET/POST | `/search` | `q`, filters (`subject`, `class_level`, `chapter`, `kind`), `top_k`, `mode` (hybrid/dense/sparse), `rerank`. Returns chunks with `citation`, `dense_rank`, `sparse_rank`, `rrf_score`. |
| GET | `/documents`, `/documents/{doc_id}` | Filter by exam/subject/class/year/kind/status; latest job. |
| GET | `/questions`, `/questions/{id}`, `/questions/stats` | Filter by exam/year/paper/session/subject/qtype/has_answer. |
| POST | `/ingestion/register` | Load the manifest into `documents`. |
| POST | `/ingestion/documents/{doc_id}`, `/ingestion/pending` | Enqueue jobs (202). |
| POST | `/solve` | JSON: `text` and/or `images_b64`, optional `subject`, `qtype`, `options`, `config` (ablation switches). Returns answer, verified flag, attempts, verdicts, evidence, checked citations, per-agent steps and tokens. |
| POST | `/solve/upload` | Multipart photo (+ optional text). |
| POST | `/solve/stream` | Same body as `/solve`; server-sent events: one `step` per finished agent, then `result`. |
| GET | `/solve/runs/{id}` | A stored solve run. |
| GET | `/pages/{doc_id}/{page}/image` | Rendered page image (citations open it). |

### 2.6 Retrieval

Dense: `embedding <=> q` on HNSW (`ef_search=100`, iterative scan so metadata filters don't starve the
result). Sparse: `plainto_tsquery` with terms OR-ed and ranked by `ts_rank_cd`, because AND-ing every word
of a question kills recall. Fusion: RRF with k = 60 over the top 50 of each. Optional cross-encoder
reranker over the top 20. nomic-embed-text uses its `search_document:` / `search_query:` prefixes.

Text conversion vs. page-image retrieval: pages are stored as text and as JPEG. The M3 comparison embeds
page images (or VLM captions of them) and measures chapter recall@k against the text index.

### 2.7 Orchestrator and subagents (milestone 2)

```
START → reader → route(subject, qtype) → researcher → solver[subject] → verifier
verifier --pass--> explainer → cite_check → END
verifier --fail & retries<2 & budget ok--> solver (with failure reason)
verifier --fail & exhausted--> explainer(verified=false) → END
```

- **reader**: qwen3-vl:4b. Output schema is strict JSON validated by Pydantic; on invalid JSON one repair
  retry, then fail with "couldn't read".
- **researcher**: `/search` with the reader's subject/chapter as soft filters (fallback unfiltered), plus
  past-paper lookup for similar questions. Returns concepts, formulas and worked examples with citations.
- **solver[maths]**: SymPy tools; compares a math-specialist model (e.g. Qwen2.5-Math) against the general
  model. **solver[physics]**: SymPy + pint + CODATA constants. **solver[chemistry]**: RDKit (structures,
  formulas), periodic table and thermo data. Each has its own prompt, few-shots, tools and model.
- **verifier**: re-solves by a different method (numeric substitution, limiting cases, dimensional
  analysis, back-substitution into options), checks units and the answer format required by `qtype`.
- **explainer**: writes the explanation; every citation is resolved to a `pages` row and the quoted span is
  fuzzy-matched against that page's text. Unverifiable citations are dropped.
- **Tool selection by embedding**: tool descriptions are embedded once; each request is embedded and only
  the top-k tool schemas are sent to the model. Measured: tool recall@k against a labelled set and prompt
  tokens saved vs. sending all schemas.

As built (M2; the hosted defaults since 2026-12-31 are in §2.11, the local models are listed here):

| Agent | Model (local) | Notes |
|---|---|---|
| reader | qwen3-vl:4b | Prefilled with an empty think block + `{"text": "` so it transcribes without its ~3k-token reasoning (90 s → 15 s per crop) and stays on the JSON shape; one repair retry. Also returns subject and type. Text with hints skips the model; text without hints is classified by qwen3:4b. |
| researcher | none (hybrid search) | Subject filter, falls back to unfiltered; exercises excluded; top 4 chunks, 1,200 chars each. |
| solver[maths / physics / chemistry / generalist] | qwen3:4b (per-subject override settings) | Own prompt and tool set; up to 4 tool rounds; 6,144-token cap; if the cap hits before a `FINAL:` line, one short follow-up asks for the final line only. |
| verifier | qwen3:4b | Sees the problem and the candidate's final answer only. Pass = its own parsed answer matches. |
| explainer | gemma3:4b (JSON mode) | Citations `[n]` + a verbatim quote each; `cite_check` fuzzy-matches the quote against `pages.text` of the cited page range (rapidfuzz partial ratio ≥ 85); failures are dropped. |

Final answer when the loop ends unverified: the answer reached most often across attempts and independent
re-solves (ties → latest attempt), `verified=false`, with `stop_reason` ∈ verified / resolves_exhausted /
token_budget / timeout / unreadable.

Tools (`app/tools/`, shared with the MCP server): `sympy` (separate process, 10 s kill timeout, name
blocklist, SymPy-only namespace), `unit_convert`, `dimensions`, `physical_constant` (pint, CODATA 2022),
`element_info`, `molecule_info` (RDKit), `search_textbook`, `past_paper_lookup` (no answers, to avoid leaking
gold answers into evals). Question images for evals and the UI are cropped from the paper PDF by question label
(`app/pipeline/papers/crop.py`).

### 2.8 Evals (milestone 3)

- Whole papers under the real marking scheme, including negative and partial marks (JEE Advanced
  multi-correct partial credit is implemented from the section instructions stored per question):
  score / max, by subject and by question type.
- Ablations: no RAG / RAG / RAG + tools / single agent vs. orchestrator / generalist vs. specialist solvers.
- Retrieval: chapter recall@k on questions with a known chapter. Citation validity rate.
- Text conversion vs. page-image retrieval.

As built (M3): `app/evals/papers.py` builds items either from a stored paper (gold answer + the paper's own
marking scheme per question; input = JEEBench LaTeX text when the question is in JEEBench, the PDF text
layer when it is clean, otherwise the VLM transcription of the question crop, cached in
`questions.metadata.vlm`) or from a stratified JEEBench sample (JEE Advanced 2023 scheme by type). Every
scored item is a row in `eval_results`, so runs resume by name and run in chunks (`--limit`);
`scripts/eval_driver.py` runs a plan of chunks under the machine-wide heavy-job lock and pauses between
chunks. Two scoring policies: `answer_all` and `skip_unverified` (leave unverified answers blank where a
wrong answer costs marks). Ablation ladder: `single` (one model call: no RAG, no tools, no verifier,
generalist prompt) → `rag` → `rag_tools` (generalist with all tools) → `specialists` → `full`
(+ verifier, one re-solve). Citation validity re-runs only the explainer + cite_check on stored solve runs.
Scanned papers (no text layer) are read page by page by the VLM (`app/services/vision_papers.py`):
subject header, section schemes and questions per page, assembled with subject/section carry-over and
matched to JEEBench gold answers.

### 2.9 MCP server and tool selection (M4)

`app/mcpserver/server.py` is an MCP server (low-level SDK server, stdio or streamable HTTP on :8402 with
DNS-rebinding protection) exposing the same `Tool` objects the solvers use, plus `solve_question` (the
whole pipeline) and `select_tools` (ranks the server's tools for a task by embedding similarity). The
client demo (`jee-lens mcp-demo`) calls `select_tools`, loads only the top-k schemas into a local model and
executes its tool calls over MCP. Measured in `app/evals/tool_selection.py`: recall@k / MRR on 52
labelled requests and the real prompt tokens (Ollama `prompt_eval_count`, prefix cache defeated with a
nonce) that the schemas cost with all tools vs top-k.

### 2.10 UI (M5)

A single static page (`app/ui/index.html`, Preact + htm + KaTeX from a CDN, no build step) served by the
API at `/ui`: question text and/or photo, optional subject/type, streamed agent steps over
`/solve/stream`, answer with a verified badge, the reader's transcription, the explanation with KaTeX, and
citations that open the cited NCERT page image (`/pages/{doc_id}/{page}/image`); failed citations are shown
struck out. `?run=<id>` replays a stored solve run. Chosen over a Vite/React build to keep the compose demo
to one image; the trade-off is a CDN dependency at view time.

### 2.11 Model gateway (2026-12-31)

The default backend is the shared LiteLLM gateway (`JEE_LLM_BACKEND=openai`, `JEE_LLM_URL=
http://localhost:8090/v1`, `http://host.docker.internal:8090/v1` from containers, master key in the local
`.env` only). Why: the local 4B models need ~5 min per full-system question on a laptop (median 294 s) and
hold the machine-wide heavy lock; free hosted models are ~10x faster and much stronger, and the gateway
gives every side project one key, one place for fallbacks, and the same OpenAI dialect for local models.

| Agent | Gateway model | Provider (fallback) |
|---|---|---|
| reader | `gemini-flash` | Gemini (vision; free tier ~20 requests/day, fallback reader `local-qwen3-vl-4b`) |
| classifier | `gpt-oss-20b` | Groq (Cloudflare) |
| solvers | `gpt-oss-120b` | Groq (Cloudflare) |
| verifier | `qwen3.8-27b` | Groq (Cloudflare): a different model family from the solver |
| explainer | `llama-3.3-70b` | Cloudflare |
| embeddings | `nomic-embed-text` | local Ollama, unchanged (the index was built with it) |

Agents use different models because free tiers rate-limit per model (Groq ~100 requests/day and 8k
tokens/min each). Each step records the provider:model that actually answered (`x-litellm-model-name` /
`x-litellm-model-api-base`), so a gateway fallback is visible in solve runs and eval results; eval runs
store the per-agent models in their config. Hosted APIs ignore assistant prefill, so the reader accepts a
complete JSON object as well as the prefilled continuation. `JEE_LLM_BACKEND=ollama` with the local tags
above talks to Ollama directly and is how the local baselines were measured.

---

## 3. Milestones

| # | Scope | Exit criteria |
|---|---|---|
| 1 | Design, corpus fetcher + manifest, MinIO, ingestion worker, NCERT chunks + embeddings, JEE Advanced and JEE Main question records, hybrid `/search`, catalog endpoints, tests, CI | Full NCERT set indexed; ≥ 2 JEE Advanced years parsed; CI green |
| 2 | Reader (VLM) + orchestrator + subject solvers with tools + verifier + explainer with citation checks; `/solve`; OTel traces with tokens | Solves a paper end-to-end locally within budgets |
| 3 | Eval harness with real marking; ablations; retrieval recall; citation validity; text vs page-image retrieval; VLM transcription of equation-dense pages | Published score table in README |
| 4 | MCP server with embedding-based tool selection (recall@k, tokens saved); solver exposed as a tool | MCP client demo + measurements |

Status per milestone, with dates and numbers: docs/PROGRESS.md.
| 5 | React + KaTeX UI: upload, streamed steps, citations that open the page image | Demo deployable with compose |
