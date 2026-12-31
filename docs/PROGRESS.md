# Progress log

Dated notes per milestone: what was built, measured numbers (with setup), decisions taken, what is left.
Hardware for every number: MacBook Pro M3 Pro, 18 GB, models served by Ollama on the host (Metal), shared
with other projects' jobs (so wall-clock times are upper bounds).

## 2026-12-31: corpus completed

- `jee-lens fetch --only ncert` succeeded this time (ncert.nic.in answered again): all 11 NCERT books are in
  MinIO and the manifest (168 documents). Ingested: **74 chapters, 1,923 pages, 3,256 chunks** (was 20 chapters /
  871 chunks). Embedding took 128 s for 2,385 new chunks (nomic-embed-text); whole run 4.6 min.
- JEE (Main) parser fix: NTA prints the marking scheme per question, and since 2025 numerical (SA) questions
  also lose 1 mark for a wrong answer. The M1 parser hard-coded 0 for SA; it now uses the printed value.
  JEE (Main) papers re-ingested (this also rendered their page images).
- JEE (Advanced) 2024, 2025 and 2026 have no public answer keys (jeeadv.ac.in removed them and JEEBench stops
  at 2023). **They are excluded from scoring**; their questions stay searchable via `past_paper_lookup`.
  The Wayback Machine was tried for archived official keys and rate-limited us (HTTP 429), so not pursued.

## 2026-12-31: milestone 2 (solve path)

Built:
- `LLM` protocol with `OllamaChat` (used for every number here) and `OpenAIChat` (OpenAI-compatible, for a
  LiteLLM proxy or cloud keys; implemented, **not run**: no cloud keys on this machine).
- Five subagents in `app/agents/` wired as a LangGraph `StateGraph` in `app/services/orchestrator.py`:
  reader → researcher → solver[subject] → verifier ⇄ solver (max 2 re-solves) → finalize → explainer.
- Reader: qwen3-vl:4b transcribes a photo / crop to text + options + figure description + subject + type.
  Text input with subject/type hints skips the model; text without hints is classified by qwen3:4b.
- Question cropping (`app/pipeline/papers/crop.py`): a stored question is cut out of its paper PDF by its
  label (`Q.n` for JEE Advanced, `Question Number : n` for NTA; English copy first), so the VLM reads one
  question instead of a page.
- Solvers: maths / physics / chemistry specialists (own prompt, model setting and tool set) and a generalist.
  Tools in `app/tools/`: `sympy` (run in a separate, killable process with a name blocklist), `unit_convert`,
  `dimensions` (pint), `physical_constant` (CODATA 2018 via pint), `element_info`, `molecule_info` (RDKit:
  formula, unsaturation, chiral centres, stereoisomer count), `search_textbook`, `past_paper_lookup`
  (never returns answers).
- Verifier: independent re-solve that sees only the candidate's final answer, not its working; passes only when
  its own parsed answer matches (a bare `VERDICT: PASS` is not enough). On fail the solver gets the reason.
  When re-solves run out, the reported answer is the one most often reached by any attempt or re-solve,
  marked `verified=false`.
- Explainer (gemma3:4b, JSON mode) cites excerpts `[n]` and quotes a phrase for each citation; `cite_check`
  fuzzy-matches each quote against the cited page's text (rapidfuzz partial ratio ≥ 85) and drops failures.
- Budgets per solve: re-solves, token budget (40k), wall clock (900 s).
- `/solve` (JSON), `/solve/upload` (multipart photo), `/solve/stream` (SSE, one event per agent),
  `/solve/runs/{id}`, `/pages/{doc_id}/{page}/image`; `solve_runs` table (migration 0002) stores every run with
  per-agent steps and token counts; OTel spans per agent, LLM call (tokens) and tool call.
  `jee-lens solve --text ... | --image ...` from the terminal. Optional Jaeger in compose (`--profile obs`).

Measured (single runs, not a benchmark; the benchmark is milestone 3):
- qwen3:4b decodes ~41 tok/s. It is the Qwen3-4B-Thinking-2507 build: it always reasons (an easy MCQ took
  2.9k tokens / 72 s), and `think=false` does not stop it.
- qwen3-vl:4b reading one question crop: ~90 s and ~3k tokens with its default thinking; **15-18 s** when the
  assistant turn is prefilled with an empty think block, with the same transcription on the samples checked
  (JEE Advanced 2023 P1 Q4/Q5). Ollama's JSON-schema mode returned `{}` while the model was thinking, so the
  reader prefills the start of the JSON object instead. gemma3:4b reads in 12-17 s but garbled the maths
  (e.g. `\nu_n` for `\sqrt{n}`) and looped on one crop, so it is not the reader.
- End-to-end: a text projectile MCQ: answer B, verified, 100 s (solver 48 s, verifier 21 s, explainer 30 s;
  explainer made 2 citations, 1 passed the page check). A photo of JEE Advanced 2023 P1 Q5 (hard 3-D geometry)
  took 379 s; reader 32 s, solver hit its 6,144-token cap.

Decisions taken on the user's behalf:
- Kept qwen3-vl:4b as the reader (accuracy) and made it fast with prefill rather than switching to gemma3.
- The VLM also classifies subject and type: gemma3:4b as a separate classifier labelled a maths MCQ as
  physics/integer in the first test.
- No math-specialist model (Qwen2.5-Math) is pulled; the maths specialist is qwen3:4b with a maths prompt and
  SymPy. Generalist vs specialist is therefore a prompt + tool-set comparison, measured in M3.
- `think=false` is kept as a config switch but not used in ablations, because this model ignores it.

Left for later milestones: eval harness and numbers (M3), MCP server + tool-selection measurements (M4), UI (M5).
