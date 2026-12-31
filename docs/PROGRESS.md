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
  `dimensions` (pint), `physical_constant` (CODATA 2022 via pint), `element_info`, `molecule_info` (RDKit:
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

## 2026-12-31: retrieval re-check on the full corpus

Same check as M1 (NCERT exercise questions as queries, hit = explanatory chunk from the question's own
chapter, subject filter on, no reranker), now over all 74 chapters: 240 queries from 55 chapters.

| mode | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| sparse (FTS) | 0.408 | 0.679 | 0.804 | 0.532 |
| dense (pgvector) | **0.733** | **0.908** | 0.946 | **0.811** |
| hybrid RRF, equal weights | 0.708 | 0.858 | 0.929 | 0.778 |
| hybrid RRF, sparse weight 0.5 | 0.721 | 0.879 | 0.950 | 0.794 |
| hybrid RRF, sparse weight 0.25 | 0.717 | 0.887 | **0.954** | 0.797 |

By subject (recall@5, equal-weight hybrid): physics sparse 0.70 / dense 0.93 / hybrid 0.89; chemistry
0.79 / 0.93 / 0.92; maths (26 queries) **0.27** / 0.73 / 0.50. With 20 chapters hybrid won (M1); with the
full corpus keyword search confuses chapters that share vocabulary, and it is nearly useless for maths.

Decisions: `/search` stays hybrid (people type keywords) with sparse weight 0.5 (better than equal weights
on every metric); the researcher agent, whose queries are whole questions, uses **dense** search. Caveat: the
weights were compared on these same 240 queries; there is no held-out set.

## 2026-12-31: milestone 4 (MCP server and tool selection): done

- `jee-lens mcp` (stdio) and `jee-lens mcp --http` / compose service `mcp` on 127.0.0.1:8402 (`/mcp`).
  Tools: sympy, unit_convert, dimensions, physical_constant, element_info, molecule_info, search_textbook,
  past_paper_lookup, solve_question, select_tools. Checked with the SDK client over both transports.
- Tool selection (nomic-embed-text, cosine between request and "name: description"), 52 labelled requests
  written for this (`evals/data/tool_requests.jsonl`), 9 rankable tools:
  **recall@1 0.750, recall@2 0.904, recall@3 0.923, recall@5 0.981, MRR 0.849**. Most top-1 misses rank
  `solve_question` first: its description ("solve a JEE question end to end") attracts any maths request.
  Descriptions were not tuned against this set.
- Prompt tokens the tool schemas cost (qwen3:4b's real `prompt_eval_count` with the schemas minus without,
  averaged over the 52 requests, prefix cache defeated with a nonce):

  | tools sent | schema tokens | saved vs all | recall@k |
  |---|---|---|---|
  | all 9 | 1,220 | | 1.000 |
  | top 1 | 216 | 82 % | 0.750 |
  | top 2 | 360 | 71 % | 0.904 |
  | top 3 | 486 | **60 %** | **0.923** |
  | top 5 | 735 | 40 % | 0.981 |

  With 9 tools the absolute saving is small (~730 tokens at k=3); it grows linearly with the catalogue, which is
  the case for MCP clients that connect several servers. k=3 is the default trade-off.
- MCP client demo (`jee-lens mcp-demo`, transcript in `evals/results/mcp_demo.txt`): the client starts the server
  over stdio, calls `select_tools(k=3)` → physical_constant, dimensions, unit_convert, gives qwen3:4b only those
  3 schemas, and executes its calls over MCP. For "de Broglie wavelength of an electron accelerated through
  150 V, in nm" it fetched h, mₑ and e and answered 0.100 nm (exact: 0.1001 nm).
- Fixed on the way: the constants tool said "CODATA 2018"; pint 0.26 ships CODATA 2022 values.

## 2026-12-31: milestone 3 (evals), in progress

Setup for every number in this section: Mac M3 Pro, 18 GB, Ollama on the host, one request at a time.
Reader qwen3-vl:4b (empty-think prefill), classifier/solvers/verifier qwen3:4b (Thinking-2507, always reasons),
explainer gemma3:4b, embeddings nomic-embed-text. Solver cap 6,144 completion tokens, verifier 4,096, 4 tool
rounds, 1 re-solve (`max_resolves=1`) in eval configs, 40k-token budget and 15-minute deadline per question.
The machine is shared through a lock with other projects, so runs go in resumable chunks.

**Reading a JEE (Main) paper with the VLM** (2 April 2025, shift 1, 75 questions). NTA's PDF has no text layer
for the question bodies, so every question goes through the reader: question crops at 150 dpi (101 crops,
questions spanning a page break get two), one VLM call per question. Mean 13.9 s, median 10.7 s, max 124 s
per question; 17 minutes for the paper. 2 of 75 came back unreadable (empty text); 58 of the 60 MCQs came back
with all four options. Known miss: an inline reaction scheme printed as an image ("consider the above
reaction") is dropped from the text.

**Ablation ladder on a JEEBench sample** (12 JEE (Advanced) 2016–2023 questions, 4 per subject, types
stratified, seed 11: 3 single-correct, 3 multi-correct, 3 integer, 3 numerical; JEE (Advanced) 2023
marking by type: MCQ +3/−1, multi-correct +4/−2 with partial marks, integer +4/0, numerical +3/0; maximum 42).
Input is JEEBench's LaTeX text, so the reader is not involved.

| config | what it adds | score /42 | accuracy | hit token cap | tool calls | p50 s/question |
|---|---|---|---|---|---|---|
| `single` | one qwen3:4b call, generalist prompt | 25 | 7/12 | 7 | – | 161 |
| `rag` | + 4 NCERT excerpts (dense search) | 36 | 10/12 | 5 | – | 147 |
| `rag_tools` | + tools (top-4 by embedding) | 35 | 10/12 | 4 | **0** | 117 |
| `specialists` | + subject solver prompts and toolsets | 29 | 8/12 | – | **0** | 163 |
| `full` | + blind verifier, 1 re-solve | 23 (25 skipping unverified) | 8/12 | – | **0** | 294 |

Reading it honestly: with 12 questions, one question is 3–4 marks. `single` → `rag` changed 3 questions from
wrong to right and none the other way. All three had run into the 6,144-token cap without RAG; with the
excerpts in context the model reached a FINAL answer sooner. `rag` → `rag_tools` changed one question each way,
which is a measure of run-to-run noise (sampling temperature > 0). The model **never called a tool** in 12
questions even though 4 were offered each time: qwen3:4b (thinking) prefers to work everything out in its
reasoning. Tools help only if the model calls them, so this run tells us nothing about their value on JEE
problems.

`rag` → `specialists`: the only two changes are questions where the specialist ran out of tokens with no FINAL
answer (scored 0). `specialists` → `full` is the interesting one. The verifier is the same 4B model and sees
only the question and the final answer:

- It **rescued** one numerical question: two solver attempts (0.88, 1.07) disagreed with the verifier, which
  got 1.3 twice; the majority over all answers returned 1.3 (correct, +3).
- It **broke two correct answers**: first attempts C and AD (correct) were rejected because the verifier
  got ACD / ABD. The re-solve feedback says "an independent re-solve got ACD", and the solver adopted it
  (−12 marks swing). Once "verified", the wrong answer looked trustworthy.
- It **agreed with a wrong answer** once (both said B; same model, same mistake).

Verified answers were right 7 of 10 times, unverified 1 of 2. With a verifier that is the same model, agreement
is weak evidence and disagreement is noisy. Leaking the verifier's answer into the re-solve turns the noise
into flips. Next change (not made, so the runs below use the measured system): a blind re-solve that is told
only that a check failed, and a final answer chosen from independent attempts instead of re-solves conditioned
on the verifier.

**Reading a scanned JEE (Advanced) paper with the VLM** (2019 Paper 1: 28 scanned pages, no text layer,
54 questions, `jee-lens vlm-paper --year 2019 --paper 1 --store`). One qwen3-vl:4b call per page at 130 dpi
returns the subject header, section marking schemes and the questions as JSON; the assembler carries subject
and section across pages. 25.4 s per page (12 minutes for the paper).

| | |
|---|---|
| pages read | 24 of 28; 4 returned malformed JSON twice (3,000 and 6,000-token budgets) |
| questions recovered | **48 of 54** (physics 15, chemistry 15, maths 18) |
| JEEBench gold answers attached | 34 of the 37 JEEBench has for this paper |
| transcription vs JEEBench text | token-set similarity mean **82.7**, median 84, worst 59 (34 matched questions) |

The VLM invented one question: on page 3, which holds only marking instructions, it returned "maths Q1". The
assembler now treats a one-page subject that both neighbouring pages contradict as a misread and drops the
duplicate. The first full read assembled to 2 questions because numbers came back as "Q.1"/"Q7"; page reads
are cached in MinIO, so the fixed assembler re-ran without new VLM calls (only the 4 failed pages were retried).
The stored records (with JEEBench answers) make 2019 Paper 1 scoreable; it is not scored in this run.

**Citation validity** (`jee-lens eval-citations --runs 30 --save`: the explainer, gemma3:4b, re-run on every
stored solve run that has retrieved excerpts; 25 qualified, mostly the `rag` / `rag_tools` eval runs).
A citation is valid when its quoted phrase is found on the cited excerpt's pages (rapidfuzz partial ratio ≥ 85).

| | |
|---|---|
| explanations | 25 (p50 23 s each) |
| citations | 61 (2.4 per explanation); 1 pointed at an excerpt that does not exist |
| valid | **33 of 61 (54 %)** |
| explanations with at least one valid citation | 16 of 25; 5 cited nothing |

The rejected ones are not near misses: the explainer "quotes" a formula it wrote itself
(`D_2 = 4D_1`, score 0) or paraphrases the textbook (scores 50–79). This is what the check is for. The UI shows
them struck out and the text keeps only verified references. A 4B explainer quotes verbatim about half the
time; a stronger explainer, or extracting quotes by span instead of asking for them, is the obvious next step.
The explanations generated here were stored on the runs (they were solved with the explainer off), so the UI
can replay them.

**Whole JEE (Main) paper, full system** (2 April 2025 shift 1, NTA final key, NTA marking +4/−1 for MCQs
and numericals; input = the VLM transcription above, so the reader's errors count against the system). Partial
at the time of writing, still running in chunks: **chemistry Q51–Q60: 35/40**, 9 of 10 correct, all 10
"verified" (including the wrong one: Q58 answered C, key B, −1). p50 223 s per question. JEE (Main) is far
easier for the model than JEE (Advanced). Do not read the chemistry number as a paper score; see
`evals/results/main-2025-04-02-s1-full.json` (regenerate with `jee-lens eval-report`) for the latest.

## 2026-12-31: milestone 5 (UI and write-up): done

- `/ui` (Preact + htm + KaTeX from a CDN, served by the API; no build step): text or photo in, agent steps
  streamed over SSE, answer with a verified badge, the reader's transcription, the explanation, citations that
  open the cited NCERT page image, and failed citations struck out. `?run=<id>` replays a stored run.
  Screenshot in the README (`docs/img/ui.png`) is a replay of a real run.
- MCP server added to compose (`mcp` service on 127.0.0.1:8402); one image (`jee-lens:local`) for migrate, app,
  worker and mcp.
- Write-up: `docs/writeup.md`.
- Found while making the screenshot: a projectile question typed without a subject was classified as maths,
  retrieved maths excerpts (a radian-conversion example) and was solved by the maths solver, still correctly.
  The explainer's citations to those excerpts were verbatim and therefore "valid" but irrelevant: citation
  validity measures quoting, not support. Fix (caa3b5d): with no subject hint the researcher probes unfiltered
  and, if 4 of the 5 nearest chunks agree on another subject, uses it for retrieval and the solver. Eval items
  always carry their subject, so no eval number changes.

## 2026-12-31 night: hosted models through the shared LiteLLM gateway

- Default backend is now the shared LiteLLM gateway (`JEE_LLM_BACKEND=openai`, `localhost:8090/v1`; key only
  in the local `.env`): reader `gemini-flash`, classifier `gpt-oss-20b`, solvers `gpt-oss-120b`, verifier
  `qwen3.8-27b`, explainer `llama-3.3-70b`; embeddings stay on local Ollama. Design: DESIGN.md §2.11.
- Hosted-chat fixes found on the way: Groq's 400 `tool_use_failed` (gpt-oss calls its built-in python tool when
  no tools are offered, or sends non-JSON arguments) gets one retry with a note; 429/503 wait for
  `retry-after`; dropped connections are retried; hosted APIs ignore the reader's prefill, so a complete JSON
  object is accepted too.
- Every step records the provider:model that answered (`x-litellm-model-name`), so the Cloudflare fallback is
  visible in results; run configs hold the per-agent models; `eval-report` writes `status` (complete or
  "partial: n of N") and `llm` into the JSON.
- Out of quota now stops an eval instead of scoring the item 0 (`ProviderUnavailableError`, exit 3); the run
  resumes by name. `eval_driver.py --hosted` skips the heavy lock.

**First hosted run, Groq API direct** (`jb12-full-groq`, full system, explainer off; solver gpt-oss-120b,
verifier qwen3.8-27b): **42/42, 12/12**, 11 of 12 verified, median 64 s per question (local full: 23/42,
294 s). First pass had 5 crashes on the 400s above and 1 on non-JSON tool arguments; those were re-run after
the fixes (the last one through the gateway, where part of it was served by Cloudflare; its row says so).

**Ablation ladder through the gateway** (same 12 questions). Groq's 100 requests/day on `gpt-oss-120b` ran out
first, then the Cloudflare account's daily free allocation, so the solver had no free provider left at
21:05 IST; partial rows are compared with the local run on the same questions:

| config | local 4B, n=12 (/42) | hosted (n) | local 4B on the same n |
|---|---|---|---|
| one model call | 25 | **21/21** (6) | 18/21 |
| + NCERT retrieval | 36 | 35/42 (12) | 36/42 |
| + tools offered | 35 | **14/14** (4; 6 tool calls) | 10/14 |
| + subject specialists | 29 | not run yet (0) | – |
| + verifier, 1 re-solve | 23 | **42/42** (12; Groq API direct) | 23/42 |

(The last row is the Groq-direct run above, not a gateway run; `jb12-full-gw` has not started.) Tool use
changed most: the hosted solver made 6 tool calls on 4 questions, the local 4B model none in 36 offers. The
`rag` misses: one physics numerical answered 2.3 (key 1.3), and one question that hit the 6,144-token cap.

Not started today for lack of quota: `jb12-specialists-gw`, `jb12-full-gw`, `adv-2023-p1-gw` (JEE (Advanced)
2023 Paper 1, JEEBench gold) and `main-2025-04-02-s1-gw` (whole JEE (Main) 2 April 2025 shift 1, 75 questions,
cached VLM reads). Gemini's free tier is about 20 requests a day per model, already used today by another
project; none of these runs needs the reader (text and cached VLM input).

Resume after the quotas reset (Cloudflare at 00:00 UTC = 05:30 IST; Groq is a rolling 24 h):

```bash
nohup .venv/bin/python -u scripts/eval_driver.py --hosted scripts/eval_plan_hosted.txt >> eval-hosted.log 2>&1 &
# then, per run: .venv/bin/jee-lens eval-report --name <run>   and commit evals/results/<run>.json
```

A day of free quota covers roughly 25–40 full-system questions (about 3–4 solver calls each against 100 Groq
requests plus the Cloudflare allocation), so the whole plan takes about 4–5 days, or less if the solver is
spread over more models (e.g. physics on `qwen3.8-27b`) at the cost of comparability.

## What is left, and what needs the user (2026-12-31 night)

The local eval plan (`scripts/eval_plan.txt`) was stopped on purpose: the local JEE (Main) run is published as
partial (15 of 75) and the hosted plan replaces the rest. Resume the hosted plan as described in the section
above; finished lines are skipped (`scripts/eval_plan_hosted.done`) and runs resume by name.

Not done:
- Blind re-solve / independent-vote verifier (the measured fix for the verifier flips above), then re-run
  `jb12-full` as `jb12-full-blind`.
- Getting the local solver to call tools (0 calls on the 36 eval questions where tools were offered); the
  hosted gpt-oss-120b does call them (6 calls on 4 questions).
- Text vs page-image (ColPali-style) retrieval comparison; reranker on the full corpus.
- Scoring JEE (Advanced) 2019 Paper 1 from the VLM records (48 questions stored, 34 with gold answers).
- The 4 VLM pages with malformed JSON (2019 P1 pages 4, 5, 7, 17).
- Hosted runs still to finish (see the section above): rest of the ladder, JEE (Advanced) 2023 P1, the whole
  JEE (Main) paper on hosted models. The local JEE (Main) run stays partial at 15 of 75 (46/60), on purpose.

Needs the user:
- Official JEE (Advanced) answer keys for 2024–2026 (they are stored but cannot be scored); and a decision on
  whether JEEBench's answers are acceptable as gold for 2016–2023 (used here).
- Whether to wait ~4–5 days of free quota for the hosted plan, or spread the solver over more free models.
