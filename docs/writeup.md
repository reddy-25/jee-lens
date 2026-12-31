# JEE Lens: what I built and what I measured

JEE Lens takes a photo (or the text) of a JEE question and returns an answer, whether an independent check
agreed with it, and an explanation that cites the NCERT pages the solution depends on. Each citation is
checked against the real page text before it is shown. It was built and first measured entirely on a laptop
(a Mac M3 Pro with 18 GB of RAM, 4-billion-parameter models served by Ollama); since 2026-12-31 the agents run
on free hosted models through a shared LiteLLM gateway, and both setups are measured below. Every number comes
with its setup; small samples and partial runs are labelled as such.

## The pipeline

```
reader ─► researcher ─► solver (maths | physics | chemistry, with tools) ─► verifier ─┬─► explainer
                            ▲                                                       │
                            └──────────── re-solve with the verifier's note ◄───────┘ (fail)
```

- **Reader** (qwen3-vl:4b): photo → question text in LaTeX, options, subject and question type, as JSON.
  qwen3-vl is a thinking model. Pre-filling the assistant turn with an empty `<think></think>` block skips
  the reasoning and takes a crop from about 90 s to 15–18 s with the same transcription. Ollama's JSON-schema
  mode returns `{}` while a model thinks, so the reader pre-fills `{"text": "` and parses the rest.
- **Researcher**: dense search over 3,256 NCERT chunks (pgvector, nomic-embed-text), subject-filtered,
  exercises excluded, top 4.
- **Solvers** (qwen3:4b Thinking-2507): one prompt and toolset per subject. Maths uses SymPy in a killable
  subprocess; physics uses pint unit conversion, dimensional analysis and CODATA 2022 constants; chemistry
  uses an element table and RDKit. All three can search the textbook. The answer must end in a
  `FINAL:` line in the format the question type needs.
- **Verifier** (qwen3:4b): sees the question and the solver's final answer, not its working, and must
  produce its own `FINAL:` answer. It passes only if the two answers match (numerical tolerance as in JEE:
  |p − g| ≤ 0.01 + 1 % of g). On a fail the solver retries with the verifier's note, up to `max_resolves`
  times; if they never agree, the majority answer is returned, marked unverified.
- **Explainer** (gemma3:4b, JSON mode): a short explanation with `[n]` references to the evidence.
  `cite_check` fuzzy-matches each quoted span against the stored text of the cited page (rapidfuzz partial
  ratio ≥ 85). References that fail are dropped from the text and shown struck out in the UI.

The orchestrator is a LangGraph state graph with a deadline, a token budget and a re-solve limit. Every run
(steps, tokens, seconds, citations) is stored in `solve_runs` and can be replayed in the UI with `?run=<id>`.

## Corpus

All 11 NCERT Physics, Chemistry and Maths books for class 11–12: 74 chapters, 1,923 pages, 3,256 chunks with
chapter, section and printed page. Past papers: 40 JEE (Advanced) papers (2007–2026), 790 question records with
section-level marking schemes, 235 of them with a public gold answer from JEEBench; 20 JEE (Main) papers with
1,375 questions joined to NTA's final answer keys. The PDFs stay in a local object store; the repository has the
fetch scripts and a manifest with checksums.

JEE (Advanced) 2024–2026 have no public answer key that I could fetch, so they are stored but not scored.

## Retrieval: hybrid lost once the corpus was complete

On 20 chapters hybrid search (dense + full-text, reciprocal rank fusion) beat dense (recall@5 0.956 vs
0.944). On all 74 chapters, with 240 exercise questions as queries, the result reversed: dense 0.908, hybrid
0.858, keyword search 0.679, and 0.27 on maths. Maths chapters share vocabulary ("function", "limit",
"integral") and exercises are formula-heavy, so keyword matching pulls the wrong chapter. Halving the keyword
weight in RRF recovered part of the loss (0.879). The researcher, whose queries are whole questions, now uses
dense search. `/search` stays hybrid at weight 0.5 because people type keywords. These weights were chosen on
the same 240 queries, without a held-out set.

## Evals

<!-- EVALS:START -->
Every run is resumable (each scored question is a row in Postgres), runs in chunks under the machine-wide
lock, and is scored with the real marking scheme, including multi-correct partial marks and negative marks.
Two policies are reported: answer everything, or leave unverified answers blank where a wrong answer costs
marks.

**Ablation ladder**: 12 JEE (Advanced) questions from JEEBench, 4 per subject, stratified by type (seed 11),
maximum 42 marks.

| config | adds | score /42 | correct | hit token cap | tool calls |
|---|---|---|---|---|---|
| `single` | one model call | 25 | 7/12 | 7 | – |
| `rag` | + 4 NCERT excerpts | 36 | 10/12 | 5 | – |
| `rag_tools` | + tools offered | 35 | 10/12 | 4 | 0 |
| `specialists` | + subject prompts and toolsets | 29 | 8/12 | – | 0 |
| `full` | + verifier and one re-solve | 23 | 8/12 | – | 0 |

Retrieval helped in the most mechanical way: the three questions it fixed had all run out of reasoning
tokens without the excerpts. Tools did nothing because the model never called one. Going from `rag` to
`rag_tools` changed one question each way, which shows the run-to-run noise. At this sample size a difference
of one question (3–4 marks) means nothing.

The verifier is the most instructive result. It is the same 4B model, and it sees only the question and the
final answer. It rescued one answer and agreed with one wrong answer. It also turned two correct first
answers into wrong ones: the re-solve was told "an independent re-solve got ACD", adopted ACD, and the wrong
answer then came out "verified". A verifier built from the same model gives weak evidence when it agrees and
noisy evidence when it disagrees, and passing its answer back to the solver turns that noise into flips. The
fix I would try next is a blind re-solve plus a final vote over independent attempts. I did not make it during
these runs so that the numbers describe one system.

**Hosted models.** The same ladder through the shared LiteLLM gateway: solver `gpt-oss-120b` (Groq, then its
Cloudflare twin once Groq's 100 requests/day ran out), verifier `qwen3.8-27b`. Both free daily quotas ran out
partway, so partial rows are compared with the local run on the same questions:

| config | local 4B, n=12 (/42) | hosted (n) | local 4B on the same n |
|---|---|---|---|
| one model call | 25 | **21/21** (6) | 18/21 |
| + NCERT retrieval | 36 | 35/42 (12) | 36/42 |
| + tools offered | 35 | **14/14** (4; 6 tool calls) | 10/14 |
| + subject specialists | 29 | not run yet (0) | – |
| + verifier, 1 re-solve | 23 | **42/42** (12; Groq API direct) | 23/42 |

The full system with the verifier, which was the worst local configuration, scored 42/42 with hosted models,
in a median 64 s instead of 294 s per question. This suggests the verifier flips above came from using the
same weak model twice; with a different, stronger model family no correct answer was flipped. The hosted solver also calls
tools. Twelve questions cannot separate `rag` from `full` at this level; the whole-paper runs can, and are
queued for the next days of free quota.

**Reading papers**: a JEE (Main) paper with no text layer (75 questions, 101 crops) transcribed at a median
10.7 s per question, with 2 unreadable. A scanned JEE (Advanced) paper (2019 Paper 1, 28 pages) read page by
page gave 48 of 54 questions; token-set similarity to JEEBench's text was 82.7 on average, and there was one
invented question, which the assembler now rejects.

**Citations**: 33 of 61 citations (54 %) quoted the cited page verbatim. The others were formulas or
paraphrases presented as quotes; the check rejects them and the UI shows them struck out.
<!-- EVALS:END -->

## MCP and tool selection

The same tool objects the solvers use are served over MCP (stdio, or streamable HTTP on :8402 with
DNS-rebinding protection), together with `solve_question` (the whole pipeline) and `select_tools`.
`select_tools` embeds the request and ranks the tools by cosine similarity to "name: description". On 52
labelled requests: recall@1 0.750, recall@3 0.923, MRR 0.849. Most top-1 misses rank `solve_question` first,
because "solve a JEE question" matches any maths request.

What it saves, measured as the model's real prompt tokens (`prompt_eval_count` with schemas minus without,
cache defeated): all 9 schemas cost 1,220 tokens, the top 3 cost 486 (−60 %). With 9 tools that is only about
730 tokens per call, but the cost grows linearly with the catalogue. That matters when a client connects
several MCP servers, which is where this approach is useful.

## Things that went wrong and what fixed them

- **Thinking models and structured output.** Both qwen3 models always reason. JSON-schema mode broke
  (`{}`), and `think=false` was ignored. Pre-filling worked for the VLM. It did not work for qwen3:4b,
  which reasons inside its content anyway, so the solver gets a token cap and a "give your FINAL answer now"
  nudge.
- **A verifier that rubber-stamps.** At first the verifier passed with an 11-token "VERDICT: PASS". Now it
  must produce its own final answer, and a pass means the two answers agree, not that it said so.
- **Classifying from text.** gemma3 labelled a maths MCQ as a physics integer question, so the wrong
  specialist solved it in the wrong format. The VLM now returns subject and type with the transcription, and
  text-only input is classified by qwen3 with an empty think block.
- **LaTeX inside JSON.** `"\frac"` decodes to a form feed plus "rac". Single backslashes before LaTeX
  commands are now doubled before parsing.
- **Explaining the wrong problem.** With the question only at the top of a long prompt, gemma3 explained
  a worked example from the evidence. The question now appears both first and last in the prompt.
- **Answer parsing.** "BCD" was rejected as a multi-correct answer, which would have scored every
  multi-correct question as wrong. Caught before any eval ran, because the gold answers failed the same
  normaliser.

- **Eval ids that collided.** JEEBench numbers questions per paper, so `jeebench-51` named two different
  questions and the second result was silently dropped by `ON CONFLICT DO NOTHING`. The ids now carry the
  paper, and a run refuses duplicate ids.
- **Reading a scanned paper.** The first full read of JEE (Advanced) 2019 Paper 1 (28 pages, 25 s a page)
  assembled to 2 questions. The VLM wrote question numbers as "Q.1" or "Q7" and the parser wanted integers.
  Four pages came back as invalid JSON, and on a page with only marking instructions the VLM invented a
  maths question. Page reads are now cached, so fixing the assembler cost no VLM time. A one-page subject
  change that both neighbouring pages contradict is treated as a misread.

## Limits

- 4B models on a laptop: a hard question takes 2–6 minutes and can run out of its token cap. Sample sizes
  are small (tens of questions, not thousands), so the ablation differences have wide error bars.
- Free hosted tiers allow about 100 requests a day per Groq model, a daily Cloudflare allocation and about 20
  Gemini requests a day, so hosted evals run over several days and some rows above are partial (n stated).
- The machine is shared with other projects through a lock, so evals ran in resumable chunks across the day.
- Not done: a text vs page-image retrieval comparison (ColPali-style), and a reranker evaluation on the full
  corpus.
