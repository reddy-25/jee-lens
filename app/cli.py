"""Command line entry point: `jee-lens fetch|register|ingest|search`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time

from app.core.config import get_settings
from app.core.container import Container
from app.core.errors import ProviderUnavailableError
from app.core.logging import configure_logging
from app.corpus import fetch as corpus_fetch
from app.models.domain import QuestionType, SearchFilters
from app.services.ingestion_service import INDEXED_KINDS, PAPER_KINDS

log = logging.getLogger("jee_lens.cli")


async def _register(c: Container) -> None:
    manifest = corpus_fetch.load_manifest(c.settings.corpus_dir / "manifest.json")
    if manifest is None:
        raise SystemExit("corpus/manifest.json missing; run `jee-lens fetch` first")
    print(json.dumps({"registered": await c.ingestion.register_manifest(manifest)}))


async def _ingest(c: Container, args: argparse.Namespace) -> None:
    kinds = set(args.kinds.split(",")) if args.kinds else INDEXED_KINDS | PAPER_KINDS
    if args.doc_id:
        docs = [d for d in [await c.catalog.get_document(x) for x in args.doc_id]]
        targets = [d for d, _ in docs]
    else:
        targets = await c.catalog.pending_documents(kinds, args.force)
        if args.exam:
            targets = [d for d in targets if d.exam == args.exam]
    if not args.sync:
        for d in targets:
            await c.queue.enqueue(d.id)
        print(json.dumps({"enqueued": len(targets)}))
        return
    started = time.perf_counter()
    totals: dict[str, float] = {}
    failures = []
    for i, d in enumerate(targets, 1):
        try:
            stats = await c.ingestion.ingest(d.id)
        except Exception as exc:
            failures.append(f"{d.doc_id}: {exc}")
            log.exception("ingest failed", extra={"doc_id": d.doc_id})
            continue
        for k in ("pages", "chunks", "questions", "answered", "embed_seconds"):
            totals[k] = totals.get(k, 0) + float(stats.get(k, 0))
        print(f"[{i}/{len(targets)}] {d.doc_id}: {json.dumps(stats)}", flush=True)
    totals["wall_seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps({"documents": len(targets), "failed": failures, "totals": totals}, indent=1))


async def _search(c: Container, args: argparse.Namespace) -> None:
    res = await c.search.search(
        args.query,
        SearchFilters(subject=args.subject, class_level=args.class_level),
        top_k=args.top_k,
        mode=args.mode,
    )
    for r in res.results:
        print(f"{r.rrf_score:.4f} d={r.dense_rank} s={r.sparse_rank} | {r.citation.label()} | {r.heading}")
        print("   ", r.content[:160].replace("\n", " "))
    print(f"took {res.took_ms} ms")


async def _eval_retrieval(c: Container, args: argparse.Namespace) -> None:
    from app.evals import retrieval

    queries = await retrieval.load_queries(c.pool, args.per_chapter)
    print(json.dumps(await retrieval.run(c.search, queries), indent=1))


async def _solve(c: Container, args: argparse.Namespace) -> None:
    import base64
    from pathlib import Path

    from app.models.solve import SolveConfig, SolveRequest

    images = [base64.b64encode(Path(p).read_bytes()).decode() for p in args.image or []]  # noqa: ASYNC240
    req = SolveRequest(
        text=args.text,
        images_b64=images,
        subject=args.subject,
        qtype=args.qtype,
        config=SolveConfig(
            use_rag=not args.no_rag,
            use_tools=not args.no_tools,
            specialists=not args.generalist,
            verify=not args.no_verify,
            explain=not args.no_explain,
            think=not args.no_think,
        ),
    )
    async for event in c.solver.stream(req):
        if "result" in event:
            r = event["result"]
            print(json.dumps(r.model_dump(mode="json", exclude={"evidence"}), indent=1)[:6000])
            print(f"answer={r.answer} verified={r.verified} stop={r.stop_reason} seconds={r.seconds}")
        else:
            for s in event["update"].get("steps", []):
                print(f"[{s.agent}] {s.seconds}s {s.prompt_tokens}+{s.completion_tokens} tok | {s.summary}")


async def _eval(c: Container, args: argparse.Namespace) -> None:
    from app.evals import papers

    config = papers.ABLATIONS[args.config]
    if args.source == "jeebench":
        years = tuple(int(y) for y in args.years.split(",")) if args.years else ()
        items = papers.jeebench_items(c, args.per_subject, seed=args.seed, years=years)
    else:
        items = await papers.paper_items(
            c, args.exam, args.year, args.paper, args.exam_date, args.shift, source=args.input
        )
    if args.subjects:
        items = [i for i in items if i.subject in args.subjects.split(",")]
    print(json.dumps({"run": args.name, "items": len(items), "config": args.config}), flush=True)
    if args.prepare_only:
        return
    try:
        done = await papers.run(c, args.name, items, config, args.limit)
    except ProviderUnavailableError as exc:
        # Keep what finished; the run resumes by name once the provider (or tomorrow's quota) is back.
        await _eval_report(c, args)
        print(json.dumps({"stopped": str(exc)[:300]}), flush=True)
        raise SystemExit(3) from exc
    print(json.dumps({"processed": done}))
    await _eval_report(c, args)


async def _eval_report(c: Container, args: argparse.Namespace) -> None:
    from pathlib import Path

    from app.evals import papers

    run_id = await c.evals.ensure_run(args.name, {})
    rows = await c.evals.results(run_id)
    summary = papers.summarize(rows)
    await c.evals.set_summary(run_id, summary)
    out = Path(c.settings.corpus_dir).parent / "evals" / "results" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    slim = [
        {
            k: r[k]
            for k in (
                "item_id",
                "subject",
                "qtype",
                "predicted",
                "gold",
                "verified",
                "marks",
                "max_marks",
                "seconds",
                "tokens",
            )
        }
        | {"detail": r["detail"]}
        for r in rows
    ]
    config = await c.evals.run_config(run_id)
    planned = config.get("items") or len(rows)
    head = {
        "run": args.name,
        # A run stopped early (free-tier quota, or on purpose) is published as partial with n stated.
        "status": "complete" if len(rows) >= planned else f"partial: {len(rows)} of {planned} questions",
        "llm": config.get("llm"),
    }
    out.write_text(json.dumps(head | {"summary": summary, "items": slim}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


async def _eval_tools(c: Container, args: argparse.Namespace) -> None:
    from pathlib import Path

    from app.evals import tool_selection
    from app.mcpserver.server import build_registry

    registry = build_registry(c)
    ranked = registry.subset([t.name for t in registry.tools if t.name != "select_tools"])
    from app.tools.base import ToolRegistry

    registry = ToolRegistry(ranked, c.embedder)
    data = Path(c.settings.corpus_dir).parent / "evals" / "data" / "tool_requests.jsonl"
    requests = tool_selection.load_requests(data)
    ks = (1, 2, 3, 5)
    report: dict[str, object] = {
        "embedder": c.settings.embed_model,
        "requests": len(requests),
        "recall": await tool_selection.recall(registry, requests, ks),
    }
    if not args.skip_tokens:
        report["tokens"] = await tool_selection.tokens(c.llm, c.settings.solver_model, registry, requests, ks)
    out = Path(c.settings.corpus_dir).parent / "evals" / "results" / "tool_selection.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


async def _mcp_demo(c: Container, args: argparse.Namespace) -> None:
    from pathlib import Path

    from app.mcpserver.client_demo import run_demo

    lines = [
        f"request: {args.request}",
        *await run_demo(c.llm, c.settings.solver_model, args.request, k=args.k),
    ]
    print("\n".join(lines), flush=True)
    out = Path(c.settings.corpus_dir).parent / "evals" / "results" / "mcp_demo.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


async def _vlm_paper(c: Container, args: argparse.Namespace) -> None:
    """Read a scanned / old-layout JEE (Advanced) paper with the VLM; report recovery against JEEBench."""
    from pathlib import Path

    from rapidfuzz import fuzz

    from app.evals.papers import load_jeebench
    from app.pipeline.papers.jeebench import load_jeebench as load_gold
    from app.services.vision_papers import VisionPaperService

    gold = load_gold(c.store.get_bytes("jeebench/data.zip"))
    svc = VisionPaperService(c.llm, c.settings.reader_model, c.catalog_documents, c.questions, c.store, gold)
    pages = None
    if args.pages:
        first, last = (int(x) for x in args.pages.split("-"))
        pages = range(first, last + 1)
    doc_id = f"jee-advanced-{args.year}-p{args.paper}"
    report = await svc.read_paper(doc_id, pages, store=args.store)
    records = report.pop("records")
    # JEEBench numbers questions per paper, so only this paper's rows are comparable.
    paper_name = f"JEE Adv {args.year} Paper {args.paper}"
    jb = {int(r["index"]): r["question"] for r in load_jeebench(c) if r["description"] == paper_name}
    sims = [
        fuzz.token_set_ratio(r.text, jb[r.metadata["jeebench_index"]])
        for r in records
        if r.metadata.get("jeebench_index") in jb
    ]
    report["text_similarity_to_jeebench_mean"] = round(sum(sims) / len(sims), 1) if sims else None
    report["model"] = c.settings.reader_model
    out = Path(c.settings.corpus_dir).parent / "evals" / "results" / f"vlm_{doc_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


async def _eval_citations(c: Container, args: argparse.Namespace) -> None:
    from pathlib import Path

    from app.agents.explainer import ExplainerAgent
    from app.evals import citations

    explainer = ExplainerAgent(c.llm, c.settings.explainer_model, c.content, c.settings.citation_min_score)
    rows = await citations.stored_runs(c.pool, args.runs)
    report = {
        "model": c.settings.explainer_model,
        "threshold": c.settings.citation_min_score,
        **(await citations.run(explainer, rows, c.pool if args.save else None)),
    }
    out = Path(c.settings.corpus_dir).parent / "evals" / "results" / "citations.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=1))


async def _run(args: argparse.Namespace) -> None:
    c = Container.build(get_settings())
    await c.start()
    try:
        if args.cmd == "register":
            await _register(c)
        elif args.cmd == "ingest":
            await _ingest(c, args)
        elif args.cmd == "search":
            await _search(c, args)
        elif args.cmd == "eval-retrieval":
            await _eval_retrieval(c, args)
        elif args.cmd == "solve":
            await _solve(c, args)
        elif args.cmd == "eval":
            await _eval(c, args)
        elif args.cmd == "eval-report":
            await _eval_report(c, args)
        elif args.cmd == "eval-tools":
            await _eval_tools(c, args)
        elif args.cmd == "mcp-demo":
            await _mcp_demo(c, args)
        elif args.cmd == "vlm-paper":
            await _vlm_paper(c, args)
        elif args.cmd == "eval-citations":
            await _eval_citations(c, args)
    finally:
        await c.close()


def _serve_mcp(argv: list[str]) -> int:
    from app.mcpserver.server import serve_http, serve_stdio

    p = argparse.ArgumentParser(prog="jee-lens mcp", description="Serve the JEE Lens tools over MCP")
    p.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    p.add_argument("--port", type=int, default=8402)
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args(argv)
    settings = get_settings()
    # stdout carries the MCP protocol on stdio; logs must go to stderr only.
    configure_logging(settings.log_level, json_logs=False, stderr=True)
    if a.http:
        serve_http(settings, a.port, a.host)
    else:
        asyncio.run(serve_stdio(settings))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["fetch"]:
        return corpus_fetch.main(argv[1:])
    if argv[:1] == ["mcp"]:
        return _serve_mcp(argv[1:])
    parser = argparse.ArgumentParser(prog="jee-lens")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the corpus (see `jee-lens fetch --help`)")
    sub.add_parser("register", help="load corpus/manifest.json into Postgres")
    ing = sub.add_parser("ingest", help="ingest pending documents")
    ing.add_argument("--doc-id", action="append", help="specific doc ids (repeatable)")
    ing.add_argument("--kinds", help="comma list of document kinds")
    ing.add_argument("--exam", help="only this exam (ncert, jee_advanced, jee_main)")
    ing.add_argument("--force", action="store_true", help="re-ingest even if up to date")
    ing.add_argument("--sync", action="store_true", help="run in this process instead of the queue")
    se = sub.add_parser("search", help="hybrid search from the terminal")
    se.add_argument("query")
    se.add_argument("--subject")
    se.add_argument("--class-level", type=int)
    se.add_argument("--top-k", type=int, default=5)
    se.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    ev = sub.add_parser("eval-retrieval", help="exercise-to-chapter recall for sparse/dense/hybrid")
    ev.add_argument("--per-chapter", type=int, default=5)
    so = sub.add_parser("solve", help="solve one question from text and/or images")
    so.add_argument("--text")
    so.add_argument("--image", action="append", help="question image path (repeatable)")
    so.add_argument("--subject", choices=["maths", "physics", "chemistry"])
    so.add_argument("--qtype", choices=[q.value for q in QuestionType])
    for flag in ("no-rag", "no-tools", "generalist", "no-verify", "no-explain", "no-think"):
        so.add_argument(f"--{flag}", action="store_true")
    ev2 = sub.add_parser("eval", help="score a paper or a JEEBench sample under the JEE marking scheme")
    ev2.add_argument("--name", required=True, help="run name; re-running the same name resumes it")
    ev2.add_argument(
        "--config", default="full", help="ablation: single, rag, rag_tools, specialists, full, ..."
    )
    ev2.add_argument("--source", choices=["paper", "jeebench"], default="paper")
    ev2.add_argument("--exam", default="jee_advanced")
    ev2.add_argument("--year", type=int)
    ev2.add_argument("--paper", type=int)
    ev2.add_argument("--exam-date", help="JEE Main: YYYY-MM-DD")
    ev2.add_argument("--shift", type=int)
    ev2.add_argument("--input", default="auto", choices=["auto", "vlm", "pdf_text", "jeebench"])
    ev2.add_argument("--per-subject", type=int, default=6)
    ev2.add_argument("--years", help="JEEBench: comma list of years")
    ev2.add_argument("--subjects", help="comma list to restrict subjects")
    ev2.add_argument("--seed", type=int, default=11)
    ev2.add_argument("--limit", type=int, help="score at most this many new items (resumable chunks)")
    ev2.add_argument("--prepare-only", action="store_true", help="build items (runs VLM transcription) only")
    rep = sub.add_parser("eval-report", help="summarise a run and write evals/results/<name>.json")
    rep.add_argument("--name", required=True)
    sub.add_parser("mcp", help="serve the tools over MCP (see `jee-lens mcp --help`)")
    et = sub.add_parser("eval-tools", help="tool-selection recall@k and schema tokens saved")
    et.add_argument("--skip-tokens", action="store_true")
    md = sub.add_parser("mcp-demo", help="MCP client demo: server-side tool selection + local model")
    md.add_argument("request")
    md.add_argument("--k", type=int, default=3)
    vp = sub.add_parser("vlm-paper", help="read a scanned JEE (Advanced) paper page by page with the VLM")
    vp.add_argument("--year", type=int, required=True)
    vp.add_argument("--paper", type=int, required=True)
    vp.add_argument("--pages", help="e.g. 1-10")
    vp.add_argument("--store", action="store_true", help="replace the paper's question records")
    ec = sub.add_parser("eval-citations", help="citation validity: re-explain stored solve runs")
    ec.add_argument("--runs", type=int, default=20)
    ec.add_argument("--save", action="store_true", help="store explanations in runs that have none")
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
