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
    finally:
        await c.close()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["fetch"]:
        return corpus_fetch.main(argv[1:])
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
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
