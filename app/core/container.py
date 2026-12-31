"""Composition root: builds every dependency once and wires them by constructor injection."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from redis import Redis

from app.agents import prompts
from app.agents.explainer import ExplainerAgent
from app.agents.reader import ReaderAgent
from app.agents.researcher import ResearcherAgent
from app.agents.solver import SolverAgent, SolverProfile
from app.agents.verifier import VerifierAgent
from app.core.config import Settings
from app.pipeline.ingestion.chunker import NcertChunker
from app.repositories.postgres.content import PgChunkSearchRepository, PgContentRepository
from app.repositories.postgres.db import Pool, make_pool
from app.repositories.postgres.documents import PgDocumentRepository
from app.repositories.postgres.jobs import PgJobRepository
from app.repositories.postgres.questions import PgQuestionRepository
from app.repositories.postgres.runs import PgEvalRepository, PgSolveRunRepository
from app.services.catalog_service import CatalogService
from app.services.embeddings import OllamaEmbedder
from app.services.ingestion_service import IngestionService
from app.services.llm import LLM, OllamaChat, OpenAIChat
from app.services.orchestrator import SolveService
from app.services.question_images import QuestionImageService
from app.services.reranker import NoopReranker, Reranker, TeiReranker
from app.services.search_service import SearchService
from app.services.storage import MinioStore
from app.tools.base import Tool, ToolRegistry
from app.tools.chemistry import element_tool, molecule_tool
from app.tools.corpus import past_paper_tool, search_textbook_tool
from app.tools.maths import sympy_tool
from app.tools.physics import constants_tool, dimensions_tool, units_tool
from app.workers.queue import IngestionQueue

SOLVER_TOOLS = {
    "maths": ("sympy",),
    "physics": ("sympy", "unit_convert", "dimensions", "physical_constant"),
    "chemistry": ("element_info", "molecule_info", "sympy", "physical_constant", "unit_convert"),
}
GENERALIST_TOOLS = (
    "sympy",
    "unit_convert",
    "dimensions",
    "physical_constant",
    "element_info",
    "molecule_info",
)


def build_llm(settings: Settings) -> tuple[LLM, httpx.AsyncClient]:
    if settings.llm_backend == "openai":
        client = httpx.AsyncClient(base_url=settings.llm_url, timeout=settings.llm_timeout_s)
        return OpenAIChat(client, settings.llm_api_key.get_secret_value()), client
    client = httpx.AsyncClient(
        base_url=settings.llm_url or settings.ollama_url, timeout=settings.llm_timeout_s
    )
    return OllamaChat(client, settings.llm_num_ctx), client


def build_tools(settings: Settings, search: SearchService, questions: PgQuestionRepository) -> list[Tool]:
    return [
        sympy_tool(settings.sympy_timeout_s),
        units_tool(),
        dimensions_tool(),
        constants_tool(),
        element_tool(),
        molecule_tool(),
        search_textbook_tool(search),
        past_paper_tool(questions),
    ]


@dataclass
class Container:
    settings: Settings
    pool: Pool
    ollama_http: httpx.AsyncClient
    llm_http: httpx.AsyncClient
    reranker_http: httpx.AsyncClient | None
    redis: Redis  # type: ignore[type-arg]
    store: MinioStore
    embedder: OllamaEmbedder
    llm: LLM
    search: SearchService
    catalog: CatalogService
    ingestion: IngestionService
    queue: IngestionQueue
    content: PgContentRepository
    questions: PgQuestionRepository
    tools: ToolRegistry
    solver: SolveService
    solver_runs: PgSolveRunRepository
    evals: PgEvalRepository
    question_images: QuestionImageService
    catalog_documents: PgDocumentRepository

    @classmethod
    def build(cls, settings: Settings) -> Container:
        pool = make_pool(settings.database_url, settings.db_pool_min, settings.db_pool_max)
        ollama_http = httpx.AsyncClient(base_url=settings.ollama_url, timeout=settings.embed_timeout_s)
        reranker_http = (
            httpx.AsyncClient(base_url=settings.reranker_url, timeout=settings.reranker_timeout_s)
            if settings.reranker_url
            else None
        )
        reranker: Reranker = TeiReranker(reranker_http) if reranker_http else NoopReranker()
        redis = Redis.from_url(settings.redis_url)
        store = MinioStore.from_settings(settings)
        embedder = OllamaEmbedder(ollama_http, settings.embed_model, settings.embed_dim, settings.embed_batch)
        llm, llm_http = build_llm(settings)
        documents = PgDocumentRepository(pool)
        content = PgContentRepository(pool)
        questions = PgQuestionRepository(pool)
        jobs = PgJobRepository(pool)
        search = SearchService(
            PgChunkSearchRepository(pool),
            embedder,
            reranker,
            rrf_k=settings.rrf_k,
            candidates=settings.search_candidates,
            sparse_weight=settings.search_sparse_weight,
        )
        tools = ToolRegistry(build_tools(settings, search, questions), embedder)
        runs = PgSolveRunRepository(pool)
        return cls(
            settings=settings,
            pool=pool,
            ollama_http=ollama_http,
            llm_http=llm_http,
            reranker_http=reranker_http,
            redis=redis,
            store=store,
            embedder=embedder,
            llm=llm,
            search=search,
            catalog=CatalogService(documents, questions, jobs),
            ingestion=IngestionService(
                documents,
                content,
                questions,
                jobs,
                store,
                embedder,
                NcertChunker(settings.chunk_target_chars, settings.chunk_max_chars),
                settings.page_image_dpi if settings.render_page_images else None,
            ),
            queue=IngestionQueue(redis, documents, jobs, settings.queue_name, settings.job_timeout_s),
            content=content,
            questions=questions,
            tools=tools,
            solver=build_solve_service(settings, llm, search, tools, content, runs),
            solver_runs=runs,
            evals=PgEvalRepository(pool),
            question_images=QuestionImageService(documents, store, settings.question_image_dpi),
            catalog_documents=documents,
        )

    async def start(self) -> None:
        await self.pool.open(wait=False)

    async def close(self) -> None:
        await self.pool.close()
        await self.ollama_http.aclose()
        await self.llm_http.aclose()
        if self.reranker_http:
            await self.reranker_http.aclose()
        self.redis.close()


def build_solve_service(
    settings: Settings,
    llm: LLM,
    search: SearchService,
    tools: ToolRegistry,
    content: PgContentRepository,
    runs: PgSolveRunRepository | None,
) -> SolveService:
    def model(specific: str) -> str:
        return specific or settings.solver_model

    profiles = {
        subject: SolverProfile(
            subject,
            model(getattr(settings, f"{subject}_model")),
            prompts.SOLVER[subject],
            SOLVER_TOOLS[subject],
        )
        for subject in SOLVER_TOOLS
    }
    generalist = SolverProfile(
        "generalist", settings.solver_model, prompts.SOLVER["generalist"], GENERALIST_TOOLS
    )
    return SolveService(
        ReaderAgent(llm, settings.reader_model, settings.classifier_model),
        ResearcherAgent(search, mode=settings.researcher_mode),
        SolverAgent(
            llm,
            tools,
            profiles,
            generalist,
            max_tokens=settings.solver_max_tokens,
            tool_rounds=settings.tool_rounds,
            tool_top_k=settings.tool_top_k,
        ),
        VerifierAgent(llm, settings.verifier_model, settings.verifier_max_tokens),
        ExplainerAgent(llm, settings.explainer_model, content, settings.citation_min_score),
        runs,
        max_resolves=settings.solve_max_resolves,
        token_budget=settings.solve_token_budget,
        timeout_s=settings.solve_timeout_s,
    )
