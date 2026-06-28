"""FastAPI application entrypoint."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import create_async_engine

from app.agents.deps import build_node_deps
from app.agents.graph import build_graph, graph_info
from app.api.routes.analyze import router as analyze_router
from app.api.routes.trading import router as trading_router
from app.api.routes.ws import router as ws_router
from app.config import settings
from app.db.session import async_session_factory
from app.services.autonomous import AutonomousTrader
from app.services.embeddings import SentenceTransformerEmbedder
from app.services.event_bus import EventBus
from app.services.graph_runner import GraphRunner
from app.services.memory import MemoryRecallService
from app.services.orchestrator import GraphOrchestrator
from app.services.trading_control import TradingControl

logger = logging.getLogger(__name__)


async def _warm_embedder(embedder) -> None:
    """Load the embedding model in a worker thread so it never blocks the loop."""
    try:
        await asyncio.to_thread(embedder.warmup)
        logger.info("embedding model ready")
    except Exception:
        logger.warning("embedder warmup failed — will lazy-load on first use", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_engine = create_async_engine(settings.database_url, future=True)
    app.state.redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    app.state.event_bus = EventBus(app.state.redis)

    # One TradingControl shared by the live engine (via deps) and the /trading API,
    # so the kill switch flips state both the graph and the autonomous loop observe.
    control = TradingControl()
    app.state.trading_control = control

    # One embedder shared by the graph nodes and the orchestrator's memory
    # service, so the MiniLM weights are loaded once. The model is only needed
    # for RAG/memory, so by default it lazy-loads (in a worker thread, via
    # asyncio.to_thread in MemoryRecallService) on first use — startup never
    # waits on it. Set embedder_warmup_on_startup=True to pre-warm in the
    # background instead so the first recall isn't slow.
    embedder = SentenceTransformerEmbedder()
    node_deps = await build_node_deps(control, embedder=embedder)
    compiled = build_graph(node_deps)
    app.state.node_deps = node_deps
    app.state.graph = compiled
    app.state.graph_info = graph_info()
    app.state.graph_runner = GraphRunner(compiled)
    memory_service = MemoryRecallService(async_session_factory, embedder)
    app.state.memory_service = memory_service

    warmup_task: asyncio.Task | None = None
    if settings.embedder_warmup_on_startup:
        warmup_task = asyncio.create_task(_warm_embedder(embedder), name="embedder-warmup")
    app.state.orchestrator = GraphOrchestrator(compiled, app.state.event_bus, memory_service)

    if settings.live_trading:
        logger.warning(
            "LIVE TRADING ENABLED — execute node will place REAL Binance orders "
            "(per-trade cap $%.2f, daily cap $%.2f)",
            settings.max_notional_per_trade_usd, settings.max_daily_notional_usd,
        )

    trader: AutonomousTrader | None = None
    if settings.autonomous_enabled:
        trader = AutonomousTrader(
            app.state.orchestrator, control,
            symbols=settings.universe_symbols,
            interval_sec=settings.autonomous_interval_sec,
        )
        trader.start()
    app.state.autonomous_trader = trader

    try:
        yield
    finally:
        if warmup_task:
            warmup_task.cancel()
        if trader:
            await trader.stop()
        await node_deps.aclose()
        await app.state.redis.aclose()
        await app.state.db_engine.dispose()


def create_app() -> FastAPI:
    application = FastAPI(
        title="Trading Intelligence",
        description="Multi-agent trading intelligence API",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "*"
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, HTTPException):
            raise exc
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "code": "internal_error",
                    "message": str(exc),
                }
            },
        )

    application.include_router(analyze_router)
    application.include_router(ws_router)
    application.include_router(trading_router)
    application.get("/health")(health)
    return application


async def health() -> dict[str, str]:
    return {"status": "ok"}


app = create_app()
