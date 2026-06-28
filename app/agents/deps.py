"""Dependency bundle injected into graph nodes — tools + paper engine."""
from __future__ import annotations

from dataclasses import dataclass

from app.config import settings
from app.db.session import async_session_factory
from app.services.embeddings import Embedder, SentenceTransformerEmbedder
from app.services.live_engine import LiveExecutionEngine
from app.services.memory import MemoryRecallService
from app.services.paper_engine import PaperEngine
from app.services.trading_control import TradingControl
from app.tools.binance import BinanceTool
from app.tools.coingecko import CoinGeckoTool
from app.tools.memory import MemoryTool
from app.tools.news import NewsTool
from app.tools.onchain import OnChainTool


@dataclass
class NodeDeps:
    """Small deps object passed to every ``make_node(deps)`` factory."""

    binance: BinanceTool
    coingecko: CoinGeckoTool
    news: NewsTool
    onchain: OnChainTool
    paper_engine: PaperEngine
    memory: MemoryTool
    # Real-money engine + runtime control. Only used by the execute node when
    # settings.live_trading is True; otherwise the paper engine handles fills.
    # Optional (default None) so lightweight test stubs can omit them; the real
    # app always populates them via build_node_deps().
    trading_control: TradingControl | None = None
    live_engine: LiveExecutionEngine | None = None

    async def aclose(self) -> None:
        await self.binance.aclose()
        await self.coingecko.aclose()
        await self.news.aclose()
        await self.onchain.aclose()


async def build_node_deps(
    control: TradingControl | None = None,
    embedder: Embedder | None = None,
) -> NodeDeps:
    """Construct a live deps bundle (shared httpx clients inside each tool).

    Pass ``embedder`` to share a single (pre-warmed) model with the rest of the
    app; when omitted a fresh lazy-loading embedder is created.
    """
    binance = BinanceTool()
    control = control or TradingControl()
    embedder = embedder or SentenceTransformerEmbedder()
    memory_service = MemoryRecallService(async_session_factory, embedder)
    return NodeDeps(
        binance=binance,
        coingecko=CoinGeckoTool(),
        news=NewsTool(),
        onchain=OnChainTool(),
        paper_engine=PaperEngine(binance),
        memory=MemoryTool(memory_service),
        trading_control=control,
        live_engine=LiveExecutionEngine(binance, control),
    )
