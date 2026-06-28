"""Application configuration loaded from the environment via pydantic-settings."""
import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime config. Values come from environment variables / a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- External services / API keys ---
    anthropic_api_key: str = ""
    binance_testnet_api_key: str = ""
    binance_testnet_api_secret: str = ""
    news_api_key: str = ""
    coingecko_api_key: str = ""  # optional on free tier

    # --- Infra ---
    database_url: str = "postgresql+asyncpg://user:pass@localhost:5433/trading"
    redis_url: str = "redis://localhost:6379/0"

    # --- Behaviour / demo config ---
    mock_onchain: bool = True
    universe: str = "BNBUSDT,ETHUSDT,BTCUSDT"
    llm_strong: str = "claude-sonnet-4-6"
    llm_cheap: str = "claude-haiku-4-5-20251001"

    # Paper trading (Task 7 minimal — full PnL tracking is Task 15)
    paper_equity_usd: float = 100_000.0

    # Memory recall (pgvector) — set false for streaming-only demos without Postgres
    memory_enabled: bool = True

    # Run the local embedding model fully offline. The MiniLM weights are cached
    # after the first download, so offline mode skips Hugging Face's startup
    # network probe (~4s) and silences the HF_TOKEN warning. Set False only if you
    # need to (re)download a model that isn't cached yet.
    hf_offline: bool = True
    # Eagerly load the embedding model at startup. Default False: the model is
    # only needed for RAG/memory, so it lazy-loads (in a worker thread) on first
    # use instead of adding ~5s to boot. Set True to pre-warm so the first recall
    # isn't slow.
    embedder_warmup_on_startup: bool = False

    # --- LIVE TRADING (REAL MONEY) ---------------------------------------
    # Master switch. While False, the execute node uses the paper simulator and
    # NO real order is ever sent. Must be explicitly set True to trade real money.
    live_trading: bool = False
    # LIVE Binance spot keys (separate from the testnet keys above). Required when
    # live_trading=True. Create at binance.com -> API Management (enable Spot
    # trading; IP-whitelist strongly recommended).
    binance_api_key: str = ""
    binance_api_secret: str = ""
    # Kill switch initial state. The runtime control (TradingControl) can flip this
    # instantly via the /trading/halt endpoint without a restart.
    trading_enabled: bool = True
    # Risk caps (USD). <= 0 means "no cap" (use deliberately). Defaults are protective;
    # raise them to trade larger size. Per-order and per-UTC-day notional ceilings.
    max_notional_per_trade_usd: float = 100.0
    max_daily_notional_usd: float = 500.0
    # Orders below this notional are skipped (avoids Binance min-notional rejections / dust).
    min_order_notional_usd: float = 10.0
    # Append-only JSONL audit trail of every live order attempt.
    audit_log_path: str = "live_orders.jsonl"

    # --- AUTONOMY (independent decisions) --------------------------------
    # When True, a background loop scans the universe on an interval and runs the
    # full graph itself (trigger="watcher"); combined with live_trading it places
    # real orders with no human in the loop. Default False — must be armed.
    autonomous_enabled: bool = False
    autonomous_interval_sec: int = 900  # 15 min between scans of each symbol

    @property
    def universe_symbols(self) -> list[str]:
        return [s.strip().upper() for s in self.universe.split(",") if s.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (single instance per process)."""
    return Settings()


settings = get_settings()

# Set Hugging Face offline BEFORE any ML library (transformers/huggingface_hub) is
# imported anywhere in the process — those libraries read these flags at import
# time, and some dependency may import them during app startup. Doing it here (a
# very early, central import) ensures the embedding model loads from local cache
# with no network probe. setdefault lets a real env var still override.
if settings.hf_offline:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
