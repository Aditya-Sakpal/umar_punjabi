"""Runtime trading control — kill switch + daily notional cap.

A single process-wide instance gates every live order. It is intentionally
separate from frozen ``settings`` so the kill switch can be flipped at runtime
(via the /trading API) without a restart, and so the per-UTC-day spend can be
tracked in one place. The :class:`LiveExecutionEngine` consults this before
sending any real order.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from app.config import settings


def _utc_today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


@dataclass
class TradingControl:
    enabled: bool = field(default_factory=lambda: settings.trading_enabled)
    max_per_trade_usd: float = field(default_factory=lambda: settings.max_notional_per_trade_usd)
    max_daily_usd: float = field(default_factory=lambda: settings.max_daily_notional_usd)
    _day: str = field(default_factory=_utc_today)
    _spent_today_usd: float = 0.0

    def _roll_day(self) -> None:
        today = _utc_today()
        if today != self._day:
            self._day = today
            self._spent_today_usd = 0.0

    # --- kill switch ---------------------------------------------------------

    def halt(self) -> None:
        self.enabled = False

    def resume(self) -> None:
        self.enabled = True

    # --- caps ----------------------------------------------------------------

    def remaining_daily_usd(self) -> float:
        """Remaining notional allowed today; ``inf`` when the cap is disabled (<=0)."""
        self._roll_day()
        if self.max_daily_usd <= 0:
            return float("inf")
        return max(0.0, self.max_daily_usd - self._spent_today_usd)

    def cap_notional(self, requested_usd: float) -> float:
        """Clamp a requested notional to the per-trade and remaining-daily caps."""
        allowed = requested_usd
        if self.max_per_trade_usd > 0:
            allowed = min(allowed, self.max_per_trade_usd)
        allowed = min(allowed, self.remaining_daily_usd())
        return max(0.0, allowed)

    def record_fill(self, notional_usd: float) -> None:
        self._roll_day()
        self._spent_today_usd += max(0.0, notional_usd)

    # --- introspection -------------------------------------------------------

    def status(self) -> dict:
        self._roll_day()
        return {
            "kill_switch_active": not self.enabled,
            "trading_enabled": self.enabled,
            "live_trading": settings.live_trading,
            "autonomous_enabled": settings.autonomous_enabled,
            "max_notional_per_trade_usd": self.max_per_trade_usd,
            "max_daily_notional_usd": self.max_daily_usd,
            "spent_today_usd": round(self._spent_today_usd, 2),
            "remaining_daily_usd": (
                None if self.max_daily_usd <= 0 else round(self.remaining_daily_usd(), 2)
            ),
            "day": self._day,
        }
