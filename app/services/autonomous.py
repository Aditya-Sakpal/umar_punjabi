"""Autonomous trader — background loop that decides and acts on its own.

When armed (``settings.autonomous_enabled``), this drives the full graph for each
symbol in the universe every ``autonomous_interval_sec`` with ``trigger="watcher"``.
Combined with ``live_trading=True`` it places real orders with no human in the loop —
so it respects the runtime kill switch on every cycle and runs symbols sequentially
to avoid hammering the exchange / model.
"""
from __future__ import annotations

import asyncio
import logging
import uuid

from app.services.orchestrator import GraphOrchestrator
from app.services.trading_control import TradingControl

logger = logging.getLogger(__name__)


class AutonomousTrader:
    def __init__(
        self,
        orchestrator: GraphOrchestrator,
        control: TradingControl,
        *,
        symbols: list[str],
        interval_sec: int,
    ) -> None:
        self._orch = orchestrator
        self._control = control
        self._symbols = symbols
        self._interval = max(30, int(interval_sec))
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop.clear()
            self._task = asyncio.create_task(self._loop(), name="autonomous-trader")
            logger.warning(
                "AUTONOMOUS TRADER STARTED — symbols=%s interval=%ss", self._symbols, self._interval
            )

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=30)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
        logger.warning("autonomous trader stopped")

    async def _sleep_interval(self) -> None:
        """Interruptible wait — wakes immediately on stop()."""
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=self._interval)
        except asyncio.TimeoutError:
            pass

    async def _loop(self) -> None:
        while not self._stop.is_set():
            if self._control.enabled:
                for symbol in self._symbols:
                    if self._stop.is_set():
                        break
                    if not self._control.enabled:  # kill switch flipped mid-cycle
                        logger.warning("kill switch active — skipping remaining symbols")
                        break
                    run_id = str(uuid.uuid4())
                    try:
                        await self._orch.run(run_id=run_id, symbol=symbol, trigger="watcher")
                    except Exception:
                        logger.exception("autonomous run failed symbol=%s run_id=%s", symbol, run_id)
            else:
                logger.info("kill switch active — autonomous cycle skipped")
            await self._sleep_interval()
