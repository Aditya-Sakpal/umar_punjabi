"""Live execution engine — places REAL Binance spot orders, with hard safety rails.

Drop-in peer of :class:`~app.services.paper_engine.PaperEngine`: it exposes the same
``execute(decision, symbol, run_id)`` shape and returns the same sim-order dict, so the
execute node and API are unchanged. The difference is that, when armed, it sends real
money to the exchange.

Every order passes a preflight gauntlet before a single byte hits Binance:
  1. kill switch (TradingControl.enabled) must be on,
  2. live keys must be configured,
  3. size is derived from *actual* account balances (spot can't short),
  4. notional is clamped to per-trade + remaining-daily caps,
  5. quantity is floored to the exchange LOT_SIZE step and checked against
     min-qty / min-notional,
  6. a deterministic clientOrderId makes the call idempotent (no double-fills).

Failures are caught, audited, and returned as an unfilled record — one bad order
must never crash an autonomous loop or fail open.
"""
from __future__ import annotations

import datetime as dt
import json
import logging

from app.agents.state import Decision
from app.config import settings
from app.services.trading_control import TradingControl
from app.tools.binance import BinanceTool

logger = logging.getLogger(__name__)


def _client_order_id(run_id: str) -> str:
    """Idempotency key — Binance rejects a duplicate newClientOrderId (max 36 chars)."""
    return ("dc" + run_id.replace("-", ""))[:36]


class LiveExecutionEngine:
    def __init__(self, binance: BinanceTool, control: TradingControl) -> None:
        self._binance = binance
        self._control = control

    def _record(self, **kwargs) -> dict:
        base = {
            "mode": "live",
            "filled": False,
            "qty": 0.0,
            "price": None,
            "fee": 0.0,
            "notional_usd": 0.0,
        }
        base.update(kwargs)
        return base

    def _audit(self, payload: dict) -> None:
        """Append-only JSONL audit of every live attempt. Never raises."""
        try:
            payload = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), **payload}
            with open(settings.audit_log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
        except Exception:
            logger.exception("audit write failed")

    async def execute(self, *, decision: Decision, symbol: str, run_id: str) -> dict:
        action = decision["action"]
        stop_loss = decision.get("stop_loss_pct", 0.0)
        if action == "HOLD":
            return self._record(
                run_id=run_id, symbol=symbol, action="HOLD", stop_loss_pct=stop_loss
            )

        # 1) kill switch
        if not self._control.enabled:
            self._audit({"run_id": run_id, "symbol": symbol, "action": action,
                         "blocked": "kill_switch_active"})
            return self._record(run_id=run_id, symbol=symbol, action=action, side=action,
                                 stop_loss_pct=stop_loss, error="kill switch active")

        try:
            # 2) sizing from real balances + exchange filters
            filters = await self._binance.exchange_filters(symbol)
            price_data = await self._binance.price(symbol)
            price = float(price_data["price"])
            if price <= 0:
                raise RuntimeError("no live price")

            size_pct = float(decision.get("size_pct", 0.0)) / 100.0
            if action == "BUY":
                quote_free = await self._binance.free_balance(filters["quote_asset"])
                requested_notional = quote_free * size_pct
            else:  # SELL — spot: can only sell what is held
                base_free = await self._binance.free_balance(filters["base_asset"])
                requested_notional = base_free * price * size_pct

            # 3) caps (per-trade + remaining daily)
            notional = self._control.cap_notional(requested_notional)
            qty = self._binance.round_step(notional / price, filters["step_size"])
            notional = qty * price  # recompute after flooring to step

            # 4) exchange minimums + dust guard
            min_notional = max(filters["min_notional"], settings.min_order_notional_usd)
            reason = None
            if qty <= 0 or qty < filters["min_qty"]:
                reason = f"qty {qty} below min_qty {filters['min_qty']}"
            elif notional < min_notional:
                reason = f"notional ${notional:.2f} below minimum ${min_notional:.2f}"
            if reason:
                self._audit({"run_id": run_id, "symbol": symbol, "action": action,
                             "blocked": reason, "requested_notional": requested_notional})
                return self._record(run_id=run_id, symbol=symbol, action=action, side=action,
                                    stop_loss_pct=stop_loss, error=reason)

            # 5) place the real order (idempotent)
            qty_str = self._binance.fmt_qty(qty, filters["step_size"])
            ack = await self._binance.live_order(
                symbol, action, qty_str, client_order_id=_client_order_id(run_id)
            )

            executed_qty = float(ack.get("executedQty", qty) or 0.0)
            quote_filled = float(ack.get("cummulativeQuoteQty", notional) or 0.0)
            avg_price = (quote_filled / executed_qty) if executed_qty > 0 else price
            fee = sum(float(f.get("commission", 0.0)) for f in ack.get("fills", []))

            self._control.record_fill(quote_filled)
            self._audit({"run_id": run_id, "symbol": symbol, "action": action,
                         "qty": executed_qty, "avg_price": avg_price,
                         "notional_usd": quote_filled, "order_id": ack.get("orderId"),
                         "status": ack.get("status"), "ok": True})

            return self._record(
                run_id=run_id, symbol=symbol, action=action, side=action, filled=True,
                qty=round(executed_qty, 8), price=round(avg_price, 8),
                mid_price=round(price, 8), fee=round(fee, 8),
                notional_usd=round(quote_filled, 2), stop_loss_pct=stop_loss,
                order_id=ack.get("orderId"), order_status=ack.get("status"),
            )
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.exception("live order failed run_id=%s symbol=%s", run_id, symbol)
            self._audit({"run_id": run_id, "symbol": symbol, "action": action,
                         "error": err, "ok": False})
            return self._record(run_id=run_id, symbol=symbol, action=action, side=action,
                                stop_loss_pct=stop_loss, error=err)
