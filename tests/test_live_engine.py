"""Safety rails for the live (real-money) execution engine.

These exercise the preflight gauntlet with a fake exchange — no network, no real
orders. They lock in the behaviours that matter when real money is at stake:
kill switch, per-trade + daily caps, min-notional rejection, and lot-size rounding.
"""
from __future__ import annotations

import pytest

from app.services.live_engine import LiveExecutionEngine, _client_order_id
from app.services.trading_control import TradingControl
from app.tools.binance import BinanceTool

FILTERS = {
    "symbol": "BTCUSDT",
    "base_asset": "BTC",
    "quote_asset": "USDT",
    "step_size": 0.00001,
    "min_qty": 0.00001,
    "min_notional": 10.0,
}


class FakeBinance:
    def __init__(self, price=20_000.0, balances=None):
        self._price = price
        self._balances = balances or {"USDT": 1000.0, "BTC": 1.0}
        self.orders: list[dict] = []

    async def exchange_filters(self, symbol):
        return dict(FILTERS)

    async def price(self, symbol):
        return {"price": self._price}

    async def free_balance(self, asset):
        return self._balances.get(asset, 0.0)

    round_step = staticmethod(BinanceTool.round_step)
    fmt_qty = staticmethod(BinanceTool.fmt_qty)

    async def live_order(self, symbol, side, qty_str, *, client_order_id):
        qty = float(qty_str)
        quote = qty * self._price
        self.orders.append(
            {"symbol": symbol, "side": side, "qty": qty, "coid": client_order_id}
        )
        return {
            "executedQty": qty_str,
            "cummulativeQuoteQty": str(quote),
            "status": "FILLED",
            "orderId": 12345,
            "fills": [{"commission": "0.0"}],
        }


def _engine(binance, control):
    eng = LiveExecutionEngine(binance, control)
    eng._audit = lambda payload: None  # no file writes in tests
    return eng


def _decision(action="BUY", size_pct=50.0):
    return {"action": action, "confidence": 0.7, "size_pct": size_pct,
            "stop_loss_pct": 2.0, "rationale": "test"}


async def test_kill_switch_blocks_order():
    binance, control = FakeBinance(), TradingControl()
    control.halt()
    out = await _engine(binance, control).execute(
        decision=_decision(), symbol="BTCUSDT", run_id="r1"
    )
    assert out["filled"] is False
    assert "kill switch" in out["error"]
    assert binance.orders == []  # nothing reached the exchange


async def test_per_trade_cap_clamps_notional():
    # 50% of $1000 = $500 requested, but per-trade cap is $100.
    binance = FakeBinance(price=20_000.0, balances={"USDT": 1000.0})
    control = TradingControl(max_per_trade_usd=100.0, max_daily_usd=0.0)
    out = await _engine(binance, control).execute(
        decision=_decision("BUY", 50.0), symbol="BTCUSDT", run_id="r2"
    )
    assert out["filled"] is True
    assert out["notional_usd"] == pytest.approx(100.0, abs=0.5)
    assert binance.orders[0]["side"] == "BUY"


async def test_below_min_notional_rejected():
    # 100% of $5 = $5, under the $10 minimum -> no order.
    binance = FakeBinance(price=20_000.0, balances={"USDT": 5.0})
    control = TradingControl(max_per_trade_usd=100.0, max_daily_usd=0.0)
    out = await _engine(binance, control).execute(
        decision=_decision("BUY", 100.0), symbol="BTCUSDT", run_id="r3"
    )
    assert out["filled"] is False
    assert "minimum" in out["error"]
    assert binance.orders == []


async def test_daily_cap_exhausts():
    binance = FakeBinance(price=20_000.0, balances={"USDT": 1000.0})
    control = TradingControl(max_per_trade_usd=100.0, max_daily_usd=150.0)
    eng = _engine(binance, control)
    a = await eng.execute(decision=_decision("BUY", 100.0), symbol="BTCUSDT", run_id="a")
    b = await eng.execute(decision=_decision("BUY", 100.0), symbol="BTCUSDT", run_id="b")
    c = await eng.execute(decision=_decision("BUY", 100.0), symbol="BTCUSDT", run_id="c")
    assert a["filled"] and a["notional_usd"] == pytest.approx(100.0, abs=0.5)
    assert b["filled"] and b["notional_usd"] == pytest.approx(50.0, abs=0.5)  # only $50 left
    assert c["filled"] is False  # daily cap exhausted
    assert control.status()["spent_today_usd"] == pytest.approx(150.0, abs=0.5)


async def test_hold_is_noop():
    binance, control = FakeBinance(), TradingControl()
    out = await _engine(binance, control).execute(
        decision=_decision("HOLD", 0.0), symbol="BTCUSDT", run_id="r4"
    )
    assert out["filled"] is False
    assert out["action"] == "HOLD"
    assert binance.orders == []


def test_client_order_id_within_binance_limit():
    coid = _client_order_id("123e4567-e89b-12d3-a456-426614174000")
    assert len(coid) <= 36 and "-" not in coid
