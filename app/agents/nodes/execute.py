"""Execute node — paper fill by default; REAL Binance order when live_trading is armed.

The engine is chosen by ``settings.live_trading``: off (default) routes to the paper
simulator, on routes to the LiveExecutionEngine, which enforces the kill switch, caps,
and exchange filters before sending a real order. Both return the same sim-order dict.
"""
from __future__ import annotations

from app.agents.deps import NodeDeps
from app.agents.nodes._helpers import hold_decision
from app.agents.state import AgentState
from app.config import settings

OWNED_KEYS = frozenset({"sim_order", "status", "errors"})


def make_node(deps: NodeDeps):
    async def execute_node(state: AgentState) -> dict:
        try:
            decision = state.get("decision") or hold_decision()
            run_id = state.get("run_id", "unknown")
            symbol = state["symbol"]
            if settings.live_trading:
                sim_order = await deps.live_engine.execute(
                    decision=decision, symbol=symbol, run_id=run_id
                )
            else:
                sim_order = await deps.paper_engine.simulate(
                    decision=decision, symbol=symbol, run_id=run_id
                )
            return {"sim_order": sim_order, "status": "execute_done"}
        except Exception as e:
            return {
                "errors": [f"execute: {e}"],
                "status": "degraded:execute",
                "sim_order": {
                    "run_id": state.get("run_id", "unknown"),
                    "symbol": state.get("symbol", ""),
                    "action": "HOLD",
                    "filled": False,
                    "qty": 0.0,
                    "price": None,
                    "fee": 0.0,
                    "error": str(e),
                },
            }

    return execute_node
