"""Trading control endpoints — status + emergency kill switch.

/trading/status  -> current live/autonomy/cap state and today's spend
/trading/halt    -> EMERGENCY STOP: blocks all further live orders immediately
/trading/resume  -> re-enable live orders after a halt
"""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.services.trading_control import TradingControl

router = APIRouter(prefix="/trading", tags=["trading"])


def _control(request: Request) -> TradingControl:
    return request.app.state.trading_control


@router.get("/status", summary="Current trading control state")
async def trading_status(request: Request) -> dict:
    return _control(request).status()


@router.post("/halt", summary="EMERGENCY STOP — block all live orders now")
async def trading_halt(request: Request) -> dict:
    control = _control(request)
    control.halt()
    return {"halted": True, **control.status()}


@router.post("/resume", summary="Re-enable live orders after a halt")
async def trading_resume(request: Request) -> dict:
    control = _control(request)
    control.resume()
    return {"halted": False, **control.status()}
