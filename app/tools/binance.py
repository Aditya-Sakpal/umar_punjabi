"""Binance tool — thin async client over public REST + Spot Testnet for orders.

Read methods (price/ohlcv/funding/volume) go through :class:`CachedFetchTool`, so
each result carries a ``stale`` flag and a dead API degrades to last-good data.
``testnet_order`` is best-effort and never raises into the caller.

No third-party Binance SDK — just httpx, per the blueprint's "thin async clients".
"""
import hashlib
import hmac
import math
import time
import urllib.parse

import httpx

from app.config import settings
from app.tools.base import CachedFetchTool

SPOT_BASE = "https://api.binance.com"
FUTURES_BASE = "https://fapi.binance.com"  # funding rate is a futures concept
TESTNET_BASE = "https://testnet.binance.vision"

# REST snapshot TTL (seconds) per the blueprint's 5–10s guidance.
DEFAULT_SNAPSHOT_TTL = 8.0
# Exchange filters change rarely; cache for a long time.
EXCHANGE_INFO_TTL = 3600.0


class BinanceTool(CachedFetchTool):
    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        snapshot_ttl: float = DEFAULT_SNAPSHOT_TTL,
    ) -> None:
        super().__init__()
        self._client = client or httpx.AsyncClient(timeout=10.0)
        self._owns_client = client is None
        self._api_key = api_key if api_key is not None else settings.binance_testnet_api_key
        self._api_secret = (
            api_secret if api_secret is not None else settings.binance_testnet_api_secret
        )
        # LIVE keys are kept separate from testnet keys on purpose, so a misconfigured
        # testnet key can never accidentally authenticate a real-money order.
        self._live_api_key = settings.binance_api_key
        self._live_api_secret = settings.binance_api_secret
        self._ttl = snapshot_ttl

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # --- cached read endpoints (public REST) ---

    async def price(self, symbol: str) -> dict:
        async def fetcher() -> dict:
            r = await self._client.get(
                f"{SPOT_BASE}/api/v3/ticker/price", params={"symbol": symbol}
            )
            r.raise_for_status()
            d = r.json()
            return {"symbol": d["symbol"], "price": float(d["price"])}

        return await self.fetch(f"price:{symbol}", fetcher, self._ttl)

    async def funding(self, symbol: str) -> dict:
        async def fetcher() -> dict:
            r = await self._client.get(
                f"{FUTURES_BASE}/fapi/v1/premiumIndex", params={"symbol": symbol}
            )
            r.raise_for_status()
            d = r.json()
            return {
                "symbol": d["symbol"],
                "funding_rate": float(d["lastFundingRate"]),
                "mark_price": float(d["markPrice"]),
                "next_funding_time": int(d["nextFundingTime"]),
            }

        return await self.fetch(f"funding:{symbol}", fetcher, self._ttl)

    async def volume(self, symbol: str) -> dict:
        async def fetcher() -> dict:
            r = await self._client.get(
                f"{SPOT_BASE}/api/v3/ticker/24hr", params={"symbol": symbol}
            )
            r.raise_for_status()
            d = r.json()
            return {
                "symbol": d["symbol"],
                "volume": float(d["volume"]),
                "quote_volume": float(d["quoteVolume"]),
                "price_change_pct": float(d["priceChangePercent"]),
            }

        return await self.fetch(f"volume:{symbol}", fetcher, self._ttl)

    async def ohlcv(self, symbol: str, interval: str = "1h", limit: int = 100) -> dict:
        async def fetcher() -> dict:
            r = await self._client.get(
                f"{SPOT_BASE}/api/v3/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
            )
            r.raise_for_status()
            rows = r.json()
            candles = [
                {
                    "open_time": int(c[0]),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5]),
                    "close_time": int(c[6]),
                }
                for c in rows
            ]
            return {"symbol": symbol, "interval": interval, "candles": candles}

        return await self.fetch(f"ohlcv:{symbol}:{interval}", fetcher, self._ttl)

    # --- order endpoint (Spot Testnet, signed, NOT cached, best-effort) ---

    async def testnet_order(self, symbol: str, side: str, qty: float) -> dict:
        """Fire a MARKET order on Binance Spot Testnet. Best-effort: any failure
        (missing keys, network, API rejection) is captured and returned, never raised."""
        try:
            if not self._api_key or not self._api_secret:
                return {"ok": False, "ack": None, "error": "testnet keys not configured"}

            params = {
                "symbol": symbol,
                "side": side.upper(),
                "type": "MARKET",
                "quantity": qty,
                "timestamp": int(time.time() * 1000),
                "recvWindow": 5000,
            }
            query = urllib.parse.urlencode(params)
            signature = hmac.new(
                self._api_secret.encode(), query.encode(), hashlib.sha256
            ).hexdigest()
            url = f"{TESTNET_BASE}/api/v3/order?{query}&signature={signature}"
            r = await self._client.post(url, headers={"X-MBX-APIKEY": self._api_key})
            r.raise_for_status()
            return {"ok": True, "ack": r.json(), "error": None}
        except Exception as e:
            return {"ok": False, "ack": None, "error": f"{type(e).__name__}: {e}"}

    # --- LIVE (real-money) helpers — api.binance.com, signed -----------------
    # These deliberately RAISE on failure (unlike testnet_order's best-effort
    # contract): a real order that silently "fails open" is far more dangerous
    # than one that surfaces an error to the caller's safety layer.

    def _sign(self, params: dict) -> str:
        query = urllib.parse.urlencode(params)
        signature = hmac.new(
            self._live_api_secret.encode(), query.encode(), hashlib.sha256
        ).hexdigest()
        return f"{query}&signature={signature}"

    async def _signed_get(self, path: str, params: dict | None = None) -> dict:
        if not self._live_api_key or not self._live_api_secret:
            raise RuntimeError("live Binance keys not configured")
        p = dict(params or {})
        p.update(timestamp=int(time.time() * 1000), recvWindow=5000)
        url = f"{SPOT_BASE}{path}?{self._sign(p)}"
        r = await self._client.get(url, headers={"X-MBX-APIKEY": self._live_api_key})
        r.raise_for_status()
        return r.json()

    async def exchange_filters(self, symbol: str) -> dict:
        """Return the trading filters for ``symbol`` (cached ~1h).

        Keys: ``step_size`` (LOT_SIZE quantity increment), ``min_qty``,
        ``min_notional`` (MIN_NOTIONAL/NOTIONAL), ``base_asset``, ``quote_asset``.
        """
        async def fetcher() -> dict:
            r = await self._client.get(
                f"{SPOT_BASE}/api/v3/exchangeInfo", params={"symbol": symbol}
            )
            r.raise_for_status()
            info = r.json()["symbols"][0]
            filters = {f["filterType"]: f for f in info["filters"]}
            lot = filters.get("LOT_SIZE", {})
            notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
            return {
                "symbol": symbol,
                "base_asset": info["baseAsset"],
                "quote_asset": info["quoteAsset"],
                "step_size": float(lot.get("stepSize", "0") or 0),
                "min_qty": float(lot.get("minQty", "0") or 0),
                "min_notional": float(
                    notional.get("minNotional", notional.get("notional", "0")) or 0
                ),
            }

        return await self.fetch(f"exchinfo:{symbol}", fetcher, EXCHANGE_INFO_TTL)

    async def free_balance(self, asset: str) -> float:
        """Free (available) balance for ``asset`` on the live spot account."""
        acct = await self._signed_get("/api/v3/account")
        for bal in acct.get("balances", []):
            if bal.get("asset") == asset:
                return float(bal.get("free", 0.0))
        return 0.0

    @staticmethod
    def round_step(qty: float, step: float) -> float:
        """Floor ``qty`` to the exchange LOT_SIZE step (never round up past balance)."""
        if step <= 0:
            return qty
        return math.floor(qty / step) * step

    @staticmethod
    def fmt_qty(qty: float, step: float) -> str:
        """Format quantity with exactly the step's decimal precision (no sci-notation)."""
        decimals = 0
        if step > 0 and step < 1:
            decimals = max(0, -int(round(math.log10(step))))
        return f"{qty:.{decimals}f}"

    async def live_order(
        self, symbol: str, side: str, qty_str: str, *, client_order_id: str
    ) -> dict:
        """Place a real MARKET order on Binance spot. Raises on any failure.

        ``client_order_id`` makes the call idempotent: Binance rejects a duplicate
        newClientOrderId, so a retried run cannot double-fill.
        """
        if not self._live_api_key or not self._live_api_secret:
            raise RuntimeError("live Binance keys not configured")
        params = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "MARKET",
            "quantity": qty_str,
            "newClientOrderId": client_order_id,
            "newOrderRespType": "FULL",
            "timestamp": int(time.time() * 1000),
            "recvWindow": 5000,
        }
        url = f"{SPOT_BASE}/api/v3/order?{self._sign(params)}"
        r = await self._client.post(url, headers={"X-MBX-APIKEY": self._live_api_key})
        r.raise_for_status()
        return r.json()
