"""Async Dhan Option Chain API client, normalized to our internal models.

Endpoints (Dhan v2):
    POST /v2/optionchain/expirylist   {UnderlyingScrip, UnderlyingSeg}
    POST /v2/optionchain              {UnderlyingScrip, UnderlyingSeg, Expiry}

Auth headers: ``access-token`` and ``client-id``.

Dhan limits the option-chain endpoint to one request per 3s *per unique
request*; different underlyings/expiries may be fetched within the same window.
We enforce a per-key minimum spacing so accidental bursts can't trip the limit.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict

import httpx

from .models import Greeks, Quote, RawChain, StrikeRow, UnderlyingInfo


class DhanError(Exception):
    """Raised for transport errors or non-success Dhan responses."""


def _f(value) -> float | None:
    """Best-effort float parse; returns None for missing/garbage values."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_side(raw: dict | None) -> Quote:
    if not isinstance(raw, dict):
        return Quote()
    g = raw.get("greeks") or {}
    return Quote(
        ltp=_f(raw.get("last_price")),
        prev_close=_f(raw.get("previous_close_price")),
        oi=_f(raw.get("oi")),
        prev_oi=_f(raw.get("previous_oi")),
        volume=_f(raw.get("volume")),
        iv=_f(raw.get("implied_volatility")),
        greeks=Greeks(
            delta=_f(g.get("delta")),
            gamma=_f(g.get("gamma")),
            theta=_f(g.get("theta")),
            vega=_f(g.get("vega")),
        ),
        bid=_f(raw.get("top_bid_price")),
        ask=_f(raw.get("top_ask_price")),
    )


def parse_option_chain(data: dict) -> RawChain:
    """Turn Dhan's ``data`` object into a normalized :class:`RawChain`.

    Tolerant of missing sides/fields and of both ``oc`` (documented) and any
    flat-list fallbacks, so a minor API shape change degrades instead of
    crashing the poller.
    """
    spot = _f(data.get("last_price"))
    oc = data.get("oc") or data.get("option_chain") or {}
    rows: list[StrikeRow] = []

    if isinstance(oc, dict):
        for strike_key, sides in oc.items():
            strike = _f(strike_key)
            if strike is None or not isinstance(sides, dict):
                continue
            rows.append(
                StrikeRow(
                    strike=strike,
                    ce=_parse_side(sides.get("ce")),
                    pe=_parse_side(sides.get("pe")),
                )
            )
    rows.sort(key=lambda r: r.strike)
    return RawChain(spot=spot, rows=rows)


class DhanProvider:
    BASE_URL = "https://api.dhan.co/v2"

    def __init__(
        self,
        access_token: str,
        client_id: str,
        min_interval: float = 3.0,
        timeout: float = 10.0,
    ) -> None:
        self._headers = {
            "access-token": access_token,
            "client-id": client_id,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self._min_interval = min_interval
        self._last: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._client = httpx.AsyncClient(timeout=timeout)

    @property
    def source_name(self) -> str:
        return "live"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _throttle(self, key: str) -> None:
        async with self._locks[key]:
            wait = self._min_interval - (time.monotonic() - self._last.get(key, 0.0))
            if wait > 0:
                await asyncio.sleep(wait)
            self._last[key] = time.monotonic()

    async def _post(self, path: str, payload: dict, throttle_key: str) -> dict:
        await self._throttle(throttle_key)
        url = f"{self.BASE_URL}{path}"
        try:
            resp = await self._client.post(url, headers=self._headers, json=payload)
        except httpx.HTTPError as exc:
            raise DhanError(f"network error calling {path}: {exc}") from exc

        if resp.status_code != 200:
            raise DhanError(f"{path} returned HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            body = resp.json()
        except ValueError as exc:
            raise DhanError(f"{path} returned non-JSON body") from exc

        status = str(body.get("status", "")).lower()
        if status and status not in ("success", "ok"):
            raise DhanError(f"{path} status={body.get('status')}: {body.get('remarks') or body}")
        return body

    async def expiry_list(self, u: UnderlyingInfo) -> list[str]:
        payload = {"UnderlyingScrip": u.security_id, "UnderlyingSeg": u.segment}
        body = await self._post("/optionchain/expirylist", payload, throttle_key=f"exp:{u.key}")
        data = body.get("data")
        if isinstance(data, dict):  # some shapes wrap the list
            data = data.get("data") or data.get("expiry") or []
        if not isinstance(data, list):
            return []
        return [str(d) for d in data]

    async def option_chain(self, u: UnderlyingInfo, expiry: str) -> RawChain:
        payload = {
            "UnderlyingScrip": u.security_id,
            "UnderlyingSeg": u.segment,
            "Expiry": expiry,
        }
        body = await self._post("/optionchain", payload, throttle_key=f"oc:{u.key}:{expiry}")
        data = body.get("data")
        if not isinstance(data, dict):
            raise DhanError("option chain response missing 'data' object")
        return parse_option_chain(data)
