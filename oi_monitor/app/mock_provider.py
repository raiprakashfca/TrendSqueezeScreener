"""Deterministic, time-evolving simulator implementing the provider interface.

Used when ``USE_MOCK=true`` or when Dhan credentials are absent, so the app is
fully runnable and testable offline. OI evolves smoothly with wall-clock time,
so the rolling 1m/3m/5m change columns actually move -- some strikes building,
some unwinding -- exactly like a live feed.
"""
from __future__ import annotations

import hashlib
import math
import time
from datetime import date, timedelta

from .models import Greeks, Quote, RawChain, StrikeRow, UnderlyingInfo

_SPOT_BASE = {
    "NIFTY": 23900.0,
    "BANKNIFTY": 51200.0,
    "FINNIFTY": 23400.0,
    "MIDCPNIFTY": 12600.0,
    "SENSEX": 78500.0,
    "BANKEX": 58100.0,
}


def _unit(*parts) -> float:
    """Deterministic pseudo-random float in [0, 1) from arbitrary key parts."""
    h = hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockProvider:
    def __init__(self, clock=time.time) -> None:
        self._clock = clock

    @property
    def source_name(self) -> str:
        return "mock"

    async def aclose(self) -> None:  # symmetry with DhanProvider
        return None

    async def expiry_list(self, u: UnderlyingInfo) -> list[str]:
        today = date.today()
        # Next 4 Thursdays (weekly) as ISO strings.
        days_to_thu = (3 - today.weekday()) % 7
        first = today + timedelta(days=days_to_thu or 7)
        return [(first + timedelta(weeks=w)).isoformat() for w in range(4)]

    async def option_chain(self, u: UnderlyingInfo, expiry: str) -> RawChain:
        t = self._clock()
        step = u.step
        base = _SPOT_BASE.get(u.key, 20000.0)
        # Slow spot drift so ATM/greeks shift over minutes.
        spot = base + 6 * step / 50 * math.sin(t / 240.0)
        atm = round(spot / step) * step

        rows: list[StrikeRow] = []
        for i in range(-10, 11):
            strike = atm + i * step
            if strike <= 0:
                continue
            rows.append(
                StrikeRow(
                    strike=strike,
                    ce=self._quote(u, expiry, strike, spot, "CE", t),
                    pe=self._quote(u, expiry, strike, spot, "PE", t),
                )
            )
        return RawChain(spot=spot, rows=rows)

    def _quote(self, u, expiry, strike, spot, side, t) -> Quote:
        step = u.step
        dist = (strike - spot) / step  # signed distance in steps from spot

        # --- OI: concentrated at OTM (calls above spot, puts below), evolving ---
        oi_center = spot + (3 if side == "CE" else -3) * step
        oi_dist = (strike - oi_center) / step
        base_oi = 200_000 * math.exp(-((oi_dist / 4.0) ** 2)) + 8_000
        phase = _unit(u.key, strike, side) * math.tau
        # Per-strike trend amplitude/sign: some strikes build, some unwind.
        trend_amp = (_unit(u.key, strike, side, "d") - 0.5) * base_oi * 0.4
        slow = trend_amp * math.sin(t / 150.0 + phase)      # ~2.5 min cycle
        fast = 0.05 * base_oi * math.sin(t / 23.0 + phase)  # ~23 s ripple
        oi = max(500.0, base_oi + slow + fast)
        prev_oi = base_oi  # stands in for prior-day OI

        # --- price: intrinsic + bell-shaped time value ---
        if side == "CE":
            intrinsic = max(spot - strike, 0.0)
            delta = 1.0 / (1.0 + math.exp(dist / 3.0))
        else:
            intrinsic = max(strike - spot, 0.0)
            delta = 1.0 / (1.0 + math.exp(dist / 3.0)) - 1.0
        time_val = (step * 2.2) * math.exp(-((dist / 5.0) ** 2)) + 1.5
        ltp = round(intrinsic + time_val + 2 * math.sin(t / 30.0 + phase), 2)

        gamma = round(0.0009 * math.exp(-((dist / 5.0) ** 2)), 5)
        theta = round(-(step * 0.06) * math.exp(-((dist / 5.0) ** 2)) - 0.5, 2)
        vega = round((step * 0.20) * math.exp(-((dist / 6.0) ** 2)), 2)
        iv = round(11.0 + 0.09 * dist * dist + _unit(u.key, strike, side, "iv") * 0.8, 2)
        volume = round(oi * (0.3 + 0.5 * _unit(u.key, strike, side, "v")))

        return Quote(
            ltp=ltp,
            prev_close=round(ltp * 0.98, 2),
            oi=round(oi),
            prev_oi=round(prev_oi),
            volume=volume,
            iv=iv,
            greeks=Greeks(delta=round(delta, 3), gamma=gamma, theta=theta, vega=vega),
            bid=round(ltp - 0.25, 2),
            ask=round(ltp + 0.25, 2),
        )
