"""Normalized data models shared between the Dhan client, poller and API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Greeks(BaseModel):
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None


class Quote(BaseModel):
    """One side (call or put) of a strike."""

    ltp: float | None = None
    prev_close: float | None = None
    oi: float | None = None
    prev_oi: float | None = None
    volume: float | None = None
    iv: float | None = None
    greeks: Greeks = Field(default_factory=Greeks)
    bid: float | None = None
    ask: float | None = None
    # Rolling OI change per window, keyed by window seconds as string:
    # {"60": +3100, "180": -900, "300": None}. Filled in by the poller.
    oi_change: dict[str, float | None] = Field(default_factory=dict)


class StrikeRow(BaseModel):
    strike: float
    ce: Quote = Field(default_factory=Quote)
    pe: Quote = Field(default_factory=Quote)


class Summary(BaseModel):
    spot: float | None = None
    atm_strike: float | None = None
    total_ce_oi: float = 0.0
    total_pe_oi: float = 0.0
    pcr: float | None = None
    max_pain: float | None = None
    # Strikes carrying the largest OTM open interest on each side
    # (resistance / support markers): highest call OI above spot, put OI below.
    max_call_oi_strike: float | None = None
    max_put_oi_strike: float | None = None


class ChainSnapshot(BaseModel):
    underlying: str
    underlying_label: str
    expiry: str
    ts: float
    windows: list[int]
    summary: Summary = Field(default_factory=Summary)
    rows: list[StrikeRow] = Field(default_factory=list)
    source: str = "live"  # "live" | "mock"
    stale: bool = False
    error: str | None = None


class RawChain(BaseModel):
    """What the data provider returns before OI-change enrichment."""

    spot: float | None = None
    rows: list[StrikeRow] = Field(default_factory=list)


class UnderlyingInfo(BaseModel):
    key: str
    label: str
    security_id: int
    segment: str
    step: float  # strike interval, used for ATM/display heuristics
