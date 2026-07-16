"""Subscription manager: polls active chains, tracks OI history, fans out via SSE.

One :class:`Subscription` exists per (underlying, expiry) being watched. A single
background loop polls each due subscription (respecting the per-key rate limit in
the provider), updates the shared :class:`OIStore`, builds an enriched snapshot,
and pushes it to every connected client queue. Idle subscriptions (no clients)
are pruned after a short grace period to bound memory and API usage.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from .models import ChainSnapshot, RawChain, Summary, UnderlyingInfo
from .oi_engine import OIStore


def compute_max_pain(rows) -> float | None:
    strikes = [r.strike for r in rows]
    if not strikes:
        return None
    best_strike = None
    best_pain = None
    for x in strikes:
        pain = 0.0
        for r in rows:
            ce_oi = r.ce.oi or 0.0
            pe_oi = r.pe.oi or 0.0
            if x > r.strike:  # ITM calls -> call writers lose
                pain += ce_oi * (x - r.strike)
            elif r.strike > x:  # ITM puts -> put writers lose
                pain += pe_oi * (r.strike - x)
        if best_pain is None or pain < best_pain:
            best_pain = pain
            best_strike = x
    return best_strike


def max_otm_oi_strikes(rows, spot):
    """Strike with the largest OTM call OI (>spot) and OTM put OI (<spot).

    Falls back to the outright max on each side when spot is unknown.
    """
    call_strike = put_strike = None
    call_oi = put_oi = -1.0
    for r in rows:
        if spot is None or r.strike > spot:
            oi = r.ce.oi or 0.0
            if oi > call_oi:
                call_oi, call_strike = oi, r.strike
        if spot is None or r.strike < spot:
            oi = r.pe.oi or 0.0
            if oi > put_oi:
                put_oi, put_strike = oi, r.strike
    return call_strike, put_strike


def build_snapshot(
    raw: RawChain,
    store: OIStore,
    windows: tuple[int, ...],
    u: UnderlyingInfo,
    expiry: str,
    ts: float,
    source: str,
) -> ChainSnapshot:
    total_ce = 0.0
    total_pe = 0.0
    for r in raw.rows:
        ce_key = (u.key, expiry, r.strike, "CE")
        pe_key = (u.key, expiry, r.strike, "PE")
        store.update(ce_key, r.ce.oi, ts)
        store.update(pe_key, r.pe.oi, ts)
        ce_d = store.deltas(ce_key, windows, ts)
        pe_d = store.deltas(pe_key, windows, ts)
        r.ce.oi_change = {str(w): ce_d[w] for w in windows}
        r.pe.oi_change = {str(w): pe_d[w] for w in windows}
        total_ce += r.ce.oi or 0.0
        total_pe += r.pe.oi or 0.0

    spot = raw.spot
    atm = None
    if raw.rows and spot is not None:
        atm = min((row.strike for row in raw.rows), key=lambda s: abs(s - spot))
    pcr = round(total_pe / total_ce, 3) if total_ce else None
    max_call_oi_strike, max_put_oi_strike = max_otm_oi_strikes(raw.rows, spot)

    return ChainSnapshot(
        underlying=u.key,
        underlying_label=u.label,
        expiry=expiry,
        ts=ts,
        windows=list(windows),
        summary=Summary(
            spot=spot,
            atm_strike=atm,
            total_ce_oi=total_ce,
            total_pe_oi=total_pe,
            pcr=pcr,
            max_pain=compute_max_pain(raw.rows),
            max_call_oi_strike=max_call_oi_strike,
            max_put_oi_strike=max_put_oi_strike,
        ),
        rows=raw.rows,
        source=source,
    )


class Subscription:
    def __init__(self, u: UnderlyingInfo, expiry: str) -> None:
        self.u = u
        self.expiry = expiry
        self.subscribers: set[asyncio.Queue] = set()
        self.last_snapshot: ChainSnapshot | None = None
        self.last_poll_mono: float = 0.0
        self.idle_since: float | None = None


class ChainService:
    def __init__(self, provider, settings) -> None:
        self._provider = provider
        self._settings = settings
        self._windows: tuple[int, ...] = tuple(settings.oi_windows)
        self._store = OIStore(settings.oi_retention_seconds)
        self._subs: dict[tuple[str, str], Subscription] = {}
        self._poll_interval = max(1.0, float(settings.poll_interval_seconds))
        self._idle_grace = 20.0
        self._task: asyncio.Task | None = None
        self._running = False

    @property
    def windows(self) -> tuple[int, ...]:
        return self._windows

    @property
    def source_name(self) -> str:
        return self._provider.source_name

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self._provider.aclose()

    def _get_or_create(self, u: UnderlyingInfo, expiry: str) -> Subscription:
        key = (u.key, expiry)
        sub = self._subs.get(key)
        if sub is None:
            sub = self._subs[key] = Subscription(u, expiry)
            # Prunable from birth; a streaming viewer clears idle_since on attach.
            sub.idle_since = time.monotonic()
        return sub

    def _drop(self, sub: Subscription) -> None:
        self._subs.pop((sub.u.key, sub.expiry), None)
        self._store.drop_series((sub.u.key, sub.expiry))

    async def _poll(self, sub: Subscription) -> None:
        sub.last_poll_mono = time.monotonic()
        try:
            raw = await self._provider.option_chain(sub.u, sub.expiry)
            ts = time.time()
            snap = build_snapshot(
                raw, self._store, self._windows, sub.u, sub.expiry, ts, self.source_name
            )
            sub.last_snapshot = snap
            self._broadcast(sub, snap)
        except Exception as exc:  # provider/parse error -> flag stale, keep serving
            if sub.last_snapshot is not None:
                stale = sub.last_snapshot.model_copy(
                    update={"stale": True, "error": str(exc)}
                )
                sub.last_snapshot = stale
                self._broadcast(sub, stale)
            else:
                snap = ChainSnapshot(
                    underlying=sub.u.key,
                    underlying_label=sub.u.label,
                    expiry=sub.expiry,
                    ts=time.time(),
                    windows=list(self._windows),
                    source=self.source_name,
                    stale=True,
                    error=str(exc),
                )
                sub.last_snapshot = snap
                self._broadcast(sub, snap)

    def _broadcast(self, sub: Subscription, snap: ChainSnapshot) -> None:
        for q in list(sub.subscribers):
            if q.full():
                try:
                    q.get_nowait()  # drop oldest for slow consumers
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(snap)
            except asyncio.QueueFull:
                pass

    async def _loop(self) -> None:
        while self._running:
            now = time.monotonic()
            for sub in list(self._subs.values()):
                if (
                    not sub.subscribers
                    and sub.idle_since is not None
                    and now - sub.idle_since > self._idle_grace
                ):
                    self._drop(sub)
            due = [
                s
                for s in self._subs.values()
                if now - s.last_poll_mono >= self._poll_interval
            ]
            if due:
                await asyncio.gather(*(self._poll(s) for s in due), return_exceptions=True)
            await asyncio.sleep(0.4)

    async def get_snapshot(self, u: UnderlyingInfo, expiry: str) -> ChainSnapshot:
        sub = self._get_or_create(u, expiry)
        # REST-only use has no persistent subscriber; refresh the grace timer so
        # the poller keeps it warm briefly but prunes it ~idle_grace after use.
        if not sub.subscribers:
            sub.idle_since = time.monotonic()
        if sub.last_snapshot is None:
            await self._poll(sub)
        return sub.last_snapshot  # type: ignore[return-value]

    async def expiry_list(self, u: UnderlyingInfo) -> list[str]:
        return await self._provider.expiry_list(u)

    async def stream(
        self, u: UnderlyingInfo, expiry: str
    ) -> AsyncIterator[ChainSnapshot]:
        sub = self._get_or_create(u, expiry)
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        sub.subscribers.add(q)
        sub.idle_since = None  # active viewer attached
        try:
            if sub.last_snapshot is not None:
                yield sub.last_snapshot  # serve cached immediately
            else:
                await self._poll(sub)  # broadcasts the fresh snapshot into q
            while True:
                yield await q.get()
        finally:
            sub.subscribers.discard(q)
            if not sub.subscribers:
                sub.idle_since = time.monotonic()
