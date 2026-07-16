"""Rolling Open-Interest history and change computation.

Design goals
------------
* **Rolling, not cumulative.** The change over an N-second window is
  ``OI(now) - OI(now - N)`` -- how much OI was added/removed in the last N
  seconds, *not* the total build-up since the session started.
* **Honest warm-up.** A window returns ``None`` until we actually hold a
  reading at least N seconds old, so the UI shows ``--`` instead of a
  misleadingly small number right after startup.
* **Deterministic & pure.** Every method accepts an explicit timestamp, so the
  logic is fully unit-testable without sleeping or patching the clock.

OI is *not* cumulative like volume: it rises when positions are opened and
falls when they are closed, so a decrease is genuine unwinding and must never
be treated as a feed reset. We only discard history when OI is missing or
non-positive (feed not ready / contract roll / new session).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field


@dataclass
class OIHistory:
    """A single OI time-series (one strike, one side) with windowed deltas.

    Samples are kept in strictly increasing timestamp order. Old samples beyond
    ``retention_seconds`` are trimmed on every append to bound memory.
    """

    retention_seconds: float = 480.0
    _ts: list[float] = field(default_factory=list)
    _oi: list[float] = field(default_factory=list)

    # -- ingest ---------------------------------------------------------------
    def add(self, oi: float | None, ts: float) -> None:
        """Record an OI reading at time ``ts`` (epoch seconds).

        A ``None`` or non-positive reading is treated as "feed not ready" and
        clears the series so stale points can't leak into a later delta.
        """
        if oi is None or oi <= 0:
            self.reset()
            return

        # Keep timestamps strictly monotonic. Two polls can share a clock tick;
        # nudge forward so lookups stay unambiguous without losing the newest OI.
        if self._ts and ts <= self._ts[-1]:
            ts = self._ts[-1] + 1e-6

        self._ts.append(ts)
        self._oi.append(float(oi))
        self._trim(ts)

    def reset(self) -> None:
        self._ts.clear()
        self._oi.clear()

    def _trim(self, now: float) -> None:
        cutoff = now - self.retention_seconds
        # Keep samples up to exactly retention_seconds old (age <= retention);
        # drop anything strictly older so the largest window's look-back at the
        # boundary still finds its baseline sample.
        keep_from = bisect_left(self._ts, cutoff)
        if keep_from:
            del self._ts[:keep_from]
            del self._oi[:keep_from]

    # -- query ----------------------------------------------------------------
    @property
    def current(self) -> float | None:
        return self._oi[-1] if self._oi else None

    @property
    def sample_count(self) -> int:
        return len(self._oi)

    def value_at_or_before(self, target_ts: float) -> float | None:
        """OI of the newest sample whose timestamp is <= ``target_ts``."""
        if not self._ts:
            return None
        idx = bisect_right(self._ts, target_ts) - 1
        if idx < 0:
            return None
        return self._oi[idx]

    def delta(self, window_seconds: float, now: float | None = None) -> float | None:
        """Change in OI over the last ``window_seconds``.

        Returns ``current - baseline`` where baseline is the reading from
        ~``window_seconds`` ago (newest sample at or before ``now - window``).
        Returns ``None`` if there is no sample old enough yet (still warming up).
        """
        if not self._oi:
            return None
        ref = self._ts[-1] if now is None else now
        baseline = self.value_at_or_before(ref - window_seconds)
        if baseline is None:
            return None
        return self._oi[-1] - baseline


class OIStore:
    """Keyed collection of :class:`OIHistory` series.

    Keys are opaque tuples, e.g. ``(underlying, expiry, strike, side)``. Callers
    ``update`` a key on each poll and read ``deltas`` for the configured windows.
    """

    def __init__(self, retention_seconds: float = 480.0) -> None:
        self.retention_seconds = retention_seconds
        self._series: dict[tuple, OIHistory] = {}

    def update(self, key: tuple, oi: float | None, ts: float) -> None:
        hist = self._series.get(key)
        if hist is None:
            hist = self._series[key] = OIHistory(self.retention_seconds)
        hist.add(oi, ts)

    def current(self, key: tuple) -> float | None:
        hist = self._series.get(key)
        return hist.current if hist else None

    def deltas(
        self, key: tuple, windows: tuple[int, ...], now: float | None = None
    ) -> dict[int, float | None]:
        hist = self._series.get(key)
        if hist is None:
            return {w: None for w in windows}
        return {w: hist.delta(w, now) for w in windows}

    def drop_series(self, key_prefix: tuple) -> None:
        """Forget every series whose key starts with ``key_prefix``."""
        n = len(key_prefix)
        for key in [k for k in self._series if k[:n] == key_prefix]:
            del self._series[key]

    def __len__(self) -> int:
        return len(self._series)
