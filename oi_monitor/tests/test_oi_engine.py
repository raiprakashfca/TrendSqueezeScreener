"""Unit tests for the rolling OI-change engine (pure, no clock/network)."""
from app.oi_engine import OIHistory, OIStore


def test_delta_none_until_window_warmed_up():
    h = OIHistory(retention_seconds=1000)
    h.add(100, ts=0)
    # Only one sample: no reading old enough for any window yet.
    assert h.delta(60, now=0) is None
    h.add(150, ts=30)
    # 30s of history: 60s window still not warmed up, but we can't look back 60s.
    assert h.delta(60, now=30) is None


def test_rolling_delta_is_now_minus_n_seconds_ago():
    h = OIHistory(retention_seconds=1000)
    h.add(1000, ts=0)
    h.add(1100, ts=60)
    h.add(1250, ts=120)
    h.add(1250, ts=180)
    # now=180: 60s ago -> sample at 120 (1250) -> 1250-1250 = 0
    assert h.delta(60, now=180) == 0
    # 3-min (180s) ago -> sample at 0 (1000) -> 1250-1000 = 250
    assert h.delta(180, now=180) == 250


def test_rolling_uses_newest_sample_at_or_before_target():
    h = OIHistory(retention_seconds=1000)
    for ts, oi in [(0, 500), (10, 520), (20, 560), (61, 640)]:
        h.add(oi, ts)
    # window 60s from now=61 -> target 1s -> newest sample <= 1 is ts=0 (500)
    assert h.delta(60, now=61) == 640 - 500


def test_oi_can_decrease_without_reset():
    # OI is NOT cumulative: unwinding (a fall) must yield a negative delta,
    # never a history reset.
    h = OIHistory(retention_seconds=1000)
    h.add(2000, ts=0)
    h.add(1500, ts=60)
    assert h.delta(60, now=60) == -500
    assert h.sample_count == 2


def test_non_positive_or_none_resets_history():
    h = OIHistory(retention_seconds=1000)
    h.add(2000, ts=0)
    h.add(2100, ts=30)
    h.add(0, ts=60)  # feed reset / not ready
    assert h.current is None
    assert h.sample_count == 0
    # Rebuild after reset
    h.add(3000, ts=90)
    h.add(3200, ts=160)
    assert h.delta(60, now=160) == 200


def test_none_reading_resets():
    h = OIHistory()
    h.add(1000, ts=0)
    h.add(None, ts=5)
    assert h.current is None


def test_retention_trims_old_samples():
    h = OIHistory(retention_seconds=300)
    h.add(100, ts=0)
    h.add(200, ts=100)
    h.add(300, ts=400)  # ts=0 now older than 400-300=100 cutoff -> trimmed
    assert h.sample_count == 2
    # The 300s window can no longer see ts=0.
    assert h.value_at_or_before(0) is None


def test_monotonic_timestamps_keep_latest_oi():
    h = OIHistory()
    h.add(100, ts=10)
    h.add(140, ts=10)  # same tick -> nudged, but latest OI wins
    assert h.current == 140
    assert h.sample_count == 2


def test_store_deltas_for_multiple_windows():
    store = OIStore(retention_seconds=1000)
    key = ("NIFTY", "2026-07-30", 23900.0, "CE")
    store.update(key, 1000, ts=0)
    store.update(key, 1200, ts=60)
    store.update(key, 1500, ts=180)
    store.update(key, 1500, ts=300)
    d = store.deltas(key, windows=(60, 180, 300), now=300)
    assert d[60] == 0        # target 240 -> sample@180 (1500); 1500-1500
    assert d[180] == 300     # target 120 -> sample@60  (1200); 1500-1200
    assert d[300] == 500     # target 0   -> sample@0   (1000); 1500-1000


def test_store_missing_key_returns_none_deltas():
    store = OIStore()
    d = store.deltas(("X",), windows=(60, 180, 300), now=100)
    assert d == {60: None, 180: None, 300: None}


def test_store_drop_series_by_prefix():
    store = OIStore()
    store.update(("NIFTY", "e1", 100.0, "CE"), 10, ts=0)
    store.update(("NIFTY", "e1", 100.0, "PE"), 20, ts=0)
    store.update(("BANKNIFTY", "e2", 200.0, "CE"), 30, ts=0)
    store.drop_series(("NIFTY", "e1"))
    assert len(store) == 1
    assert store.current(("BANKNIFTY", "e2", 200.0, "CE")) == 30
