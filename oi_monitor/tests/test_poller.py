"""Tests for snapshot-derived summary helpers (max pain, max-OTM-OI strikes)."""
from app.models import Quote, StrikeRow
from app.poller import compute_max_pain, max_otm_oi_strikes


def mkrow(strike, ce_oi, pe_oi):
    return StrikeRow(strike=strike, ce=Quote(oi=ce_oi), pe=Quote(oi=pe_oi))


def test_max_otm_oi_strikes_respects_spot():
    rows = [
        mkrow(100, ce_oi=10, pe_oi=500),
        mkrow(110, ce_oi=20, pe_oi=800),   # OTM put, largest put OI below spot
        mkrow(120, ce_oi=50, pe_oi=50),    # ATM
        mkrow(130, ce_oi=900, pe_oi=20),   # OTM call, largest call OI above spot
        mkrow(140, ce_oi=300, pe_oi=10),
    ]
    call, put = max_otm_oi_strikes(rows, spot=120)
    assert call == 130
    assert put == 110


def test_max_otm_oi_strikes_ignores_wrong_side():
    # A huge CE OI *below* spot must NOT win the call marker (it isn't OTM).
    rows = [
        mkrow(90, ce_oi=9999, pe_oi=1),   # below spot -> not an OTM call
        mkrow(130, ce_oi=100, pe_oi=1),   # OTM call
    ]
    call, _ = max_otm_oi_strikes(rows, spot=120)
    assert call == 130


def test_max_otm_oi_strikes_no_spot_uses_outright_max():
    rows = [mkrow(100, ce_oi=5, pe_oi=1), mkrow(110, ce_oi=9, pe_oi=7)]
    call, put = max_otm_oi_strikes(rows, spot=None)
    assert call == 110 and put == 110


def test_compute_max_pain_symmetric_center():
    rows = [mkrow(100, 100, 100), mkrow(110, 100, 100), mkrow(120, 100, 100)]
    assert compute_max_pain(rows) == 110


def test_compute_max_pain_empty():
    assert compute_max_pain([]) is None
