"""Integration tests for the FastAPI app running against the mock provider.

No Dhan credentials are present in the test env, so the app auto-selects the
mock provider (effective_mock == True).
"""
from fastapi.testclient import TestClient

from app.main import app


def test_config_and_underlyings():
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert cfg["source"] == "mock"
        assert cfg["windows"] == [60, 180, 300]
        assert cfg["gated"] is False

        unds = client.get("/api/underlyings").json()
        assert any(u["key"] == "NIFTY" for u in unds)


def test_expiries_and_chain_shape():
    with TestClient(app) as client:
        expiries = client.get("/api/expiries?underlying=NIFTY").json()["expiries"]
        assert expiries, "mock should return expiries"

        snap = client.get(f"/api/chain?underlying=NIFTY&expiry={expiries[0]}").json()
        assert snap["source"] == "mock"
        assert snap["underlying"] == "NIFTY"
        assert len(snap["rows"]) > 5

        row = snap["rows"][0]
        # Each side carries an oi_change entry per configured window.
        assert set(row["ce"]["oi_change"].keys()) == {"60", "180", "300"}
        assert set(row["pe"]["oi_change"].keys()) == {"60", "180", "300"}
        # Greeks present
        assert "delta" in row["ce"]["greeks"]

        summary = snap["summary"]
        assert summary["atm_strike"] is not None
        assert summary["spot"] is not None
        assert summary["pcr"] is not None
        # Resistance/support markers present and on the correct side of spot.
        assert summary["max_call_oi_strike"] > summary["spot"]
        assert summary["max_put_oi_strike"] < summary["spot"]


def test_unknown_underlying_404():
    with TestClient(app) as client:
        assert client.get("/api/expiries?underlying=NOPE").status_code == 404
        assert client.get("/api/chain?underlying=NOPE&expiry=2026-01-01").status_code == 404


def test_access_gate_enforced_when_key_set():
    with TestClient(app) as client:
        client.app.state.settings.app_access_key = "secret"
        try:
            assert client.get("/api/underlyings").status_code == 401
            ok = client.get("/api/underlyings", headers={"X-App-Key": "secret"})
            assert ok.status_code == 200
            # key via query param (used by EventSource)
            assert client.get("/api/underlyings?key=secret").status_code == 200
        finally:
            client.app.state.settings.app_access_key = ""
