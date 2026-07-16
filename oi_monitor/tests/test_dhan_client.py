"""Tests for Dhan response parsing (pure, no network)."""
from app.dhan_client import _f, parse_option_chain


def test_f_parses_floats_and_junk():
    assert _f("12.5") == 12.5
    assert _f(12.5) == 12.5
    assert _f(None) is None
    assert _f("") is None
    assert _f("abc") is None
    assert _f(0) == 0.0


SAMPLE = {
    "last_price": 23500.0,
    "oc": {
        "23500.000000": {
            "ce": {
                "last_price": 150.5,
                "oi": 1000,
                "previous_oi": 900,
                "volume": 55,
                "implied_volatility": 12.5,
                "greeks": {"delta": 0.6, "theta": -5.1, "gamma": 0.0004, "vega": 10.2},
                "top_bid_price": 149.9,
                "top_ask_price": 151.0,
            },
            "pe": {
                "last_price": 40.0,
                "oi": 2000,
                "previous_oi": 2100,
                "volume": 33,
                "implied_volatility": 13.1,
                "greeks": {"delta": -0.4, "theta": -4.0, "gamma": 0.0004, "vega": 9.8},
            },
        },
        "23400.000000": {  # out of order on purpose
            "ce": {"last_price": 200.0, "oi": 500},
            # pe intentionally missing
        },
    },
}


def test_parse_option_chain_basic():
    chain = parse_option_chain(SAMPLE)
    assert chain.spot == 23500.0
    # Rows sorted ascending by strike
    assert [r.strike for r in chain.rows] == [23400.0, 23500.0]

    atm = chain.rows[1]
    assert atm.ce.ltp == 150.5
    assert atm.ce.oi == 1000
    assert atm.ce.greeks.delta == 0.6
    assert atm.ce.bid == 149.9 and atm.ce.ask == 151.0
    assert atm.pe.oi == 2000
    assert atm.pe.greeks.delta == -0.4


def test_parse_handles_missing_side():
    chain = parse_option_chain(SAMPLE)
    low = chain.rows[0]  # 23400, pe missing
    assert low.ce.oi == 500
    assert low.pe.oi is None  # empty Quote, no crash


def test_parse_tolerates_empty_and_bad_shapes():
    assert parse_option_chain({}).rows == []
    assert parse_option_chain({"last_price": None, "oc": {}}).rows == []
    # non-numeric strike key is skipped, not fatal
    bad = {"oc": {"NOTANUMBER": {"ce": {"oi": 1}}, "100.0": {"ce": {"oi": 5}}}}
    rows = parse_option_chain(bad).rows
    assert [r.strike for r in rows] == [100.0]
