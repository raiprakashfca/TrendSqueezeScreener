"""Curated list of supported underlyings and their Dhan identifiers.

Dhan's Option Chain API needs the underlying's ``security_id`` and exchange
``segment``. Index security IDs are well-known and stable; equities/other
underlyings can be added here (find their security id in Dhan's instrument
master CSV at https://images.dhan.co/api-data/api-scrip-master-detailed.csv).

``segment`` values used by Dhan:
    IDX_I    - Index (NSE & BSE indices)
    NSE_FNO  - NSE F&O (stock options underlying)
    BSE_FNO  - BSE F&O
"""
from __future__ import annotations

from .models import UnderlyingInfo

# Order here is the order shown in the UI dropdown.
UNDERLYINGS: list[UnderlyingInfo] = [
    UnderlyingInfo(key="NIFTY", label="NIFTY 50", security_id=13, segment="IDX_I", step=50),
    UnderlyingInfo(key="BANKNIFTY", label="BANK NIFTY", security_id=25, segment="IDX_I", step=100),
    UnderlyingInfo(key="FINNIFTY", label="FIN NIFTY", security_id=27, segment="IDX_I", step=50),
    UnderlyingInfo(key="MIDCPNIFTY", label="MIDCAP NIFTY", security_id=442, segment="IDX_I", step=25),
    UnderlyingInfo(key="SENSEX", label="SENSEX", security_id=51, segment="IDX_I", step=100),
    UnderlyingInfo(key="BANKEX", label="BANKEX", security_id=69, segment="IDX_I", step=100),
]

_BY_KEY = {u.key: u for u in UNDERLYINGS}


def list_underlyings() -> list[UnderlyingInfo]:
    return list(UNDERLYINGS)


def get_underlying(key: str) -> UnderlyingInfo | None:
    return _BY_KEY.get(key.upper())
