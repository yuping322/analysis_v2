"""normalize_stock_symbol 口径与股票池后缀一致。"""

from __future__ import annotations

import pytest

from analysis_v2.core.symbols import normalize_stock_symbol


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("000001.XSHE", "000001.SZ"),
        ("600000.XSHG", "600000.SH"),
        ("000001.sz", "000001.SZ"),
        ("sz000001", "000001.SZ"),
        ("SH600000", "600000.SH"),
        ("600000", "600000.SH"),
        ("1", "000001.SZ"),
        ("430047.BJ", "430047.BJ"),
    ],
)
def test_normalize_stock_symbol(raw: str, expected: str) -> None:
    assert normalize_stock_symbol(raw) == expected
