"""迁移等价性测试 — 对比 PanelContext 方法与等价 pandas groupby 计算。

不依赖外部数据源，纯 mock 数据验证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch._panel_context import PanelContext


@pytest.fixture
def mock_panel_2symbol() -> pd.DataFrame:
    """2 symbols × 60 days"""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    rows = []
    for sym, seed in [("000001.SZ", 42), ("000002.SZ", 99)]:
        rng = np.random.RandomState(seed)
        price = 100 * np.cumprod(1 + rng.randn(60) * 0.015)
        for i, d in enumerate(dates):
            o = price[i] * (1 + rng.randn() * 0.003)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": o,
                    "high": o * 1.02,
                    "low": o * 0.98,
                    "close": price[i],
                    "volume": abs(rng.randn() * 1e6 + 5e6),
                }
            )
    return pd.DataFrame(rows)


# ── Groupby 参考实现 ──


def _ref_ma(grp, w):
    return grp["close"].rolling(w, min_periods=1).mean().values


def _ref_ema(grp, s):
    return grp["close"].ewm(span=s, adjust=False, min_periods=1).mean().values


def _ref_roc(grp, p):
    return grp["close"].pct_change(periods=p).values


def _ref_atr(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    prev_c = pd.Series(c).shift(1).values
    tr = np.maximum(np.maximum(h - l, np.abs(h - prev_c)), np.abs(l - prev_c))
    return pd.Series(tr).ewm(alpha=1.0 / w, min_periods=1, adjust=False).mean().values


def _ref_cci(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    tp = (h + l + c) / 3.0
    ma_tp = pd.Series(tp).rolling(w, min_periods=1).mean()
    mad = pd.Series(np.abs(tp - ma_tp)).rolling(w, min_periods=1).mean()
    m = np.where(mad != 0, mad, 1e-10)
    return (tp - ma_tp.values) / (0.015 * m)


def _ref_willr(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    hh = pd.Series(h).rolling(w, min_periods=1).max()
    ll = pd.Series(l).rolling(w, min_periods=1).min()
    denom = hh - ll
    return np.where(denom != 0, (hh - c) / denom * -100.0, -50.0).astype(float)


def _ref_trix(grp, s):
    c = grp["close"]
    alpha = 2.0 / (s + 1)
    e1 = c.ewm(alpha=alpha, adjust=False).mean()
    e2 = e1.ewm(alpha=alpha, adjust=False).mean()
    e3 = e2.ewm(alpha=alpha, adjust=False).mean()
    prev = e3.shift(1)
    return np.where(prev != 0, (e3 - prev) / prev * 100.0, 0.0).astype(float)


def _ref_sharpe(grp, w):
    c = grp["close"]
    ret = c.pct_change()
    mu = ret.rolling(w, min_periods=1).mean() * 252
    sigma = ret.rolling(w, min_periods=2).std() * np.sqrt(252)
    return np.where(sigma != 0, (mu - 0.02) / sigma, 0.0).astype(float)


_REF_FUNCS = {
    "ma": _ref_ma,
    "ema": _ref_ema,
    "roc": _ref_roc,
    "atr": _ref_atr,
    "cci": _ref_cci,
    "willr": _ref_willr,
    "trix": _ref_trix,
    "sharpe": _ref_sharpe,
}

_METHOD_PARAMS = [
    ("ma", (5,)),
    ("ema", (12,)),
    ("roc", (5,)),
    ("atr", (14,)),
    ("cci", (20,)),
    ("willr", (14,)),
    ("trix", (9,)),
    ("sharpe", (20,)),
]


class TestPanelContextVsGroupBy:
    """PanelContext 方法与等价 pandas groupby 计算一致。"""

    @pytest.fixture
    def ctx(self, mock_panel_2symbol):
        panel = mock_panel_2symbol.sort_values(["symbol", "date"]).reset_index(
            drop=True
        )
        return PanelContext(panel, count=60, start_date=None)

    @pytest.mark.parametrize("func_name,args", _METHOD_PARAMS)
    def test_method_matches_groupby(self, ctx, mock_panel_2symbol, func_name, args):
        panel = mock_panel_2symbol.sort_values(["symbol", "date"]).reset_index(
            drop=True
        )

        ctx_result = getattr(ctx, func_name)(*args)
        if isinstance(ctx_result, tuple):
            ctx_result = ctx_result[0]

        parts = []
        for _, grp in panel.groupby("symbol"):
            parts.append(_REF_FUNCS[func_name](grp, *args))
        expected = np.concatenate(parts)

        min_len = min(len(ctx_result), len(expected))
        ctx_result, expected = ctx_result[-min_len:], expected[-min_len:]

        assert np.allclose(
            ctx_result, expected, atol=1e-8, rtol=1e-5, equal_nan=True
        ), f"{func_name}{args}: max_diff={np.nanmax(np.abs(ctx_result - expected)):.2e}"
