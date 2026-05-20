"""``compute_batch_factors`` 等价性冒烟：向量回落 + Factor.evaluate + 直通列收口。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.batch_engine import compute_batch_factors
from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups
from analysis_v2.factor_batch.engine_group_specs import ENGINE_GROUP_SPECS
from analysis_v2.factors import FactorRegistry


def _two_symbol_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for symbol in ["000001.sz", "000002.sz"]:
        for i, date in enumerate(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        ):
            base = 10.0 if symbol == "000001.sz" else 20.0
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": base + i,
                    "high": base + i + 0.5,
                    "low": base + i - 0.5,
                    "close": base + i + 0.2,
                    "volume": float(1000 + i * 100),
                    "amount": float(10000 + i * 1000),
                }
            )
    df = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_ema_5_registry_matches_engine_spec_alias() -> None:
    """``ema_5`` 的规范名必须与 ``ENGINE_GROUP_SPECS`` / 向量组一致。"""
    assert FactorRegistry.get("ema_5").name == "ema_5"


def test_compute_batch_no_spurious_canonical_resolve() -> None:
    """请求 ``ema_5`` 时不得把无关规范名并入 eval 分组（历史 ``a_ema_5`` 污染）。"""
    daily = _two_symbol_panel()
    out, errs = compute_batch_factors(daily, ["ma_5", "ema_5", "ema_12"])
    assert not errs
    assert out["ma_5"].notna().any()
    assert out["ema_5"].notna().any()
    assert out["ema_12"].notna().any()


def test_panel_passthrough_ohlcv_columns() -> None:
    """无 Factor 注册名的原生行情列从输入面板直通。"""
    daily = _two_symbol_panel()
    out, errs = compute_batch_factors(daily, ["close", "volume"])
    assert not errs
    np.testing.assert_array_almost_equal(out["close"].to_numpy(), daily["close"])
    np.testing.assert_array_almost_equal(out["volume"].to_numpy(), daily["volume"])


@pytest.mark.parametrize("gid", sorted({g for g, _, _ in ENGINE_GROUP_SPECS}))
def test_vector_engine_groups_discoverable(gid: str) -> None:
    """硬编码 VECTOR 组的 ``gid`` 与 ``batch_vector_engine`` 挂载一致。"""
    assert gid in get_engine_batch_groups()
