"""Size 衍生因子：cube_of_size, non_linear_size

从流通市值出发，先做 ln → zscore，再计算两个衍生量：
- cube_of_size: OLS(z^3 | z + intercept) 的残差（正交化）
- non_linear_size: z^3 - 0.5 * z（Barra 原始公式）

这两个因子需要全市场截面同时计算，所以覆盖 compute_batch。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _ols_residual(z: np.ndarray) -> np.ndarray:
    """z^3 ~ z + intercept 的 OLS 残差（正交化后）。"""
    z3 = z**3
    z_design = np.column_stack([np.ones_like(z), z])
    beta, _, _, _ = np.linalg.lstsq(z_design, z3, rcond=None)
    return z3 - z_design @ beta


def _compute_panel(
    symbols: list[str], start_date: str | None, end_date: str, data_source, col: str
) -> pd.DataFrame:
    """跨日期面板计算，col ∈ {"cube_of_size", "non_linear_size"}。"""
    if start_date:
        dates = pd.bdate_range(start_date, end_date)
    else:
        dates = [pd.Timestamp(end_date)]

    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for dt in dates:
        date_str = str(dt.date())
        mc_values: dict[str, float] = {}
        for symbol in symbols:
            try:
                val = data_source.get_valuation(symbol, end_date=date_str)
                if val is not None and not val.empty:
                    row = val.iloc[-1]
                    mc = row.get("market_cap") or row.get("circulating_market_cap")
                    if mc is not None and mc > 0:
                        mc_values[symbol] = float(mc)
            except Exception:
                continue
        if len(mc_values) < 5:
            continue

        sym_list = list(mc_values.keys())
        ln_mc = np.log(np.array([mc_values[s] for s in sym_list]))
        z = (ln_mc - ln_mc.mean()) / (ln_mc.std() + 1e-12)

        if col == "cube_of_size":
            values = _ols_residual(z)
        else:
            values = z**3 - 0.5 * z

        rows[dt] = {s: float(values[i]) for i, s in enumerate(sym_list)}

    if not rows:
        return pd.DataFrame()
    panel = pd.DataFrame(rows).T
    panel.index.name = "date"
    return panel.reindex(columns=symbols)


@FactorRegistry.register(
    "cube_of_size_barra", category="barra", aliases=["cube_of_size_barra"]
)
class CubeOfSizeBarraFactor(FactorBase):
    name = "cube_of_size_barra"
    category = "barra"
    phase = 1
    cross_sectional = True
    description = "OLS(z^3 ~ z) residual of ln(market_cap), z=zscore(ln(mcap))"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return _compute_panel(
            symbols,
            start_date,
            end_date or start_date or str(pd.Timestamp.now().date()),
            self.data_source,
            "cube_of_size_barra",
        )


@FactorRegistry.register(
    "non_linear_size_cs", category="barra", aliases=["non_linear_size_cs"]
)
class NonLinearSizeCSFactor(FactorBase):
    name = "non_linear_size_cs"
    category = "barra"
    phase = 1
    cross_sectional = True
    description = "z^3 - 0.5*z, where z=zscore(ln(market_cap)) (Barra formula)"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return _compute_panel(
            symbols,
            start_date,
            end_date or start_date or str(pd.Timestamp.now().date()),
            self.data_source,
            "non_linear_size_cs",
        )
