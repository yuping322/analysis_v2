"""Shared synthetic-data builders for T4 ``PortfolioBuilder`` tests.

Not a test module itself (no ``test_`` prefix) — pytest won't collect it.
The sandbox has no real historical data (T4 task doc §5 判据 3), so every
test here works off synthetic ``RiskModel``s constructed directly rather
than through the full T6 pipeline (``factors/risk_model/pipeline.py``),
which needs a multi-day returns history to estimate. Directly constructing
``RiskModel(exposures=..., factor_cov=..., specific_risk=...)`` is the
supported, validated contract (``model.py::validate_risk_model``) — there is
nothing pipeline-specific about consuming one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_lab.risk_model.model import RiskModel


def make_symbols(n: int) -> list[str]:
    return [f"S{i:05d}" for i in range(n)]


def make_industry(symbols: list[str], n_industries: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    codes = [f"IND{i}" for i in range(n_industries)]
    return pd.Series(rng.choice(codes, size=len(symbols)), index=symbols)


def make_risk_model(
    symbols: list[str],
    industry: pd.Series,
    n_style: int = 10,
    seed: int = 0,
    specific_risk_range: tuple[float, float] = (0.01, 0.03),
) -> RiskModel:
    """A RiskModel whose exposures follow the T6 production naming
    convention (style columns unprefixed, industry dummies ``ind_<code>``,
    country factor named ``country``) so ``translate.split_factor_groups``
    classifies them the same way a real pipeline output would."""
    rng = np.random.default_rng(seed)
    n = len(symbols)
    style_cols = [f"style_{i}" for i in range(n_style)]
    B_style = pd.DataFrame(
        rng.normal(size=(n, n_style)), index=symbols, columns=style_cols
    )
    ind_dummies = pd.get_dummies(industry.reindex(symbols), prefix="ind", dtype=float)
    country = pd.Series(1.0, index=symbols, name="country")
    B = pd.concat([B_style, ind_dummies, country], axis=1)

    factor_names = list(B.columns)
    k = len(factor_names)
    A = rng.normal(scale=0.02, size=(k, k))
    Sigma_f = pd.DataFrame(
        A @ A.T + np.eye(k) * 1e-5, index=factor_names, columns=factor_names
    )
    specific_risk = pd.Series(rng.uniform(*specific_risk_range, size=n), index=symbols)
    return RiskModel(
        date=pd.Timestamp("2026-01-01"),
        exposures=B,
        factor_cov=Sigma_f,
        specific_risk=specific_risk,
    )


def make_identity_risk_model(symbols: list[str], covariance: np.ndarray) -> RiskModel:
    """A degenerate RiskModel with ``B = I`` and ``Sigma_f = covariance``,
    ``specific_risk = 0`` — makes the factor-structure risk expansion
    ``quad_form(B.T@x, Sigma_f) + sum_squares(sqrt(Delta)*x)`` collapse
    exactly to the dense ``quad_form(x, covariance)`` (Delta=0 contributes
    nothing), which is what the T2 legacy optimizer computed directly. Used
    only by the regression-parity test against
    ``portfolio_lab/tests/fixtures/legacy_qp_optimizer.py``.
    """
    n = len(symbols)
    B = pd.DataFrame(np.eye(n), index=symbols, columns=symbols)
    Sigma_f = pd.DataFrame(covariance, index=symbols, columns=symbols)
    specific_risk = pd.Series(0.0, index=symbols)
    return RiskModel(
        date=pd.Timestamp("2026-01-01"),
        exposures=B,
        factor_cov=Sigma_f,
        specific_risk=specific_risk,
    )
