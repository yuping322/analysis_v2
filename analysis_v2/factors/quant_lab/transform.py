"""Quant Lab: cross-sectional standardization and winsorization — wide panel."""

from __future__ import annotations

import pandas as pd


def standardize(factor: pd.DataFrame) -> pd.DataFrame:
    return factor.sub(factor.mean(axis=1), axis=0).div(
        factor.std(axis=1).replace(0, None), axis=0
    )


def winsorize(factor: pd.DataFrame, q: float = 0.01) -> pd.DataFrame:
    lower = factor.quantile(q, axis=1)
    upper = factor.quantile(1 - q, axis=1)
    return factor.clip(lower=lower, upper=upper, axis=0)


def process_factor(factor: pd.DataFrame) -> pd.DataFrame:
    return winsorize(standardize(factor))
