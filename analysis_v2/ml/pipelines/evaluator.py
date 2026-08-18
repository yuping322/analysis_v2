"""长短期回测评估器 — 对 ML 预测做分位数分割、固定 Top-N、排名加权回测。"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


class LongShortEvaluator:
    def evaluate(
        self,
        predictions: pd.DataFrame,
        top_pct: float = 0.3,
        bottom_pct: float = 0.3,
        method: Literal["quantile", "top_n", "rank_weighted"] = "quantile",
        top_n: int = 10,
    ) -> dict[str, Any]:
        if method not in ("quantile", "top_n", "rank_weighted"):
            raise ValueError(
                f"method must be 'quantile', 'top_n', or 'rank_weighted', "
                f"got '{method}'"
            )
        required = {"date", "symbol", "y_pred", "y_true"}
        missing = required - set(predictions.columns)
        if missing:
            raise ValueError(f"predictions missing required columns: {missing}")
        if predictions.empty:
            msg = "predictions cannot be empty"
            raise ValueError(msg)

        df = predictions.copy()
        result: dict[str, Any] = {
            "method": method,
            "n_dates": int(df["date"].nunique()),
            "n_records": len(df),
        }

        try:
            if method == "quantile":
                ls_daily = self._quantile_long_short(df, top_pct, bottom_pct)
                result["top_pct"] = top_pct
                result["bottom_pct"] = bottom_pct
            elif method == "top_n":
                ls_daily = self._topn_long_short(df, top_n)
                result["top_n"] = top_n
            else:
                ls_daily = self._rank_weighted_long_short(df)
        except Exception as e:
            logger.exception("LongShortEvaluator.evaluate failed")
            result["error"] = str(e)
            return result

        if ls_daily.empty or len(ls_daily) < 2:
            result["error"] = "insufficient long-short daily returns"
            return result

        result.update(self._compute_pnl_metrics(ls_daily))
        result["ic_mean"] = self._compute_daily_ic(df)
        return result

    @staticmethod
    def _quantile_long_short(
        df: pd.DataFrame,
        top_pct: float,
        bottom_pct: float,
    ) -> pd.Series:
        long_returns: list[float] = []
        short_returns: list[float] = []
        dates: list = []

        for date, group in df.groupby("date", sort=True):
            valid = group[["y_pred", "y_true"]].dropna()
            if len(valid) < 5:
                continue
            preds = valid["y_pred"]
            trues = valid["y_true"]
            top_threshold = preds.quantile(1 - top_pct)
            bottom_threshold = preds.quantile(bottom_pct)
            long_mask = preds >= top_threshold
            short_mask = preds <= bottom_threshold
            if long_mask.sum() == 0 or short_mask.sum() == 0:
                continue
            long_ret = float(trues[long_mask].mean())
            short_ret = float(trues[short_mask].mean())
            long_returns.append(long_ret)
            short_returns.append(short_ret)
            dates.append(date)

        if not dates:
            return pd.Series(dtype=float)
        return pd.Series(np.array(long_returns) - np.array(short_returns), index=dates)

    @staticmethod
    def _topn_long_short(
        df: pd.DataFrame,
        top_n: int,
    ) -> pd.Series:
        long_returns: list[float] = []
        short_returns: list[float] = []
        dates: list = []

        for date, group in df.groupby("date", sort=True):
            valid = group[["y_pred", "y_true"]].dropna()
            if len(valid) < 2 * top_n:
                continue
            sorted_df = valid.sort_values("y_pred", ascending=False)
            long_ret = sorted_df["y_true"].head(top_n).mean()
            short_ret = sorted_df["y_true"].tail(top_n).mean()
            long_returns.append(float(long_ret))
            short_returns.append(float(short_ret))
            dates.append(date)

        if not dates:
            return pd.Series(dtype=float)
        return pd.Series(np.array(long_returns) - np.array(short_returns), index=dates)

    @staticmethod
    def _rank_weighted_long_short(
        df: pd.DataFrame,
    ) -> pd.Series:
        ls_list: list[float] = []
        dates: list = []

        for date, group in df.groupby("date", sort=True):
            valid = group[["y_pred", "y_true"]].dropna()
            if len(valid) < 5:
                continue
            ranks = valid["y_pred"].rank(pct=True)
            weights = (ranks - 0.5) * 2
            weighted = (valid["y_true"] * weights).sum() / weights.abs().sum()
            ls_list.append(float(weighted))
            dates.append(date)

        if not dates:
            return pd.Series(dtype=float)
        return pd.Series(ls_list, index=dates)

    @staticmethod
    def _compute_pnl_metrics(ls_daily: pd.Series) -> dict[str, float]:
        valid = ls_daily.dropna()
        if len(valid) == 0:
            return {
                "total_return": 0.0,
                "annual_return": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "volatility": 0.0,
                "win_rate": 0.0,
                "n_long_short_days": 0,
            }
        cum = (1 + valid).cumprod()
        total_return = float(cum.iloc[-1] - 1)
        n_years = len(valid) / 252.0
        annual_return = (
            float((1 + total_return) ** (1 / n_years) - 1) if n_years > 0 else 0.0
        )
        std = float(valid.std())
        sharpe = float(valid.mean() / std * np.sqrt(252)) if std > 1e-15 else 0.0
        peak = cum.cummax()
        drawdown = (cum - peak) / peak
        max_dd = float(drawdown.min())
        win_rate = float((valid > 0).mean())
        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "volatility": std,
            "win_rate": win_rate,
            "n_long_short_days": len(valid),
        }

    @staticmethod
    def _compute_daily_ic(df: pd.DataFrame) -> float:
        ic_values: list[float] = []
        for _, group in df.groupby("date"):
            valid = group[["y_pred", "y_true"]].dropna()
            if len(valid) < 5:
                continue
            try:
                corr, _ = spearmanr(valid["y_pred"], valid["y_true"])
                if not np.isnan(corr):
                    ic_values.append(float(corr))
            except Exception:
                continue
        return float(np.mean(ic_values)) if ic_values else 0.0
