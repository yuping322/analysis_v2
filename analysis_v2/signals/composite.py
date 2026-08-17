from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..indicators import ema, ma, rsi, volatility
from .base import SignalBase

logger = logging.getLogger(__name__)


def _aggregate_signals(
    signal_pairs: list[tuple[SignalBase, str]],
    symbol: str,
    end_date: str | None,
    logger_prefix: str,
) -> pd.DataFrame | None:
    """Run sub-signals, concat non-empty results; log + skip on failure.

    Returns the combined ``DataFrame`` (with a ``sig_name`` column tagging each
    row's source), or ``None`` if every sub-signal was empty/failed. Per-signal
    exceptions are logged at WARNING level (never silently swallowed).
    """
    all_results = []
    for sig, name in signal_pairs:
        try:
            df = sig.detect(symbol, end_date)
            if not df.empty:
                df["sig_name"] = name
                all_results.append(df)
        except Exception as exc:
            logger.warning(
                "%s sub-signal %s failed for %s: %s",
                logger_prefix,
                name,
                symbol,
                exc,
            )
            continue
    if not all_results:
        return None
    combined = pd.concat(all_results, ignore_index=True)
    if combined.empty or "date" not in combined.columns:
        return None
    combined["date"] = pd.to_datetime(combined["date"])
    return combined


class MultiSignalConfirmSignal(SignalBase):
    name = "multi_confirm"
    signal_type = "composite"
    description = "多信号确认信号"

    def __init__(
        self,
        signal_list: list[tuple[SignalBase, str]] | None = None,
        min_agree: int = 2,
        data_source=None,
    ):
        super().__init__(data_source)
        self.signal_list = signal_list or []
        self.min_agree = min_agree

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        if not self.signal_list:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        combined = _aggregate_signals(
            self.signal_list, symbol, end_date, "MultiSignalConfirmSignal"
        )
        if combined is None:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        signals = []
        for date_val, group in combined.groupby("date"):
            direction_counts = group["direction"].value_counts()
            buy_count = direction_counts.get("buy", 0)
            sell_count = direction_counts.get("sell", 0)
            total = len(group)
            if buy_count >= self.min_agree:
                signals.append(
                    {
                        "date": date_val,
                        "type": "multi_confirm_buy",
                        "direction": "buy",
                        "strength": buy_count / total,
                        "metadata": {"agree_count": buy_count, "total_signals": total},
                    }
                )
            elif sell_count >= self.min_agree:
                signals.append(
                    {
                        "date": date_val,
                        "type": "multi_confirm_sell",
                        "direction": "sell",
                        "strength": sell_count / total,
                        "metadata": {"agree_count": sell_count, "total_signals": total},
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class FactorScoreSignal(SignalBase):
    name = "factor_score"
    signal_type = "composite"
    description = "因子打分信号"

    def __init__(
        self,
        factor_names: list[str] | None = None,
        weights: dict[str, float] | None = None,
        zscore_lookback: int = 252,
        data_source=None,
    ):
        super().__init__(data_source)
        self.factor_names = factor_names or []
        self.weights = weights or {}
        self.zscore_lookback = zscore_lookback

    def _compute_factors(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        factors = {}
        close = df["close"]
        volume = (
            df["volume"]
            if "volume" in df.columns
            else pd.Series(np.nan, index=close.index)
        )
        factors["ma_ratio"] = close / ma(close, 20)
        factors["ema_ratio"] = close / ema(close, 20)
        try:
            factors["rsi_value"] = rsi(close, 14)
        except Exception:
            factors["rsi_value"] = pd.Series(50.0, index=close.index)
        factors["volume_ratio"] = volume / ma(volume, 20)
        factors["volatility_value"] = volatility(close, 20)
        factors["momentum"] = close.pct_change(20)
        return factors

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            from ..factors.api.core import FactorAPI

            api = FactorAPI(self.data_source)
            factors = {}
            for name in self.factor_names:
                try:
                    f = api.get_factor(symbol, name, end_date=end_date)
                    if f is not None and not f.empty:
                        factors[name] = f
                except Exception:
                    continue
            if not factors:
                df = self.data_source.get_stock_daily(
                    symbol, end_date=end_date, count=self.zscore_lookback + 20
                )
                if df.empty:
                    return pd.DataFrame(
                        columns=["date", "type", "direction", "strength", "metadata"]
                    )
                factors = self._compute_factors(df)
        except ImportError:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.zscore_lookback + 20
            )
            if df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            factors = self._compute_factors(df)
        if not factors:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        factor_names = self.factor_names or list(factors.keys())
        if not factor_names:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        weights = self.weights or {
            name: 1.0 / len(factor_names) for name in factor_names
        }
        total_score = None
        date_index = None
        for name in factor_names:
            if name not in factors:
                continue
            f = factors[name]
            if isinstance(f, pd.DataFrame):
                if "value" in f.columns:
                    f = f["value"]
                elif "score" in f.columns:
                    f = f["score"]
                else:
                    f = f.iloc[:, 0]
            if date_index is None:
                date_index = f.index if hasattr(f, "index") else None
            f_mean = f.rolling(self.zscore_lookback).mean()
            f_std = f.rolling(self.zscore_lookback).std()
            f_z = (f - f_mean) / f_std
            w = weights.get(name, 1.0 / len(factor_names))
            if total_score is None:
                total_score = f_z * w
            else:
                total_score = total_score.add(f_z * w, fill_value=0)
        if total_score is None or total_score.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        signals = []
        for i in range(len(total_score)):
            score = total_score.iloc[i]
            if pd.isna(score):
                continue
            d = total_score.index[i] if hasattr(total_score, "index") else i
            if score > 1.0:
                signals.append(
                    {
                        "date": d,
                        "type": "factor_score_buy",
                        "direction": "buy",
                        "strength": min((score - 1.0) / 2.0, 1.0),
                        "metadata": {"total_score": score, "factors": factor_names},
                    }
                )
            elif score < -1.0:
                signals.append(
                    {
                        "date": d,
                        "type": "factor_score_sell",
                        "direction": "sell",
                        "strength": min(abs(score + 1.0) / 2.0, 1.0),
                        "metadata": {"total_score": score, "factors": factor_names},
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class RegimeConditionalSignal(SignalBase):
    name = "regime_cond"
    signal_type = "composite"
    description = "市场状态条件信号"

    def __init__(
        self,
        up_signal: SignalBase | None = None,
        down_signal: SignalBase | None = None,
        regime_window: int = 60,
        data_source=None,
    ):
        super().__init__(data_source)
        self.up_signal = up_signal
        self.down_signal = down_signal
        self.regime_window = regime_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.regime_window + 200
        )
        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        close = df["close"]
        ma200 = ma(close, 200)
        if ma200.empty or pd.isna(ma200.iloc[-1]):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        is_bull = close.iloc[-1] > ma200.iloc[-1]
        if is_bull and self.up_signal is not None:
            result = self.up_signal.detect(symbol, end_date)
            if not result.empty:
                result["metadata"] = result["metadata"].apply(
                    lambda m: (
                        {**m, "regime": "bull"}
                        if isinstance(m, dict)
                        else {"regime": "bull"}
                    )
                )
            return result
        if not is_bull and self.down_signal is not None:
            result = self.down_signal.detect(symbol, end_date)
            if not result.empty:
                result["metadata"] = result["metadata"].apply(
                    lambda m: (
                        {**m, "regime": "bear"}
                        if isinstance(m, dict)
                        else {"regime": "bear"}
                    )
                )
            return result
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


class RiskBudgetSignal(SignalBase):
    name = "risk_budget"
    signal_type = "composite"
    description = "风险预算信号"

    def __init__(self, target_vol: float = 0.15, lookback: int = 20, data_source=None):
        super().__init__(data_source)
        self.target_vol = target_vol
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + 10
        )
        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        close = df["close"]
        ret = close.pct_change().dropna()
        if len(ret) < self.lookback:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        recent_ret = ret.tail(self.lookback)
        daily_vol = recent_ret.std()
        annualized_vol = daily_vol * np.sqrt(252)
        if annualized_vol == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        risk_budget = self.target_vol / annualized_vol
        strength = abs(risk_budget - 1.0)
        strength = min(strength, 1.0)
        if risk_budget < 0.5:
            return pd.DataFrame(
                [
                    {
                        "date": df.index[-1]
                        if "date" not in df.columns
                        else df["date"].iloc[-1],
                        "type": "risk_reduce",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "risk_budget": risk_budget,
                            "annualized_vol": annualized_vol,
                            "target_vol": self.target_vol,
                        },
                    }
                ]
            )
        if risk_budget > 1.5:
            return pd.DataFrame(
                [
                    {
                        "date": df.index[-1]
                        if "date" not in df.columns
                        else df["date"].iloc[-1],
                        "type": "risk_add",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "risk_budget": risk_budget,
                            "annualized_vol": annualized_vol,
                            "target_vol": self.target_vol,
                        },
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


class EnsembleSignal(SignalBase):
    name = "ensemble"
    signal_type = "composite"
    description = "集成信号"

    def __init__(
        self,
        signals: list[tuple[SignalBase, str]] | None = None,
        method: str = "vote",
        weights: dict[str, float] | None = None,
        data_source=None,
    ):
        super().__init__(data_source)
        self.signals = signals or []
        self.method = method
        self.weights = weights or {}

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        if not self.signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        combined = _aggregate_signals(self.signals, symbol, end_date, "EnsembleSignal")
        if combined is None:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        signals = []
        for date_val, group in combined.groupby("date"):
            direction_counts = group["direction"].value_counts()
            buy_count = direction_counts.get("buy", 0)
            sell_count = direction_counts.get("sell", 0)
            total = len(group)
            if self.method == "weighted":
                total_weight = 0.0
                weighted_buy = 0.0
                weighted_sell = 0.0
                for _, row in group.iterrows():
                    w = self.weights.get(row["sig_name"], 1.0)
                    total_weight += w
                    if row["direction"] == "buy":
                        weighted_buy += w
                    elif row["direction"] == "sell":
                        weighted_sell += w
                if total_weight == 0:
                    continue
                if weighted_buy > weighted_sell:
                    signals.append(
                        {
                            "date": date_val,
                            "type": "ensemble_buy",
                            "direction": "buy",
                            "strength": weighted_buy / total_weight,
                            "metadata": {
                                "method": "weighted",
                                "buy_weight": weighted_buy,
                                "sell_weight": weighted_sell,
                            },
                        }
                    )
                elif weighted_sell > weighted_buy:
                    signals.append(
                        {
                            "date": date_val,
                            "type": "ensemble_sell",
                            "direction": "sell",
                            "strength": weighted_sell / total_weight,
                            "metadata": {
                                "method": "weighted",
                                "buy_weight": weighted_buy,
                                "sell_weight": weighted_sell,
                            },
                        }
                    )
            elif buy_count > sell_count:
                signals.append(
                    {
                        "date": date_val,
                        "type": "ensemble_buy",
                        "direction": "buy",
                        "strength": buy_count / total,
                        "metadata": {
                            "method": "vote",
                            "buy": int(buy_count),
                            "sell": int(sell_count),
                        },
                    }
                )
            elif sell_count > buy_count:
                signals.append(
                    {
                        "date": date_val,
                        "type": "ensemble_sell",
                        "direction": "sell",
                        "strength": sell_count / total,
                        "metadata": {
                            "method": "vote",
                            "buy": int(buy_count),
                            "sell": int(sell_count),
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


__all__ = [
    "EnsembleSignal",
    "FactorScoreSignal",
    "MultiSignalConfirmSignal",
    "RegimeConditionalSignal",
    "RiskBudgetSignal",
]
