"""
基本面信号
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SignalBase


class PEGSignal(SignalBase):
    name = "peg_signal"
    signal_type = "fundamental"
    description = "PEG估值信号"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            fin_df = self.data_source.get_finance_indicators(symbol, end_date=end_date)
            if fin_df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            if "peg" in fin_df.columns and fin_df["peg"].notna().any():
                peg_vals = fin_df["peg"]
                combined = fin_df
            else:
                val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                if (
                    val_df.empty
                    or "pe_ttm" not in val_df.columns
                    or "inc_net_profit_yoy" not in fin_df.columns
                ):
                    return pd.DataFrame(
                        columns=["date", "type", "direction", "strength", "metadata"]
                    )
                combined = fin_df[["inc_net_profit_yoy"]].join(
                    val_df[["pe_ttm"]], how="inner"
                )
                if combined.empty:
                    return pd.DataFrame(
                        columns=["date", "type", "direction", "strength", "metadata"]
                    )
                growth = combined["inc_net_profit_yoy"].abs() / 100.0
                combined["peg"] = np.where(
                    growth != 0, combined["pe_ttm"] / growth, np.nan
                )
                peg_vals = combined["peg"]

            signals = []
            for i in range(len(combined)):
                date = (
                    combined.index[i]
                    if "date" not in combined.columns
                    else combined["date"].iloc[i]
                )
                peg = peg_vals.iloc[i]
                if pd.isna(peg):
                    continue

                if peg < 0.5:
                    direction = "buy"
                elif peg > 2:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "peg_signal",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {"peg": float(peg)},
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class PERatioSignal(SignalBase):
    name = "pe_percentile"
    signal_type = "fundamental"
    description = "PE百分位信号"

    def __init__(self, lookback=250, buy_pct=20, sell_pct=80, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback
        self.buy_pct = buy_pct
        self.sell_pct = sell_pct

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_valuation(symbol, end_date=end_date)
            if df.empty or "pe_ttm" not in df.columns:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            pe = df["pe_ttm"]
            signals = []
            for i in range(len(df)):
                date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
                start = max(0, i - self.lookback + 1)
                window = pe.iloc[start : i + 1].dropna()
                if len(window) < 20:
                    continue
                current = pe.iloc[i]
                if pd.isna(current):
                    continue
                pct = (window <= current).sum() / len(window) * 100

                if pct <= self.buy_pct:
                    direction = "buy"
                elif pct >= self.sell_pct:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "pe_percentile",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "pe": float(current),
                            "percentile": float(pct),
                            "lookback": self.lookback,
                            "buy_pct": self.buy_pct,
                            "sell_pct": self.sell_pct,
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class PBRatioSignal(SignalBase):
    name = "pb_percentile"
    signal_type = "fundamental"
    description = "PB百分位信号"

    def __init__(self, lookback=250, buy_pct=20, sell_pct=80, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback
        self.buy_pct = buy_pct
        self.sell_pct = sell_pct

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_valuation(symbol, end_date=end_date)
            if df.empty or "pb_ttm" not in df.columns:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            pb = df["pb_ttm"]
            signals = []
            for i in range(len(df)):
                date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
                start = max(0, i - self.lookback + 1)
                window = pb.iloc[start : i + 1].dropna()
                if len(window) < 20:
                    continue
                current = pb.iloc[i]
                if pd.isna(current):
                    continue
                pct = (window <= current).sum() / len(window) * 100

                if pct <= self.buy_pct:
                    direction = "buy"
                elif pct >= self.sell_pct:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "pb_percentile",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "pb": float(current),
                            "percentile": float(pct),
                            "lookback": self.lookback,
                            "buy_pct": self.buy_pct,
                            "sell_pct": self.sell_pct,
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class ROEExtremeSignal(SignalBase):
    name = "roe_signal"
    signal_type = "fundamental"
    description = "ROE极端值信号"

    def __init__(self, buy_threshold=0.20, sell_threshold=0.05, data_source=None):
        super().__init__(data_source)
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_finance_indicators(symbol, end_date=end_date)
            if df.empty or "roe_pct" not in df.columns:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for i in range(len(df)):
                date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
                roe = df["roe_pct"].iloc[i]
                if pd.isna(roe):
                    continue
                roe_dec = roe / 100.0

                if roe_dec > self.buy_threshold:
                    direction = "buy"
                elif roe_dec < self.sell_threshold:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "roe_signal",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "roe_pct": float(roe),
                            "roe_dec": float(roe_dec),
                            "buy_threshold": self.buy_threshold,
                            "sell_threshold": self.sell_threshold,
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class EarningsSurpriseSignal(SignalBase):
    name = "earnings_surprise"
    signal_type = "fundamental"
    description = "盈利惊喜信号"

    def __init__(self, surprise_mult=0.2, data_source=None):
        super().__init__(data_source)
        self.surprise_mult = surprise_mult

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            actual_df = self.data_source.get_finance_indicators(
                symbol, end_date=end_date
            )
            forecast_df = self.data_source.get_analyst_forecast(
                symbol, end_date=end_date
            )

            if actual_df.empty or forecast_df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            if "eps" not in actual_df.columns or "eps_avg" not in forecast_df.columns:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            combined = actual_df[["eps"]].join(forecast_df[["eps_avg"]], how="inner")
            if combined.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for i in range(len(combined)):
                date = (
                    combined.index[i]
                    if "date" not in combined.columns
                    else combined["date"].iloc[i]
                )
                actual = combined["eps"].iloc[i]
                forecast = combined["eps_avg"].iloc[i]
                if pd.isna(actual) or pd.isna(forecast) or forecast == 0:
                    continue

                surprise = (actual - forecast) / abs(forecast)
                if surprise > self.surprise_mult:
                    direction = "buy"
                elif surprise < -self.surprise_mult:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "earnings_surprise",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "actual_eps": float(actual),
                            "forecast_eps": float(forecast),
                            "surprise": float(surprise),
                            "surprise_mult": self.surprise_mult,
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class CashFlowQualitySignal(SignalBase):
    name = "cf_quality"
    signal_type = "fundamental"
    description = "现金流质量信号"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            cf_df = self.data_source.get_financial(
                symbol, "cashflow", "q", None, end_date
            )
            inc_df = self.data_source.get_financial(
                symbol, "income", "q", None, end_date
            )

            if cf_df.empty or inc_df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            if (
                "net_operate_cash_flow" not in cf_df.columns
                or "net_profit" not in inc_df.columns
            ):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            combined = cf_df[["net_operate_cash_flow"]].join(
                inc_df[["net_profit"]], how="inner"
            )
            if combined.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for i in range(len(combined)):
                date = (
                    combined.index[i]
                    if "date" not in combined.columns
                    else combined["date"].iloc[i]
                )
                ocf = combined["net_operate_cash_flow"].iloc[i]
                net_profit = combined["net_profit"].iloc[i]
                if pd.isna(ocf) or pd.isna(net_profit) or net_profit == 0:
                    continue

                ratio = ocf / net_profit
                if ratio > 1:
                    direction = "buy"
                elif ratio < 0:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "cf_quality",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "ocf": float(ocf),
                            "net_profit": float(net_profit),
                            "ratio": float(ratio),
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class FinancialHealthSignal(SignalBase):
    name = "fin_health"
    signal_type = "fundamental"
    description = "财务健康(Altman Z-score)信号"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            bal_df = self.data_source.get_financial(
                symbol, "balance", "q", None, end_date
            )
            inc_df = self.data_source.get_financial(
                symbol, "income", "q", None, end_date
            )

            if bal_df.empty or inc_df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            required_bal = [
                "total_assets",
                "total_liabilities",
                "current_assets",
                "current_liabilities",
                "retained_earnings",
            ]
            required_inc = ["EBIT", "revenue"]

            for col in required_bal:
                if col not in bal_df.columns:
                    return pd.DataFrame(
                        columns=["date", "type", "direction", "strength", "metadata"]
                    )
            for col in required_inc:
                if col not in inc_df.columns:
                    return pd.DataFrame(
                        columns=["date", "type", "direction", "strength", "metadata"]
                    )

            combined = bal_df[required_bal].join(inc_df[required_inc], how="inner")

            val_df = self.data_source.get_valuation(symbol, end_date=end_date)
            if not val_df.empty and "market_cap" in val_df.columns:
                combined = combined.join(val_df[["market_cap"]], how="left")

            if combined.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for i in range(len(combined)):
                date = (
                    combined.index[i]
                    if "date" not in combined.columns
                    else combined["date"].iloc[i]
                )
                ta = combined["total_assets"].iloc[i]
                tl = combined["total_liabilities"].iloc[i]
                ca = combined["current_assets"].iloc[i]
                cl = combined["current_liabilities"].iloc[i]
                re = combined["retained_earnings"].iloc[i]
                ebit = combined["EBIT"].iloc[i]
                rev = combined["revenue"].iloc[i]

                if pd.isna(ta) or ta == 0:
                    continue

                wc = ca - cl
                x1 = wc / ta
                x2 = re / ta
                x3 = ebit / ta

                mc = (
                    combined["market_cap"].iloc[i]
                    if "market_cap" in combined.columns
                    and not pd.isna(combined["market_cap"].iloc[i])
                    else 0
                )
                x4 = mc / tl if tl != 0 else 0
                x5 = rev / ta

                z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5

                if z > 3:
                    direction = "buy"
                elif z < 1.8:
                    direction = "sell"
                else:
                    direction = "hold"

                signals.append(
                    {
                        "date": date,
                        "type": "fin_health",
                        "direction": direction,
                        "strength": 1.0,
                        "metadata": {
                            "z_score": float(z),
                            "x1": float(x1),
                            "x2": float(x2),
                            "x3": float(x3),
                            "x4": float(x4),
                            "x5": float(x5),
                        },
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


__all__ = [
    "CashFlowQualitySignal",
    "EarningsSurpriseSignal",
    "FinancialHealthSignal",
    "PBRatioSignal",
    "PEGSignal",
    "PERatioSignal",
    "ROEExtremeSignal",
]
