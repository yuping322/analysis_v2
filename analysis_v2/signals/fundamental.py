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


class PerformanceForecastSurpriseSignal(SignalBase):
    name = "performance_forecast_surprise"
    signal_type = "fundamental"
    description = "业绩预告超预期信号"

    def __init__(self, threshold=0.5, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_performance_forecast(symbol)
            if df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            latest = df.iloc[-1]
            date = (
                latest.get("publish_date", latest.get("end_date"))
                if "publish_date" in df.columns or "end_date" in df.columns
                else df.index[-1]
            )
            yoy = latest.get("net_profit_yoy", None)
            if yoy is None or pd.isna(yoy):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            ftype = str(latest.get("forecast_type", ""))

            if "预增" in ftype and yoy > self.threshold:
                direction = "buy"
            elif "预减" in ftype and yoy < -self.threshold:
                direction = "sell"
            else:
                direction = "hold"

            strength = min(abs(yoy) / 1.0, 1.0)
            signals = [
                {
                    "date": date,
                    "type": "performance_forecast_surprise",
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "net_profit_yoy": float(yoy),
                        "forecast_type": ftype,
                        "end_date": str(latest.get("end_date", "")),
                    },
                }
            ]
            return pd.DataFrame(signals)
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class AnalystUpgradeClusterSignal(SignalBase):
    name = "analyst_upgrade_cluster"
    signal_type = "fundamental"
    description = "分析师评级上调集群信号"

    def __init__(self, window=30, min_upgrades=3, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.min_upgrades = min_upgrades

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
            if df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            if "publish_date" in df.columns:
                date_col = "publish_date"
            elif "date" in df.columns:
                date_col = "date"
            else:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            df_filtered = df.copy()
            df_filtered[date_col] = pd.to_datetime(df_filtered[date_col])
            if end_date is not None:
                cutoff = pd.Timestamp(end_date) - pd.Timedelta(days=self.window)
                df_filtered = df_filtered[df_filtered[date_col] >= cutoff]
            else:
                latest_date = df_filtered[date_col].max()
                cutoff = latest_date - pd.Timedelta(days=self.window)
                df_filtered = df_filtered[df_filtered[date_col] >= cutoff]

            if df_filtered.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            if "rating_change" in df.columns:
                numeric_rc = pd.to_numeric(
                    df_filtered["rating_change"], errors="coerce"
                )
                upgrade_mask = numeric_rc.notna() & (numeric_rc > 0)
            else:
                upgrade_mask = pd.Series(False, index=df_filtered.index)

            upgrade_count = int(upgrade_mask.sum())
            latest_date_str = str(df_filtered[date_col].max().date())

            if upgrade_count >= self.min_upgrades:
                direction = "buy"
            else:
                direction = "hold"

            strength = min(upgrade_count / 10.0, 1.0)
            signals = [
                {
                    "date": latest_date_str,
                    "type": "analyst_upgrade_cluster",
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "upgrade_count": upgrade_count,
                        "window": self.window,
                        "latest_date": latest_date_str,
                    },
                }
            ]
            return pd.DataFrame(signals)
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class AuditOpinionWarningSignal(SignalBase):
    name = "audit_opinion_warning"
    signal_type = "fundamental"
    description = "审计意见非标警告信号"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_audit_opinion(symbol)
            if df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for i in range(len(df)):
                date = (
                    df.index[i]
                    if "date" not in df.columns
                    else df["date"].iloc[i]
                )
                opinion = (
                    str(df["opinion_type"].iloc[i])
                    if "opinion_type" in df.columns
                    else ""
                )
                auditor = (
                    str(df["auditor"].iloc[i])
                    if "auditor" in df.columns
                    else ""
                )

                if "无法表示意见" in opinion:
                    strength = 1.0
                elif "否定意见" in opinion:
                    strength = 0.9
                elif "保留意见" in opinion:
                    strength = 0.7
                elif "带强调事项段" in opinion:
                    strength = 0.5
                else:
                    continue

                signals.append(
                    {
                        "date": date,
                        "type": "audit_opinion_warning",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "opinion_type": opinion,
                            "report_date": str(date),
                            "auditor": auditor,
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
    "AnalystUpgradeClusterSignal",
    "AuditOpinionWarningSignal",
    "CashFlowQualitySignal",
    "EarningsSurpriseSignal",
    "FinancialHealthSignal",
    "PBRatioSignal",
    "PEGSignal",
    "PERatioSignal",
    "PerformanceForecastSurpriseSignal",
    "ROEExtremeSignal",
    "RevenueCompositionChangeSignal",
]


_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class RevenueCompositionChangeSignal(SignalBase):
    name = "revenue_composition_change"
    signal_type = "fundamental"
    description = "收入构成突变信号"
    timeframe = "daily"

    def __init__(self, threshold_pct: float = 0.1, window: int = 4, data_source=None):
        super().__init__(data_source)
        self.threshold_pct = threshold_pct
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_revenue_composition(symbol)
            if df.empty:
                return _EMPTY

            rev_col = (
                "segment_revenue"
                if "segment_revenue" in df.columns
                else "revenue" if "revenue" in df.columns else None
            )
            if (
                rev_col is None
                or "segment_name" not in df.columns
                or "date" not in df.columns
                or "total_revenue" not in df.columns
            ):
                return _EMPTY

            df = df.copy()
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")

            dates = pd.Series(df["date"].unique())
            if len(dates) < 2:
                return _EMPTY

            if self.window and len(dates) > self.window:
                dates = dates.iloc[-self.window:]

            signals = []
            for i in range(1, len(dates)):
                signals.extend(
                    self._compare_periods(df, dates.iloc[i - 1], dates.iloc[i], rev_col)
                )

            if not signals:
                return _EMPTY
            return pd.DataFrame(signals)
        except Exception:
            return _EMPTY

    def _compare_periods(self, df, prev_date, cur_date, rev_col):
        prev_data = df[df["date"] == prev_date]
        cur_data = df[df["date"] == cur_date]

        prev_segments = {}
        for _, row in prev_data.iterrows():
            rev = row[rev_col]
            total = row["total_revenue"]
            if not pd.isna(rev) and not pd.isna(total) and total != 0:
                prev_segments[row["segment_name"]] = rev / total

        cur_segments = {}
        for _, row in cur_data.iterrows():
            rev = row[rev_col]
            total = row["total_revenue"]
            if not pd.isna(rev) and not pd.isna(total) and total != 0:
                cur_segments[row["segment_name"]] = rev / total

        signals = []
        all_segments = set(prev_segments.keys()) | set(cur_segments.keys())
        for seg in all_segments:
            old_pct = prev_segments.get(seg, 0.0)
            new_pct = cur_segments.get(seg, 0.0)
            change_pct = new_pct - old_pct

            if abs(change_pct) <= self.threshold_pct:
                continue

            if seg not in prev_segments and new_pct > 0.2:
                direction = "buy"
            elif change_pct > self.threshold_pct and new_pct > 0.2:
                direction = "buy"
            elif change_pct < -self.threshold_pct and old_pct > 0.15:
                direction = "sell"
            else:
                continue

            strength = min(abs(change_pct) / (2 * self.threshold_pct), 1.0)
            signals.append(
                {
                    "date": cur_date,
                    "type": self.name,
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "segment": seg,
                        "old_ratio": float(old_pct),
                        "new_ratio": float(new_pct),
                        "change": float(change_pct),
                    },
                }
            )
        return signals
