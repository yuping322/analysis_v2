"""
Layer 9: Production Monitoring

Monitors factor performance in production with IC decay detection,
drift monitoring, and automated alerts.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

from .types import AlertSeverity, MonitoringAlert

logger = logging.getLogger(__name__)


def calculate_transition_matrix(
    time_series: pd.Series,
    n_bins: int = 5,
) -> dict[str, Any]:
    """
    计算 Markov 转移矩阵（分位数状态转移概率）
    来源: FactorHub factor_monitoring_service.py
    """
    ts = time_series.dropna()
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = [ts.quantile(q) for q in quantiles]
    bin_labels = [f"Q{i + 1}" for i in range(n_bins)]

    binned = pd.cut(
        ts, bins=bin_edges, labels=False, include_lowest=True, duplicates="drop"
    )
    binned_clean = binned.dropna()
    effective_bins = (
        min(n_bins, int(binned.nunique())) if binned is not None else n_bins
    )

    trans_counts = np.zeros((effective_bins, effective_bins))
    for i in range(len(binned_clean) - 1):
        frm = int(binned_clean.iloc[i])
        to = int(binned_clean.iloc[i + 1])
        if 0 <= frm < effective_bins and 0 <= to < effective_bins:
            trans_counts[frm, to] += 1

    trans_matrix = np.zeros((effective_bins, effective_bins))
    for i in range(effective_bins):
        s = trans_counts[i].sum()
        if s > 0:
            trans_matrix[i] = trans_counts[i] / s

    actual_labels = bin_labels[:effective_bins]
    return {
        "matrix": trans_matrix.tolist(),
        "bin_labels": actual_labels,
        "bin_edges": [float(e) for e in bin_edges],
        "actual_bins": effective_bins,
    }


def detect_structural_breaks(
    time_series: pd.Series,
    window: int = 60,
) -> dict[str, Any]:
    """
    检测结构性断点（滚动均值变化 + 峰值检测）
    来源: FactorHub factor_monitoring_service.py
    """
    ts = time_series.dropna()
    rolling_mean = ts.rolling(window=window, min_periods=1).mean()
    mean_change = rolling_mean.diff().abs()
    threshold = mean_change.mean() + 3 * mean_change.std()
    peaks, _ = find_peaks(mean_change.values, height=threshold, distance=window // 2)
    breakpoint_dates = [str(ts.index[i]) for i in peaks if i < len(ts)]

    return {
        "breakpoints": breakpoint_dates,
        "num_breaks": len(breakpoint_dates),
        "method": "Rolling Mean Change Detection",
        "threshold": float(threshold),
        "window": window,
    }


def analyze_seasonality(
    time_series: pd.Series,
) -> dict[str, Any]:
    """
    FFT 频域分析检测周期性
    来源: FactorHub factor_monitoring_service.py
    """
    ts = time_series.dropna()
    if len(ts) < 50:
        return {"error": "数据不足（需要≥50个点）"}

    detrended = ts - ts.mean()
    fft_vals = fft(detrended.values)
    n = len(ts)
    freqs = fftfreq(n, d=1)
    power = np.abs(fft_vals)

    pos_idx = freqs > 0
    pos_freqs = freqs[pos_idx]
    pos_power = power[pos_idx]

    peaks, _ = find_peaks(pos_power, height=np.mean(pos_power))
    dominant_periods = []
    for peak in peaks[:5]:
        freq_val = pos_freqs[peak]
        if freq_val > 0:
            dominant_periods.append(
                {
                    "period_days": float(1.0 / freq_val),
                    "frequency": float(freq_val),
                    "power": float(pos_power[peak]),
                }
            )

    return {
        "dominant_periods": dominant_periods,
        "data_length": len(ts),
        "interpretation": f"检测到 {len(dominant_periods)} 个显著周期成分",
    }


class FactorMonitor:
    """
    Production factor monitoring system
    """

    def __init__(
        self,
        alert_thresholds: dict[str, Any] | None = None,
        lookback_window: int = 63,  # Trading days
    ):
        """
        Initialize factor monitor

        Args:
            alert_thresholds: Custom alert thresholds
            lookback_window: Rolling window for monitoring (trading days)
        """
        self.alert_thresholds = alert_thresholds or self._get_default_thresholds()
        self.lookback_window = lookback_window
        self.alert_handlers: list[Callable[[MonitoringAlert], None]] = []

    def _get_default_thresholds(self) -> dict[str, Any]:
        """Get default monitoring thresholds"""
        return {
            "ic_decay_ratio": 0.5,  # Alert if IC drops to 50% of baseline
            "ic_baseline_window": 252,  # 1 year baseline
            "coverage_drop_threshold": 0.1,  # 10% coverage drop
            "turnover_spike_threshold": 2.0,  # 2x normal turnover
            "distribution_drift_pvalue": 0.05,  # KS test significance
            "max_consecutive_losses": 10,  # Max consecutive losing days
        }

    def register_alert_handler(self, handler: Callable[[MonitoringAlert], None]):
        """Register alert handler function"""
        self.alert_handlers.append(handler)

    def monitor_ic_decay(
        self, factor_id: str, ic_series: pd.Series, baseline_window: int | None = None
    ) -> MonitoringAlert | None:
        """
        Monitor for IC decay

        Args:
            factor_id: Factor identifier
            ic_series: Time series of IC values
            baseline_window: Baseline window length

        Returns:
            Alert if decay detected, None otherwise
        """
        baseline_window = baseline_window or self.alert_thresholds["ic_baseline_window"]

        if len(ic_series) < baseline_window + self.lookback_window:
            return None

        # Calculate recent vs baseline IC
        recent_ic = ic_series.tail(self.lookback_window).mean()
        baseline_ic = (
            ic_series.tail(baseline_window)
            .head(baseline_window - self.lookback_window)
            .mean()
        )

        if baseline_ic == 0:
            return None

        decay_ratio = abs(recent_ic) / abs(baseline_ic)

        if decay_ratio < self.alert_thresholds["ic_decay_ratio"]:
            alert = MonitoringAlert(
                factor_id=factor_id,
                severity=AlertSeverity.WARNING,
                message=f"IC decay detected: {decay_ratio:.1%} of baseline",
                metric_name="ic_decay_ratio",
                current_value=decay_ratio,
                threshold_value=self.alert_thresholds["ic_decay_ratio"],
                timestamp=datetime.now().astimezone(),
                action_required="Review factor construction and data sources",
            )
            self._trigger_alert(alert)
            return alert

        return None

    def monitor_coverage(
        self, factor_id: str, coverage_series: pd.Series
    ) -> MonitoringAlert | None:
        """
        Monitor factor coverage for significant drops

        Args:
            factor_id: Factor identifier
            coverage_series: Time series of coverage ratios

        Returns:
            Alert if coverage drop detected
        """
        if len(coverage_series) < self.lookback_window:
            return None

        recent_coverage = coverage_series.tail(self.lookback_window).mean()
        baseline_coverage = coverage_series.head(
            len(coverage_series) - self.lookback_window
        ).mean()

        coverage_drop = baseline_coverage - recent_coverage

        if coverage_drop > self.alert_thresholds["coverage_drop_threshold"]:
            alert = MonitoringAlert(
                factor_id=factor_id,
                severity=AlertSeverity.WARNING,
                message=f"Coverage dropped by {coverage_drop:.1%}",
                metric_name="coverage_drop",
                current_value=coverage_drop,
                threshold_value=self.alert_thresholds["coverage_drop_threshold"],
                timestamp=datetime.now().astimezone(),
                action_required="Investigate data source issues",
            )
            self._trigger_alert(alert)
            return alert

        return None

    def monitor_turnover(
        self, factor_id: str, turnover_series: pd.Series
    ) -> MonitoringAlert | None:
        """
        Monitor for abnormal turnover spikes

        Args:
            factor_id: Factor identifier
            turnover_series: Time series of turnover ratios

        Returns:
            Alert if turnover spike detected
        """
        if len(turnover_series) < self.lookback_window:
            return None

        recent_turnover = turnover_series.tail(self.lookback_window).mean()
        baseline_turnover = turnover_series.head(
            len(turnover_series) - self.lookback_window
        ).mean()

        if baseline_turnover == 0:
            return None

        turnover_ratio = recent_turnover / baseline_turnover

        if turnover_ratio > self.alert_thresholds["turnover_spike_threshold"]:
            alert = MonitoringAlert(
                factor_id=factor_id,
                severity=AlertSeverity.WARNING,
                message=f"Turnover spike: {turnover_ratio:.1f}x baseline",
                metric_name="turnover_spike",
                current_value=turnover_ratio,
                threshold_value=self.alert_thresholds["turnover_spike_threshold"],
                timestamp=datetime.now().astimezone(),
                action_required="Check for data quality issues or regime changes",
            )
            self._trigger_alert(alert)
            return alert

        return None

    def monitor_distribution_drift(
        self, factor_id: str, current_values: pd.Series, reference_values: pd.Series
    ) -> MonitoringAlert | None:
        """
        Monitor for distribution drift using Kolmogorov-Smirnov test

        Args:
            factor_id: Factor identifier
            current_values: Current factor values
            reference_values: Reference distribution values

        Returns:
            Alert if significant drift detected
        """
        from scipy.stats import ks_2samp

        try:
            _stat, pvalue = ks_2samp(current_values.dropna(), reference_values.dropna())

            if pvalue < self.alert_thresholds["distribution_drift_pvalue"]:
                alert = MonitoringAlert(
                    factor_id=factor_id,
                    severity=AlertSeverity.WARNING,
                    message=f"Distribution drift detected (KS p-value: {pvalue:.4f})",
                    metric_name="distribution_drift_pvalue",
                    current_value=pvalue,
                    threshold_value=self.alert_thresholds["distribution_drift_pvalue"],
                    timestamp=datetime.now().astimezone(),
                    action_required="Retrain models or investigate data source changes",
                )
                self._trigger_alert(alert)
                return alert

        except Exception as e:
            logger.warning(f"Distribution drift test failed for {factor_id}: {e}")

        return None

    def monitor_consecutive_losses(
        self, factor_id: str, pnl_series: pd.Series
    ) -> MonitoringAlert | None:
        """
        Monitor for excessive consecutive losses

        Args:
            factor_id: Factor identifier
            pnl_series: Daily P&L series

        Returns:
            Alert if too many consecutive losses
        """
        if len(pnl_series) < self.lookback_window:
            return None

        # Calculate consecutive losses in recent window
        recent_pnl = pnl_series.tail(self.lookback_window)
        signs = np.sign(recent_pnl)

        # Find max consecutive negative values
        max_consecutive_losses = 0
        current_losses = 0

        for sign in signs:
            if sign < 0:
                current_losses += 1
                max_consecutive_losses = max(max_consecutive_losses, current_losses)
            else:
                current_losses = 0

        if max_consecutive_losses >= self.alert_thresholds["max_consecutive_losses"]:
            alert = MonitoringAlert(
                factor_id=factor_id,
                severity=AlertSeverity.CRITICAL,
                message=f"{max_consecutive_losses} consecutive losses in {self.lookback_window} days",
                metric_name="consecutive_losses",
                current_value=max_consecutive_losses,
                threshold_value=self.alert_thresholds["max_consecutive_losses"],
                timestamp=datetime.now().astimezone(),
                action_required="Immediate factor review and potential shutdown",
            )
            self._trigger_alert(alert)
            return alert

        return None

    def run_comprehensive_monitoring(
        self, factor_id: str, monitoring_data: dict[str, pd.Series]
    ) -> list[MonitoringAlert]:
        """
        Run comprehensive monitoring suite

        Args:
            factor_id: Factor identifier
            monitoring_data: Dictionary with monitoring time series:
                - ic_series: IC values
                - coverage_series: Coverage ratios
                - turnover_series: Turnover ratios
                - current_values: Current factor distribution
                - reference_values: Reference factor distribution
                - pnl_series: Daily P&L

        Returns:
            List of triggered alerts
        """
        alerts = []

        # IC decay monitoring
        if "ic_series" in monitoring_data:
            alert = self.monitor_ic_decay(factor_id, monitoring_data["ic_series"])
            if alert:
                alerts.append(alert)

        # Coverage monitoring
        if "coverage_series" in monitoring_data:
            alert = self.monitor_coverage(factor_id, monitoring_data["coverage_series"])
            if alert:
                alerts.append(alert)

        # Turnover monitoring
        if "turnover_series" in monitoring_data:
            alert = self.monitor_turnover(factor_id, monitoring_data["turnover_series"])
            if alert:
                alerts.append(alert)

        # Distribution drift monitoring
        if (
            "current_values" in monitoring_data
            and "reference_values" in monitoring_data
        ):
            alert = self.monitor_distribution_drift(
                factor_id,
                monitoring_data["current_values"],
                monitoring_data["reference_values"],
            )
            if alert:
                alerts.append(alert)

        # Consecutive losses monitoring
        if "pnl_series" in monitoring_data:
            alert = self.monitor_consecutive_losses(
                factor_id, monitoring_data["pnl_series"]
            )
            if alert:
                alerts.append(alert)

        return alerts

    def _trigger_alert(self, alert: MonitoringAlert):
        """Trigger alert through registered handlers"""
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                logger.exception(f"Alert handler failed: {e}")

    def generate_monitoring_report(
        self, factors_data: dict[str, dict[str, pd.Series]]
    ) -> pd.DataFrame:
        """
        Generate comprehensive monitoring report

        Args:
            factors_data: Dictionary of factor_id -> monitoring_data

        Returns:
            Monitoring report DataFrame
        """
        report_records = []

        for factor_id, monitoring_data in factors_data.items():
            alerts = self.run_comprehensive_monitoring(factor_id, monitoring_data)

            record = {
                "factor_id": factor_id,
                "monitoring_date": datetime.now().astimezone(),
                "alerts_count": len(alerts),
                "alerts_critical": len(
                    [a for a in alerts if a.severity == AlertSeverity.CRITICAL]
                ),
                "alerts_warning": len(
                    [a for a in alerts if a.severity == AlertSeverity.WARNING]
                ),
                "alerts_info": len(
                    [a for a in alerts if a.severity == AlertSeverity.INFO]
                ),
            }

            # Add key metrics
            if (
                "ic_series" in monitoring_data
                and not monitoring_data["ic_series"].empty
            ):
                record["latest_ic"] = monitoring_data["ic_series"].iloc[-1]
                record["ic_trend"] = (
                    monitoring_data["ic_series"].tail(20).mean()
                    - monitoring_data["ic_series"].tail(40).head(20).mean()
                )

            if (
                "coverage_series" in monitoring_data
                and not monitoring_data["coverage_series"].empty
            ):
                record["latest_coverage"] = monitoring_data["coverage_series"].iloc[-1]

            report_records.append(record)

        return pd.DataFrame(report_records)


# Default alert handlers
def log_alert_handler(alert: MonitoringAlert):
    """Log alert to logger"""
    level = {
        AlertSeverity.INFO: logging.INFO,
        AlertSeverity.WARNING: logging.WARNING,
        AlertSeverity.CRITICAL: logging.CRITICAL,
    }.get(alert.severity, logging.INFO)

    logger.log(level, f"FACTOR ALERT [{alert.factor_id}]: {alert.message}")
    logger.log(level, f"Action required: {alert.action_required}")


def email_alert_handler(alert: MonitoringAlert):
    """Email alert handler — not configured."""
    logger.warning("email_alert_handler not configured — email alerts disabled")


def slack_alert_handler(alert: MonitoringAlert):
    """Slack alert handler — not configured."""
    logger.warning("slack_alert_handler not configured — Slack alerts disabled")


# ═══ API monitoring check (merged from factor_compute/validation/api_audit) ═══


def run_api_monitoring_check() -> str:
    """Test FactorAPI with sample calls, checking latency and data quality.

    Queries random factors for random symbols and measures response time,
    data completeness, and value sanity.
    """
    from analysis_v2.data import _ensure_initialized
    from analysis_v2.factor_compute.config import get_dynamic_factors
    from analysis_v2.factors import FactorAPI

    _ensure_initialized()

    report_lines = ["=" * 60, "Factor API Audit", "=" * 60, ""]

    dynamic = get_dynamic_factors(
        exclude_categories={"intraday", "industry", "label", "champion"}
    )
    factors = random.sample(dynamic, min(10, len(dynamic))) if dynamic else []

    symbols = ["000001.SZ", "600519.SH", "000858.SZ", "300750.SZ", "601318.SH"]

    if not factors:
        report_lines.append("  No dynamic factors available.")
        return "\n".join(report_lines)

    report_lines.append(f"  Testing {len(factors)} factors x {len(symbols)} symbols")

    api = FactorAPI()
    end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    report_lines.append("")
    report_lines.append(
        f"{'Symbol':<12s} {'Factor':<25s} {'Latency':>8s} {'Rows':>6s} {'NaN%':>6s} {'Status'}"
    )
    report_lines.append("-" * 80)

    total_ok = 0
    total_fail = 0

    for symbol in symbols:
        for factor_name in factors:
            t0 = time.time()
            try:
                result = api.get_factors(
                    securities=[symbol],
                    factors=[factor_name],
                    start_date=start_date,
                    end_date=end_date,
                )
                elapsed = time.time() - t0
                if result is not None and factor_name in result.data:
                    series = result.data[factor_name]
                    if isinstance(series, pd.DataFrame):
                        vals = series.to_numpy().flatten()
                    else:
                        vals = series.values if hasattr(series, "values") else series
                    rows = len(vals) if hasattr(vals, "__len__") else 0
                    nan_pct = float(pd.isna(vals).mean()) if rows > 0 else 1.0
                    if nan_pct < 0.5 and rows > 0:
                        report_lines.append(
                            f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {rows:>6d} {nan_pct:>5.1%}  OK"
                        )
                        total_ok += 1
                    else:
                        report_lines.append(
                            f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {rows:>6d} {nan_pct:>5.1%}  EMPTY"
                        )
                        total_fail += 1
                else:
                    elapsed = time.time() - t0
                    report_lines.append(
                        f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {'-':>6s} {'-':>6s}  MISSING"
                    )
                    total_fail += 1
            except Exception as e:
                elapsed = time.time() - t0
                report_lines.append(
                    f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {'-':>6s} {'-':>6s}  ERROR: {e!s:.30}"
                )
                total_fail += 1

    report_lines.append("-" * 80)
    report_lines.append(f"  OK: {total_ok}  FAIL: {total_fail}")
    report_lines.append(
        "  Status: PASS" if total_fail == 0 else f"  Status: {total_fail} FAILURES"
    )

    return "\n".join(report_lines)
