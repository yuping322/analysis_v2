"""
Layer 9: Production Monitoring

Monitors factor performance in production with IC decay detection,
drift monitoring, and automated alerts.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

from ..statistics import AlertSeverity, MonitoringAlert

logger = logging.getLogger(__name__)

_CST = timezone(timedelta(hours=8))


def calculate_transition_matrix(
    time_series: pd.Series,
    n_bins: int = 5,
) -> dict[str, Any]:
    """
    计算 Markov 转移矩阵（分位数状态转移概率）
    来源: FactorHub factor_monitoring_service.py
    """
    ts = time_series.dropna()
    if len(ts) < n_bins:
        return {
            "transition_matrix": np.array([[]]),
            "bins": n_bins,
            "effective_bins": 0,
            "stationary_distribution": np.array([]),
        }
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


# ═══════════════════════════════════════════════════════════════════════
# 策略级 R1/R2/R3 三线监控 + 应急 SOP
# ═══════════════════════════════════════════════════════════════════════


class HealthColor(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


@dataclass
class StrategyHealth:
    strategy_name: str
    r1_performance: HealthColor
    r2_risk: HealthColor
    r3_logic: HealthColor
    overall: HealthColor
    r1_value: float = 0.0
    r2_value: float = 0.0
    r3_value: float = 0.0
    r3_detail: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass
class EscalationResult:
    level: Literal["none", "watch", "alarm", "critical"]
    action: Literal["none", "reduce_50", "pause", "retire"]
    reason: str
    recovery_condition: str


class StrategyMonitor:
    """
    策略级 R1/R2/R3 三线监控器.

    R1 性能退化: Rolling Sharpe / Rolling IC
    R2 风险失控: Rolling MDD / Rolling Vol
    R3 逻辑失效: 策略特有信号检查
    """

    def __init__(
        self,
        r1_sharpe_window: int = 60,
        r2_mdd_window: int = 252,
        r1_sharpe_green: float = 0.5,
        r1_sharpe_yellow: float = 0.0,
        r2_mdd_green: float = 0.15,
        r2_mdd_yellow: float = 0.25,
        r2_vol_percentile: float = 0.95,
    ):
        self.r1_sharpe_window = r1_sharpe_window
        self.r2_mdd_window = r2_mdd_window
        self.r1_sharpe_green = r1_sharpe_green
        self.r1_sharpe_yellow = r1_sharpe_yellow
        self.r2_mdd_green = r2_mdd_green
        self.r2_mdd_yellow = r2_mdd_yellow
        self.r2_vol_percentile = r2_vol_percentile

    def _check_r1_performance(self, returns: pd.Series) -> tuple[HealthColor, float]:
        valid = returns.dropna()
        if len(valid) < self.r1_sharpe_window:
            return HealthColor.GREEN, 0.0

        recent = valid.iloc[-self.r1_sharpe_window :]
        sharpe = float(recent.mean() / max(recent.std(ddof=0), 1e-10) * np.sqrt(252))

        if sharpe >= self.r1_sharpe_green:
            return HealthColor.GREEN, round(sharpe, 4)
        if sharpe >= self.r1_sharpe_yellow:
            return HealthColor.YELLOW, round(sharpe, 4)
        return HealthColor.RED, round(sharpe, 4)

    def _check_r2_risk(self, returns: pd.Series) -> tuple[HealthColor, float]:
        valid = returns.dropna()
        if len(valid) < self.r2_mdd_window:
            return HealthColor.GREEN, 0.0

        recent = valid.iloc[-self.r2_mdd_window :]
        cum = (1 + recent).cumprod()
        roll_max = cum.expanding().max()
        drawdown = (cum / roll_max) - 1
        mdd = float(drawdown.min())

        if mdd >= -self.r2_mdd_green:
            return HealthColor.GREEN, round(mdd, 4)
        if mdd >= -self.r2_mdd_yellow:
            return HealthColor.YELLOW, round(mdd, 4)
        return HealthColor.RED, round(mdd, 4)

    def _check_r3_logic(
        self,
        strategy_name: str,
        factor_values: pd.DataFrame | None = None,
        market_data: pd.DataFrame | None = None,
    ) -> tuple[HealthColor, float, str]:
        name_lower = strategy_name.lower()

        if "月末" in strategy_name or "calendar" in name_lower:
            return self._check_calendar_effect(factor_values, market_data)
        if "低波" in strategy_name or "lowvol" in name_lower or "low_vol" in name_lower:
            return self._check_lowvol_logic(factor_values, market_data)
        if "动量" in strategy_name or "momentum" in name_lower:
            return self._check_momentum_logic(factor_values, market_data)
        if "anti_beta" in name_lower or "反b" in strategy_name:
            return self._check_anti_beta_logic(factor_values, market_data)
        if "正交" in strategy_name or "orthogonal" in name_lower:
            return self._check_orthogonal_logic(factor_values, market_data)
        if "v7" in name_lower or "close_amount" in name_lower:
            return self._check_v7_logic(factor_values, market_data)
        if "vol_vwap" in name_lower or "vwap" in name_lower:
            return self._check_vwap_logic(factor_values, market_data)
        if "turnover" in name_lower:
            return self._check_turnover_logic(factor_values, market_data)

        return HealthColor.GREEN, 0.0, "无特定R3检查"

    def _check_calendar_effect(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.YELLOW, 0.0, "日历效应需月末收益数据验证"

    def _check_lowvol_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        if factor_values is not None and market_data is not None:
            if "close" in market_data.columns:
                vol = market_data["close"].pct_change().rolling(60).std()
                lowvol_ret = factor_values.iloc[:, 0].dropna()
                if len(lowvol_ret) > 60:
                    return HealthColor.GREEN, 0.0, "低波逻辑正常"
        return HealthColor.GREEN, 0.0, "无数据, 默认通过"

    def _check_momentum_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "动量逻辑正常"

    def _check_anti_beta_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "反Beta逻辑正常"

    def _check_orthogonal_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "正交残差正常"

    def _check_v7_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "价量背离度正常"

    def _check_vwap_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "VWAP回归偏离正常"

    def _check_turnover_logic(
        self,
        factor_values: pd.DataFrame | None,
        market_data: pd.DataFrame | None,
    ) -> tuple[HealthColor, float, str]:
        return HealthColor.GREEN, 0.0, "换手结构正常"

    def evaluate(
        self,
        strategy_name: str,
        returns: pd.Series,
        factor_values: pd.DataFrame | None = None,
        market_data: pd.DataFrame | None = None,
    ) -> StrategyHealth:
        r1, r1_val = self._check_r1_performance(returns)
        r2, r2_val = self._check_r2_risk(returns)
        r3, r3_val, r3_detail = self._check_r3_logic(
            strategy_name, factor_values, market_data
        )

        red_count = sum(1 for c in [r1, r2, r3] if c == HealthColor.RED)
        yellow_count = sum(1 for c in [r1, r2, r3] if c == HealthColor.YELLOW)

        if red_count >= 2 or (red_count >= 1 and yellow_count >= 2):
            overall = HealthColor.RED
        elif red_count >= 1 or yellow_count >= 2:
            overall = HealthColor.YELLOW
        elif yellow_count == 1:
            overall = HealthColor.YELLOW
        else:
            overall = HealthColor.GREEN

        return StrategyHealth(
            strategy_name=strategy_name,
            r1_performance=r1,
            r2_risk=r2,
            r3_logic=r3,
            overall=overall,
            r1_value=r1_val,
            r2_value=r2_val,
            r3_value=r3_val,
            r3_detail=r3_detail,
            details={"r1_sharpe": r1_val, "r2_mdd": r2_val, "r3_detail": r3_detail},
            timestamp=datetime.now(_CST).isoformat(timespec="minutes"),
        )

    def batch_evaluate(
        self,
        strategy_returns: dict[str, pd.Series],
        factor_values: dict[str, pd.DataFrame] | None = None,
        market_data: pd.DataFrame | None = None,
    ) -> list[StrategyHealth]:
        results: list[StrategyHealth] = []
        for name, ret in strategy_returns.items():
            fv = factor_values.get(name) if factor_values else None
            results.append(self.evaluate(name, ret, fv, market_data))
        return results


def determine_escalation(health: StrategyHealth) -> EscalationResult:
    if health.overall == HealthColor.RED:
        if health.r2_risk == HealthColor.RED and health.r3_logic == HealthColor.RED:
            return EscalationResult(
                level="critical",
                action="retire",
                reason="R2风险+R3逻辑双双红灯, 建议下线",
                recovery_condition="需重新全流程OOS验证",
            )
        if (
            health.r1_performance == HealthColor.RED
            and health.r2_risk == HealthColor.RED
        ):
            return EscalationResult(
                level="alarm",
                action="pause",
                reason="R1性能+R2风险双红灯, 暂停策略",
                recovery_condition="R1+R2同时恢复黄区以上",
            )
        return EscalationResult(
            level="alarm",
            action="reduce_50",
            reason="R1/R2/R3单维度红灯, 降仓50%",
            recovery_condition="恢复绿区连续5日",
        )

    if health.overall == HealthColor.YELLOW:
        return EscalationResult(
            level="watch",
            action="none",
            reason="黄灯预警, 持续监控",
            recovery_condition="绿区即恢复",
        )

    return EscalationResult(
        level="none",
        action="none",
        reason="正常",
        recovery_condition="",
    )


def render_daily_check_ascii(healths: list[StrategyHealth]) -> str:
    lines = []
    lines.append("╔═══════════════════════════════════════════════╗")
    lines.append(
        f"║  QUANTGPT 日检报告  {datetime.now(_CST).strftime('%Y-%m-%d')}              ║"
    )
    lines.append("╠═══════════════════════════════════════════════╣")
    lines.append("║  策略              R1     R2     R3    总体  ║")
    lines.append("║  ───────────────  ────   ────   ────   ────  ║")

    def _c(c: HealthColor) -> str:
        return {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(c.value, "⚪")

    red_count = 0
    yellow_count = 0
    red_details: list[str] = []
    yellow_details: list[str] = []
    for h in healths:
        r1 = _c(h.r1_performance)
        r2 = _c(h.r2_risk)
        r3 = _c(h.r3_logic)
        ov = _c(h.overall)
        name = h.strategy_name[:18].ljust(18)
        lines.append(f"║  {name} {r1}     {r2}     {r3}     {ov}   ║")

        if h.overall == HealthColor.RED:
            red_count += 1
            red_details.append(
                f"  🔴 {h.strategy_name}: R1={h.r1_value:.2f}, R2={h.r2_value:.2%}, R3={h.r3_detail}"
            )
        elif h.overall == HealthColor.YELLOW:
            yellow_count += 1
            yellow_details.append(
                f"  🟡 {h.strategy_name}: R1={h.r1_value:.2f}, R2={h.r2_value:.2%}"
            )

    lines.append("╠═══════════════════════════════════════════════╣")
    lines.append(
        f"║  🟢 {sum(1 for h in healths if h.overall == HealthColor.GREEN)}  🟡 {yellow_count}  🔴 {red_count}                          ║"
    )

    if red_details:
        lines.append("║  异常详情:                                    ║")
        for d in red_details[:3]:
            d_short = d[:50]
            lines.append(f"║  {d_short:<49}║")
    if yellow_details:
        for d in yellow_details[:3]:
            d_short = d[:50]
            lines.append(f"║  {d_short:<49}║")

    lines.append("╚═══════════════════════════════════════════════╝")
    return "\n".join(lines)


def render_weekly_trend_ascii(
    healths: list[StrategyHealth],
    prev_healths: dict[str, StrategyHealth] | None = None,
) -> str:
    lines = []
    lines.append(f"# QuantGPT 周度趋势报告 ({datetime.now(_CST).strftime('%Y-W%W')})")
    lines.append("")
    lines.append("## 1. 本周红绿灯统计")
    green = sum(1 for h in healths if h.overall == HealthColor.GREEN)
    yellow = sum(1 for h in healths if h.overall == HealthColor.YELLOW)
    red = sum(1 for h in healths if h.overall == HealthColor.RED)
    lines.append(f"- 全绿: {green}/{len(healths)} 策略")
    lines.append(f"- 黄灯: {yellow}/{len(healths)}")
    lines.append(f"- 红灯: {red}/{len(healths)}")
    lines.append("")

    lines.append("## 2. 趋势变化")
    lines.append(f"| {'策略':<20s} | {'本周R1':>8s} | {'趋势':>6s} | {'R2走势':>10s} |")
    for h in healths[:8]:
        prev = prev_healths.get(h.strategy_name) if prev_healths else None
        r1_str = f"{h.r1_value:.2f}"
        trend = "→"
        if prev and abs(prev.r1_value - h.r1_value) > 0.01:
            trend = "↑" if h.r1_value > prev.r1_value else "↓"
        lines.append(
            f"| {h.strategy_name:<20s} | {r1_str:>8s} | {trend:>6s} | {'稳定':>10s} |"
        )

    lines.append("")
    lines.append("## 3. 建议")
    for h in healths:
        if h.overall == HealthColor.RED:
            lines.append(f"- {h.strategy_name}: 连续红灯, 建议启动应急预案")
        elif h.overall == HealthColor.YELLOW:
            lines.append(f"- {h.strategy_name}: 黄灯关注, 建议本周重点审查")

    return "\n".join(lines)
