"""
factor_momentum.py — 因子动量监控与动态权重调整

对 production 组合中每个因子:
  1. 每日计算 rolling_20d_IC / rolling_60d_IC
  2. 计算衰减信号: ic_decay = 20d_IC / 60d_IC - 1
  3. 动态调整:
     - 近 20d IC 转负 → 权重 × 0.5
     - 近 60d IC 也转负 → 权重 = 0 (暂停)
  4. 产出 HTML dashboard 报告

用法:
    # 计算因子动量
    python -m analysis_v2.factors.factor_momentum --portfolio CLEAN_V1 --output report.html

    # 作为模块集成到 weights.py
    from analysis_v2.factors.factor_momentum import FactorMomentumMonitor
    monitor = FactorMomentumMonitor(config)
    adjusted_weights = monitor.adjust(original_weights)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_REPORT_DIR = _PROJECT_ROOT / "data_cache" / "factor_momentum"
_REPORT_DIR.mkdir(parents=True, exist_ok=True)


class FactorMomentumMonitor:
    """因子动量监控器.

    跟踪每个因子的 rolling IC 并动态调整权重。
    """

    def __init__(
        self,
        portfolio_name: str = "CLEAN_V1",
        ic_short_window: int = 20,
        ic_long_window: int = 60,
        negative_threshold: float = 0.0,
        decay_warning: float = -0.3,
    ):
        """
        Args:
            portfolio_name: 组合名称 (对应 portfolio_config 中的 key)
            ic_short_window: 短期 IC 滚动窗口 (交易日)
            ic_long_window: 长期 IC 滚动窗口 (交易日)
            negative_threshold: IC 转负阈值
            decay_warning: 衰减告警阈值 (如 -0.3 = 衰减超过 30%)
        """
        self.portfolio_name = portfolio_name
        self.ic_short_window = ic_short_window
        self.ic_long_window = ic_long_window
        self.negative_threshold = negative_threshold
        self.decay_warning = decay_warning

        # State
        self.ic_history: dict[str, pd.Series] = {}  # factor_name -> daily IC series
        self.last_update: datetime | None = None

    def update_ic(self, factor_name: str, date: str, ic_value: float) -> None:
        """记录单因子单日 IC."""
        if factor_name not in self.ic_history:
            self.ic_history[factor_name] = pd.Series(dtype=float)
        self.ic_history[factor_name].loc[pd.Timestamp(date)] = ic_value
        self.last_update = datetime.now()

    def update_batch(self, ic_df: pd.DataFrame) -> None:
        """批量更新 IC.

        Args:
            ic_df: DataFrame, index=date, columns=factor_name, values=IC
        """
        for col in ic_df.columns:
            series = ic_df[col].dropna()
            if factor_name := col:
                if factor_name not in self.ic_history:
                    self.ic_history[factor_name] = pd.Series(dtype=float)
                self.ic_history[factor_name] = (
                    pd.concat(
                        [
                            self.ic_history[factor_name],
                            series,
                        ]
                    )
                    .groupby(level=0)
                    .last()
                )  # deduplicate by date
        self.last_update = datetime.now()

    def compute_rolling_ic(self, factor_name: str) -> dict[str, float]:
        """计算因子的 rolling IC 统计."""
        series = self.ic_history.get(factor_name, pd.Series(dtype=float))
        if len(series) < self.ic_long_window:
            return {
                "ic_20d": np.nan,
                "ic_60d": np.nan,
                "ic_decay": np.nan,
                "status": "insufficient_data",
            }

        ic_20d = series.iloc[-self.ic_short_window :].mean()
        ic_60d = series.iloc[-self.ic_long_window :].mean()
        ic_decay = (ic_20d / ic_60d - 1.0) if abs(ic_60d) > 1e-8 else np.nan

        # Determine status
        if np.isnan(ic_20d):
            status = "no_data"
        elif ic_20d <= self.negative_threshold and (
            np.isnan(ic_60d) or ic_60d <= self.negative_threshold
        ):
            status = "paused"
        elif ic_20d <= self.negative_threshold:
            status = "warning"
        elif not np.isnan(ic_decay) and ic_decay < self.decay_warning:
            status = "decay_alert"
        else:
            status = "healthy"

        return {
            "ic_20d": round(float(ic_20d), 6),
            "ic_60d": round(float(ic_60d), 6) if not np.isnan(ic_60d) else np.nan,
            "ic_decay": round(float(ic_decay), 4) if not np.isnan(ic_decay) else np.nan,
            "status": status,
        }

    def adjust(self, original_weights: dict[str, float]) -> dict[str, float]:
        """根据 factor momentum 动态调整权重.

        Rules:
          - ic_20d < 0 and ic_60d < 0 → weight = 0 (暂停)
          - ic_20d < 0 but ic_60d > 0 → weight × 0.5 (降权)
          - ic_decay < -0.3 → weight × 0.75 (衰减告警)
          - otherwise → weight unchanged

        Args:
            original_weights: {factor_name: weight} original weights

        Returns:
            Adjusted weights (sum may not equal 1.0; normalize after)
        """
        adjusted = {}
        for name, weight in original_weights.items():
            stats = self.compute_rolling_ic(name)
            status = stats["status"]

            if status == "paused":
                adjusted[name] = 0.0
                logger.warning(
                    "Factor %s PAUSED: ic_20d=%.4f, ic_60d=%.4f",
                    name,
                    stats["ic_20d"],
                    stats["ic_60d"],
                )
            elif status == "warning":
                adjusted[name] = weight * 0.5
                logger.info(
                    "Factor %s WARNING: ic_20d=%.4f (reduced to %.4f)",
                    name,
                    stats["ic_20d"],
                    adjusted[name],
                )
            elif status == "decay_alert":
                adjusted[name] = weight * 0.75
                logger.info(
                    "Factor %s DECAY: ic_decay=%.2f (reduced to %.4f)",
                    name,
                    stats["ic_decay"],
                    adjusted[name],
                )
            else:
                adjusted[name] = weight

        # Normalize
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}

        return adjusted

    def generate_dashboard(self, output_path: str | None = None) -> str:
        """Generate HTML dashboard report.

        Args:
            output_path: Output file path (default: auto-generated).

        Returns:
            Path to generated HTML file
        """
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_path is None:
            output_path = str(_REPORT_DIR / f"factor_momentum_{now}.html")

        stats = {}
        for name in self.ic_history:
            stats[name] = self.compute_rolling_ic(name)

        # Build HTML
        rows_html = ""
        for name, s in sorted(stats.items(), key=lambda x: x[1].get("ic_20d", 0) or 0):
            ic20 = s.get("ic_20d", np.nan)
            ic60 = s.get("ic_60d", np.nan)
            decay = s.get("ic_decay", np.nan)
            status = s.get("status", "unknown")

            color_map = {
                "healthy": "#22c55e",
                "warning": "#f59e0b",
                "decay_alert": "#f97316",
                "paused": "#ef4444",
                "insufficient_data": "#94a3b8",
                "no_data": "#94a3b8",
            }
            color = color_map.get(status, "#94a3b8")

            ic20_str = f"{ic20:+.4f}" if not np.isnan(ic20) else "N/A"
            ic60_str = f"{ic60:+.4f}" if not np.isnan(ic60) else "N/A"
            decay_str = f"{decay:+.2%}" if not np.isnan(decay) else "N/A"

            rows_html += f"""
                <tr>
                    <td style="text-align:left; font-family:monospace">{name}</td>
                    <td style="text-align:right">{ic20_str}</td>
                    <td style="text-align:right">{ic60_str}</td>
                    <td style="text-align:right">{decay_str}</td>
                    <td style="text-align:center; color:{color}; font-weight:bold">
                        {"●" if status != "no_data" else "○"} {status.upper().replace("_", " ")}
                    </td>
                </tr>"""

        html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Factor Momentum Dashboard — {now}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       max-width: 900px; margin: 40px auto; padding: 0 20px;
       background: #0f172a; color: #e2e8f0; }}
h1 {{ font-size: 20px; margin-bottom: 8px; }}
.sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ padding: 8px 12px; border-bottom: 1px solid #1e293b; }}
th {{ text-align: left; font-size: 12px; color: #64748b; text-transform: uppercase; }}
tr:hover {{ background: #1e293b; }}
.legend {{ margin-top: 24px; font-size: 12px; color: #64748b; }}
.legend span {{ margin-right: 16px; }}
.legend .dot {{ font-size: 16px; }}
</style>
</head>
<body>
<h1>Factor Momentum Dashboard</h1>
<div class="sub">
    Portfolio: {self.portfolio_name} &nbsp;|&nbsp;
    IC windows: {self.ic_short_window}d / {self.ic_long_window}d &nbsp;|&nbsp;
    Updated: {now}
</div>
<table>
<thead>
<tr><th>Factor</th><th style="text-align:right">IC 20d</th><th style="text-align:right">IC 60d</th>
    <th style="text-align:right">Decay</th><th style="text-align:center">Status</th></tr>
</thead>
<tbody>{rows_html}
</tbody>
</table>
<div class="legend">
    <span class="dot" style="color:#22c55e">●</span> HEALTHY
    <span class="dot" style="color:#f59e0b">●</span> WARNING (20d IC negative)
    <span class="dot" style="color:#f97316">●</span> DECAY ALERT (>30% IC decay)
    <span class="dot" style="color:#ef4444">●</span> PAUSED (20d+60d IC both negative → weight=0)
    <span class="dot" style="color:#94a3b8">○</span> INSUFFICIENT DATA
</div>
</body>
</html>"""

        with open(output_path, "w") as f:
            f.write(html)

        logger.info("Dashboard saved to %s", output_path)
        return output_path

    def to_dict(self) -> dict[str, Any]:
        """Export current state to dict."""
        return {
            "portfolio_name": self.portfolio_name,
            "ic_short_window": self.ic_short_window,
            "ic_long_window": self.ic_long_window,
            "last_update": self.last_update.isoformat() if self.last_update else None,
            "factors": {
                name: self.compute_rolling_ic(name) for name in self.ic_history
            },
        }

    def save_state(self, path: str | None = None) -> str:
        """Save monitor state to JSON."""
        if path is None:
            path = str(_REPORT_DIR / "monitor_state.json")
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load_state(cls, path: str) -> FactorMomentumMonitor:
        """Load monitor state from JSON."""
        with open(path) as f:
            data = json.load(f)
        monitor = cls(
            portfolio_name=data["portfolio_name"],
            ic_short_window=data["ic_short_window"],
            ic_long_window=data["ic_long_window"],
        )
        for name, stats in data.get("factors", {}).items():
            # Reconstruct synthetic IC series for visualization
            if stats.get("ic_20d") is not None and not np.isnan(stats["ic_20d"]):
                monitor.ic_history[name] = pd.Series(
                    [stats["ic_20d"]] * monitor.ic_short_window,
                    index=pd.date_range(
                        end=datetime.now(), periods=monitor.ic_short_window, freq="B"
                    ),
                )
        if data.get("last_update"):
            monitor.last_update = datetime.fromisoformat(data["last_update"])
        return monitor


# ── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Factor Momentum Monitor")
    parser.add_argument("--portfolio", default="CLEAN_V1", help="Portfolio name")
    parser.add_argument(
        "--ic-file", type=str, help="Path to IC CSV/JSON file for batch update"
    )
    parser.add_argument("--output", type=str, help="Output HTML path")
    parser.add_argument(
        "--weights", type=str, help="JSON string of factor weights for adjustment"
    )
    args = parser.parse_args()

    monitor = FactorMomentumMonitor(portfolio_name=args.portfolio)

    if args.ic_file:
        if args.ic_file.endswith(".csv"):
            df = pd.read_csv(args.ic_file, index_col=0, parse_dates=True)
        elif args.ic_file.endswith(".json"):
            df = pd.read_json(args.ic_file)
        else:
            df = pd.read_parquet(args.ic_file)
        monitor.update_batch(df)

    dashboard_path = monitor.generate_dashboard(args.output)
    print(f"Dashboard: {dashboard_path}")

    if args.weights:
        original = json.loads(args.weights)
        adjusted = monitor.adjust(original)
        print(f"Original weights: {original}")
        print(f"Adjusted weights: {adjusted}")

    monitor.save_state()
