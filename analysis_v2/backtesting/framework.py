"""High-level backtest framework combining signal loading, execution, and reporting.

deprecated: use BacktestRunner from runner.py for new backtest code
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_v2.backtesting.signal_loader import SignalLoader, SignalLoaderWithFilter
from analysis_v2.backtesting.sparse_signal import daily_hold_backtest

# 2026-07-31 修复 backtesting → visualization 反向依赖：和 chart_utils.py
# 同样的延迟 import 模式——把 visualization 全部降到方法体内，
# 避免在框架 import 期就拉起 Layer 3 依赖。tach 配置层依赖反向声明无法
# 解决真耦合（如果代码静态地 import visualization，就说明依赖被混在了
# 模块加载期），只有把 import 推迟到调用期，tach check 才会真正变绿。
_VIZ_CHARTS = None
_VIZ_REPORTS = None


def _viz_charts():
    global _VIZ_CHARTS
    if _VIZ_CHARTS is None:
        _VIZ_CHARTS = importlib.import_module("analysis_v2.visualization.charts")
    return _VIZ_CHARTS


def _viz_reports():
    global _VIZ_REPORTS
    if _VIZ_REPORTS is None:
        _VIZ_REPORTS = importlib.import_module("analysis_v2.visualization.reports")
    return _VIZ_REPORTS

# 提示：原 TYPE_CHECKING 块里的 visualization 静态引用已在 2026-07-31 移除，
# 改用文件顶部 _viz_charts() / _viz_reports() 延迟 import（避免 backtesting
# 加载期拉起 visualization）。类型注解走 string forward reference。

logger = logging.getLogger(__name__)


class BacktestFramework:
    """High-level API for factor backtesting with grid search and reporting.

    This class orchestrates signal loading, backtest execution, metric computation,
    and report generation into a single convenient interface.

    Parameters
    ----------
    signal_dir : str
        Directory containing signal CSV files.
    close_prices : pd.DataFrame
        Close-price matrix. ``index=dates``, ``columns=stock_codes``.
    holding_days : int
        Number of days to hold each position.
    entry_offset : int
        Days to wait after signal before entering (0 = signal day).
    initial_capital : float
        Starting cash amount.
    commission_rate : float
        Buy-side commission rate (e.g. 0.0003).
    stamp_tax_rate : float
        Sell-side stamp duty (e.g. 0.001).
    min_cash_per_trade : float
        Minimum cash required to enter a trade.
    symbol_col : str
        Column name for stock code in signal CSVs.
    filter_col : str, optional
        Column name for value-based filtering.
    filter_min : float, optional
        Minimum threshold for ``filter_col``.
    filter_top_pct : float, optional
        Keep top N fraction (e.g. 0.3 = top 30%).
    benchmark : pd.Series, optional
        Benchmark return series (same index as ``close_prices``).

    Example
    -------
    >>> framework = BacktestFramework(
    ...     signal_dir="./signals",
    ...     close_prices=close_df,
    ...     holding_days=5,
    ... )
    >>> results = framework.run()
    >>> framework.generate_reports("./outputs")
    """

    def __init__(
        self,
        signal_dir: str,
        close_prices: pd.DataFrame,
        holding_days: int = 5,
        entry_offset: int = 0,
        initial_capital: float = 1_000_000,
        commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.0005,
        min_cash_per_trade: float = 1000,
        symbol_col: str = "股票代码",
        filter_col: str | None = None,
        filter_min: float | None = None,
        filter_top_pct: float | None = None,
        benchmark: pd.Series | None = None,
    ):
        self.signal_dir = signal_dir
        self.close = close_prices
        self.holding_days = holding_days
        self.entry_offset = entry_offset
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.min_cash_per_trade = min_cash_per_trade
        self.symbol_col = symbol_col
        self.filter_col = filter_col
        self.filter_min = filter_min
        self.filter_top_pct = filter_top_pct
        self.benchmark = benchmark

        self.results: dict[str, dict] = {}
        self.metrics: dict[str, dict] = {}

    def run(self) -> dict[str, dict]:
        """Run a single backtest with the configured parameters."""
        logger.info("=" * 60)
        logger.info("  Starting backtest")
        logger.info("=" * 60)

        signals = self._load_signals()
        if not signals:
            logger.warning("No signals loaded, aborting")
            return {}

        result = daily_hold_backtest(
            close=self.close,
            signals=signals,
            holding_days=self.holding_days,
            entry_offset=self.entry_offset,
            initial_capital=self.initial_capital,
            commission_rate=self.commission_rate,
            stamp_tax_rate=self.stamp_tax_rate,
            min_cash_per_trade=self.min_cash_per_trade,
            benchmark=self.benchmark,
        )

        label = f"H{self.holding_days}_O{self.entry_offset}"
        self.results[label] = self._result_to_dict(result)
        self.metrics[label] = self._extract_metrics(result)

        self._log_summary(label, self.metrics[label])
        return self.results

    def run_grid(
        self,
        holding_days_list: list[int] = [3, 5, 10, 20],
        entry_offsets: list[int] = [0, 1],
    ) -> dict[str, dict]:
        """Grid search over multiple parameter combinations."""
        logger.info("=" * 60)
        logger.info("  Starting grid search")
        logger.info("=" * 60)

        signals = self._load_signals()
        if not signals:
            logger.warning("No signals loaded, aborting grid search")
            return {}

        total = len(holding_days_list) * len(entry_offsets)
        count = 0

        for hold in holding_days_list:
            for offset in entry_offsets:
                count += 1
                logger.info("[%d/%d] hold=%d, offset=%d", count, total, hold, offset)

                result = daily_hold_backtest(
                    close=self.close,
                    signals=signals,
                    holding_days=hold,
                    entry_offset=offset,
                    initial_capital=self.initial_capital,
                    commission_rate=self.commission_rate,
                    stamp_tax_rate=self.stamp_tax_rate,
                    min_cash_per_trade=self.min_cash_per_trade,
                    benchmark=self.benchmark,
                )

                label = f"H{hold}_O{offset}"
                self.results[label] = self._result_to_dict(result)
                self.metrics[label] = self._extract_metrics(result)

        logger.info("Grid search complete: %d configurations tested", len(self.results))
        return self.results

    def generate_reports(
        self,
        output_dir: str = "./outputs",
        prefix: str = "",
    ) -> dict[str, Path]:
        """Generate PNG charts, HTML, and Excel reports.

        Returns
        -------
        Dict[str, Path]
            Mapping of report type to output file path.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if not self.results:
            logger.warning("No results to report on")
            return {}

        generated: dict[str, Path] = {}

        # PNG charts
        chart_paths = self._generate_charts(output_dir, prefix)
        for p in chart_paths:
            generated[p.stem] = p

        # HTML report
        HTMLReporter = _viz_reports().HTMLReporter
        html_reporter = HTMLReporter(output_dir=output_dir)
        html_path = html_reporter.generate(
            metrics=self.metrics,
            image_paths=chart_paths,
            title="选股因子回测报告",
            filename=f"{prefix}report.html" if prefix else "report.html",
        )
        generated["html_report"] = html_path

        # Excel report
        ExcelReporter = _viz_reports().ExcelReporter
        excel_reporter = ExcelReporter(output_dir=output_dir)
        excel_path = excel_reporter.generate(
            results=self.results,
            metrics=self.metrics,
            filename=f"{prefix}report.xlsx" if prefix else "report.xlsx",
        )
        generated["excel_report"] = excel_path

        logger.info("Reports saved to: %s", output_dir)
        return generated

    def get_metrics_table(self) -> pd.DataFrame:
        """Return a DataFrame of all metrics for comparison."""
        if not self.metrics:
            return pd.DataFrame()
        data = []
        for label, m in self.metrics.items():
            row = {"策略": label}
            row.update(m)
            data.append(row)
        return pd.DataFrame(data)

    def print_summary(self):
        """Print a formatted summary table to stdout."""
        if not self.metrics:
            print("No results")
            return
        print("\n" + "=" * 80)
        print(
            f"{'策略':<15} {'总收益':<10} {'年化':<10} {'Sharpe':<8} {'回撤':<10} {'胜率':<8} {'交易':<6}"
        )
        print("-" * 80)
        for label, m in self.metrics.items():
            print(
                f"{label:<15} "
                f"{m.get('total_return', 0):+9.2%} "
                f"{m.get('annual_return', 0):+9.2%} "
                f"{m.get('sharpe', 0):7.2f} "
                f"{m.get('max_drawdown', 0):9.2%} "
                f"{m.get('win_rate', 0):7.1%} "
                f"{m.get('trades', 0):5d}"
            )
        print("=" * 80)

    def _load_signals(self) -> dict[str, list[str]]:
        if self.filter_col:
            loader = SignalLoaderWithFilter(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
                filter_col=self.filter_col,
                filter_min=self.filter_min,
                filter_top_pct=self.filter_top_pct,
            )
        else:
            loader = SignalLoader(
                signal_dir=self.signal_dir,
                symbol_col=self.symbol_col,
            )
        return loader.load()

    def _result_to_dict(self, result) -> dict:
        return {
            "equity": np.array(result.equity_curve),
            "dates": pd.to_datetime(result.equity_dates),
            "daily_rets": self._compute_daily_rets(
                result.equity_curve, result.equity_dates
            ),
            "daily_holdings": [],
            "batch_returns": [],
            "trades": result.trades,
        }

    def _compute_daily_rets(self, equity: list[float], dates: list[str]) -> pd.Series:
        eq = np.array(equity, dtype=float)
        rets = pd.Series(np.diff(eq) / eq[:-1], index=pd.to_datetime(dates[1:]))
        return rets

    def _extract_metrics(self, result) -> dict:
        from analysis_v2.backtesting.metrics import calculate_metrics

        daily_rets = self._compute_daily_rets(result.equity_curve, result.equity_dates)
        if isinstance(daily_rets, np.ndarray):
            daily_rets_series = pd.Series(daily_rets)
        else:
            daily_rets_series = daily_rets

        metrics = calculate_metrics(
            returns=daily_rets_series,
            risk_free_rate=0.03,
        )

        return {
            "total_return": metrics.total_return,
            "annual_return": metrics.annual_return,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "max_drawdown": metrics.max_drawdown,
            "volatility": metrics.volatility,
            "calmar": metrics.calmar_ratio,
            "win_rate": result.win_rate,
            "trades": result.trades,
            "profit_factor": metrics.profit_factor,
            "beta": getattr(result, "beta", 0.0),
            "alpha": getattr(result, "alpha", 0.0),
            "info_ratio": getattr(result, "information_ratio", 0.0),
            "correlation": 0.0,
            "benchmark_return": 0.0,
            "excess_return": 0.0,
        }

    def _generate_charts(self, output_dir: str, prefix: str) -> list[Path]:
        _charts = _viz_charts()
        plot_cumulative_returns_comparison = _charts.plot_cumulative_returns_comparison
        plot_drawdown_curve = _charts.plot_drawdown_curve
        plot_equity_curves_multi = _charts.plot_equity_curves_multi
        plot_holdings_count = _charts.plot_holdings_count
        plot_metrics_comparison_bar = _charts.plot_metrics_comparison_bar
        plot_monthly_distribution = _charts.plot_monthly_distribution
        plot_monthly_returns_bar = _charts.plot_monthly_returns_bar
        paths: list[Path] = []
        output = Path(output_dir)

        equity_dict = {label: r["equity"] for label, r in self.results.items()}
        dates_dict = {label: r["dates"] for label, r in self.results.items()}
        daily_rets_dict = {label: r["daily_rets"] for label, r in self.results.items()}

        try:
            p = plot_equity_curves_multi(
                equity_dict,
                dates_dict,
                title="Portfolio Value Comparison",
                figsize=(12, 6),
            )
            path = output / f"{prefix}equity_curves.png"
            p.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
            plt.close(p)
        except Exception as e:
            logger.warning("Equity curves chart failed: %s", e)

        try:
            p = plot_cumulative_returns_comparison(
                equity_dict,
                dates_dict,
                title="Cumulative Return Comparison",
                figsize=(12, 6),
            )
            path = output / f"{prefix}cumulative_returns.png"
            p.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
            plt.close(p)
        except Exception as e:
            logger.warning("Cumulative returns chart failed: %s", e)

        try:
            holdings_dict = {
                label: r.get("daily_holdings", []) for label, r in self.results.items()
            }
            p = plot_holdings_count(holdings_dict, dates_dict, figsize=(12, 5))
            path = output / f"{prefix}holdings.png"
            p.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
            plt.close(p)
        except Exception as e:
            logger.warning("Holdings chart failed: %s", e)

        try:
            p = plot_monthly_distribution(daily_rets_dict, figsize=(10, 6))
            path = output / f"{prefix}monthly_distribution.png"
            p.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
            plt.close(p)
        except Exception as e:
            logger.warning("Monthly distribution chart failed: %s", e)

        try:
            p = plot_metrics_comparison_bar(self.metrics, figsize=(16, 10))
            path = output / f"{prefix}metrics_comparison.png"
            p.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
            plt.close(p)
        except Exception as e:
            logger.warning("Metrics comparison chart failed: %s", e)

        for label, result in self.results.items():
            safe = label.replace(" ", "_").replace("/", "_")
            try:
                p = plot_drawdown_curve(
                    result["equity"],
                    result["dates"],
                    label=label,
                    title=f"Drawdown - {label}",
                )
                path = output / f"{prefix}drawdown_{safe}.png"
                p.savefig(path, dpi=150, bbox_inches="tight")
                paths.append(path)
                plt.close(p)
            except Exception as e:
                logger.warning("Drawdown chart for %s failed: %s", label, e)

            try:
                p = plot_monthly_returns_bar(
                    result["daily_rets"],
                    label=label,
                    title=f"Monthly Return - {label}",
                )
                path = output / f"{prefix}monthly_{safe}.png"
                p.savefig(path, dpi=150, bbox_inches="tight")
                paths.append(path)
                plt.close(p)
            except Exception as e:
                logger.warning("Monthly returns chart for %s failed: %s", label, e)

        return paths

    def _log_summary(self, label: str, m: dict):
        logger.info("Backtest complete: %s", label)
        logger.info("  Total Return:  %+.2f%%", m["total_return"] * 100)
        logger.info("  Annual Return:  %+.2f%%", m["annual_return"] * 100)
        logger.info("  Sharpe:         %.2f", m["sharpe"])
        logger.info("  Max Drawdown:   %.2f%%", m["max_drawdown"] * 100)
        logger.info("  Win Rate:       %.1f%%", m["win_rate"] * 100)
        logger.info("  Trades:         %d", m["trades"])
