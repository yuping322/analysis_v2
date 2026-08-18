"""Parameter Sensitivity Analysis — vendored from v2/optimization/sensitivity.py."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from analysis_v2.ml.platform.components.optimization.utils import (
    OptimizationConfig,
    calculate_ic_series,
    calculate_portfolio_metrics,
    load_predictions,
    save_results,
)

logger = logging.getLogger(__name__)

try:
    import seaborn as sns

    _HAVE_SEABORN = True
except ImportError:
    _HAVE_SEABORN = False
    logger.info("seaborn not available, sensitivity plots disabled")


@dataclass
class ParameterRange:
    """Parameter range for sensitivity analysis."""

    name: str
    values: list[Any]
    description: str = ""


class SensitivityAnalyzer:
    """Parameter sensitivity analyzer — tests each parameter independently."""

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.output_dir = Path(config.output_dir) / "sensitivity"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = []

    def define_parameter_ranges(self) -> list[ParameterRange]:
        return [
            ParameterRange(
                name="n_stocks",
                values=[30, 40, 50, 60, 80, 100],
                description="Number of stocks in portfolio",
            ),
            ParameterRange(
                name="max_single_weight",
                values=[0.02, 0.025, 0.03, 0.04, 0.05],
                description="Maximum weight per stock",
            ),
            ParameterRange(
                name="max_turnover",
                values=[0.2, 0.25, 0.3, 0.35, 0.4],
                description="Maximum portfolio turnover",
            ),
            ParameterRange(
                name="max_single_family_weight",
                values=[0.3, 0.35, 0.4, 0.45, 0.5],
                description="Maximum weight per factor family",
            ),
            ParameterRange(
                name="weight_smoothing_halflife",
                values=[2, 3, 4, 5, 6, 8],
                description="Weight smoothing half-life",
            ),
        ]

    def run_single_parameter_scan(
        self,
        param_range: ParameterRange,
        predictions_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Scanning parameter: {param_range.name}")
        logger.info(f"Values: {param_range.values}")
        results = []
        for i, param_value in enumerate(param_range.values):
            logger.info(
                f"\n[{i + 1}/{len(param_range.values)}] Testing {param_range.name} = {param_value}"
            )
            try:
                n_stocks = (
                    param_value
                    if param_range.name == "n_stocks"
                    else self.config.n_stocks
                )
                portfolio_kwargs = {"n_stocks": n_stocks}
                if param_range.name == "max_single_weight":
                    portfolio_kwargs["max_single_weight"] = param_value
                elif param_range.name == "max_turnover":
                    portfolio_kwargs["max_turnover"] = param_value
                elif param_range.name == "max_single_family_weight":
                    portfolio_kwargs["max_single_family_weight"] = param_value
                elif param_range.name == "weight_smoothing_halflife":
                    portfolio_kwargs["weight_smoothing_halflife"] = param_value

                ic_series = calculate_ic_series(predictions_df)
                ic_mean = ic_series.mean()
                ic_std = ic_series.std()
                ic_ir = ic_mean / ic_std if ic_std > 0 else 0
                portfolio_metrics = calculate_portfolio_metrics(
                    predictions_df, **portfolio_kwargs
                )

                result = {
                    "param_name": param_range.name,
                    "param_value": param_value,
                    "ic_mean": ic_mean,
                    "ic_std": ic_std,
                    "ic_ir": ic_ir,
                    "ic_positive_ratio": (ic_series > 0).mean(),
                    **portfolio_metrics,
                }
                results.append(result)
                logger.info(
                    f"  IC Mean: {ic_mean:.4f}  IC IR: {ic_ir:.4f}  "
                    f"Annual Return: {portfolio_metrics['annual_return']:.2f}%  "
                    f"Sharpe: {portfolio_metrics['sharpe']:.2f}"
                )
            except Exception as e:
                logger.error(f"  Error: {e}")
                continue
        return results

    def run_all_scans(self, predictions_path: str | Path) -> pd.DataFrame:
        logger.info("\n" + "=" * 80)
        logger.info("Starting Parameter Sensitivity Analysis")
        predictions_df = load_predictions(
            predictions_path, years=[self.config.validation_year], merge_actuals=True
        )
        if len(predictions_df) == 0:
            logger.error(f"No data for validation year {self.config.validation_year}")
            return pd.DataFrame()
        logger.info(f"Loaded {len(predictions_df)} predictions")
        if "pchg" not in predictions_df.columns:
            logger.error("pchg column not found — cannot calculate portfolio metrics")
            return pd.DataFrame()
        param_ranges = self.define_parameter_ranges()
        all_results = []
        for param_range in param_ranges:
            results = self.run_single_parameter_scan(param_range, predictions_df)
            all_results.extend(results)
        if not all_results:
            return pd.DataFrame()
        df_results = pd.DataFrame(all_results)
        output_path = self.output_dir / "sensitivity_results.csv"
        df_results.to_csv(output_path, index=False)
        logger.info(f"Results saved to {output_path}")
        self.results = df_results
        return df_results

    def analyze_results(self, df_results: pd.DataFrame) -> dict[str, Any]:
        logger.info("\n" + "=" * 80)
        logger.info("Analyzing Sensitivity Results")
        analysis = {}
        for param_name in df_results["param_name"].unique():
            df_param = df_results[df_results["param_name"] == param_name]
            ic_range = df_param["ic_mean"].max() - df_param["ic_mean"].min()
            ic_cv = df_param["ic_mean"].std() / abs(df_param["ic_mean"].mean())
            sharpe_range = df_param["sharpe"].max() - df_param["sharpe"].min()
            sharpe_cv = df_param["sharpe"].std() / abs(df_param["sharpe"].mean())
            best_idx = df_param["ic_ir"].idxmax()
            best_value = df_param.loc[best_idx, "param_value"]
            best_ic_ir = df_param.loc[best_idx, "ic_ir"]
            analysis[param_name] = {
                "ic_range": float(ic_range),
                "ic_cv": float(ic_cv),
                "sharpe_range": float(sharpe_range),
                "sharpe_cv": float(sharpe_cv),
                "best_value": best_value,
                "best_ic_ir": float(best_ic_ir),
                "sensitivity_score": float((ic_cv + sharpe_cv) / 2),
            }
            logger.info(
                f"\n{param_name}:  IC Range={ic_range:.4f}  Best={best_value}  IR={best_ic_ir:.4f}"
            )
        save_results(
            analysis, self.output_dir / "sensitivity_analysis.json", format="json"
        )
        return analysis

    def generate_plots(self, df_results: pd.DataFrame):
        if not _HAVE_SEABORN:
            logger.warning("seaborn not available — skipping plots")
            return
        import seaborn as sns

        logger.info("Generating sensitivity plots...")
        plot_dir = self.output_dir / "plots"
        plot_dir.mkdir(exist_ok=True)
        sns.set_style("whitegrid")
        for param_name in df_results["param_name"].unique():
            df_param = df_results[df_results["param_name"] == param_name]
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                f"Sensitivity Analysis: {param_name}", fontsize=16, fontweight="bold"
            )
            axes[0, 0].plot(
                df_param["param_value"],
                df_param["ic_mean"],
                "o-",
                linewidth=2,
                markersize=8,
            )
            axes[0, 0].set_xlabel(param_name)
            axes[0, 0].set_ylabel("IC Mean")
            axes[0, 1].plot(
                df_param["param_value"],
                df_param["ic_ir"],
                "o-",
                linewidth=2,
                markersize=8,
                color="orange",
            )
            axes[0, 1].set_xlabel(param_name)
            axes[0, 1].set_ylabel("IC IR")
            axes[1, 0].plot(
                df_param["param_value"],
                df_param["annual_return"],
                "o-",
                linewidth=2,
                markersize=8,
                color="green",
            )
            axes[1, 0].set_xlabel(param_name)
            axes[1, 0].set_ylabel("Annual Return (%)")
            axes[1, 1].plot(
                df_param["param_value"],
                df_param["sharpe"],
                "o-",
                linewidth=2,
                markersize=8,
                color="red",
            )
            axes[1, 1].set_xlabel(param_name)
            axes[1, 1].set_ylabel("Sharpe Ratio")
            plt.tight_layout()
            plot_path = plot_dir / f"{param_name}_sensitivity.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info(f"  Saved: {plot_path}")

    def generate_report(self, df_results: pd.DataFrame, analysis: dict[str, Any]):
        logger.info("Generating sensitivity report...")
        report_lines = [
            "=" * 80,
            "Parameter Sensitivity Analysis Report",
            "=" * 80,
            "",
            f"Validation Year: {self.config.validation_year}",
            f"Number of Parameters Tested: {len(analysis)}",
            "",
            "【Parameter Sensitivity Ranking】",
            "",
            "Rank | Parameter                      | Sensitivity | IC CV    | Best Value",
            "-" * 80,
        ]
        sorted_params = sorted(
            analysis.items(), key=lambda x: x[1]["sensitivity_score"], reverse=True
        )
        for rank, (param_name, metrics) in enumerate(sorted_params, 1):
            report_lines.append(
                f"{rank:2d}   | {param_name:30s} | {metrics['sensitivity_score']:>11.4f} | "
                f"{metrics['ic_cv']:>8.4f} | {metrics['best_value']}"
            )
        report_lines.append("")
        report_lines.append("【Recommendations】")
        high_sens = [p for p, m in sorted_params if m["sensitivity_score"] > 0.1]
        low_sens = [p for p, m in sorted_params if m["sensitivity_score"] < 0.05]
        report_lines.append(
            f"High Sensitivity: {', '.join(high_sens) if high_sens else 'None'}"
        )
        report_lines.append(
            f"Low Sensitivity: {', '.join(low_sens) if low_sens else 'None'}"
        )
        report_lines.append("")
        report_lines.append("=" * 80)
        report_text = "\n".join(report_lines)
        report_path = self.output_dir / "sensitivity_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        logger.info(f"Report saved to {report_path}")
        print(report_text)


__all__ = ["ParameterRange", "SensitivityAnalyzer"]
