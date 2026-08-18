"""事件研究引擎 — 市场模型法评估事件对股票分组的影响

核心流程:
    1. 事件发生前 N 天为估计窗口，回归 R_i = alpha + beta * R_m
    2. 事件窗口内计算异常收益 (AR) = 实际收益 - 预期收益
    3. 累加得到 CAR，连乘得到 BHAR
    4. Patell Z 检验 / BMP 检验显著性
    5. 组间差异 t 检验

用法:
    analyzer = EventStudyAnalyzer(config)
    result = analyzer.run(
        returns_panel=daily_returns,        # date × symbol
        factor_panel=exposure_scores,        # date × symbol
        group_mapping={1: "真受益", 0: "伪暴露"},
        benchmark_returns=index_returns,     # date 序列
    )
    print(result.stats)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as t_dist

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 数据类型
# ══════════════════════════════════════════════════════════════════


@dataclass
class EventStudyConfig:
    """事件研究配置"""

    # 事件定义: DataFrame[symbol, event_date, event_type]
    event_dates: pd.DataFrame

    # 窗口参数
    pre_window: int = 10  # 事件前窗口（天）
    post_window: int = 60  # 事件后窗口（天）
    estimation_window: int = 120  # 估计窗口（天，用于市场模型）
    benchmark_method: str = "market"  # "market" | "industry" | "constant_mean"
    min_estimation_days: int = 60  # 最少估计期交易日数


@dataclass
class EventStudyResult:
    """事件研究输出"""

    car_series: dict[str, pd.Series] = field(default_factory=dict)
    # {group_name: Series(index=event_time_index, values=mean CAR)}

    bhar_series: dict[str, pd.Series] = field(default_factory=dict)
    # {group_name: Series(index=event_time_index, values=mean BHAR)}

    stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    # 列: group, n_events, mean_car, car_t, car_p, mean_bhar, bhar_t, bhar_p, positive_ratio

    cross_sectional_test: dict[str, Any] = field(default_factory=dict)
    # {window_label: {t_stat, p_value}} 各窗口期组间差异检验

    car_matrix: dict[str, pd.DataFrame] = field(default_factory=dict)
    # {group_name: DataFrame(n_events × event_time)] 用于 debug


# ══════════════════════════════════════════════════════════════════
# 事件研究分析器
# ══════════════════════════════════════════════════════════════════


class EventStudyAnalyzer:
    """事件研究核心分析器"""

    def __init__(self, config: EventStudyConfig) -> None:
        self.config = config

    def run(
        self,
        returns_panel: pd.DataFrame,  # date × symbol 日收益矩阵
        factor_panel: pd.DataFrame,  # date × symbol 因子值（暴露分类）
        group_mapping: dict[int, str],  # {factor_value: group_name}
        benchmark_returns: pd.Series | None = None,  # 市场指数日收益
    ) -> EventStudyResult:
        """主入口：按因子分组，计算各组 CAR/BHAR，做显著性检验

        Args:
            returns_panel: index=date, columns=symbol, values=daily return
            factor_panel: index=date, columns=symbol, values=factor/exposure value
            group_mapping: e.g. {1: "真受益", 0: "伪暴露", -1: "真受损"}
            benchmark_returns: 市场基准收益（market model 需要）

        Returns:
            EventStudyResult
        """
        # 行业/常数均值基准方法预留 stub
        if self.config.benchmark_method not in ("market",):
            raise NotImplementedError(
                f"benchmark_method '{self.config.benchmark_method}' not implemented; only 'market' is supported"
            )

        result = EventStudyResult()

        if self.config.benchmark_method == "market" and benchmark_returns is None:
            msg = "market model requires benchmark_returns"
            raise ValueError(msg)

        # 按 factor 分组
        event_time_index = pd.RangeIndex(
            -self.config.pre_window,
            self.config.post_window + 1,
            name="event_time",
        )

        stats_rows = []
        for group_value, group_name in group_mapping.items():
            # 获取该组的事件
            group_events = self._filter_group_events(
                factor_panel,
                group_value,
            )
            if group_events.empty:
                logger.warning("No events found for group '%s'", group_name)
                continue

            logger.info(
                "Processing group '%s': %d events",
                group_name,
                len(group_events),
            )

            # 构建 CAR 矩阵
            car_matrices: list[pd.Series] = []
            bhar_values: list[float] = []

            for _, event in group_events.iterrows():
                symbol = event["symbol"]
                event_date = event["event_date"]

                if symbol not in returns_panel.columns:
                    continue

                # 确定事件前后日期窗口
                try:
                    symbol_returns = returns_panel[symbol].dropna()
                    event_idx = symbol_returns.index.get_loc(event_date)
                except (KeyError, TypeError):
                    continue

                pre_start = max(0, event_idx - self.config.pre_window)
                post_end = min(
                    len(symbol_returns) - 1,
                    event_idx + self.config.post_window,
                )
                est_start = max(
                    0,
                    event_idx - self.config.estimation_window - self.config.pre_window,
                )
                est_end = max(0, event_idx - self.config.pre_window - 1)

                if est_end - est_start + 1 < self.config.min_estimation_days:
                    continue

                # 估计窗口
                est_returns = symbol_returns.iloc[est_start : est_end + 1]
                bench = benchmark_returns if benchmark_returns is not None else None
                if bench is not None:
                    bench_est = bench.reindex(est_returns.index).dropna()
                    if len(bench_est) < self.config.min_estimation_days:
                        continue
                    common_idx = est_returns.index.intersection(bench_est.index)
                    est_returns = est_returns.loc[common_idx]
                    bench_est = bench_est.loc[common_idx]
                else:
                    bench_est = None

                # 事件窗口
                event_returns = symbol_returns.iloc[pre_start : post_end + 1]
                if bench is not None:
                    bench_event = bench.reindex(event_returns.index)
                else:
                    bench_event = None

                # 计算异常收益
                ar = self.compute_abnormal_returns(
                    est_returns.values,
                    event_returns.values,
                    bench_est.values if bench_est is not None else None,
                    bench_event.values if bench_event is not None else None,
                )
                if ar is None:
                    continue

                car = np.cumsum(ar)

                # 对齐到事件时间轴
                car_idx = pd.RangeIndex(
                    -self.config.pre_window,
                    -self.config.pre_window + len(car),
                    name="event_time",
                )
                car_series = pd.Series(car, index=car_idx)
                car_matrices.append(car_series)

                # BHAR
                if bench_event is not None and len(bench_event) >= len(event_returns):
                    bh = self.compute_bhar(
                        event_returns.values,
                        bench_event.values[: len(event_returns)],
                    )
                    bhar_values.append(bh)
                else:
                    bhar_values.append(np.nan)

            if not car_matrices:
                logger.warning("No valid CAR for group '%s'", group_name)
                continue

            # 对齐所有 CAR 到共同事件时间
            aligned_cars = []
            for cs in car_matrices:
                aligned_cars.append(cs.reindex(event_time_index))

            car_df = pd.concat(aligned_cars, axis=1, ignore_index=True)

            # 统计
            mean_car = car_df.mean(axis=1)
            n_events = car_df.shape[1]
            se_car = car_df.std(axis=1, ddof=1) / np.sqrt(n_events)
            car_t = mean_car / se_car.replace(0, np.nan)
            car_p = 2 * (1 - t_dist.cdf(np.abs(car_t), df=n_events - 1))
            if not isinstance(car_p, pd.Series):
                car_p = pd.Series(car_p, index=car_t.index)

            mean_bhar = np.nanmean(bhar_values) if bhar_values else np.nan
            bhar_se = (
                np.nanstd(bhar_values, ddof=1) / np.sqrt(len(bhar_values))
                if len(bhar_values) > 1
                else 0
            )
            bhar_t_val = mean_bhar / bhar_se if bhar_se > 0 else 0
            bhar_p_val = (
                2 * (1 - t_dist.cdf(abs(bhar_t_val), df=len(bhar_values) - 1))
                if len(bhar_values) > 1
                else 1.0
            )

            positive_ratio = np.mean(mean_car > 0)

            result.car_series[group_name] = mean_car
            result.car_matrix[group_name] = car_df

            # BHAR 在最终事件时间点
            bhar_at_end = pd.Series(
                np.nanmean([b for b in bhar_values if not np.isnan(b)])
                if any(not np.isnan(b) for b in bhar_values)
                else np.nan,
                index=event_time_index,
            )
            bhar_at_end.iloc[1:] = np.nan
            result.bhar_series[group_name] = bhar_at_end

            # 构建当前组的统计行（在循环内执行）
            stats_rows.append(
                {
                    "group": group_name,
                    "n_events": car_df.shape[1],
                    "mean_car": float(mean_car.iloc[-1])
                    if len(mean_car) > 0
                    else np.nan,
                    "car_t": float(car_t.iloc[-1]) if len(car_t) > 0 else np.nan,
                    "car_p": float(car_p.iloc[-1]) if len(car_p) > 0 else np.nan,
                    "mean_bhar": mean_bhar if not np.isnan(mean_bhar) else np.nan,
                    "positive_ratio": float(positive_ratio),
                }
            )

        # 组装 stats DataFrame
        result.stats = pd.DataFrame(stats_rows) if stats_rows else pd.DataFrame()

        # 组间差异检验
        if len(result.car_series) >= 2:
            groups = list(result.car_series.keys())
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    g1, g2 = groups[i], groups[j]
                    diff_result = self.compare_groups(result, g1, g2)
                    if diff_result:
                        result.cross_sectional_test[f"{g1}_vs_{g2}"] = diff_result

        return result

    def _filter_group_events(
        self,
        factor_panel: pd.DataFrame,
        group_value: int,
    ) -> pd.DataFrame:
        """从 factor_panel 中筛选指定因子值的事件

        使用阈值穿越检测：仅当因子值从其他值穿越到 group_value 时触发事件。
        这样可以避免为每个日期都生成事件。

        Returns:
            DataFrame: symbol, event_date, event_type
            按 event_date 排序
        """
        events = []
        # 每个 symbol 独立检测穿越
        for sym in factor_panel.columns:
            series = factor_panel[sym]
            prev_val = None
            for date, val in series.items():
                if (
                    val == group_value
                    and prev_val is not None
                    and prev_val != group_value
                ):
                    events.append(
                        {
                            "symbol": sym,
                            "event_date": date,
                            "event_type": f"factor_{group_value}",
                        }
                    )
                prev_val = val
        return pd.DataFrame(events)

    def compute_abnormal_returns(
        self,
        est_returns: np.ndarray,
        event_returns: np.ndarray,
        est_benchmark: np.ndarray | None = None,
        event_benchmark: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """计算异常收益 (Abnormal Returns)

        market model: AR = R_i - (alpha + beta * R_m)
        无基准时：AR = R_i (constant mean return)

        Args:
            est_returns: 估计窗口收益率序列
            event_returns: 事件窗口收益率序列
            est_benchmark: 估计窗口基准收益率
            event_benchmark: 事件窗口基准收益率

        Returns:
            AR 序列
        """
        try:
            if est_benchmark is not None and self.config.benchmark_method == "market":
                import statsmodels.api as sm

                X = sm.add_constant(est_benchmark)
                model = sm.OLS(est_returns, X).fit()
                _alpha, _beta = model.params

                X_event = sm.add_constant(event_benchmark)
                expected = model.predict(X_event)
                ar = event_returns - expected
            else:
                # constant mean return model
                mean_ret = np.nanmean(est_returns)
                ar = event_returns - mean_ret

            return ar

        except Exception as e:
            logger.debug("AR computation failed: %s", e)
            return None

    def compute_car(self, ar_series: pd.Series) -> pd.Series:
        """累计异常收益 CAR = ∑ AR"""
        return ar_series.cumsum()

    def compute_bhar(
        self,
        returns: np.ndarray,
        benchmark_returns: np.ndarray,
    ) -> float:
        """持有期异常收益 BHAR = (1+R_i)连乘积 - (1+R_m)连乘积"""
        stock_bh = np.prod(1 + returns) - 1
        bench_bh = np.prod(1 + benchmark_returns) - 1
        return float(stock_bh - bench_bh)

    def patell_z_test(
        self,
        car_matrix: pd.DataFrame,
        ar_std: pd.Series | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Patell Z 检验 — 标准化异常收益的横截面检验

        Args:
            car_matrix: DataFrame(event_time × events), CAR values
            ar_std: 估计窗口残差标准差

        Returns:
            z_stat, p_value arrays for each event_time
        """
        if ar_std is None:
            std_car = car_matrix.div(
                car_matrix.std(axis=1, ddof=1).replace(0, np.nan), axis=0
            )
        else:
            std_car = car_matrix.div(ar_std.values[:, np.newaxis], axis=0)

        n = std_car.shape[1]
        z = std_car.mean(axis=1) * np.sqrt(n)
        p_value = 2 * (1 - norm.cdf(np.abs(z)))
        return np.asarray(z), np.asarray(p_value)

    def bmp_test(
        self,
        ar_data: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """BMP (Boehmer-Musumeci-Poulsen) 检验

        允许事件导致的方差增加，比 Patell 更保守。
        """
        n = ar_data.shape[1]
        sar = ar_data.div(ar_data.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
        t_stats = sar.mean(axis=1) / (sar.std(axis=1, ddof=1) / np.sqrt(n)).replace(
            0, np.nan
        )
        p_values = 2 * (1 - t_dist.cdf(np.abs(t_stats), df=n - 1))
        return np.asarray(t_stats), np.asarray(p_values)

    def compare_groups(
        self,
        result: EventStudyResult,
        group_a: str,
        group_b: str,
    ) -> dict[str, Any]:
        """检验 group_a 的 CAR 是否显著大于 group_b

        Returns:
            dict: mean_car_diff, t_stat, p_value, significant
        """
        if group_a not in result.car_series or group_b not in result.car_series:
            return {}

        car_a = result.car_series[group_a]
        car_b = result.car_series[group_b]

        diff = car_a - car_b
        diff = diff.dropna()

        if len(diff) < 2:
            return {}

        t_stat = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        t_stat = 0.0 if np.isnan(t_stat) else float(t_stat)
        p_val = 2 * (1 - t_dist.cdf(abs(t_stat), df=len(diff) - 1))

        return {
            "mean_car_diff": float(diff.mean()),
            "t_stat": t_stat,
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
        }

    def plot(
        self,
        result: EventStudyResult,
        output_path: str,
    ) -> None:
        """输出事件研究可视化

        3×2 矩阵图：
            (0,0) CAR 曲线
            (0,1) CAR Spread 差值
            (0,2) BHAR 分布直方图
            (1,0) CAR 热力图
            (1,1) 统计表
            (1,2) 组间差异检验
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available, skipping event study plot")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # (0,0) CAR 曲线
        for group, car in result.car_series.items():
            axes[0, 0].plot(car.index, car.values, label=group, linewidth=2)
        axes[0, 0].axhline(0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 0].axvline(0, color="black", linestyle=":", alpha=0.3)
        axes[0, 0].set_title("CAR by Group", fontsize=12)
        axes[0, 0].set_xlabel("Event Time (days)")
        axes[0, 0].set_ylabel("Cumulative Abnormal Return")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # (0,1) CAR Spread
        if len(result.car_series) >= 2:
            groups = list(result.car_series.keys())
            g1, g2 = groups[0], groups[1]
            spread = result.car_series[g1] - result.car_series[g2]
            axes[0, 1].plot(spread.index, spread.values, color="darkgreen", linewidth=2)
            axes[0, 1].fill_between(
                spread.index,
                0,
                spread.values,
                alpha=0.3,
                color="green",
            )
            axes[0, 1].axhline(0, color="gray", linestyle="--", alpha=0.5)
            axes[0, 1].set_title(f"CAR Spread ({g1} - {g2})", fontsize=12)
            axes[0, 1].set_xlabel("Event Time (days)")
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, "Need ≥2 groups", ha="center", va="center")

        # (0,2) BHAR 分布
        for group, bhar in result.bhar_series.items():
            bhar_vals = bhar.dropna().values
            if len(bhar_vals) > 0:
                axes[0, 2].hist(bhar_vals, alpha=0.5, label=group, bins=20)
        axes[0, 2].axvline(0, color="gray", linestyle="--", alpha=0.5)
        axes[0, 2].set_title("BHAR Distribution", fontsize=12)
        axes[0, 2].legend()
        axes[0, 2].set_xlabel("Buy-and-Hold Abnormal Return")

        # (1,0) CAR 热力图
        if result.car_series:
            car_df = pd.DataFrame(
                {g: result.car_series[g].to_numpy() for g in result.car_series},
                index=next(iter(result.car_series.values())).index,
            )
            im = axes[1, 0].imshow(
                car_df.values.T,
                aspect="auto",
                cmap="RdBu_r",
            )
            axes[1, 0].set_yticks(range(len(car_df.columns)))
            axes[1, 0].set_yticklabels(car_df.columns)
            axes[1, 0].set_title("CAR Heatmap", fontsize=12)
            axes[1, 0].set_xlabel("Event Time")
            plt.colorbar(im, ax=axes[1, 0])

        # (1,1) 统计表
        if not result.stats.empty:
            table_data = result.stats.round(4)
            axes[1, 1].axis("tight")
            axes[1, 1].axis("off")
            table = axes[1, 1].table(
                cellText=table_data.values,
                colLabels=table_data.columns,
                cellLoc="center",
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            axes[1, 1].set_title("Statistics Summary", fontsize=12)
        else:
            axes[1, 1].text(0.5, 0.5, "No stats", ha="center", va="center")
            axes[1, 1].axis("off")

        # (1,2) 组间差异
        diff_text = ""
        for key, val in result.cross_sectional_test.items():
            sig = "*** " if val.get("significant") else ""
            diff_text += (
                f"{sig}{key}:\n"
                f"  diff={val.get('mean_car_diff', '?'):.4f}\n"
                f"  t={val.get('t_stat', '?'):.3f}, "
                f"p={val.get('p_value', '?'):.4f}\n"
            )
        if diff_text:
            axes[1, 2].text(
                0.1, 0.5, diff_text, fontsize=10, va="center", family="monospace"
            )
        else:
            axes[1, 2].text(0.5, 0.5, "No group comparison", ha="center", va="center")
        axes[1, 2].set_title("Cross-Group Tests", fontsize=12)
        axes[1, 2].axis("off")

        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Event study plot saved to %s", output_path)
