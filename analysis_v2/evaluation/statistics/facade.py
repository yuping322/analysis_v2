"""FactorEval — statistics/ 的薄门面。

包装 evaluation/statistics/ 下的现有实现，提供一致的调用签名。
所有方法接受统一的 DataFrame(date×symbol) 格式输入。

算单项指标（IC/IR/quality/...）用这里；走完整评估流程（FactorSpec→Certificate）
用 analysis_v2.evaluation.reporting.unified.UnifiedEvaluator。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


class FactorEval:
    """统一因子评估入口。

    用法:
        eval = FactorEval()
        ic_series = eval.ic(factor_panel, returns_panel)
        ic_ir = eval.ir(ic_series, window=60)
        stats = eval.quality(factor_panel)
        ls_returns = eval.long_short(factor_panel, returns_panel)
        sig = eval.significance(ls_returns)
    """

    # ── IC / IR ──────────────────────────────────────────────────

    @staticmethod
    def ic(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        method: str = "rank",
        min_stocks: int = 30,
        signal_delay: int = 0,
    ) -> pd.Series:
        """计算每日截面 IC。

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol 日收益率面板
            method: "rank" → Spearman, "pearson" → Pearson
            min_stocks: 每日最少股票数，低于此返回 NaN
            signal_delay: 信号延迟天数 (默认 0)。
                - 0: factor 在 T 收盘可观察 → 用 returns[T+1] 算 forward return
                  (适合 close-to-close 已知的量价/估值因子)
                - 1: factor 在 T 收盘后发布 → 实际只能在 T+1 收盘成交,
                  应使用 returns[T+2] 与 factor[T] 对齐 (避免 1-day 前视偏差)
                  (适合龙虎榜 / 跌停池 / 大宗交易 / T 收盘后公告类因子)

        Returns:
            Series(index=date, values=day IC)
        """
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")
        if signal_delay > 0:
            # 因子发布日 T 与 forward return T+1+delay 对齐: 把 factor 向前 shift delay 天
            # factor[T] 对应 returns[T+1+delay], 等价于把 factor.shift(signal_delay)[T+delay]
            # 与 returns[T+delay] 配对 — 即先把 factor 向后移动, IC 用未延迟的 returns
            factor = factor.shift(signal_delay)
        return cross_sectional_ic(factor, returns, method=method, min_stocks=min_stocks)

    @staticmethod
    def ir(ic_series: pd.Series, window: int = 60) -> pd.Series:
        """滚动 IR = rolling_mean(IC) / rolling_std(IC) * sqrt(window)。

        min_periods 自适应：window>=20 用 window//4，否则用 window//2，保证短窗口也有值。
        """
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        min_periods = max(2, window // 4) if window >= 20 else max(2, window // 2)
        rm = ic_series.rolling(window, min_periods=min_periods).mean()
        rs = ic_series.rolling(window, min_periods=min_periods).std()
        ir_series = rm / rs.replace(0, np.nan) * np.sqrt(window)
        return ir_series.clip(lower=-1e6, upper=1e6)

    @staticmethod
    def ic_summary(ic_series: pd.Series) -> dict[str, float]:
        """IC 统计摘要。

        Returns:
            主键 (facade 风格):
                {mean_ic, std_ic, ir, true_ir, t_stat, p_value, pos_pct, n_days}
            兼容键 (与 analysis_v2.core.ic_core.ic_summary 对齐):
                {ic_mean, ic_std, ic_ir, true_ic_ir, ic_positive_ratio, ic_significance}

        字段语义说明:
            - ``ir`` / ``ic_ir``: 兼容旧调用方的"IR-t-stat 复合指标",
              实际值 = ``mean/std * sqrt(N)`` 即 t 统计量。
              保留此字段以避免破坏 ~30 个已有调用点的阈值逻辑,
              **不应**再用于新代码 — 新代码请用 ``t_stat`` 或 ``true_ir``。
            - ``true_ir`` / ``true_ic_ir``: 真正的 IC Information Ratio = ``mean/std``,
              无样本量放大, 跨样本可比。推荐用作因子排序的稳定性指标。
            - ``t_stat``: scipy ttest_1samp 返回的 t 统计量, 与 ``ir`` 数值等价
              (仅 round 4 精度差异), 显式字段供新代码使用。
        """
        ic_clean = ic_series.dropna()
        if len(ic_clean) < 5:
            return {
                "mean_ic": np.nan,
                "std_ic": np.nan,
                "ir": np.nan,
                "true_ir": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "pos_pct": np.nan,
                "n_days": 0,
                "ic_mean": np.nan,
                "ic_std": np.nan,
                "ic_ir": np.nan,
                "true_ic_ir": np.nan,
                "ic_positive_ratio": np.nan,
                "ic_significance": np.nan,
            }
        mean_ic = float(ic_clean.mean())
        std_ic = float(ic_clean.std())
        # legacy ir 字段: mean/std * sqrt(N), 实际是 t-stat 的近似。
        # 旧调用方依赖此值做阈值筛选 (>=2.0 / 3.0), 保留语义不动。
        ir_val = float(mean_ic / std_ic * np.sqrt(len(ic_clean))) if std_ic > 0 else 0.0
        # 新增 true_ir: 真 IR = mean/std, 无 sqrt(N) 放大, 跨样本可比。
        true_ir_val = float(mean_ic / std_ic) if std_ic > 0 else 0.0
        from scipy import stats as sp_stats

        t_stat, p_val = sp_stats.ttest_1samp(ic_clean, 0)
        pos_pct = float((ic_clean > 0).mean())
        return {
            "mean_ic": round(mean_ic, 6),
            "std_ic": round(std_ic, 6),
            "ir": round(ir_val, 4),
            "true_ir": round(true_ir_val, 4),
            "t_stat": round(float(t_stat), 4),
            "p_value": round(float(p_val), 6),
            "pos_pct": round(pos_pct, 4),
            "n_days": len(ic_clean),
            # 兼容键（与 core.ic_core.ic_summary 对齐，方便第三方脚本迁移）
            "ic_mean": round(mean_ic, 6),
            "ic_std": round(std_ic, 6),
            "ic_ir": round(ir_val, 4),
            "true_ic_ir": round(true_ir_val, 4),
            "ic_positive_ratio": round(pos_pct, 4),
            "ic_significance": round(float(p_val), 6),
        }

    @staticmethod
    def ic_decay(
        factor: pd.DataFrame,
        close: pd.DataFrame,
        max_lag: int = 5,
        method: str = "rank",
        min_stocks: int = 5,
        signal_delay: int = 0,
    ) -> pd.DataFrame:
        """IC 衰减 — 不同 forward lag 下因子对收益的预测能力。

        Args:
            factor: date×symbol 因子面板
            close: date×symbol 收盘价面板
            max_lag: 最大前瞻 lag 天数
            method: IC 计算方法 ("rank" / "pearson")
            min_stocks: 每日截面最少股票数
            signal_delay: 信号延迟天数 (默认 0)。``FactorEval.ic`` 文档同义;
                lag k 处的 forward return 仍为 ``close.shift(-(k+signal_delay))/close - 1``。

        Returns:
            DataFrame(index=1..max_lag, columns=[ic_mean, ic_std, ic_pos_pct, n_days])
        """
        if max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {max_lag}")
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")

        common_dates = factor.index.intersection(close.index)
        common_symbols = factor.columns.intersection(close.columns).unique()
        if len(common_dates) == 0 or len(common_symbols) == 0:
            return pd.DataFrame(columns=["ic_mean", "ic_std", "ic_pos_pct", "n_days"])

        factor = factor.loc[common_dates, common_symbols]
        close = close.loc[common_dates, common_symbols]

        # 自适应 min_stocks：数据本身不够时自动降低
        n_available = len(common_symbols)
        actual_min_stocks = min(min_stocks, max(2, n_available - 2))

        rows: list[dict[str, float | int]] = []
        for lag in range(1, max_lag + 1):
            # Bug 7: forward return = close[t+lag+delay]/close[t] - 1
            # signal_delay=0 时, 等价 close.shift(-lag)/close - 1
            # signal_delay>0 时, 因子发布后须延迟 delay 天成交, forward return 整体后移
            effective_lag = lag + signal_delay
            fwd_ret = close.shift(-effective_lag) / close - 1
            ic_series = cross_sectional_ic(
                factor, fwd_ret, method=method, min_stocks=actual_min_stocks
            )
            valid = ic_series.dropna()
            if len(valid) == 0:
                rows.append(
                    {
                        "ic_mean": float("nan"),
                        "ic_std": float("nan"),
                        "ic_pos_pct": float("nan"),
                        "n_days": 0,
                    }
                )
            else:
                rows.append(
                    {
                        "ic_mean": float(valid.mean()),
                        "ic_std": float(valid.std()) if len(valid) > 1 else 0.0,
                        "ic_pos_pct": float((valid > 0).mean()),
                        "n_days": len(valid),
                    }
                )

        return pd.DataFrame(rows, index=range(1, max_lag + 1))

    # ── 因子质量 ──────────────────────────────────────────────────

    @staticmethod
    def quality(factor: pd.DataFrame) -> dict[str, Any]:
        """因子质量检查。

        Returns:
            {coverage, nan_ratio, n_symbols, n_dates,
             has_inf, pct_outlier, min, max, mean, std}
        """
        if factor.empty:
            return {
                "coverage": 0.0,
                "nan_ratio": 1.0,
                "n_symbols": 0,
                "n_dates": 0,
                "has_inf": False,
                "pct_outlier": 0.0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }

        total = factor.size
        n_valid = int(factor.notna().sum().sum())
        cov = n_valid / max(total, 1)
        nan_ratio = 1.0 - cov

        values = factor.values.flatten()
        values = values[~np.isnan(values)]

        if len(values) == 0:
            return {
                "coverage": 0.0,
                "nan_ratio": 1.0,
                "n_symbols": 0,
                "n_dates": 0,
                "has_inf": False,
                "pct_outlier": 0.0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }

        has_inf = bool(np.isinf(values).any())
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return {
                "coverage": round(cov, 4),
                "nan_ratio": round(nan_ratio, 4),
                "n_symbols": factor.shape[1],
                "n_dates": factor.shape[0],
                "has_inf": True,
                "pct_outlier": 0.0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }

        q1, q3 = np.percentile(finite, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
        n_outlier = int(((finite < lower) | (finite > upper)).sum())
        pct_out = n_outlier / max(len(finite), 1)

        return {
            "coverage": round(cov, 4),
            "nan_ratio": round(nan_ratio, 4),
            "n_symbols": factor.shape[1],
            "n_dates": factor.shape[0],
            "has_inf": has_inf,
            "pct_outlier": round(pct_out, 4),
            "min": round(float(finite.min()), 6),
            "max": round(float(finite.max()), 6),
            "mean": round(float(finite.mean()), 6),
            "std": round(float(finite.std()), 6),
        }

    # ── Long-Short 组合收益 ──────────────────────────────────────

    @staticmethod
    def long_short(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        n_groups: int = 10,
        signal_delay: int = 0,
    ) -> pd.Series:
        """Long-Short 组合日收益（多 - 空）。

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol 日收益率面板
            n_groups: 分组数（默认 10 = 十分位）
            signal_delay: 信号延迟天数 (默认 0)。``FactorEval.ic`` 文档同义。

        Returns:
            Series(index=date, values=long_short_daily_return)

        Notes:
            ``ls_cum_return`` / ``ls_mean`` 等下游统计是 ``paper PnL``: 不计交易成本、
            借券费用、停牌 / T+1 限制、冲击成本。对稀疏因子 (如龙虎榜) 或 alpha decay
            快的因子, 净值复利会给出不可达的天文数字, 仅用于排序/筛选, **不可直接
            作为实盘预期收益**。请用 ``backtesting/`` 下完整引擎做实盘可执行性验证。
        """
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")
        if signal_delay > 0:
            factor = factor.shift(signal_delay)
        # 稀疏因子的自适应降级: 当每日非 NaN 中位数 < n_groups*2 时, 减少分组数,
        # 避免每组 < 2 只股票导致 long/short 集中风险被放大。
        n_per_day_median = int(factor.notna().sum(axis=1).median())
        effective_n_groups = n_groups
        # 至少 2 组, 至多保持调用方指定的 n_groups
        while effective_n_groups > 2 and n_per_day_median < effective_n_groups * 4:
            effective_n_groups -= 1
        if effective_n_groups != n_groups:
            logger.info(
                f"long_short: n_groups auto {n_groups}→{effective_n_groups} "
                f"(median non-NaN per day = {n_per_day_median})"
            )

        common_dates = factor.index.intersection(returns.index)
        common_symbols = factor.columns.intersection(returns.columns)
        factor = factor.loc[common_dates, common_symbols]
        returns = returns.loc[common_dates, common_symbols]

        ls_returns = []
        for dt in common_dates:
            f = factor.loc[dt].dropna().sort_values()
            r = returns.loc[dt]
            if len(f) < effective_n_groups * 2:
                ls_returns.append(np.nan)
                continue
            n_per_group = len(f) // effective_n_groups
            long_idx = f.index[-n_per_group:]
            short_idx = f.index[:n_per_group]
            ls_returns.append(float(r[long_idx].mean() - r[short_idx].mean()))

        return pd.Series(index=common_dates, data=ls_returns, name="long_short")

    # ── 显著性检验 ────────────────────────────────────────────────

    @staticmethod
    def significance(
        daily_returns: pd.DataFrame | pd.Series,
        method: str = "ttest",
    ) -> pd.DataFrame:
        """对维度/因子日收益序列做显著性检验。

        Args:
            daily_returns: DataFrame(date × dimension) 或 Series(index=date)
            method: "ttest" — t 检验, "fdr" — + FDR 校正

        Returns:
            DataFrame(index=dimension, columns=[mean, t, p, fdr_sig, nom_sig, ...])
        """
        from scipy import stats as sp_stats

        if isinstance(daily_returns, pd.Series):
            daily_returns = daily_returns.to_frame("factor")

        results = []
        for col in daily_returns.columns:
            s = daily_returns[col].dropna()
            if len(s) < 5:
                results.append(
                    {"dim": col, "mean": np.nan, "t": np.nan, "p": np.nan, "n": 0}
                )
                continue
            t_stat, p_val = sp_stats.ttest_1samp(s, 0)
            results.append(
                {
                    "dim": col,
                    "mean": float(s.mean()),
                    "t": float(t_stat),
                    "p": float(p_val),
                    "n": len(s),
                }
            )

        sig_df = pd.DataFrame(results)

        if method == "fdr" and not sig_df.empty:
            sig_df = FactorEval._apply_fdr(sig_df)

        return sig_df

    @staticmethod
    def _apply_fdr(df: pd.DataFrame) -> pd.DataFrame:
        """Benjamini-Hochberg FDR 校正（委托 FDRController）。"""
        from analysis_v2.evaluation.statistics.significance.fdr import FDRController

        df = df.copy()
        df["nom_sig"] = df["p"] < 0.05
        valid = df["p"].notna()
        n_valid = valid.sum()
        if n_valid < 2:
            df["fdr_sig"] = df["nom_sig"]
            return df

        p_vals = df.loc[valid, "p"].values
        controller = FDRController({"alpha": 0.05})
        result = controller.correct_multiple_testing(
            p_vals.tolist(), method="benjamini_hochberg"
        )

        fdr_result = np.full(len(df), False)
        fdr_result[valid] = result.rejected
        df["fdr_sig"] = fdr_result
        return df

    # ── 分组收益 ──────────────────────────────────────────────────

    @staticmethod
    def group_returns(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        n_groups: int = 5,
        signal_delay: int = 0,
    ) -> pd.DataFrame:
        """分组收益分析（五分位/十分位）。

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol 日收益率面板
            n_groups: 分组数
            signal_delay: 信号延迟天数 (默认 0)。``FactorEval.ic`` 文档同义。

        Returns:
            DataFrame(index=group, columns=[mean, std, sharpe, n_dates, ...])

        Notes:
            ``cum_return`` 字段为 ``paper PnL``: 不计交易成本/停牌/冲击成本,
            仅作因子单调性可视化用, 不可作为实盘预期收益。
        """
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")
        if signal_delay > 0:
            factor = factor.shift(signal_delay)
        common_dates = factor.index.intersection(returns.index)
        common_symbols = factor.columns.intersection(returns.columns)
        factor = factor.loc[common_dates, common_symbols]
        returns = returns.loc[common_dates, common_symbols]

        group_labels = range(n_groups)
        group_returns: dict[int, list[float]] = {g: [] for g in group_labels}

        for dt in common_dates:
            f = factor.loc[dt].dropna()
            r = returns.loc[dt]
            common = f.index.intersection(r.index)
            if len(common) < n_groups * 2:
                continue
            f = f[common]
            r = r[common]
            # Rank into groups
            ranks = f.rank(method="first")
            bins = (
                pd.qcut(ranks, n_groups, labels=group_labels)
                if len(f) >= n_groups
                else None
            )
            if bins is None:
                continue
            for g in group_labels:
                mask = bins == g
                g_ret = float(r[mask].mean())
                group_returns[g].append(g_ret)

        rows = []
        for g in group_labels:
            vals = np.array(group_returns[g])
            if len(vals) < 3:
                continue
            # Skip NaN daily returns (e.g. halted stock); use nanmean for robustness.
            n_valid = int(np.sum(~np.isnan(vals)))
            if n_valid < 3:
                continue
            valid_vals = vals[~np.isnan(vals)]
            std_val = float(valid_vals.std())
            rows.append(
                {
                    "group": g,
                    "mean": float(valid_vals.mean()),
                    "std": std_val,
                    "sharpe": float(valid_vals.mean() / std_val * np.sqrt(252))
                    if std_val > 0
                    else 0.0,
                    "n_dates": len(valid_vals),
                    "cum_return": float(np.prod(1 + valid_vals) - 1),
                }
            )

        result = pd.DataFrame(rows)
        if not result.empty:
            result["monotonicity"] = (
                result["mean"].is_monotonic_increasing if len(result) > 1 else True
            )
        return result

    @staticmethod
    def compute_decay_weights(
        factor_panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
        weights: dict[str, float] | None = None,
        decay_lookback: int = 5,
        min_weight: float = 0.0,
        **decay_kwargs: Any,
    ) -> dict[str, float]:
        """衰减感知权重调整。

        对每个因子计算 cusum 衰减信号, 将近期触发衰减的因子降权,
        未触发的因子重新分配权重。

        Args:
            factor_panels: {因子名: date×symbol 面板}
            returns: date×symbol 日收益率面板
            weights: 原始权重 dict {因子名: 权重}, 默认等权
            decay_lookback: 检查过去几天内的衰减信号
            min_weight: 衰减后最小权重 (默认 0 = 完全剔除)
            **decay_kwargs: 传给 decay_detector 的参数

        Returns:
            dict[str, float]: 调整后的权重 {因子名: 权重}
        """
        names = list(factor_panels.keys())
        if not names:
            return {}

        if weights is None:
            weights = {n: 1.0 / len(names) for n in names}

        decay_flags: dict[str, pd.Series] = {}
        for name in names:
            panel = factor_panels[name]
            try:
                dd = FactorEval.decay_detector(panel, returns, **decay_kwargs)
                decay_flags[name] = dd["decay_flag"]
            except Exception:
                decay_flags[name] = pd.Series(dtype=bool)

        # Latest decay state per factor
        adj_weights = {}
        for name in names:
            w = weights.get(name, 0.0)
            flag = decay_flags.get(name, pd.Series(dtype=bool))
            recent_decay = flag.tail(decay_lookback).any() if len(flag) > 0 else False
            adj_weights[name] = min_weight if recent_decay else w

        # Re-normalize
        total = sum(adj_weights.values())
        if total <= 0:
            return {n: 1.0 / len(names) for n in names}
        return {n: w / total for n, w in adj_weights.items()}

    @staticmethod
    def decay_detector(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        ic_window: int = 20,
        velocity_window: int = 20,
        cusum_threshold: float = 0.02,
        min_stocks: int = 30,
    ) -> pd.DataFrame:
        """因子衰退检测 (IC_velocity + cusum).

        QuantGPT Governor 方法:
          IC_velocity = IC(t) - IC(t-window)  — IC 动量
          cusum = Σ max(0, -IC_velocity)      — 负向累计和
          当 cusum > threshold → 因子衰退, 缩减权重

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol 日收益率面板
            ic_window: 计算 IC 的滚动窗口
            velocity_window: IC_velocity 窗口
            cusum_threshold: cusum 触发阈值
            min_stocks: 每日最少股票数

        Returns:
            DataFrame(index=date, columns=[ic, ic_velocity, cusum, decay_flag])
        """
        ic = FactorEval.ic(factor, returns, min_stocks=min_stocks)
        ic_ma = ic.rolling(ic_window, min_periods=ic_window // 2).mean()
        ic_velocity = ic_ma.diff(velocity_window)
        cusum = ic_velocity.clip(upper=0).abs().cumsum()
        decay_flag = cusum > cusum_threshold

        return pd.DataFrame(
            {
                "ic": ic,
                "ic_ma": ic_ma,
                "ic_velocity": ic_velocity,
                "cusum": cusum,
                "decay_flag": decay_flag,
            }
        )

    # ── Neutralized IC ────────────────────────────────────────────

    @staticmethod
    def neutralized_ic(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        sector_panel: pd.DataFrame,
        method: str = "rank",
        signal_delay: int = 0,
    ) -> pd.Series:
        """行业中性化后的截面 IC（仅行业，不含市值中性化）。

        对每个日期按 sector 分组, 减去组内因子均值得到残差, 再与
        forward returns 计算截面 IC。剔除行业暴露后的纯 alpha 能力。

        这是单指标速查工具（FactorEval 的定位见类文档字符串），不是
        `NeutralizedICGate` 实际使用的实现——那个 Gate 走的是
        `evaluation.statistics.ic.neutralized_ic.compute_neutralized_ic`，
        同时做行业 + log 市值中性化（回归剥离两个暴露，而不是只做行业分组
        去均值），是 protocol `statistical_tests.neutralized_ic` 真正认可的
        口径。这里只做行业中性化时，用这个方法即可；需要市值中性化时改用
        `compute_neutralized_ic`。

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol forward returns 面板
            sector_panel: date×symbol 行业代码面板 (字符串/类别)
            method: "rank" → Spearman, "pearson" → Pearson
            signal_delay: 信号延迟天数 (默认 0)。``FactorEval.ic`` 文档同义。

        Returns:
            Series(index=date, values=neutralized IC per date)

        Examples:
            >>> ic = FactorEval.neutralized_ic(factor, returns, sector)
        """
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")
        if signal_delay > 0:
            factor = factor.shift(signal_delay)
        common_dates = factor.index.intersection(returns.index).intersection(
            sector_panel.index
        )
        if len(common_dates) == 0:
            return pd.Series(dtype=float, name="neutralized_ic")

        results: dict[Any, float] = {}
        for dt in common_dates:
            f = factor.loc[dt]
            r = returns.loc[dt]
            s = sector_panel.loc[dt]
            common = f.index.intersection(r.index).intersection(s.index)
            if len(common) == 0:
                results[dt] = float("nan")
                continue
            f = f.loc[common]
            r = r.loc[common]
            s = s.loc[common]
            mask = f.notna() & r.notna() & s.notna()
            if mask.sum() == 0:
                results[dt] = float("nan")
                continue
            f = f[mask]
            r = r[mask]
            s = s[mask]
            res = f.astype(float).groupby(s).transform(lambda x: x - x.mean())
            ic_val = FactorEval.ic(
                res.to_frame(), r.to_frame(), method=method, min_stocks=30
            )
            results[dt] = float(ic_val.iloc[0]) if len(ic_val) > 0 else float("nan")

        return pd.Series(results, name="neutralized_ic")

    # ── Conditional IC ───────────────────────────────────────────

    @staticmethod
    def conditional_ic(
        factor: pd.DataFrame,
        returns: pd.DataFrame,
        condition_panel: pd.DataFrame,
        condition: str = ">0",
        method: str = "rank",
        signal_delay: int = 0,
    ) -> pd.Series:
        """条件子集上的截面 IC。

        按条件表达式筛选 condition_panel, 仅在满足条件的股票子集上
        计算截面 IC。要求每日至少 50 只满足条件的有效股票。

        Args:
            factor: date×symbol 因子面板
            returns: date×symbol forward returns 面板
            condition_panel: date×symbol 条件值面板
            condition: 比较表达式 (如 ">0", "<=0.5")
            method: "rank" → Spearman, "pearson" → Pearson
            signal_delay: 信号延迟天数 (默认 0)。``FactorEval.ic`` 文档同义。

        Returns:
            Series(index=date, values=conditional IC per date)

        Examples:
            >>> ic = FactorEval.conditional_ic(factor, returns, cond, ">0")
        """
        if not condition or not any(op in condition for op in (">", "<", "=", "!")):
            raise ValueError(f"invalid condition: {condition!r}")
        if signal_delay < 0:
            raise ValueError(f"signal_delay must be >= 0, got {signal_delay}")
        if signal_delay > 0:
            factor = factor.shift(signal_delay)

        common_dates = factor.index.intersection(returns.index).intersection(
            condition_panel.index
        )
        if len(common_dates) == 0:
            return pd.Series(dtype=float, name="conditional_ic")

        results: dict[Any, float] = {}
        for dt in common_dates:
            f = factor.loc[dt]
            r = returns.loc[dt]
            c = condition_panel.loc[dt]
            common = f.index.intersection(r.index).intersection(c.index)
            if len(common) == 0:
                results[dt] = float("nan")
                continue
            f = f.loc[common]
            r = r.loc[common]
            c = c.loc[common]
            try:
                mask = (
                    c.eval(f"@c {condition}".split("@c ")[1])
                    if False
                    else (pd.eval(f"c {condition}"))
                )
            except Exception:
                results[dt] = float("nan")
                continue
            mask = mask & f.notna() & r.notna()
            if mask.sum() < 50:
                results[dt] = float("nan")
                continue
            f_sel = f[mask].to_frame()
            r_sel = r[mask].to_frame()
            ic_val = FactorEval.ic(f_sel, r_sel, method=method, min_stocks=30)
            results[dt] = float(ic_val.iloc[0]) if len(ic_val) > 0 else float("nan")

        return pd.Series(results, name="conditional_ic")

    # ── Factor Correlation Matrix ────────────────────────────────

    @staticmethod
    def factor_correlation_matrix(
        factor_dict: dict[str, pd.DataFrame],
        method: str = "rank",
    ) -> pd.DataFrame:
        """多因子两两相关性矩阵。

        将每个 date×symbol 面板 stack 成单 Series, 对齐后计算两两相关性。
        method="rank" 时用 Spearman, 否则 Pearson。

        Args:
            factor_dict: {因子名: date×symbol 面板}
            method: "rank" → Spearman, "pearson" → Pearson

        Returns:
            DataFrame(index=factor_name, columns=factor_name, values=corr)

        Examples:
            >>> corr = FactorEval.factor_correlation_matrix(
            ...     {"ma5": ma5_panel, "macd": macd_panel}
            ... )
        """
        names = list(factor_dict.keys())
        n = len(names)
        if n == 0:
            return pd.DataFrame()
        if n == 1:
            return pd.DataFrame({names[0]: [1.0]}, index=names)

        stacked: dict[str, pd.Series] = {}
        for name in names:
            panel = factor_dict[name]
            if isinstance(panel.columns, pd.MultiIndex):
                s = panel.stack()
            else:
                s = panel.stack()
            s.name = name
            stacked[name] = s

        aligned = pd.concat(stacked.values(), axis=1)
        aligned.columns = names

        if method == "rank":
            aligned = aligned.rank()

        corr = aligned.corr(method="pearson")
        corr.index = names
        corr.columns = names
        return corr
