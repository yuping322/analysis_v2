"""Factor gauntlet — 因子「生成 → 评测 → 合成」流水线的可复用核心.

实现 CLAUDE.md 速查表的固定 pipeline（步骤 1-5），一次调用全部跑完，
输出逐阶段 pass/fail + 最终 verdict 的一页报告：

1. IC 初筛           FactorEval.ic / ic_summary
2. 逐年稳定          日 IC 按年分拆
3. Walk-Forward      walk_forward_backtest（多空回测适配器）
4. 单因子多空回测    FactorEval.long_short + calculate_metrics
5. 冗余度 + 组合对比 IC 序列相关性 + strategy_compose.compare_strategies

本模块只操作内存中的 date×symbol 面板，不做名称解析和数据加载 —
那些在 Layer 3 完成（``analysis_v2.api.factor_pipeline`` / CLI
``analysis-v2 research pipeline``）。因此可以直接喂合成数据做单测。

用法::

    from analysis_v2.backtesting.factor_gauntlet import run_factor_gauntlet

    report = run_factor_gauntlet(
        factor_panel, returns_panel,
        factor_name="my_factor",
        baseline_panels={"prod_low_close_var": ..., ...},
    )
    print(report.to_markdown())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from analysis_v2.backtesting.metrics import calculate_metrics
from analysis_v2.backtesting.strategy_compose import (
    Strategy,
    backtest_strategy,
    compose_factors,
)
from analysis_v2.backtesting.walk_forward import (
    WalkForwardConfig,
    walk_forward_backtest,
)
from analysis_v2.core.types import BacktestResult
from analysis_v2.evaluation.statistics.facade import FactorEval

logger = logging.getLogger(__name__)

# Verdicts（与 CLAUDE.md 流水线的分支一一对应）
VERDICT_REJECT_WEAK_IC = "reject_weak_ic"  # 弱预测，丢弃
VERDICT_HOLD_UNSTABLE = "hold_unstable"  # 年份不稳定，暂缓
VERDICT_HOLD_OVERFIT = "hold_overfit"  # 过拟合，暂缓
VERDICT_HOLD_WEAK_SELECTION = "hold_weak_selection"  # 选股能力弱，暂缓
VERDICT_REDUNDANT = "redundant"  # 与现有因子冗余，不加入
VERDICT_ACCEPT_REPLACE = "accept_replace"  # 替代最弱因子后夏普提升
VERDICT_ACCEPT_ADD = "accept_add"  # 加入后组合 IC 提升
VERDICT_BACKUP = "backup"  # 通过评测但未改善组合，存为备选
VERDICT_PASSED = "passed_gauntlet"  # 通过评测（未提供基准组合）


@dataclass
class GauntletThresholds:
    """判定阈值 — 默认值即 CLAUDE.md 速查表的标准.

    和 `evaluation/protocol/v1.yaml`（UnifiedEvaluator 证书用的阈值来源）
    是两套故意不同的口径，不是同一件事的两份拷贝：这里是"要不要把这个
    因子加进现有组合"的五步组合构建关卡（IC 检验 → 年度稳定性 → WFO OOS
    Sharpe → 多空回测 → 对现有组合的边际贡献），protocol/v1.yaml 是"这个
    因子本身能不能通过研究级统计认证"的单因子证书标准——两者衡量的对象
    不同（组合边际贡献 vs 单因子统计显著性），窗口构造方法也不同
    （train_ratio 切分 vs protocol 的月度 train/test/embargo），不能直接
    拿数字对齐；一个因子完全可能通过其中一套、不通过另一套，这是设计
    使然。真要统一判定口径需要研究侧决定"两套关卡到底要不要合并成一套
    流程"，不是本文件能单方面拍板的阈值挪用。
    """

    ic_min: float = 0.03  # 步骤1: IC_mean
    icir_min: float = 0.5  # 步骤1: ICIR = ic_mean / ic_std
    yearly_ic_min: float = 0.02  # 步骤2: 每年 IC_mean
    oos_sharpe_min: float = 0.8  # 步骤3: OOS Sharpe
    sharpe_drop_max: float = 0.5  # 步骤3: IS - OOS 夏普衰减
    ls_annual_min: float = 0.10  # 步骤4: top-bottom 年化
    ls_sharpe_min: float = 0.8  # 步骤4: 多空夏普
    corr_max: float = 0.7  # 步骤5: 与现有因子 IC 相关性
    sharpe_gain_min: float = 0.05  # 步骤5: 替代最弱因子后夏普相对提升
    ic_gain_min: float = 0.01  # 步骤5: 加入后组合 IC 提升
    # 计算参数
    ic_horizon: int = 5  # IC 前瞻收益天数
    n_quantiles: int = 5  # 分组数
    min_stocks: int = 30  # 每日截面最少股票数
    n_windows: int = 5  # WFO 窗口数
    train_ratio: float = 0.7  # WFO 训练集比例
    rebalance_days: int = 20  # 组合对比调仓天数
    top_k: int = 20  # 组合对比持仓数
    borderline_pct: float = 0.10  # 距阈值 <10% 视为边界情况


@dataclass
class StageResult:
    """单个阶段的判定结果."""

    name: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    borderline: bool = False


@dataclass
class GauntletReport:
    """流水线报告 — verdict + 逐阶段结果."""

    factor: str
    verdict: str
    direction: int  # 1 = 因子值越大越好；-1 = 已翻转符号
    stages: list[StageResult] = field(default_factory=list)
    baseline: str = ""

    @property
    def accepted(self) -> bool:
        return self.verdict in (VERDICT_ACCEPT_REPLACE, VERDICT_ACCEPT_ADD)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "verdict": self.verdict,
            "direction": self.direction,
            "baseline": self.baseline,
            "accepted": self.accepted,
            "stages": [
                {
                    "name": s.name,
                    "passed": s.passed,
                    "borderline": s.borderline,
                    "reason": s.reason,
                    "metrics": s.metrics,
                }
                for s in self.stages
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# 因子流水线报告 — {self.factor}",
            "",
            f"- **Verdict**: `{self.verdict}`",
            f"- **方向**: {'正向' if self.direction > 0 else '反向（已翻转符号）'}",
        ]
        if self.baseline:
            lines.append(f"- **基准组合**: {self.baseline}")
        lines += [
            "",
            "| 阶段 | 结果 | 关键指标 | 说明 |",
            "|------|------|----------|------|",
        ]
        for s in self.stages:
            status = "✅" if s.passed else "❌"
            if s.borderline:
                status += " ⚠️边界"
            metric_str = ", ".join(
                f"{k}={_fmt(v)}"
                for k, v in s.metrics.items()
                if isinstance(v, (int, float))
            )
            lines.append(f"| {s.name} | {status} | {metric_str} | {s.reason} |")
        return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """h 天前瞻复合收益（用于 IC）；horizon=1 时即次日收益."""
    cum = (1.0 + returns.fillna(0.0)).cumprod()
    fwd = cum.shift(-horizon) / cum - 1.0
    return fwd.where(returns.notna())


def _near(value: float, threshold: float, pct: float) -> bool:
    """value 距 threshold 在 ±pct 相对范围内 → 边界情况."""
    if not np.isfinite(value) or threshold == 0:
        return False
    return abs(value - threshold) / abs(threshold) <= pct


def _ls_backtest_fn(n_groups: int) -> Any:
    """walk_forward_backtest 的 backtest_fn 适配器.

    ``ohlcv`` 槽位传入的是日收益面板（已 shift，无前视）；
    每个窗口内用 FactorEval.long_short 生成多空日收益再算指标。
    """

    def _fn(
        returns_slice: pd.DataFrame, factor_slice: pd.DataFrame, **_: Any
    ) -> BacktestResult:
        ls = FactorEval.long_short(factor_slice, returns_slice, n_groups=n_groups)
        m = calculate_metrics(ls.dropna())
        return BacktestResult(
            total_return=m.total_return,
            annual_return=m.annual_return,
            sharpe_ratio=m.sharpe_ratio,
            max_drawdown=m.max_drawdown,
            win_rate=m.win_rate,
            equity_curve=[],
            volatility=m.volatility,
        )

    return _fn


def _safe_backtest(
    strat: Strategy,
    all_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> dict[str, Any]:
    try:
        return backtest_strategy(
            strategy=strat, factor_panels=all_panels, returns_panel=returns
        )
    except Exception as e:
        logger.warning("组合回测失败 %s: %s", strat.name, e)
        return {"sharpe": float("nan"), "annual_return": float("nan")}


def run_factor_gauntlet(  # noqa: PLR0911
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    factor_name: str = "candidate",
    baseline_panels: dict[str, pd.DataFrame] | None = None,
    baseline_weights: dict[str, float] | None = None,
    baseline_name: str = "baseline",
    thresholds: GauntletThresholds | None = None,
    *,
    stop_on_fail: bool = True,
) -> GauntletReport:
    """跑完整的因子评测流水线，返回逐阶段报告.

    Args:
        factor_panel: date×symbol 因子面板。
        returns_panel: date×symbol 日收益率面板（当日收益，函数内部处理前视）。
        factor_name: 因子名（仅用于报告）。
        baseline_panels: 现有策略因子面板 {name: DataFrame}；None 则跳过步骤5。
        baseline_weights: 基准因子权重（仅记录在报告中，组合对比统一等权）。
        baseline_name: 基准组合名（仅用于报告）。
        thresholds: 判定阈值，默认 CLAUDE.md 标准。
        stop_on_fail: True 时某阶段失败立即返回（默认，与速查表语义一致）。

    Returns:
        GauntletReport — verdict + stages。
    """
    th = thresholds or GauntletThresholds()

    # 对齐日期/股票
    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_syms = factor_panel.columns.intersection(returns_panel.columns)
    factor = factor_panel.loc[common_dates, common_syms]
    returns = returns_panel.loc[common_dates, common_syms]

    report = GauntletReport(
        factor=factor_name,
        verdict=VERDICT_REJECT_WEAK_IC,
        direction=1,
        baseline=baseline_name if baseline_panels else "",
    )
    if len(common_dates) < 60 or len(common_syms) < th.min_stocks:
        report.stages.append(
            StageResult(
                name="数据对齐",
                passed=False,
                metrics={"n_dates": len(common_dates), "n_symbols": len(common_syms)},
                reason="因子与行情的交集不足（需 ≥60 个交易日、≥min_stocks 只股票）",
            )
        )
        return report

    fwd_h = _forward_returns(returns, th.ic_horizon)
    fwd_1 = returns.shift(-1)  # t 日选股 → t+1 日收益，防止前视

    # ── 步骤1: IC 初筛（含方向判定）────────────────────────────
    ic_series = FactorEval.ic(factor, fwd_h, min_stocks=th.min_stocks)
    summary = FactorEval.ic_summary(ic_series)
    if np.isfinite(summary["mean_ic"]) and summary["mean_ic"] < 0:
        # 反向因子：翻转符号后继续评测
        factor = -factor
        ic_series = -ic_series
        summary = FactorEval.ic_summary(ic_series)
        report.direction = -1

    icir = (
        summary["mean_ic"] / summary["std_ic"]
        if summary.get("std_ic") and summary["std_ic"] > 0
        else float("nan")
    )
    s1_pass = bool(
        np.isfinite(summary["mean_ic"])
        and summary["mean_ic"] > th.ic_min
        and np.isfinite(icir)
        and icir > th.icir_min
    )
    report.stages.append(
        StageResult(
            name="IC初筛",
            passed=s1_pass,
            metrics={
                "ic_mean": summary["mean_ic"],
                "icir": round(float(icir), 4) if np.isfinite(icir) else float("nan"),
                "t_stat": summary["t_stat"],
                "n_days": summary["n_days"],
            },
            reason="" if s1_pass else f"需 IC_mean>{th.ic_min} 且 ICIR>{th.icir_min}",
            borderline=_near(summary["mean_ic"], th.ic_min, th.borderline_pct),
        )
    )
    if not s1_pass:
        report.verdict = VERDICT_REJECT_WEAK_IC
        if stop_on_fail:
            return report

    # ── 步骤2: 逐年稳定 ────────────────────────────────────────
    ic_clean = ic_series.dropna()
    yearly = ic_clean.groupby(ic_clean.index.to_series().dt.year).mean()
    yearly_metrics = {f"ic_{y}": round(float(v), 4) for y, v in yearly.items()}
    bad_years = [str(y) for y, v in yearly.items() if v < th.yearly_ic_min]
    s2_pass = len(yearly) > 0 and not bad_years
    report.stages.append(
        StageResult(
            name="逐年稳定",
            passed=s2_pass,
            metrics=yearly_metrics,
            reason="" if s2_pass else f"不达标年份: {', '.join(bad_years)}",
            borderline=any(
                _near(float(v), th.yearly_ic_min, th.borderline_pct) for v in yearly
            ),
        )
    )
    if not s2_pass:
        report.verdict = VERDICT_HOLD_UNSTABLE
        if stop_on_fail:
            return report

    # ── 步骤3: Walk-Forward（多空回测，防过拟合）──────────────
    total_n = len(common_dates)
    per_window = max(total_n // th.n_windows, 1)
    wf_config = WalkForwardConfig(
        n_windows=th.n_windows,
        train_ratio=th.train_ratio,
        min_train_days=max(10, int(per_window * th.train_ratio * 0.5)),
        min_test_days=max(5, int(per_window * (1 - th.train_ratio) * 0.5)),
    )
    wfo = walk_forward_backtest(
        ohlcv=fwd_1,
        factor=factor,
        config=wf_config,
        backtest_fn=_ls_backtest_fn(th.n_quantiles),
    )
    # 衰减判定：绝对衰减 < 0.5 或 相对衰减 < 50%（stability = 1 - drop/IS），
    # 否则高夏普因子会因绝对差值大而被误判为过拟合
    drop_ok = (
        wfo.sharpe_drop < th.sharpe_drop_max
        or wfo.stability_score > 1.0 - th.sharpe_drop_max
    )
    s3_pass = bool(
        len(wfo.window_results) > 0
        and wfo.avg_oos_sharpe > th.oos_sharpe_min
        and drop_ok
    )
    report.stages.append(
        StageResult(
            name="Walk-Forward",
            passed=s3_pass,
            metrics={
                "oos_sharpe": round(wfo.avg_oos_sharpe, 4),
                "sharpe_drop": round(wfo.sharpe_drop, 4),
                "stability": round(wfo.stability_score, 4),
                "n_windows": len(wfo.window_results),
            },
            reason=""
            if s3_pass
            else f"需 OOS Sharpe>{th.oos_sharpe_min} 且 sharpe_drop<{th.sharpe_drop_max}",
            borderline=_near(wfo.avg_oos_sharpe, th.oos_sharpe_min, th.borderline_pct),
        )
    )
    if not s3_pass:
        report.verdict = VERDICT_HOLD_OVERFIT
        if stop_on_fail:
            return report

    # ── 步骤4: 单因子多空回测（选股能力）──────────────────────
    ls_daily = FactorEval.long_short(factor, fwd_1, n_groups=th.n_quantiles)
    ls_m = calculate_metrics(ls_daily.dropna())
    s4_pass = bool(
        ls_m.annual_return > th.ls_annual_min and ls_m.sharpe_ratio > th.ls_sharpe_min
    )
    report.stages.append(
        StageResult(
            name="单因子回测",
            passed=s4_pass,
            metrics={
                "ls_annual": round(ls_m.annual_return, 4),
                "ls_sharpe": round(ls_m.sharpe_ratio, 4),
                "ls_max_dd": round(ls_m.max_drawdown, 4),
                "win_rate": round(ls_m.win_rate, 4),
            },
            reason=""
            if s4_pass
            else f"需 top-bottom 年化>{th.ls_annual_min:.0%} 且多空夏普>{th.ls_sharpe_min}",
            borderline=_near(ls_m.annual_return, th.ls_annual_min, th.borderline_pct),
        )
    )
    if not s4_pass:
        report.verdict = VERDICT_HOLD_WEAK_SELECTION
        if stop_on_fail:
            return report

    if not baseline_panels:
        report.verdict = VERDICT_PASSED
        return report

    # ── 步骤5a: 与现有因子的冗余度（IC 序列相关性）────────────
    base_ic: dict[str, pd.Series] = {}
    base_ic_mean: dict[str, float] = {}
    corr_metrics: dict[str, Any] = {}
    max_corr = 0.0
    for name, panel in baseline_panels.items():
        b_ic = FactorEval.ic(
            panel.loc[
                panel.index.intersection(common_dates),
                panel.columns.intersection(common_syms),
            ],
            fwd_h,
            min_stocks=th.min_stocks,
        )
        base_ic[name] = b_ic
        base_ic_mean[name] = float(abs(b_ic.mean())) if b_ic.notna().any() else 0.0
        corr = float(ic_series.corr(b_ic))
        if np.isfinite(corr):
            corr_metrics[f"corr_{name}"] = round(corr, 4)
            max_corr = max(max_corr, abs(corr))
    s5_pass = max_corr <= th.corr_max
    report.stages.append(
        StageResult(
            name="冗余度",
            passed=s5_pass,
            metrics={"max_ic_corr": round(max_corr, 4), **corr_metrics},
            reason="" if s5_pass else f"与现有因子 IC 相关性>{th.corr_max}，已覆盖",
            borderline=_near(max_corr, th.corr_max, th.borderline_pct),
        )
    )
    if not s5_pass:
        report.verdict = VERDICT_REDUNDANT
        if stop_on_fail:
            return report

    # ── 步骤5b: 组合对比（替换最弱因子 / 直接加入）────────────
    weakest = min(base_ic_mean, key=lambda k: base_ic_mean[k])
    all_panels = {**baseline_panels, factor_name: factor}
    base_factors = list(baseline_panels)

    def _mk(name: str, factors: list[str]) -> Strategy:
        return Strategy(
            name=name,
            factors=factors,
            composite_method="equal_weight",
            top_k=th.top_k,
            rebalance_days=th.rebalance_days,
            direction="long_short",
        )

    strat_base = _mk(baseline_name, base_factors)
    strat_add = _mk(f"{baseline_name}+{factor_name}", [*base_factors, factor_name])
    strat_replace = _mk(
        f"replace_{weakest}",
        [f for f in base_factors if f != weakest] + [factor_name],
    )

    bt: dict[str, dict[str, Any]] = {
        strat.name: _safe_backtest(strat, all_panels, returns)
        for strat in (strat_base, strat_add, strat_replace)
    }

    base_sharpe = float(bt[strat_base.name]["sharpe"])
    replace_sharpe = float(bt[strat_replace.name]["sharpe"])
    add_sharpe = float(bt[strat_add.name]["sharpe"])
    if np.isfinite(base_sharpe) and base_sharpe > 0.1:
        replace_gain = (replace_sharpe - base_sharpe) / abs(base_sharpe)
    else:
        replace_gain = replace_sharpe - base_sharpe

    # 组合 IC 提升：等权合成面板的 IC（加入前 vs 加入后）
    ic_before = float(
        FactorEval.ic(
            compose_factors(strat_base, all_panels), fwd_h, min_stocks=th.min_stocks
        ).mean()
    )
    ic_after = float(
        FactorEval.ic(
            compose_factors(strat_add, all_panels), fwd_h, min_stocks=th.min_stocks
        ).mean()
    )
    ic_gain = ic_after - ic_before

    accept_replace = np.isfinite(replace_gain) and replace_gain > th.sharpe_gain_min
    accept_add = np.isfinite(ic_gain) and ic_gain > th.ic_gain_min
    s6_pass = bool(accept_replace or accept_add)
    report.stages.append(
        StageResult(
            name="组合对比",
            passed=s6_pass,
            metrics={
                "base_sharpe": round(base_sharpe, 4),
                "replace_sharpe": round(replace_sharpe, 4),
                "add_sharpe": round(add_sharpe, 4),
                "replace_gain": round(float(replace_gain), 4),
                "composite_ic_before": round(ic_before, 4),
                "composite_ic_after": round(ic_after, 4),
                "ic_gain": round(float(ic_gain), 4),
                "weakest_factor": weakest,
                "baseline_weights": baseline_weights or {},
            },
            reason=(
                f"替换 {weakest} 后夏普提升 {replace_gain:+.1%}"
                if accept_replace
                else (
                    f"加入后组合 IC 提升 {ic_gain:+.4f}"
                    if accept_add
                    else "替换/加入均未达标，存为备选"
                )
            ),
        )
    )

    if accept_replace:
        report.verdict = VERDICT_ACCEPT_REPLACE
    elif accept_add:
        report.verdict = VERDICT_ACCEPT_ADD
    else:
        report.verdict = VERDICT_BACKUP
    return report


__all__ = [
    "GauntletReport",
    "GauntletThresholds",
    "StageResult",
    "run_factor_gauntlet",
]
