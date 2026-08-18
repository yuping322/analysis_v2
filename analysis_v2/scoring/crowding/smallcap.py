"""
SmallCapCrowding — 小盘低波策略冲突检测与拥挤崩溃情景分析
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SmallCapCrowdingReport:
    avg_correlation: float
    max_correlation: float
    min_correlation: float
    current_correlation: float
    crowding_days_pct: float
    extreme_crowding_days_pct: float
    current_level: str
    historical_scenarios: list[dict[str, Any]]
    crash_simulation: dict[str, float]
    mitigation_plan: list[str]
    factor_list: list[str]
    smallcap_lowvol_index: pd.Series | None = None


from typing import Any


@dataclass
class CrashScenario:
    period: str
    return_val: float
    vol: float
    sharpe: float
    description: str


def compute_smallcap_lowvol_index(
    factor_returns: dict[str, pd.Series],
    smallcap_lowvol_factors: list[str] | None = None,
) -> pd.Series:
    valid = {
        k: v
        for k, v in factor_returns.items()
        if smallcap_lowvol_factors is None or k in smallcap_lowvol_factors
    }
    if not valid:
        return pd.Series(dtype=float)
    df = pd.DataFrame(valid)
    return df.mean(axis=1)


def analyze_smallcap_crowding(
    factor_returns: dict[str, pd.Series],
    smallcap_lowvol_factors: list[str] | None = None,
    crowding_threshold: float = 0.7,
    extreme_threshold: float = 0.8,
    window: int = 60,
) -> SmallCapCrowdingReport:
    valid = {
        k: v
        for k, v in factor_returns.items()
        if smallcap_lowvol_factors is None or k in smallcap_lowvol_factors
    }
    factor_list = list(valid.keys())

    if len(factor_list) < 2:
        return _empty_report(factor_list)

    df = pd.DataFrame(valid)
    rolling_corrs = df.rolling(window=window, min_periods=window // 2).corr()
    n_factors = len(factor_list)
    n_pairs = n_factors * (n_factors - 1) // 2

    # 用两个名字：dict 累积、Series 消费。原来同一个名字先绑 dict 再绑 Series，
    # mypy 按首次赋值定型，后面的 .dropna() 就成了"dict 没有 dropna"。
    avg_corr_by_date: dict[object, float] = {}
    for idx in rolling_corrs.index.levels[0]:
        corr_mat = rolling_corrs.loc[idx].values
        triu = []
        for i in range(n_factors):
            for j in range(i + 1, n_factors):
                v = corr_mat[i, j]
                if np.isfinite(v):
                    triu.append(abs(v))
        avg_corr_by_date[idx] = float(np.mean(triu)) if triu else 0.0

    avg_corr_series = pd.Series(avg_corr_by_date).sort_index()
    all_corrs = avg_corr_series.dropna()

    if len(all_corrs) == 0:
        return _empty_report(factor_list)

    current_corr = float(all_corrs.iloc[-1])
    max_corr = float(all_corrs.max())
    min_corr = float(all_corrs.min())
    avg_corr = float(all_corrs.mean())
    crowding_pct = float((all_corrs > crowding_threshold).mean())
    extreme_pct = float((all_corrs > extreme_threshold).mean())

    if current_corr >= extreme_threshold:
        level = "极高度拥挤"
    elif current_corr >= crowding_threshold:
        level = "高度拥挤"
    elif current_corr >= crowding_threshold - 0.1:
        level = "中度拥挤"
    else:
        level = "低度拥挤"

    scenarios = _build_crash_scenarios(df, factor_list)
    crash_sim = _simulate_crash(avg_corr, current_corr)
    mitigation = _build_mitigation_plan(
        current_corr, crowding_threshold, extreme_threshold
    )

    return SmallCapCrowdingReport(
        avg_correlation=avg_corr,
        max_correlation=max_corr,
        min_correlation=min_corr,
        current_correlation=current_corr,
        crowding_days_pct=round(crowding_pct * 100, 1),
        extreme_crowding_days_pct=round(extreme_pct * 100, 1),
        current_level=level,
        historical_scenarios=scenarios,
        crash_simulation=crash_sim,
        mitigation_plan=mitigation,
        factor_list=factor_list,
        smallcap_lowvol_index=avg_corr_series,
    )


def _empty_report(factor_list: list[str]) -> SmallCapCrowdingReport:
    return SmallCapCrowdingReport(
        avg_correlation=0.0,
        max_correlation=0.0,
        min_correlation=0.0,
        current_correlation=0.0,
        crowding_days_pct=0.0,
        extreme_crowding_days_pct=0.0,
        current_level="数据不足",
        historical_scenarios=[],
        crash_simulation={"温和": 0, "中等": 0, "极端": 0},
        mitigation_plan=["需要至少2个因子进行分析"],
        factor_list=factor_list,
    )


def _build_crash_scenarios(
    df: pd.DataFrame, factor_list: list[str]
) -> list[dict[str, Any]]:
    equal_weight = df.mean(axis=1)
    scenarios: list[dict[str, Any]] = []
    periods = [
        ("2018-06~2018-12", "2018-06-01", "2018-12-31", "贸易战+去杠杆"),
        ("2022-01~2022-04", "2022-01-01", "2022-04-30", "俄乌+疫情"),
        ("2024-01~2024-02", "2024-01-01", "2024-02-29", "微盘股崩溃"),
    ]
    for label, start, end, desc in periods:
        try:
            sub = equal_weight.loc[start:end]
            if len(sub) < 5:
                continue
            ret = float((sub + 1).prod() - 1)
            vol = float(sub.std() * np.sqrt(252))
            sharpe = float(sub.mean() / max(sub.std(), 1e-10) * np.sqrt(252))

            top_factor = max(
                factor_list,
                key=lambda f: abs(float((df.loc[start:end, f] + 1).prod() - 1)),
            )
            top_ret = float((df.loc[start:end, top_factor] + 1).prod() - 1)

            scenarios.append(
                {
                    "period": label,
                    "description": desc,
                    "equal_weight_return": round(ret * 100, 1),
                    "annualized_vol": round(vol * 100, 1),
                    "sharpe": round(sharpe, 2),
                    "worst_factor": top_factor,
                    "worst_factor_return": round(top_ret * 100, 1),
                }
            )
        except Exception:
            continue
    return scenarios


def _simulate_crash(avg_corr: float, current_corr: float) -> dict[str, float]:
    base_loss = 0.10
    multiplier = max(1.0, current_corr / max(avg_corr, 0.01))
    return {
        "温和_预期损失": round(base_loss * multiplier, 3),
        "中等_预期损失": round(base_loss * 2 * multiplier, 3),
        "极端_预期损失": round(base_loss * 3 * multiplier, 3),
    }


def _build_mitigation_plan(
    current_corr: float,
    crowding_threshold: float,
    extreme_threshold: float,
) -> list[str]:
    plan = [
        "合并冗余因子: 组内相关性>0.85的因子只保留IC最高的一个",
        "替换纯小盘暴露: 将纯市值因子转为行业中性市值因子",
        "加入大盘反贝塔: 配置15-20%大盘低波因子作为对冲",
    ]
    if current_corr >= extreme_threshold:
        plan.insert(0, "立即减仓30%, 启用HS300风险平价组合替代小盘暴露")
        plan.append("设立止损: 单周回撤>8%时触发减半仓")
    elif current_corr >= crowding_threshold:
        plan.insert(0, "减仓10-15%, 增配大盘价值因子")
        plan.append("监控: rolling 60d avg_corr 突破0.85时执行减仓25%")
    return plan
