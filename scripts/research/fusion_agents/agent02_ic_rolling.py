#!/usr/bin/env python3
"""agent02 — IC 滚动加权融合 (击败等权 baseline).

对比 4 种权重方案:
    A. baseline: 8 因子等权
    B. IC 加权(全样本): 用整个训练期 IC 均值作静态权重
    C. IC 滚动加权(60d 训练): 每次调仓用最近 60d IC 均值动态分配
    D. IC-IR 滚动加权: 权重 ∝ IC * IR (滚动) / 归一化

策略要点:
    - 8 因子: corr_c10_amt20, bias_20, rsi_14, money_flow_20,
              amt_1m_3m, mom_1y, ma_20, corr_c10_only
    - 自算 STR(5,1): -close.pct_change(5) / delta  (作为第 9 个候选)
    - 滚动训练: 窗口 60 天, 仅保留 IC>0 的因子
    - 权重 = IC_i / ΣIC_j (IC>0 才参与)
    - 持有期 21 天 (月频调仓)
    - 持仓: top-20% 等权 (n_long = n_stocks // 5)

评估:
    - 用 FactorEval.ic_summary 算组合 IC/IR (组合因子 vs 21d 前瞻收益)
    - 用 _metrics 算 AnnRet/Sharpe/MDD/Calmar/WinRate
    - print_table 输出对比表

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent02_ic_rolling.py

输出: data_cache/temp/research/fusion_agents/agent02_ic_rolling_<ts>/
    ├── result.json
    └── report.md
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header, print_table, subheader

logger = logging.getLogger(__name__)

START, END = "2024-01-01", "2026-06-01"
TRAIN_WIN, HOLD_WIN = 60, 21
N_LONG_FRAC = 0.2  # top-20% 持仓
MIN_STOCKS = 30  # 最少股票数

FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]


# ── 工具 ───────────────────────────────────────────────────────────


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """短周期反转 STR: -close.pct_change(window) / delta。"""
    return -close.pct_change(window) / delta


def daily_cross_sectional_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    min_stocks: int = MIN_STOCKS,
) -> pd.Series:
    """逐日截面 Spearman IC (与 FactorEval.ic 等价的轻封装)。"""
    return FactorEval.ic(factor, returns, method="rank", min_stocks=min_stocks)


def metrics(ret: pd.Series) -> dict[str, float]:
    """计算策略绩效指标。"""
    if ret is None or len(ret) < 5:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
        }
    ann_ret = float(ret.mean() * 252)
    ann_std = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_std if ann_std > 1e-8 else 0.0
    cum = (1 + ret).cumprod()
    mdd = float(((cum - cum.cummax()) / cum.cummax()).min())
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-8 else 0.0
    win_rate = float((ret > 0).mean())
    return {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "mdd": round(mdd, 4),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
    }


def align_panels(
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """对齐所有面板到共同的 dates × symbols。"""
    common_syms: pd.Index = returns.columns
    for p in panels.values():
        common_syms = common_syms.intersection(p.columns)
    common_idx: pd.Index = returns.index
    for p in panels.values():
        common_idx = common_idx.intersection(p.index)
    aligned = {name: panels[name].loc[common_idx, common_syms] for name in panels}
    return aligned, returns.loc[common_idx, common_syms]


# ── 权重方案 ────────────────────────────────────────────────────────


def weights_equal(names: list[str]) -> dict[str, float]:
    """等权。"""
    w = 1.0 / len(names)
    return dict.fromkeys(names, w)


def weights_ic_static(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    syms: pd.Index,
    train_s: pd.Timestamp,
    train_e: pd.Timestamp,
) -> dict[str, float]:
    """全样本 IC 加权 — 用 [train_s, train_e] 区间 IC 均值, 静态权重。"""
    ic_vals = {}
    for name, panel in factor_panels.items():
        f_train = panel.loc[train_s:train_e, syms]
        r_train = returns.loc[train_s:train_e, syms]
        ic_series = daily_cross_sectional_ic(f_train, r_train).dropna()
        ic_vals[name] = float(ic_series.mean()) if len(ic_series) > 0 else 0.0
    return _normalize_positive(ic_vals)


def weights_ic_rolling(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    syms: pd.Index,
    train_s: pd.Timestamp,
    train_e: pd.Timestamp,
) -> dict[str, float]:
    """IC 滚动加权 — 与全样本 IC 加权在此等价 (用最近 60d IC 均值)。

    注: 每次调仓点取 [train_s, train_e] = [t-60, t-1] 的 IC 序列均值,
    属于滚动使用最近窗口的 IC 信号, 与全样本 IC 的区别在于窗口随调仓前进。
    """
    return weights_ic_static(factor_panels, returns, syms, train_s, train_e)


def weights_ic_ir_rolling(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    syms: pd.Index,
    train_s: pd.Timestamp,
    train_e: pd.Timestamp,
) -> dict[str, float]:
    """IC-IR 滚动加权 — 权重 ∝ IC * IR (训练窗口内)."""
    ic_vals: dict[str, float] = {}
    ir_vals: dict[str, float] = {}
    for name, panel in factor_panels.items():
        f_train = panel.loc[train_s:train_e, syms]
        r_train = returns.loc[train_s:train_e, syms]
        ic_series = daily_cross_sectional_ic(f_train, r_train).dropna()
        if len(ic_series) < 5:
            ic_vals[name] = 0.0
            ir_vals[name] = 0.0
            continue
        ic_mean = float(ic_series.mean())
        ic_std = float(ic_series.std())
        ir = ic_mean / ic_std if ic_std > 1e-8 else 0.0
        ic_vals[name] = ic_mean
        ir_vals[name] = ir
    # 只保留 IC>0 且 IR>0 的因子
    score = {n: max(ic_vals[n] * ir_vals[n], 0.0) for n in factor_panels}
    total = sum(score.values())
    if total < 1e-10:
        return {n: 1.0 / len(factor_panels) for n in factor_panels}
    return {n: s / total for n, s in score.items()}


def _normalize_positive(ic_vals: dict[str, float]) -> dict[str, float]:
    """只保留 IC>0 的因子, 归一化到权重和为1。

    若全部 IC≤0, 回退到等权 (避免空仓导致回测失败)。
    """
    pos = {k: max(v, 0.0) for k, v in ic_vals.items()}
    total = sum(pos.values())
    if total < 1e-10:
        return {n: 1.0 / len(ic_vals) for n in ic_vals}
    return {n: v / total for n, v in pos.items()}


# ── 回测引擎 ────────────────────────────────────────────────────────


def rolling_backtest(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    method: str,
    train_win: int = TRAIN_WIN,
    hold_win: int = HOLD_WIN,
) -> tuple[pd.Series, pd.Series]:
    """滚动回测 + 返回组合 IC 序列 (用于 FactorEval.ic_summary)。

    Args:
        method: "equal" | "ic_static" | "ic_rolling" | "ic_ir_rolling"

    Returns:
        (daily_returns, composite_factor_panel)
        composite_factor_panel: date×symbol 组合后的合成因子值 (用于 IC 评估)
    """
    names = list(factor_panels.keys())
    common_idx: pd.Index = returns.index
    for p in factor_panels.values():
        common_idx = common_idx.intersection(p.index)
    common_syms: pd.Index = returns.columns
    for p in factor_panels.values():
        common_syms = common_syms.intersection(p.columns)

    if len(common_idx) < train_win + hold_win or len(common_syms) < MIN_STOCKS:
        return pd.Series(dtype=float), pd.DataFrame()

    all_dates = sorted(common_idx)
    pos_series = pd.Series(index=all_dates, dtype=float)
    composite = pd.DataFrame(
        index=all_dates,
        columns=common_syms,
        dtype=float,
    )

    ds = pd.Series(index=all_dates, data=all_dates)
    rebalance_dates = [g.iloc[0] for _, g in ds.groupby(ds.dt.to_period("M"))]

    n_total = len(names)
    static_weights: dict[str, float] | None = None
    if method == "ic_static":
        # 用整个 [first, last_rebalance_train_e] 的 IC 一次性算
        first_train_s = all_dates[0]
        # 用直到首个调仓点之前的全部数据算 IC (全样本 IC 权重)
        first_rb = next(
            (d for d in rebalance_dates if all_dates.index(d) >= train_win),
            None,
        )
        if first_rb is None:
            return pd.Series(dtype=float), pd.DataFrame()
        first_train_e = all_dates[all_dates.index(first_rb) - 1]
        static_weights = weights_ic_static(
            factor_panels,
            returns,
            common_syms,
            first_train_s,
            first_train_e,
        )

    for rb_date in rebalance_dates:
        rb_idx = all_dates.index(rb_date)
        if rb_idx < train_win:
            continue
        hold_end = min(rb_idx + hold_win, len(all_dates))
        if rb_idx >= hold_end:
            continue

        train_s = all_dates[rb_idx - train_win]
        train_e = all_dates[rb_idx - 1]

        if method == "equal":
            weights = weights_equal(names)
        elif method == "ic_static":
            weights = static_weights or weights_equal(names)
        elif method == "ic_rolling":
            weights = weights_ic_rolling(
                factor_panels,
                returns,
                common_syms,
                train_s,
                train_e,
            )
        elif method == "ic_ir_rolling":
            weights = weights_ic_ir_rolling(
                factor_panels,
                returns,
                common_syms,
                train_s,
                train_e,
            )
        else:
            raise ValueError(f"未知 method: {method}")

        for i in range(rb_idx, hold_end):
            dt = all_dates[i]
            daily_ret = 0.0
            n_contrib = 0
            composite_row = pd.Series(0.0, index=common_syms)
            for name, panel in factor_panels.items():
                w = weights.get(name, 0.0)
                if w <= 0:
                    continue
                f_row = panel.loc[dt, common_syms].dropna()
                r_row = returns.loc[dt, common_syms]
                both = f_row.index.intersection(r_row.index)
                if len(both) < MIN_STOCKS:
                    continue
                n_long = max(int(len(both) * N_LONG_FRAC), 1)
                top = f_row[both].sort_values(ascending=False).index[:n_long]
                daily_ret += w * float(r_row[top].mean())
                # 组合因子: 加权 rank (z-score) 用作合成信号评估 IC
                ranked = f_row[both].rank(pct=True)
                composite_row[both] = composite_row[both].add(
                    w * ranked,
                    fill_value=0.0,
                )
                n_contrib += 1
            if n_contrib > 0:
                pos_series.loc[dt] = daily_ret
                composite.loc[dt] = composite_row

    return pos_series.dropna(), composite.dropna(how="all").dropna(axis=1, how="all")


# ── 主流程 ──────────────────────────────────────────────────────────


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    header("IC 滚动加权融合 - agent02_ic_rolling")

    # 1. 加载 8 因子
    subheader("加载因子数据")
    cache = FactorCache()
    panels: dict[str, pd.DataFrame] = {}
    for name in FACTOR_NAMES:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            logger.warning("因子 %s 为空, 跳过", name)
            continue
        panels[name] = p
        print(f"  {name}: {p.shape}")

    # 2. 加载 close, 算 STR + 日收益 (用 t+1 收益作为前瞻收益, 与 f01 一致)
    subheader("加载行情 + 算 STR(5,1) + 收益")
    mkt = cache.load_market_panel(START, END, columns=["close"])
    close = mkt.get("close")
    if close is None or close.empty:
        print("  ERROR: 无行情数据")
        return

    str_panel = compute_str(close, window=5, delta=1.0)
    panels["STR(5d)"] = str_panel
    print(f"  STR(5d): {str_panel.shape}")

    # t+1 前瞻收益 (用于训练期的 IC 计算)
    returns = close.pct_change().shift(-1)
    # 用于回测段收益: 当前调仓后下一天的收益 (等同于 hold 期 daily 收益)
    print(f"  returns: {returns.shape}")

    # 3. 对齐
    subheader("对齐面板")
    panels, returns = align_panels(panels, returns)
    print(f"  交易日: {len(returns.index)}, 股票数: {len(returns.columns)}")
    if len(returns.index) < TRAIN_WIN + HOLD_WIN + 10:
        print(f"  ERROR: 数据量不足 (需要 >{TRAIN_WIN + HOLD_WIN + 10} 天)")
        return

    factor_names = list(panels.keys())
    print(f"  使用因子 ({len(factor_names)}): {factor_names}")

    # 4. 三种回测
    subheader(f"滚动回测 (Train={TRAIN_WIN}d, Hold={HOLD_WIN}d)")

    eq_ret, eq_comp = rolling_backtest(panels, returns, "equal")
    print(f"  baseline 等权:      {len(eq_ret)} 个交易日")

    ic_static_ret, ic_static_comp = rolling_backtest(panels, returns, "ic_static")
    print(f"  IC 全样本加权:      {len(ic_static_ret)} 个交易日")

    ic_roll_ret, ic_roll_comp = rolling_backtest(panels, returns, "ic_rolling")
    print(f"  IC 滚动加权:        {len(ic_roll_ret)} 个交易日")

    icir_roll_ret, icir_roll_comp = rolling_backtest(panels, returns, "ic_ir_rolling")
    print(f"  IC-IR 滚动加权:     {len(icir_roll_ret)} 个交易日")

    if all(r.empty for r in [eq_ret, ic_static_ret, ic_roll_ret, icir_roll_ret]):
        print("  ERROR: 回测结果均为空")
        return

    # 5. 评估: FactorEval.ic_summary (合成因子 vs 21d 前瞻收益)
    subheader("FactorEval 评估 (合成因子 IC/IR)")
    eval = FactorEval()

    # 21d 前瞻收益 (用于 IC 评估, 不重叠)
    fwd_21 = (close.pct_change(HOLD_WIN).shift(-HOLD_WIN)).loc[
        returns.index, returns.columns
    ]

    def _ic_summary(comp: pd.DataFrame) -> dict[str, float]:
        if comp.empty:
            return {"ic_mean": 0.0, "ic_ir": 0.0}
        # 用非 NaN overlap 算 IC
        ic_series = eval.ic(comp, fwd_21, method="rank", min_stocks=MIN_STOCKS)
        s = eval.ic_summary(ic_series)
        return {
            "ic_mean": round(s.get("mean_ic") or 0.0, 4),
            "ic_ir": round(s.get("ir") or 0.0, 4),
        }

    eq_ic = _ic_summary(eq_comp)
    ic_static_ic = _ic_summary(ic_static_comp)
    ic_roll_ic = _ic_summary(ic_roll_comp)
    icir_roll_ic = _ic_summary(icir_roll_comp)

    # 6. 绩效指标
    eq_m = metrics(eq_ret)
    ic_static_m = metrics(ic_static_ret)
    ic_roll_m = metrics(ic_roll_ret)
    icir_roll_m = metrics(icir_roll_ret)

    # 7. 输出对比表
    subheader("策略绩效对比")
    rows = {
        "指标": ["年化收益", "夏普比", "最大回撤", "卡玛比", "胜率", "IC均值", "IC-IR"],
        "Baseline 等权": [
            f"{eq_m['ann_ret'] * 100:+.2f}%",
            f"{eq_m['sharpe']:.3f}",
            f"{eq_m['mdd'] * 100:.2f}%",
            f"{eq_m['calmar']:.3f}",
            f"{eq_m['win_rate'] * 100:.1f}%",
            f"{eq_ic['ic_mean']:.4f}",
            f"{eq_ic['ic_ir']:.3f}",
        ],
        "IC 全样本加权": [
            f"{ic_static_m['ann_ret'] * 100:+.2f}%",
            f"{ic_static_m['sharpe']:.3f}",
            f"{ic_static_m['mdd'] * 100:.2f}%",
            f"{ic_static_m['calmar']:.3f}",
            f"{ic_static_m['win_rate'] * 100:.1f}%",
            f"{ic_static_ic['ic_mean']:.4f}",
            f"{ic_static_ic['ic_ir']:.3f}",
        ],
        "IC 滚动加权": [
            f"{ic_roll_m['ann_ret'] * 100:+.2f}%",
            f"{ic_roll_m['sharpe']:.3f}",
            f"{ic_roll_m['mdd'] * 100:.2f}%",
            f"{ic_roll_m['calmar']:.3f}",
            f"{ic_roll_m['win_rate'] * 100:.1f}%",
            f"{ic_roll_ic['ic_mean']:.4f}",
            f"{ic_roll_ic['ic_ir']:.3f}",
        ],
        "IC-IR 滚动加权": [
            f"{icir_roll_m['ann_ret'] * 100:+.2f}%",
            f"{icir_roll_m['sharpe']:.3f}",
            f"{icir_roll_m['mdd'] * 100:.2f}%",
            f"{icir_roll_m['calmar']:.3f}",
            f"{icir_roll_m['win_rate'] * 100:.1f}%",
            f"{icir_roll_ic['ic_mean']:.4f}",
            f"{icir_roll_ic['ic_ir']:.3f}",
        ],
    }
    df = pd.DataFrame(rows)
    print_table(df, "4 种权重方案对比")

    # 8. 保存结果
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"data_cache/temp/research/fusion_agents/agent02_ic_rolling_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "method": "IC 滚动加权融合",
        "start": START,
        "end": END,
        "factors": factor_names,
        "train_window": TRAIN_WIN,
        "hold_window": HOLD_WIN,
        "str": {"window": 5, "delta": 1.0},
        "top_frac": N_LONG_FRAC,
        "min_stocks": MIN_STOCKS,
        "results": {
            "baseline_equal": {**eq_m, **eq_ic},
            "ic_static": {**ic_static_m, **ic_static_ic},
            "ic_rolling": {**ic_roll_m, **ic_roll_ic},
            "ic_ir_rolling": {**icir_roll_m, **icir_roll_ic},
        },
        "improvement_vs_baseline": {
            "ic_rolling": {
                "sharpe": round(ic_roll_m["sharpe"] - eq_m["sharpe"], 4),
                "ann_ret": round(ic_roll_m["ann_ret"] - eq_m["ann_ret"], 4),
                "calmar": round(ic_roll_m["calmar"] - eq_m["calmar"], 4),
                "ic_mean": round(ic_roll_ic["ic_mean"] - eq_ic["ic_mean"], 4),
                "ic_ir": round(ic_roll_ic["ic_ir"] - eq_ic["ic_ir"], 4),
            },
            "ic_ir_rolling": {
                "sharpe": round(icir_roll_m["sharpe"] - eq_m["sharpe"], 4),
                "ann_ret": round(icir_roll_m["ann_ret"] - eq_m["ann_ret"], 4),
                "calmar": round(icir_roll_m["calmar"] - eq_m["calmar"], 4),
                "ic_mean": round(icir_roll_ic["ic_mean"] - eq_ic["ic_mean"], 4),
                "ic_ir": round(icir_roll_ic["ic_ir"] - eq_ic["ic_ir"], 4),
            },
        },
    }

    result_path = out_dir / "result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # 写 report.md (供人读)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("# agent02 IC 滚动加权融合报告\n\n")
        f.write(f"- 数据区间: {START} → {END}\n")
        f.write(f"- 训练窗口: {TRAIN_WIN}d, 持有期: {HOLD_WIN}d\n")
        f.write(f"- 因子: {', '.join(factor_names)}\n")
        f.write(f"- 持仓: top-{int(N_LONG_FRAC * 100)}% 等权\n\n")
        f.write("## 策略绩效对比\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## 结论\n\n")
        shp_imp = result["improvement_vs_baseline"]["ic_rolling"]["sharpe"]
        if shp_imp > 0.05:
            verdict = f"IC 滚动加权显著提升夏普比 (+{shp_imp:.3f}), 击败 baseline"
        elif shp_imp > 0:
            verdict = f"IC 滚动加权小幅提升夏普比 (+{shp_imp:.3f})"
        else:
            verdict = f"IC 滚动加权未提升夏普比 ({shp_imp:.3f})"
        f.write(verdict + "\n")

    print(f"\n结果已保存: {result_path}")
    print(f"报告: {out_dir / 'report.md'}")

    # 9. 结论
    subheader("结论")
    shp_imp = result["improvement_vs_baseline"]["ic_rolling"]["sharpe"]
    if shp_imp > 0.05:
        print(f"✓ IC 滚动加权显著提升 (+{shp_imp:.3f}) 击败 baseline")
    elif shp_imp > 0:
        print(f"△ IC 滚动加权小幅提升 (+{shp_imp:.3f})")
    else:
        print(f"✗ IC 滚动加权未提升 ({shp_imp:.3f})")

    shp_ir = result["improvement_vs_baseline"]["ic_ir_rolling"]["sharpe"]
    if shp_ir > shp_imp:
        print(f"  IC-IR 加权表现更优 (夏普+{shp_ir:.3f} vs +{shp_imp:.3f})")


if __name__ == "__main__":
    main()
