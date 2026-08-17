#!/usr/bin/env python3
"""agent04: 极端样本训练 + IC 加权复合策略.

目标:
    极端样本只保留截面 returns top/bottom 10% 的股票, 在该子集上算 IC,
    再用 IC 加权融合 8 因子 + STR, 对比三种方案:
        1. baseline: 等权 8 因子 + STR
        2. extreme:  极端样本训练 + IC 加权
        3. full:     全样本训练 + IC 加权

流程:
    1. FactorCache 加载 8 因子 + 自算 STR(5d)
    2. 极端样本: 调用 build_labels(label_type='extreme', extreme_pct=0.10)
       逐日只保留 returns top/bottom 10% 的股票 (其他置 NaN)
    3. 滚动 60d 训练 → 21d 持有; 训练段算 IC, 权重 = IC_i / Σ|IC_j|
       (只取正 IC)
    4. FactorEval 评估复合因子 IC/IR
    5. 输出 AnnRet / Sharpe / MDD / IC / IR

数据: 2024-01-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/agent04_extreme_ic.py
结果: data_cache/temp/research/fusion_agents/agent04_*/result.json
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.platform.ml.v3_ml.label_builder import build_labels

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
MIN_STOCKS = 30
EXTREME_PCT = 0.10
TOP_PCT = 0.20  # top 20% 多头组
STR_WINDOW = 5
STR_DELTA = 1.0

FACTOR_NAMES: list[str] = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]


# ── 数据准备 ──────────────────────────────────────────────────


def compute_str(
    close: pd.DataFrame, window: int = STR_WINDOW, delta: float = STR_DELTA
) -> pd.DataFrame:
    """短周期反转 STR = -close.pct_change(window) / delta."""
    return -close.pct_change(window) / delta


def to_long_df(panel: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """date×symbol 宽面板 → long DataFrame(trade_date, instrument, value_name)."""
    df = panel.melt(var_name="instrument", value_name=value_name, ignore_index=False)
    return df.reset_index().rename(columns={"index": "trade_date"})


def extreme_filter_returns(
    returns: pd.DataFrame, extreme_pct: float = EXTREME_PCT
) -> pd.DataFrame:
    """逐日只保留截面 returns top/bottom extreme_pct 的股票, 其他置 NaN.

    复用 build_labels(label_type='extreme') 的语义, 但输入是 date×symbol 面板.
    """
    long_df = to_long_df(returns, "ret")
    long_df["close"] = long_df[
        "ret"
    ]  # build_labels 用 close 计算 future_return, 这里直接给已算好的收益
    labeled = build_labels(
        long_df,
        horizon=1,
        label_type="extreme",
        date_col="trade_date",
        instrument_col="instrument",
        close_col="close",
        extreme_pct=extreme_pct,
    )
    # 重建宽面板
    extreme_panel = labeled.pivot_table(
        index="trade_date", columns="instrument", values="label_1d", aggfunc="first"
    )
    extreme_panel.index = pd.to_datetime(extreme_panel.index)
    return extreme_panel


# ── IC 计算 / 加权 ─────────────────────────────────────────────


def daily_cross_sectional_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    min_stocks: int = MIN_STOCKS,
) -> pd.Series:
    """逐日截面 Spearman IC (复用 FactorEval 风格, 不依赖第三方便利迭代)."""
    eval_ = FactorEval()
    return eval_.ic(factor, returns, method="rank", min_stocks=min_stocks)


def ic_weighted_composite(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    train_win: int = TRAIN_DAYS,
    hold_win: int = HOLD_DAYS,
    *,
    use_extreme: bool = False,
    extreme_pct: float = EXTREME_PCT,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """滚动训练 IC 加权得到复合因子面板.

    Args:
        factor_panels: {name: date×symbol}
        returns: date×symbol 日收益面板 (用于训练 IC)
        train_win: 训练窗口
        hold_win: 持有窗口
        use_extreme: True 则在训练段对 returns 做极端样本过滤
        extreme_pct: 极端样本比例

    Returns:
        composite_panel: date×symbol 复合因子 (训练段末期权重 → 持有段加权合成)
        weights_history: {name: 平均权重}
    """
    common_idx = returns.index
    for p in factor_panels.values():
        common_idx = common_idx.intersection(p.index)
    common_syms = returns.columns
    for p in factor_panels.values():
        common_syms = common_syms.intersection(p.columns)
    if len(common_idx) < train_win + hold_win or len(common_syms) < MIN_STOCKS:
        return pd.DataFrame(dtype=float), {}

    all_dates = sorted(common_idx)
    composite = pd.DataFrame(index=all_dates, columns=common_syms, dtype=float)
    weights_acc: dict[str, list[float]] = {n: [] for n in factor_panels}

    # 月度调仓 (训练 train_win, 持有 hold_win)
    ds = pd.Series(index=all_dates, data=all_dates)
    rebalance_dates = [g.iloc[0] for _, g in ds.groupby(ds.dt.to_period("M"))]

    for rb_date in rebalance_dates:
        rb_idx = all_dates.index(rb_date)
        if rb_idx < train_win:
            continue
        hold_end = min(rb_idx + hold_win, len(all_dates))
        if rb_idx >= hold_end:
            continue

        train_s = all_dates[rb_idx - train_win]
        train_e = all_dates[rb_idx - 1]
        hold_dates = all_dates[rb_idx:hold_end]

        # 训练段 IC
        ic_vals: dict[str, float] = {}
        for name, panel in factor_panels.items():
            f_train = panel.loc[train_s:train_e, common_syms]
            r_train = returns.loc[train_s:train_e, common_syms]
            if use_extreme:
                r_train = extreme_filter_returns(r_train, extreme_pct)
            ic_series = daily_cross_sectional_ic(
                f_train, r_train, min_stocks=MIN_STOCKS
            )
            ic_clean = ic_series.dropna()
            ic_vals[name] = float(ic_clean.mean()) if len(ic_clean) > 0 else 0.0

        # 权重 = IC_i / Σ|IC_j|, 只取正 IC
        pos_ic = {k: max(v, 0.0) for k, v in ic_vals.items()}
        total = sum(pos_ic.values())
        if total <= 1e-10:
            weights = {n: 1.0 / len(factor_panels) for n in factor_panels}
        else:
            weights = {k: v / total for k, v in pos_ic.items()}

        for n, w in weights.items():
            weights_acc[n].append(w)

        # 持有段加权合成: composite(t) = Σ w_i * factor_i(t)
        for name, panel in factor_panels.items():
            w = weights[name]
            if w <= 0:
                continue
            chunk = panel.loc[hold_dates, common_syms]
            composite.loc[hold_dates, common_syms] = composite.loc[
                hold_dates, common_syms
            ].add(w * chunk, fill_value=0.0)

    # 训练取样股票为空的列保持 NaN
    weights_history = {
        n: float(np.mean(ws)) if ws else 0.0 for n, ws in weights_acc.items()
    }
    return composite, weights_history


def equal_weight_composite(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """等权合成: composite = mean(factors)."""
    aligned: list[pd.DataFrame] = []
    common_idx = None
    common_syms = None
    for p in factor_panels.values():
        if common_idx is None:
            common_idx = p.index
            common_syms = p.columns
        else:
            common_idx = common_idx.intersection(p.index)
            common_syms = common_syms.intersection(p.columns)
    aligned = [p.loc[common_idx, common_syms] for p in factor_panels.values()]
    stack = pd.concat(aligned, axis=0, keys=range(len(aligned)))
    return stack.groupby(level=1).mean()


# ── 回测 / 评估 ───────────────────────────────────────────────


def long_short_returns(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = TOP_PCT,
) -> pd.Series:
    """逐日按 composite 排序取 top_pct 多头, 返回日级多头收益 (%)."""
    cd = composite.index.intersection(returns.index)
    cs = composite.columns.intersection(returns.columns)
    c, r = composite.loc[cd, cs], returns.loc[cd, cs]
    ls = []
    for dt in cd:
        ct = c.loc[dt].dropna()
        rt = r.loc[dt]
        both = ct.index.intersection(rt.index)
        if len(both) < MIN_STOCKS:
            ls.append(np.nan)
            continue
        ct, rt = ct[both], rt[both]
        n_long = max(len(ct) * int(top_pct * 10) // 10, 1)
        top_idx = ct.sort_values(ascending=False).index[:n_long]
        ls.append(float(rt[top_idx].mean() * 100))
    return pd.Series(index=cd, data=ls, name="long_only")


def metrics(
    ret: pd.Series, composite: pd.DataFrame, returns: pd.DataFrame
) -> dict[str, float]:
    """计算 AnnRet / Sharpe / MDD / IC / IR."""
    ret = ret.dropna()
    if len(ret) < 5:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "ic": 0.0, "ir": 0.0}
    ann = float(ret.mean() * 252)
    std = float(ret.std() * np.sqrt(252))
    sharpe = ann / std if std > 1e-10 else 0.0
    cum = (1 + ret / 100).cumprod()
    rm = cum.cummax()
    mdd = float(((cum - rm) / rm).min() * 100)
    eval_ = FactorEval()
    try:
        cd = composite.index.intersection(returns.index)
        cs = composite.columns.intersection(returns.columns)
        ic_series = eval_.ic(
            composite.loc[cd, cs], returns.loc[cd, cs], min_stocks=MIN_STOCKS
        )
        ic_summary = eval_.ic_summary(ic_series)
        ic_mean = float(ic_summary.get("mean_ic", 0.0) or 0.0)
        ir_val = float(ic_summary.get("ir", 0.0) or 0.0)
    except Exception:
        ic_mean, ir_val = 0.0, 0.0
    return {
        "ann_ret": round(ann, 4),
        "sharpe": round(sharpe, 4),
        "mdd": round(mdd, 4),
        "ic": round(ic_mean, 6),
        "ir": round(ir_val, 4),
    }


# ── main ──────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    print("=" * 60)
    print("agent04: 极端样本训练 + IC 加权复合策略")
    print("=" * 60)

    cache = FactorCache()

    print("\n[1/5] 加载 8 缓存因子 + 自算 STR...")
    factors: dict[str, pd.DataFrame] = {}
    for name in FACTOR_NAMES:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            logger.warning("因子 %s 加载失败, 跳过", name)
            continue
        factors[name] = p
        print(f"  {name}: {p.shape}")

    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("  ERROR: 无行情数据, 退出")
        return {}
    str_panel = compute_str(close, window=STR_WINDOW, delta=STR_DELTA)
    factors["STR(5d)"] = str_panel
    print(f"  STR(5d): {str_panel.shape}")

    # 收益 (next-day forward return 作为 IC 评估目标)
    returns = close.pct_change().shift(-1)
    print(f"  returns: {returns.shape}")

    # 三个方案都用相同的对齐面板
    common_idx = returns.index
    for p in factors.values():
        common_idx = common_idx.intersection(p.index)
    common_syms = returns.columns
    for p in factors.values():
        common_syms = common_syms.intersection(p.columns)
    returns = returns.loc[common_idx, common_syms]
    for n in list(factors.keys()):
        factors[n] = factors[n].loc[common_idx, common_syms]
    print(f"  对齐后: {len(common_idx)} 交易日 / {len(common_syms)} 股票")

    print("\n[2/5] Baseline: 等权 9 因子...")
    baseline_composite = equal_weight_composite(factors)
    baseline_ret = long_short_returns(baseline_composite, returns)
    baseline_m = metrics(baseline_ret, baseline_composite, returns)
    print(f"  Baseline: {baseline_m}")

    print("\n[3/5] 全样本 IC 加权...")
    full_composite, full_w = ic_weighted_composite(
        factors, returns, TRAIN_DAYS, HOLD_DAYS, use_extreme=False
    )
    full_ret = long_short_returns(full_composite, returns)
    full_m = metrics(full_ret, full_composite, returns)
    print(f"  Full-IC: {full_m}")
    print(f"  权重均值: {full_w}")

    print("\n[4/5] 极端样本 IC 加权 (extreme_pct=0.10)...")
    extreme_composite, extreme_w = ic_weighted_composite(
        factors,
        returns,
        TRAIN_DAYS,
        HOLD_DAYS,
        use_extreme=True,
        extreme_pct=EXTREME_PCT,
    )
    extreme_ret = long_short_returns(extreme_composite, returns)
    extreme_m = metrics(extreme_ret, extreme_composite, returns)
    print(f"  Extreme-IC: {extreme_m}")
    print(f"  权重均值: {extreme_w}")

    # ── 结果表格 ────────────────────────────────────────────
    rows = [
        {
            "策略": "Baseline 等权",
            "年化%": f"{baseline_m['ann_ret']:.2f}",
            "Sharpe": f"{baseline_m['sharpe']:.3f}",
            "MDD%": f"{baseline_m['mdd']:.2f}",
            "IC": f"{baseline_m['ic']:.4f}",
            "IR": f"{baseline_m['ir']:.3f}",
        },
        {
            "策略": "全样本 IC 加权",
            "年化%": f"{full_m['ann_ret']:.2f}",
            "Sharpe": f"{full_m['sharpe']:.3f}",
            "MDD%": f"{full_m['mdd']:.2f}",
            "IC": f"{full_m['ic']:.4f}",
            "IR": f"{full_m['ir']:.3f}",
        },
        {
            "策略": "极端样本 IC 加权",
            "年化%": f"{extreme_m['ann_ret']:.2f}",
            "Sharpe": f"{extreme_m['sharpe']:.3f}",
            "MDD%": f"{extreme_m['mdd']:.2f}",
            "IC": f"{extreme_m['ic']:.4f}",
            "IR": f"{extreme_m['ir']:.3f}",
        },
    ]
    table = pd.DataFrame(rows)
    print("\n[5/5] 策略绩效对比:")
    print(table.to_string(index=False))

    # ── 写结果 ───────────────────────────────────────────────
    run_id = f"agent04_extreme_ic_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion_agents" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "params": {
            "factors": list(factors.keys()),
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "extreme_pct": EXTREME_PCT,
            "top_pct": TOP_PCT,
            "str_window": STR_WINDOW,
        },
        "strategies": {
            "baseline_equal": baseline_m,
            "full_ic_weighted": full_m,
            "extreme_ic_weighted": extreme_m,
        },
        "weights": {
            "full_sample": full_w,
            "extreme_sample": extreme_w,
        },
        "improvement": {
            "extreme_vs_baseline_sharpe": round(
                extreme_m["sharpe"] - baseline_m["sharpe"], 4
            ),
            "full_vs_baseline_sharpe": round(
                full_m["sharpe"] - baseline_m["sharpe"], 4
            ),
            "extreme_vs_full_sharpe": round(extreme_m["sharpe"] - full_m["sharpe"], 4),
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    meta = {
        "command": "uv run python3 scripts/research/fusion_agents/agent04_extreme_ic.py",
        "params": {"start": START, "end": END},
        "ts": pd.Timestamp.now().isoformat(),
        "exit_code": 0,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )

    report = [
        "# agent04: 极端样本训练 + IC 加权复合策略 报告",
        "",
        f"- 数据: {START} → {END}",
        f"- 因子 ({len(factors)}): {list(factors.keys())}",
        f"- 训练 {TRAIN_DAYS}d → 持有 {HOLD_DAYS}d",
        f"- 极端样本: top/bottom {EXTREME_PCT * 100:.0f}% 截面收益",
        f"- 多头: top {TOP_PCT * 100:.0f}% 因子值",
        "",
        "## 绩效对比",
        "",
        "| 策略 | 年化% | Sharpe | MDD% | IC | IR |",
        "|---|---|---|---|---|---|",
    ]
    report.extend(
        f"| {r['策略']} | {r['年化%']} | {r['Sharpe']} | {r['MDD%']} | {r['IC']} | {r['IR']} |"
        for r in rows
    )
    report.extend(
        [
            "",
            "## 因子权重均值 (full_sample)",
            "",
            "| 因子 | 权重 |",
            "|---|---|",
        ]
    )
    for n, w in sorted(full_w.items(), key=lambda x: -x[1]):
        report.append(f"| {n} | {w:.4f} |")
    report.extend(
        [
            "",
            "## 因子权重均值 (extreme_sample)",
            "",
            "| 因子 | 权重 |",
            "|---|---|",
        ]
    )
    for n, w in sorted(extreme_w.items(), key=lambda x: -x[1]):
        report.append(f"| {n} | {w:.4f} |")
    report.extend(
        [
            "",
            "## 结论",
            "",
            f"- 极端样本 IC 加权 vs Baseline: ΔSharpe = {result['improvement']['extreme_vs_baseline_sharpe']:+.3f}",
            f"- 全样本 IC 加权 vs Baseline:    ΔSharpe = {result['improvement']['full_vs_baseline_sharpe']:+.3f}",
            f"- 极端 vs 全样本:                ΔSharpe = {result['improvement']['extreme_vs_full_sharpe']:+.3f}",
        ]
    )
    (out_dir / "report.md").write_text("\n".join(report))

    print(f"\n结果保存: {out_dir}/")
    print(f"耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    run()
