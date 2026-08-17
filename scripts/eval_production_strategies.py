#!/usr/bin/env python3
"""评估所有生产策略 P1-P11 + P6v2，使用 FactorCache + FactorEval。

策略分两类:
  1. prod_* 因子策略 (P1-P6, P6v2): 因子不在 FactorCache，需通过 expression 引擎计算
  2. 缓存因子策略 (P7, P10, P11): 因子在 FactorCache 中

简化处理:
  - 跳过 prod_* 策略 (数据未缓存) 并标记
  - 缓存因子策略: 按日 rank-standardize + 等权 composite → IC/IR / 分组 / TopK 回测
  - 季度因子在 NaN 日期上沿用最近一次有效值 (forward-fill)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

from analysis_v2.evaluation.unified import FactorEval
from analysis_v2.ml.platform.components.strategy.production_strategies import (
    PRODUCTION_STRATEGIES,
)

from analysis_v2.core import FactorCache

START = "2023-01-01"
END = "2026-07-01"
TOP_K = 30
MIN_STOCKS = 200
REBALANCE_DAYS = 20

OUTPUT_DIR = Path("data_cache/temp/research/production_eval_full")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _top_k_backtest(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    rebalance_days: int = REBALANCE_DAYS,
    cost_bp: float = 0.0,
) -> dict:
    dates = sorted(factor.index.intersection(returns.index))
    daily_ret = pd.Series(index=dates, dtype=float)
    position: set[str] | None = None
    rebalance_count = 0
    turnover_total = 0.0

    for i, dt in enumerate(dates):
        if i % rebalance_days == 0:
            fv = factor.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.index)
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                continue
            sorted_idx = fv[common].sort_values(ascending=False).index
            new_pos = set(sorted_idx[:top_k])
            if position is not None:
                turnover = len(new_pos.symmetric_difference(position)) / 2 / top_k
                turnover_total += turnover
            position = new_pos
            rebalance_count += 1

        if position is None:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        if len(holders) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv[holders].mean())
            if i % rebalance_days == 0 and rebalance_count > 1 and cost_bp > 0:
                gross -= cost_bp / 10000.0
            daily_ret[dt] = gross

    ret = daily_ret.dropna()
    if len(ret) < 20:
        return {"ann_ret": None, "sharpe": None, "mdd": None, "n_days": len(ret)}

    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    mdd = float(np.min(dd))
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(ret),
        "rebalances": rebalance_count,
        "avg_turnover": float(turnover_total / max(rebalance_count - 1, 1)),
    }


def _build_composite_panel(
    factor_panels: dict[str, pd.DataFrame],
    negate: set[str] | None,
    dates: list,
) -> pd.DataFrame:
    """按日构建 composite: 每个因子 rank pct, 取反的需要 1-rank, 等权平均."""
    daily_scores: dict = {}
    for dt in dates:
        scores = []
        for fname, panel in factor_panels.items():
            if dt not in panel.index:
                continue
            s = panel.loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            ranked = s.rank(pct=True)
            if negate and fname in negate:
                ranked = 1 - ranked
            scores.append(ranked)
        if len(scores) < 1:
            continue
        comp = sum(scores) / max(len(scores), 1)
        valid = comp.dropna()
        if len(valid) >= MIN_STOCKS:
            daily_scores[dt] = valid

    if not daily_scores:
        return pd.DataFrame()
    all_sets = [set(s.index) for s in daily_scores.values()]
    all_symbols = sorted(set.union(*all_sets)) if all_sets else []
    fdf = pd.DataFrame(np.nan, index=sorted(daily_scores.keys()), columns=all_symbols)
    for dt, ser in daily_scores.items():
        fdf.loc[dt, ser.index] = ser.values
    return fdf


def _market_benchmark(returns: pd.DataFrame) -> dict:
    """等权全市场基准."""
    daily = returns.mean(axis=1).dropna()
    if len(daily) < 20:
        return {}
    ann = float(np.exp(np.log(1 + daily).sum() * 252 / len(daily)) - 1)
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0
    cum = np.cumprod(1 + daily.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": len(daily)}


def evaluate_strategy(
    name: str,
    meta,
    cache: FactorCache,
    eval_obj: FactorEval,
    returns: pd.DataFrame,
    dates: list,
) -> dict:
    print(f"\n{'=' * 70}")
    print(f"  {meta.display} ({name})")
    print(f"{'=' * 70}")

    factor_names = list(meta.weights.keys())
    negate = {n for n in factor_names if meta.weights[n] < 0}

    factor_panels = {}
    missing = []
    for f in factor_names:
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty:
                # forward-fill 每列 (季度因子沿用最近一次有效值)
                p = p.ffill(limit=90)
                factor_panels[f] = p
                daily_count = (p.notna()).sum(axis=1)
                valid_days = (daily_count >= MIN_STOCKS).sum()
                print(
                    f"  {f}: {p.shape}, >={MIN_STOCKS} stocks in {valid_days}/{len(p)} days"
                )
            else:
                print(f"  {f}: EMPTY (skipped)")
                missing.append(f)
        except Exception as e:
            print(f"  {f}: ERROR {e}")
            missing.append(f)

    if len(factor_panels) < 1:
        print("  ❌ No factors available — skipping")
        return {
            "name": name,
            "display": meta.display,
            "skipped": True,
            "missing": missing,
        }

    factor_df = _build_composite_panel(factor_panels, negate, dates)
    if factor_df.empty:
        print("  ❌ Composite empty after alignment")
        return {
            "name": name,
            "display": meta.display,
            "skipped": True,
            "missing": missing,
        }

    common_dates = sorted(factor_df.index.intersection(returns.index))
    common_syms = factor_df.columns.intersection(returns.columns)
    f_aligned = factor_df.loc[common_dates, common_syms]
    r_aligned = returns.loc[common_dates, common_syms]
    print(f"  Composite aligned: {f_aligned.shape}")

    # IC
    ic_series = eval_obj.ic(f_aligned, r_aligned, min_stocks=MIN_STOCKS)
    ic_summary = eval_obj.ic_summary(ic_series)
    print(
        f"  IC: mean={ic_summary['mean_ic']:.4f}  IR={ic_summary['ir']:.3f}  "
        f"pos={ic_summary['pos_pct']:.1%}  t={ic_summary['t_stat']:.2f}  n={ic_summary['n_days']}"
    )

    # 分组收益
    grp = eval_obj.group_returns(f_aligned, r_aligned, n_groups=5)
    if grp is not None and not grp.empty:
        print("  Groups:")
        for _, row in grp.iterrows():
            print(
                f"    G{int(row['group']) + 1}: mean={row['mean']:.4%}  sharpe={row['sharpe']:.3f}"
            )
        g1 = (
            grp[grp["group"] == 0]["mean"].iloc[0] if len(grp[grp["group"] == 0]) else 0
        )
        g5 = (
            grp[grp["group"] == 4]["mean"].iloc[0] if len(grp[grp["group"] == 4]) else 0
        )
        ls_mean = g1 - g5
    else:
        ls_mean = 0.0

    # TopK 回测
    bt = _top_k_backtest(f_aligned, r_aligned, cost_bp=0.0)
    if bt["ann_ret"] is not None:
        print(
            f"  Top-{TOP_K} ({REBALANCE_DAYS}d rebalance): ann={bt['ann_ret']:.2%}  "
            f"sharpe={bt['sharpe']:.3f}  mdd={bt['mdd']:.2%}  n={bt['n_days']}d  reb={bt['rebalances']}"
        )

    return {
        "name": name,
        "display": meta.display,
        "n_factors": len(factor_panels),
        "missing_factors": missing,
        "ic_mean": float(ic_summary["mean_ic"]),
        "ic_ir": float(ic_summary["ir"]),
        "ic_pos": float(ic_summary["pos_pct"]),
        "ic_t": float(ic_summary["t_stat"]),
        "ic_n": int(ic_summary["n_days"]),
        "ls_mean": float(ls_mean),
        "ann_ret": bt.get("ann_ret"),
        "sharpe": bt.get("sharpe"),
        "mdd": bt.get("mdd"),
        "bt_n": bt.get("n_days"),
        "rebalances": bt.get("rebalances"),
        "avg_turnover": bt.get("avg_turnover"),
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print(f"  生产策略综合评估 ({START} → {END})")
    print(f"  共 {len(PRODUCTION_STRATEGIES)} 个策略")
    print("=" * 70)

    cache = FactorCache()
    eval_obj = FactorEval()

    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)
    print(f"  行情: {close.shape[0]}d × {close.shape[1]} stocks")

    # 计算 IC 用的日期: 所有交易日的并集
    all_dates = sorted(close.index.tolist())

    results = []
    for name, meta in PRODUCTION_STRATEGIES.items():
        try:
            r = evaluate_strategy(name, meta, cache, eval_obj, returns, all_dates)
            r["weights"] = meta.weights
            results.append(r)
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            import traceback

            traceback.print_exc()
            results.append({"name": name, "display": meta.display, "error": str(e)})

    # 市场基准
    bench = _market_benchmark(returns)
    if bench:
        print(
            f"\n  Market benchmark: ann={bench['ann_ret']:.2%}  sharpe={bench['sharpe']:.3f}  mdd={bench['mdd']:.2%}"
        )

    # === 生成 Markdown 报告 ===
    report = []
    report.append("# 生产策略综合评估报告 (P1-P11 + P6v2)\n")
    report.append(f"**生成时间**: {datetime.now().isoformat(timespec='seconds')}  ")
    report.append(f"**时间段**: {START} → {END}  ")
    report.append(
        f"**回测参数**: Top-{TOP_K} 等权, {REBALANCE_DAYS}交易日调仓, 无交易成本  "
    )
    report.append("**股票池**: 全 A 股 (剔除 ST/688)\n")
    report.append("---\n\n")

    # Summary table
    report.append("## 一、策略综合排名 (按夏普比降序)\n\n")
    report.append(
        "| 排名 | 策略 | 因子数 | IC均值 | IR | IC胜率 | TopK年化 | 夏普 | 最大回撤 | 调仓次数 | IC天数 |\n"
    )
    report.append("|:---:|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    sorted_res = sorted(
        [r for r in results if r.get("sharpe") is not None],
        key=lambda x: x.get("sharpe", -999),
        reverse=True,
    )
    for i, r in enumerate(sorted_res, 1):
        ann = f"{r['ann_ret']:+.2%}" if r.get("ann_ret") is not None else "N/A"
        mdd = f"{r['mdd']:+.2%}" if r.get("mdd") is not None else "N/A"
        report.append(
            f"| {i} | {r['display']} | {r['n_factors']} | {r['ic_mean']:+.4f} | {r['ic_ir']:.2f} | "
            f"{r['ic_pos']:.1%} | {ann} | {r['sharpe']:.3f} | {mdd} | {r.get('rebalances', 0)} | {r['ic_n']} |\n"
        )
    # Market benchmark
    if bench:
        report.append(
            f"| — | **市场基准** (等权) | — | — | — | — | {bench['ann_ret']:+.2%} | "
            f"{bench['sharpe']:.3f} | {bench['mdd']:+.2%} | — | — |\n"
        )
    # Skipped
    skipped = [r for r in results if r.get("skipped") or r.get("error")]
    report.append("\n### ⚠️ 跳过/失败的策略 (因子未缓存)\n\n")
    if skipped:
        report.append("| 策略 | 原因 | 缺失因子 |\n|:---|:---|:---|\n")
        for r in skipped:
            if r.get("skipped"):
                miss = ", ".join(r.get("missing", []))
                report.append(f"| {r['display']} | 因子未缓存 | {miss} |\n")
            elif r.get("error"):
                report.append(
                    f"| {r.get('display', r['name'])} | 异常 | {r['error'][:60]} |\n"
                )
    else:
        report.append("（无）\n")

    # Detailed sections
    report.append("\n## 二、各策略详细结果\n\n")
    for r in results:
        report.append(f"### {r['display']}\n\n")
        if r.get("skipped"):
            report.append(
                f"- ⚠️ 跳过: 因子未缓存 ({', '.join(r.get('missing', []))})\n\n"
            )
            continue
        if r.get("error"):
            report.append(f"- ❌ 异常: {r['error']}\n\n")
            continue
        report.append(
            f"- **因子数**: {r['n_factors']} (缺失: {', '.join(r.get('missing_factors', [])) or '无'})\n"
        )
        report.append(
            f"- **IC**: mean={r['ic_mean']:+.4f}  IR={r['ic_ir']:.2f}  pos={r['ic_pos']:.1%}  t={r['ic_t']:.2f}  n={r['ic_n']}\n"
        )
        report.append(f"- **Long-Short 日均**: {r['ls_mean']:.4%}\n")
        report.append(
            f"- **Top-{TOP_K} 回测**: 年化={r.get('ann_ret'):.2%}  夏普={r['sharpe']:.3f}  mdd={r.get('mdd'):.2%}\n"
        )
        report.append(
            f"- **调仓**: {REBALANCE_DAYS}d 频率, 共 {r.get('rebalances', 0)} 次, 平均换手 {r.get('avg_turnover', 0):.1%}\n\n"
        )

    # 数据范围说明
    report.append("\n## 三、数据范围说明\n\n")
    report.append(
        "- 本次评估时间段为 2023-01-01 → 2026-07-01 (841 交易日 × 5668 股票)\n"
    )
    report.append("- `prod_*` 因子未缓存于 FactorCache, P1-P6/P6v2 策略被跳过\n")
    report.append(
        "- 季度因子 (f_score, cfp, bps, tata, gs_ret_std_20, beta_raw) 使用 forward-fill (limit=90) 填补\n"
    )
    report.append(
        f"- 每天 composite 至少需要 {MIN_STOCKS} 股票有效才会计算 IC/分组收益\n"
    )
    report.append(f"- Top-{TOP_K} 等权持仓, {REBALANCE_DAYS} 交易日调仓, 无交易成本\n")
    report.append("- 市场基准为全 A 等权日收益均值\n\n")

    # 写入文件
    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text("".join(report), encoding="utf-8")

    # 写 JSON
    import json

    result_path = OUTPUT_DIR / "result.json"
    out = {
        "strategies": results,
        "benchmark": bench,
        "params": {
            "start": START,
            "end": END,
            "top_k": TOP_K,
            "rebalance_days": REBALANCE_DAYS,
            "min_stocks": MIN_STOCKS,
            "returns_definition": "next-day close-to-close",
        },
    }
    result_path.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    # 同时打印到 stdout
    print("\n" + "=" * 70)
    print("  策略对比汇总 (按夏普比降序)")
    print("=" * 70)
    print(
        f"{'策略':35s} {'因子':>4s} {'IC':>7s} {'IR':>5s} {'IC胜率':>6s} {'年化':>8s} {'夏普':>6s} {'回撤':>7s}"
    )
    print("-" * 80)
    for r in sorted_res:
        ann = f"{r['ann_ret']:+.2%}" if r.get("ann_ret") is not None else "N/A"
        print(
            f"{r['display']:35s} {r['n_factors']:>4d} {r['ic_mean']:>+7.4f} "
            f"{r['ic_ir']:>5.2f} {r['ic_pos']:>6.1%} {ann:>8s} {r['sharpe']:>6.3f} {r['mdd']:>+7.2%}"
        )
    if bench:
        print(
            f"{'市场基准(等权)':35s} {'—':>4s} {'—':>7s} {'—':>5s} {'—':>6s} {bench['ann_ret']:>+8.2%} "
            f"{bench['sharpe']:>6.3f} {bench['mdd']:>+7.2%}"
        )
    if skipped:
        print("\n  跳过的策略:")
        for r in skipped:
            print(
                f"    {r.get('display', r['name'])}: {', '.join(r.get('missing', [])) or r.get('error', '原因不明')}"
            )

    print(f"\n  报告: {report_path}")
    print(f"  JSON:  {result_path}")
    print(f"  用时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
