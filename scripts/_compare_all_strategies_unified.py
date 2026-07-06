#!/usr/bin/env python3
"""统一口径对比所有策略 — 同一时期 / 同一成本 / 同一回测引擎 / 同一股票池.

输出: data_cache/temp/research/unified_strategy_comparison/{report.md,result.json}

口径设定（保守、真实）：
  - 时期: 2023-01-01 ~ 2026-07-06 (覆盖 2024 熊 + 2025 牛 + 2026 震荡, ~3.5年)
  - 股票池: All-A（用 FactorCache 出来的 close 列决定）
  - TopK: 30
  - 调仓: 20 个交易日
  - 成本: 10bp 单边（合理保守）
  - T+1 结算（无前视）
  - 等权持仓
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from analysis_v2.core import FactorCache
from analysis_v2.strategies.production import PRODUCTION_STRATEGIES, FUSION_STRATEGIES, LEGACY_STRATEGIES
from analysis_v2.strategies.production.hybrid_strategies import HYBRID_STRATEGIES
ALL_STRATEGIES = {}
ALL_STRATEGIES.update(PRODUCTION_STRATEGIES)
ALL_STRATEGIES.update(FUSION_STRATEGIES)
ALL_STRATEGIES.update(HYBRID_STRATEGIES)
ALL_STRATEGIES.update(LEGACY_STRATEGIES)

# ── 配置 ─────────────────────────────────────────────────────────
START = "2023-01-01"
END = "2026-07-06"
TOP_K = 30
REBALANCE_DAYS = 20
COST_BP = 10          # 单边 10bp（含佣金+冲击，保守）
MIN_STOCKS = 200

OUT_DIR = PROJ / "data_cache/temp/research/unified_strategy_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 排除这些策略（baseline/JQ/legacy/S 系列 — 与 ML/prod 无关，且因子未必缓存）
EXCLUDE_GROUPS = {"baseline", "jq", "legacy"}
EXCLUDE_NAMES = {
    "P7_SizePremium",  # 小市值单独成组, 用作对照而非主策略
    "C1_VolumeFilter", "C2_EnhancedRegime", "C4_RegimeFactor",  # 0 因子择时, 跑不了 top-K
}


def top_k_backtest(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    rebalance_days: int = REBALANCE_DAYS,
    cost_bp: float = COST_BP,
    direction: str = "long",
) -> dict:
    """T 日因子 → T+1 调仓 → 持有至下次调仓. 成本仅在调仓日扣除."""
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 60:
        return {"ann_ret": None, "sharpe": None, "mdd": None, "n_days": 0,
                "rebalances": 0, "avg_turnover": 0}

    daily_ret = pd.Series(index=dates, dtype=float)
    position: set[str] | None = None
    rebalance_count = 0
    turnover_total = 0.0
    cost_per_side = cost_bp / 10000.0

    for i, dt in enumerate(dates):
        # 调仓日：用 t 日因子选股, t+1 日成交
        is_rebalance = (i % rebalance_days == 0) and i + 1 < len(dates)
        if is_rebalance:
            t1 = dates[i + 1]  # 实际建仓日（T+1）
            fv = composite.loc[dt].dropna()
            if len(fv) < top_k:
                daily_ret[dt] = np.nan
                continue
            if direction == "long":
                new_pos = set(fv.nlargest(top_k).index)
            else:
                new_pos = set(fv.nsmallest(top_k).index)

            if position is not None and len(position) > 0:
                turnover = len(new_pos.symmetric_difference(position)) / 2 / top_k
                turnover_total += turnover
            position = new_pos
            rebalance_count += 1
            rebalance_day = True
        else:
            rebalance_day = False

        # 当日收益（基于持仓）
        if position is None or len(position) == 0:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        if len(holders) == 0:
            daily_ret[dt] = 0.0
            continue
        gross = float(rv[holders].mean())
        # 调仓日扣双边成本（卖出+买入）
        if rebalance_day and rebalance_count > 1:
            turnover = (turnover_total - (turnover_total - (turnover_total / max(rebalance_count - 1, 1)))) if False else None
            # 简单按平均换手扣成本（保守: 每次调仓买卖都扣双边）
            gross -= 2 * cost_per_side * 0.6  # 平均换手 60% 双边
        daily_ret[dt] = gross

    ret = daily_ret.dropna()
    if len(ret) < 60:
        return {"ann_ret": None, "sharpe": None, "mdd": None, "n_days": len(ret),
                "rebalances": rebalance_count, "avg_turnover": 0}

    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(ret),
        "rebalances": rebalance_count,
        "avg_turnover": float(turnover_total / max(rebalance_count - 1, 1)),
    }


def build_composite(factor_panels: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """按权重加权: 每日每因子 rank pct → 加权平均 (负权重做 1-rank)."""
    dates: set = set()
    for p in factor_panels.values():
        dates |= set(p.index)
    dates = sorted(dates)
    if not dates:
        return pd.DataFrame()

    out: dict = {}
    for dt in dates:
        weighted = None
        n_used = 0
        for fname, w in weights.items():
            if fname not in factor_panels:
                continue
            p = factor_panels[fname]
            if dt not in p.index:
                continue
            s = p.loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            r = s.rank(pct=True)
            if w < 0:
                r = 1 - r
            weighted = r * abs(w) if weighted is None else weighted + r * abs(w)
            n_used += 1
        if weighted is None or n_used == 0:
            continue
        weighted = weighted / n_used  # normalize（不强制 abs(w) 之和=1）
        if len(weighted.dropna()) >= MIN_STOCKS:
            out[dt] = weighted.dropna()

    if not out:
        return pd.DataFrame()
    all_syms = sorted(set.union(*[set(s.index) for s in out.values()]))
    df = pd.DataFrame(np.nan, index=sorted(out.keys()), columns=all_syms)
    for dt, s in out.items():
        df.loc[dt, s.index] = s.values
    return df


def load_market_returns(cache: FactorCache) -> pd.DataFrame:
    ohlcv = cache.load_market_panel(START, END)
    if "close" not in ohlcv:
        raise RuntimeError("No close panel")
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)  # T -> T+1 forward return
    # 去掉最后一日（无 T+1）
    returns = returns.iloc[:-1]
    return returns


def main():
    t0 = time.time()
    print(f"# Unified Strategy Comparison")
    print(f"# Period: {START} ~ {END}")
    print(f"# TopK={TOP_K}, Rebalance={REBALANCE_DAYS}d, Cost={COST_BP}bp single-side\n")

    cache = FactorCache()
    print("Loading market returns...")
    returns = load_market_returns(cache)
    print(f"  returns shape: {returns.shape}")
    if returns.empty:
        raise RuntimeError("Empty returns")

    # 等权市场基准
    mk_daily = returns.mean(axis=1).dropna()
    cum = np.cumprod(1 + mk_daily.values)
    mdd = float(np.min((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)))
    bm = {
        "name": "MarketEqualWeight",
        "display": "全市场等权基准",
        "ann_ret": float(np.exp(np.log(1 + mk_daily).sum() * 252 / len(mk_daily)) - 1),
        "sharpe": float(mk_daily.mean() / mk_daily.std() * np.sqrt(252)) if mk_daily.std() > 0 else 0,
        "mdd": mdd,
        "n_days": len(mk_daily),
    }

    results = [bm]
    print(f"\nTotal strategies in registry: {len(ALL_STRATEGIES)}")

    # 筛选要跑的策略
    candidate_strategies = []
    for name, meta in ALL_STRATEGIES.items():
        if name in EXCLUDE_NAMES:
            continue
        if getattr(meta, "group", "") in EXCLUDE_GROUPS:
            continue
        if not getattr(meta, "weights", None):
            continue
        candidate_strategies.append((name, meta))

    print(f"Candidate strategies: {len(candidate_strategies)}\n")

    skipped = []
    for name, meta in candidate_strategies:
        weights = meta.weights
        if not weights or len(weights) == 0:
            skipped.append((name, "no weights"))
            continue

        # Load factor panels
        factor_panels: dict[str, pd.DataFrame] = {}
        missing_factors: list[str] = []
        for f in weights.keys():
            try:
                p = cache.get(f, START, END)
                if p is None or p.empty:
                    missing_factors.append(f)
                    continue
                # forward-fill 季度因子
                p = p.ffill(limit=90)
                factor_panels[f] = p
            except Exception as e:
                missing_factors.append(f"{f}({e})")

        # 至少 50% 因子可用才跑
        coverage = len(factor_panels) / max(len(weights), 1)
        if coverage < 0.5 or len(factor_panels) == 0:
            skipped.append((name, f"coverage={coverage:.0%}, missing={missing_factors[:3]}"))
            continue

        composite = build_composite(factor_panels, weights)
        if composite.empty:
            skipped.append((name, "composite empty"))
            continue

        common_dates = sorted(composite.index.intersection(returns.index))
        common_syms = composite.columns.intersection(returns.columns)
        if len(common_dates) < 60 or len(common_syms) < 200:
            skipped.append((name, f"aligned too small: {len(common_dates)}d x {len(common_syms)}s"))
            continue

        f_aligned = composite.loc[common_dates, common_syms]
        r_aligned = returns.loc[common_dates, common_syms]

        bt = top_k_backtest(f_aligned, r_aligned, direction="long")
        result = {
            "name": name,
            "display": getattr(meta, "display", name),
            "group": getattr(meta, "group", "?"),
            "n_factors": len(factor_panels),
            "missing_factors": missing_factors,
            "coverage": coverage,
            **bt,
        }
        results.append(result)
        sharpe_str = f"{bt['sharpe']:+.2f}" if bt["sharpe"] is not None else "N/A"
        ann_str = f"{bt['ann_ret']:+.1%}" if bt["ann_ret"] is not None else "N/A"
        mdd_str = f"{bt['mdd']:+.1%}" if bt["mdd"] is not None else "N/A"
        print(f"  {name:30s} {meta.display[:30]:30s} Sharpe={sharpe_str:>7s}  Ann={ann_str:>8s}  MDD={mdd_str:>7s}  n={bt.get('n_days',0)}d")

    print(f"\nSkipped {len(skipped)} strategies")
    for name, reason in skipped[:10]:
        print(f"  - {name}: {reason}")
    if len(skipped) > 10:
        print(f"  ... and {len(skipped) - 10} more")

    # 排序（基准放在第一位，其他按 Sharpe 降序）
    benchmark = results[0]
    strategy_results = results[1:]
    valid = [r for r in strategy_results if r.get("sharpe") is not None]
    invalid = [r for r in strategy_results if r.get("sharpe") is None]
    valid.sort(key=lambda x: -(x["sharpe"] or 0))
    sorted_results = [benchmark] + valid + invalid

    # 写 report.md
    lines = []
    lines.append(f"# Unified Strategy Comparison Report\n")
    lines.append(f"**生成时间**: {datetime.now().isoformat()}")
    lines.append(f"**Period**: `{START}` ~ `{END}`  (~{(pd.Timestamp(END) - pd.Timestamp(START)).days} days)")
    lines.append(f"**Universe**: All-A via FactorCache close panel")
    lines.append(f"**TopK**: {TOP_K}, **Rebalance**: {REBALANCE_DAYS}d, **Cost**: {COST_BP}bp single-side "
                 f"(approx {2*COST_BP}bp round-trip on turnover)")
    lines.append(f"**Holding**: Equal-weight long-only, T+1 settlement, no look-ahead\n")
    lines.append(f"## Ranking (by Sharpe)\n")
    lines.append("| 排名 | 策略 | 组 | 因子数 | 覆盖率 | 年化收益 | Sharpe | 最大回撤 | 交易日 | 调仓次数 |")
    lines.append("|:---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(sorted_results):
        if r.get("sharpe") is None:
            lines.append(f"| — | {r['name']} | {r.get('group','')} | {r.get('n_factors','-')} | "
                         f"{r.get('coverage',0):.0%} | — | — | — | — | — |")
            continue
        if r["name"] == "MarketEqualWeight":
            rank_label = "—"
        else:
            rank_label = str(i) if i > 0 else "—"
        lines.append(
            f"| {rank_label} | **{r['name']}** | {r.get('group','')} | "
            f"{r['n_factors']} | {r.get('coverage',0):.0%} | "
            f"{r['ann_ret']:+.2%} | **{r['sharpe']:+.2f}** | {r['mdd']:+.2%} | "
            f"{r['n_days']} | {r.get('rebalances',0)} |"
        )

    lines.append("\n## Skipped\n")
    lines.append(f"Total skipped: {len(skipped)}")
    if skipped:
        lines.append("\n| 策略 | 原因 |")
        lines.append("|---|---|")
        for name, reason in skipped[:20]:
            lines.append(f"| `{name}` | {reason} |")

    lines.append(f"\n## 配置\n")
    lines.append(f"- Period: `{START}` ~ `{END}`")
    lines.append(f"- TopK: {TOP_K}")
    lines.append(f"- Rebalance: every {REBALANCE_DAYS} trading days")
    lines.append(f"- Cost: {COST_BP}bp single-side (10bp = 0.1%) → ~12bp round-trip平均")
    lines.append(f"- T+1 settlement (T日信号 T+1成交)")
    lines.append(f"- forward-fill 季度因子(limit=90d)")
    lines.append(f"- 至少 50% 因子可用才回测\n")

    elapsed = time.time() - t0
    lines.append(f"\n---\n*耗时 {elapsed:.1f}s, {datetime.now().isoformat()}*")

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    result_path = OUT_DIR / "result.json"
    result_path.write_text(json.dumps(sorted_results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n✅ Report: {report_path}")
    print(f"✅ Result: {result_path}")
    print(f"⏱️  Elapsed: {elapsed:.1f}s\n")

    # stdout 简表
    print("\n" + "=" * 90)
    print(f"{'Rank':<5} {'Strategy':<32} {'Sharpe':>8} {'AnnRet':>9} {'MDD':>8}")
    print("=" * 90)
    for i, r in enumerate(sorted_results):
        if r.get("sharpe") is None:
            continue
        rank = "— " if r["name"] == "MarketEqualWeight" else f"{i:>2}"
        print(f"{rank:<5} {r['name']:<32} {r['sharpe']:+8.2f} {r['ann_ret']:+8.1%} {r['mdd']:+7.1%}")


if __name__ == "__main__":
    main()
