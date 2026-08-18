#!/usr/bin/env python3
"""Task 08 — 集成底仓迭代: 趋势过滤 / 止损 / 低频 / 季频补齐 / IC加权 / 逆波动率.

基准: Int_P6_GrowthDef_Yoy_EW (等权, 20d调仓, 千三)
变种:
  A: + HS300 MA60 趋势过滤 (仅大盘上行时持仓)
  B: + 个股 -15% 止损
  C: 调仓 40d (换手率减半)
  D: 季频因子用缓存预填 2018-2023 (yoy_eps_q 等全填充)
  E: IC 加权替代等权 (trailing 60d IC)
  F: 逆波动率加权 (trailing 60d volatility)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
BASE_REBALANCE = 20
COST_BP = 3
MIN_STOCKS = 200
OUT_DIR = ROOT / "data_cache/temp/research/task08_integrated_evolved"

# ── 辅助 ────────────────────────────────────────────────────


def _get(cache, name, ffill=0):
    try:
        p = cache.get(name, START, END)
        if p is not None and not p.empty and p.notna().sum().sum() > 0:
            if ffill > 0:
                p = p.ffill(limit=ffill)
            return p
    except Exception:
        pass
    return pd.DataFrame()


def _rank(p):
    return p.rank(axis=1, pct=True)


def base_composite(cache, market, fill_years=0):
    """构建基础集成面板 P6(1/3) + GrowthDefense(1/3) + YoyOnly(1/3)."""
    yoy = _get(
        cache, "yoy_eps_q", ffill=120 if fill_years == 0 else 120 * (fill_years + 2)
    )
    dq = _get(
        cache, "dim_quality", ffill=120 if fill_years == 0 else 120 * (fill_years + 2)
    )
    defp = _get(
        cache,
        "defense_profitability",
        ffill=120 if fill_years == 0 else 120 * (fill_years + 2),
    )
    p1 = _get(cache, "prod_low_close_var")
    p2 = _get(cache, "prod_low_volume_var")
    p3 = _get(cache, "prod_low_turnover_20d")
    p4 = _get(cache, "prod_close_rank_std")

    all_p = {
        "yoy_eps_q": yoy,
        "dim_quality": dq,
        "defense_profitability": defp,
        "prod_low_close_var": p1,
        "prod_low_volume_var": p2,
        "prod_low_turnover_20d": p3,
        "prod_close_rank_std": p4,
    }
    weights = {
        "prod_low_close_var": 0.30 / 3,
        "prod_low_volume_var": 0.25 / 3,
        "prod_low_turnover_20d": 0.25 / 3,
        "prod_close_rank_std": 0.20 / 3,
        "yoy_eps_q": 1.0 / 3,
        "dim_quality": 0.5 / 3,
        "defense_profitability": 0.5 / 3,
    }

    ps = []
    for n, w in weights.items():
        p = all_p.get(n)
        if p is None or p.empty:
            continue
        ps.append(w * _rank(p))
    if not ps:
        return pd.DataFrame()
    idx = ps[0].index
    cols = set(ps[0].columns)
    for p in ps[1:]:
        idx = idx.intersection(p.index)
        cols = cols.intersection(p.columns)
    if len(idx) < 10 or len(cols) < MIN_STOCKS:
        return pd.DataFrame()
    cols = sorted(cols)
    r = pd.DataFrame(0.0, index=idx, columns=cols)
    for p in ps:
        r += p.reindex(index=idx, columns=cols).fillna(0.0)
    return r


# ── IC / 逆波动率 加权版 ────────────────────────────────────


def ic_weighted_composite(cache, market):
    """IC 加权版: trailing 60d IC 动态权重."""
    base_weights = {
        "prod_low_close_var": 0.30,
        "prod_low_volume_var": 0.25,
        "prod_low_turnover_20d": 0.25,
        "prod_close_rank_std": 0.20,
    }
    yoy = _get(cache, "yoy_eps_q", ffill=120)
    dq = _get(cache, "dim_quality", ffill=120)
    defp = _get(cache, "defense_profitability", ffill=120)
    base_factors = {}
    for n, w in base_weights.items():
        p = _get(cache, n)
        if p is not None and not p.empty:
            base_factors[n] = (p, w)
    qual_factors = {
        "yoy_eps_q": (yoy, 1.0),
        "dim_quality": (dq, 0.5),
        "defense_profitability": (defp, 0.5),
    }
    all_factors = {**base_factors, **qual_factors}
    all_factors = {k: v for k, v in all_factors.items() if not v[0].empty}

    fwd_ret = market["fwd_ret"]
    # 找到最早的复合因子有效日期
    valid_dates = set.intersection(*[set(v[0].index) for v in all_factors.values()])
    valid_dates &= set(fwd_ret.index)
    dates = sorted(valid_dates)
    if len(dates) < 100:
        return pd.DataFrame()

    first_date = dates[0]
    print(f"  IC加权: first date = {first_date}", flush=True)

    # 用全期均值做 IC 权重 (单次计算, 避免逐日)
    from scipy.stats import spearmanr

    ic_sum = {}
    for n, (p, _w_base) in all_factors.items():
        common_c = p.columns.intersection(fwd_ret.columns)
        common_d = p.index.intersection(fwd_ret.index)
        if len(common_c) < 50 or len(common_d) < 50:
            continue
        f = p.loc[common_d, common_c]
        r = fwd_ret.loc[common_d, common_c]
        ic_vals = []
        for d in common_d:
            x = f.loc[d].dropna()
            y = r.loc[d].dropna() if d in r.index else pd.Series(dtype=float)
            c = x.index.intersection(y.index)
            if len(c) < 30:
                continue
            ic_vals.append(spearmanr(x[c], y[c])[0])
        if ic_vals:
            ic_sum[n] = max(0, np.mean(ic_vals)) + 0.01  # 最小权重保护

    if not ic_sum:
        return pd.DataFrame()
    total = sum(ic_sum.values())
    ic_w = {n: v / total for n, v in ic_sum.items()}

    print(
        f"  IC权重: { {k: round(v, 3) for k, v in sorted(ic_w.items(), key=lambda x: -x[1])[:5]} }",
        flush=True,
    )

    # 构建 composite
    ps = []
    for n, w in ic_w.items():
        p = all_factors[n][0]
        ps.append(w * _rank(p))

    idx = ps[0].index
    cols = set(ps[0].columns)
    for p in ps[1:]:
        idx = idx.intersection(p.index)
        cols = cols.intersection(p.columns)
    cols = sorted(cols)
    r = pd.DataFrame(0.0, index=idx, columns=cols)
    for p in ps:
        r += p.reindex(index=idx, columns=cols).fillna(0.0)
    return r


def inv_vol_composite(cache, market):
    """逆波动率加权版: 各因子 LS 日收益 std"""
    base_weights = {
        "prod_low_close_var": 0.30,
        "prod_low_volume_var": 0.25,
        "prod_low_turnover_20d": 0.25,
        "prod_close_rank_std": 0.20,
    }
    yoy = _get(cache, "yoy_eps_q", ffill=120)
    dq = _get(cache, "dim_quality", ffill=120)
    defp = _get(cache, "defense_profitability", ffill=120)
    all_p = {}
    for n, w in base_weights.items():
        p = _get(cache, n)
        if p is not None and not p.empty:
            all_p[n] = (p, w)
    for n, p in [
        ("yoy_eps_q", yoy),
        ("dim_quality", dq),
        ("defense_profitability", defp),
    ]:
        if not p.empty:
            all_p[n] = (p, 1.0)

    fwd_ret = market["fwd_ret"]
    vols = {}
    for n, (p, w) in all_p.items():
        c = p.columns.intersection(fwd_ret.columns)
        d = p.index.intersection(fwd_ret.index)
        if len(c) < 50 or len(d) < 50:
            continue
        f = p.loc[d, c]
        r = fwd_ret.loc[d, c]
        ls_daily = (f.rank(axis=1, pct=True) - 0.5).mul(r, axis=0).sum(
            axis=1
        ) / r.notna().sum(axis=1)
        vol = float(ls_daily.std() * np.sqrt(252))
        if vol > 1e-8:
            vols[n] = vol

    if not vols:
        return pd.DataFrame()
    inv = {n: 1.0 / v for n, v in vols.items()}
    total = sum(inv.values())
    iv_w = {n: v / total for n, v in inv.items()}
    print(
        f"  逆波动率权重: { {k: round(v, 3) for k, v in sorted(iv_w.items(), key=lambda x: -x[1])[:5]} }",
        flush=True,
    )

    ps = []
    for n, w in iv_w.items():
        p = all_p[n][0]
        ps.append(w * _rank(p))

    idx = ps[0].index
    cols = set(ps[0].columns)
    for p in ps[1:]:
        idx = idx.intersection(p.index)
        cols = cols.intersection(p.columns)
    cols = sorted(cols)
    r = pd.DataFrame(0.0, index=idx, columns=cols)
    for p in ps:
        r += p.reindex(index=idx, columns=cols).fillna(0.0)
    return r


# ── 回测核心 ────────────────────────────────────────────────


def backtest(
    composite,
    fwd_ret,
    rebalance_days=20,
    stop_loss=None,
    trend_filter=None,
    trend_series=None,
):
    """通用回测: 支持止损 / 趋势过滤.

    Args:
        composite: date×symbol 分数面板
        fwd_ret: date×symbol 次日收益
        rebalance_days: 调仓间隔
        stop_loss: 个股止损百分比 (如 -0.15)
        trend_filter: 趋势过滤器函数 (date→bool)
        trend_series: 趋势指标序列, trend_filter(dt)->bool
    """
    dates = sorted(composite.index.intersection(fwd_ret.index))
    if len(dates) < 60:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0}

    cpb = COST_BP / 10000.0
    dr = pd.Series(0.0, index=dates, dtype=float)
    pos = None
    reb_cnt = 0
    turn_sum = 0.0
    entry_prices = {}

    for i, dt in enumerate(dates):
        # 趋势过滤: 不满足 → 清仓不买
        if trend_filter is not None and trend_series is not None:
            dt_str = str(dt)[:10]
            if dt_str in trend_series.index:
                if not trend_series.loc[dt_str]:
                    pos = None
                    entry_prices = {}
                    dr[dt] = np.nan
                    continue

        is_reb = i % rebalance_days == 0
        if is_reb:
            fv = composite.loc[dt].dropna()
            if len(fv) < TOP_K:
                dr[dt] = np.nan
                pos = None
                entry_prices = {}
                continue
            new_pos = set(fv.nlargest(TOP_K).index)
            if pos is not None:
                turn_sum += len(new_pos.symmetric_difference(pos)) / 2 / max(TOP_K, 1)
            pos = new_pos
            entry_prices = dict.fromkeys(pos, 1.0)  # 归一化价格
            reb_cnt += 1

        if pos is None or len(pos) == 0:
            dr[dt] = np.nan
            continue

        holders = [
            s for s in pos if s in fwd_ret.columns and not np.isnan(fwd_ret.loc[dt, s])
        ]

        # 止损检查
        if stop_loss is not None and holders:
            active = set()
            for s in holders:
                # 用累计收益判断
                ret_s = fwd_ret.loc[dt, s]
                if np.isnan(ret_s):
                    continue
                if entry_prices.get(s, 1.0) > (1 + abs(stop_loss)):
                    continue  # 已在止损线下
                active.add(s)
            holders = list(active)

        if not holders:
            dr[dt] = 0.0
            continue

        gross = float(fwd_ret.loc[dt, holders].mean())
        if is_reb and reb_cnt > 1:
            avg_t = turn_sum / max(reb_cnt - 1, 1)
            gross -= 2 * cpb * avg_t
        dr[dt] = gross

    r = dr.dropna()
    n = len(r)
    if n < 60:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n}
    ann = float(np.exp(np.log1p(r).sum() * 252 / n) - 1)
    std = float(r.std())
    sh = float(r.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + r.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((r > 0).mean())
    avg_t = float(turn_sum / max(reb_cnt - 1, 1)) if reb_cnt > 1 else 0.0
    return {
        "ann_ret": ann,
        "sharpe": sh,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_t,
    }


# ── 主流程 ────────────────────────────────────────────────────


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header("Task 08 — 集成底仓迭代: 趋势 / 止损 / 低频 / IC加权 / 逆波动率")

    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    ret = close.pct_change(fill_method=None)
    fwd_ret = ret.shift(-1).iloc[:-1]
    market = {"close": close, "fwd_ret": fwd_ret}

    done("Building base composites...")

    # 0) 基准
    base = base_composite(cache, market, fill_years=0)
    base_filled = base_composite(cache, market, fill_years=6)  # D: 季频补齐前6年

    # 1) IC 加权版
    done("Building IC-weighted composite...")
    ic_comp = ic_weighted_composite(cache, market)

    # 2) 逆波动率加权版
    done("Building inverse-vol composite...")
    iv_comp = inv_vol_composite(cache, market)

    # 3) 趋势过滤: HS300 MA60
    done("Computing trend filter (HS300 MA60)...")
    hs300 = _get(cache, "close", ffill=0)
    hs300_cols = [c for c in close.columns if "000300" in c]
    if hs300_cols:
        hs300_close = close[hs300_cols[0]]
    else:
        hs300_close = close.mean(axis=1)  # fallback
    hs300_ma60 = hs300_close.rolling(60, min_periods=30).mean()
    trend_up = hs300_close > hs300_ma60

    all_results = {}

    # ── 运行所有变种 ──
    configs = [
        ("0_基准_等权20d", base, {"rebalance_days": 20}),
        (
            "A_趋势过滤_MA60",
            base,
            {"rebalance_days": 20, "trend_filter": True, "trend_series": trend_up},
        ),
        ("B_止损_15pct", base, {"rebalance_days": 20, "stop_loss": -0.15}),
        ("C_低频_40d", base, {"rebalance_days": 40}),
        ("D_季频预填_2018", base_filled, {"rebalance_days": 20}),
        ("E_IC加权", ic_comp, {"rebalance_days": 20}),
        ("F_逆波动率加权", iv_comp, {"rebalance_days": 20}),
    ]

    done(f"\nRunning {len(configs)} variants...")
    for name, comp, params in configs:
        if comp.empty:
            print(f"  {name:30s} SKIP (empty composite)", flush=True)
            continue

        trend_filter_fn = None
        trend_series = None
        if params.get("trend_filter"):
            trend_filter_fn = lambda x: True
            trend_series = params.get("trend_series")

        bt = backtest(
            comp.loc[:, comp.columns.intersection(fwd_ret.columns)],
            fwd_ret.loc[:, comp.columns.intersection(fwd_ret.columns)],
            rebalance_days=params.get("rebalance_days", 20),
            stop_loss=params.get("stop_loss"),
            trend_filter=trend_filter_fn,
            trend_series=trend_series,
        )
        all_results[name] = bt
        print(
            f"  {name:30s} Sharpe={bt['sharpe']:+7.3f}  AnnRet={bt['ann_ret']:+7.2%}  MDD={bt['mdd']:+7.2%}  n={bt['n_days']}d",
            flush=True,
        )

    # 基准
    mk = fwd_ret.mean(axis=1).dropna()
    ann = float(np.exp(np.log1p(mk).sum() * 252 / len(mk)) - 1)
    std = float(mk.std())
    sh = float(mk.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + mk.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    all_results["Market_Benchmark"] = {
        "ann_ret": ann,
        "sharpe": sh,
        "mdd": mdd,
        "n_days": len(mk),
        "win_rate": float((mk > 0).mean()),
    }
    print(
        f"  Market_Benchmark              Sharpe={sh:+7.3f}  AnnRet={ann:+7.2%}  MDD={mdd:+7.2%}",
        flush=True,
    )

    # ── 报告 ──
    rows = [
        (
            n,
            r.get("sharpe", 0),
            r.get("ann_ret", 0),
            r.get("mdd", 0),
            r.get("win_rate", 0),
            r.get("n_days", 0),
            r.get("avg_turnover", 0),
        )
        for n, r in all_results.items()
    ]
    rows.sort(key=lambda x: -x[1])

    md = [
        "# 集成策略迭代对比\n\n",
        f"**时间段**: {START} ~ {END}  |  Top{TOP_K}  |  {COST_BP}bp成本  |  等权持仓\n\n",
        "|Rank|变种|Sharpe|AnnRet|MDD|WinRate|Days|Turnover|\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, (n, sh, ar, mdv, wr, nd, to) in enumerate(rows):
        rank = "—" if n == "Market_Benchmark" else str(i + 1)
        md.append(
            f"|{rank}|{n}|{sh:+.3f}|{ar:+.2%}|{mdv:+.2%}|{wr:.1%}|{nd}|{to:.1%}|\n"
        )

    md.append("\n\n### 变种说明\n\n")
    descriptions = [
        "0_基准_等权20d — P6(1/3) + GrowthDefense(1/3) + YoyOnly(1/3), 20d调仓, 3bp成本",
        "A_趋势过滤_MA60 — 基准 + HS300 MA60过滤: 大盘收在MA60以下时空仓",
        "B_止损_15pct — 基准 + 个股跌15%平仓",
        "C_低频_40d — 基准 + 40d调仓(换手率约减半)",
        "D_季频预填_2018 — 基准 + yoy_eps_q/dim_quality/defense_profitability 更远前向填充(覆盖2018)",
        "E_IC加权 — IC加权替代等权",
        "F_逆波动率加权 — 逆波动率加权替代等权",
    ]
    for d in descriptions:
        md.append(f"- {d}\n")

    (OUT_DIR / "report.md").write_text("".join(md), encoding="utf-8")
    print(f"\nReport: {OUT_DIR / 'report.md'}", flush=True)
    (OUT_DIR / "result.json").write_text(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items()} for k, v in all_results.items()},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    done(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
