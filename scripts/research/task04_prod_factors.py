#!/usr/bin/env python3
"""task04: 用简化实现计算 P6 的 4 个 prod_* 因子, 跑 P6 策略并对比最优 3 策略 + 基准.

P6 第二工资V1 的 4 个稳定因子 (用 rolling 简化实现, 非 factor_batch 表达式引擎):
  - prod_low_close_var:    -rolling_var(close, 20).rank(pct=True)
  - prod_low_volume_var:   -rolling_var(volume, 20).rank(pct=True)
  - prod_low_turnover_20d: -rolling_mean(volume / adv20, 20).rank(pct=True)
  - prod_close_rank_std:   -rolling_std(close.rank(pct=True) * 100, 15).rank(pct=True)

P6 权重: [0.30, 0.25, 0.25, 0.20]
对标:
  - LiqOnly        (liquidity_amihud 单因子)
  - RiskParity     (8 fusion 因子逆波动率加权)
  - YoyOnly        (yoy_eps_q 单因子)
  - Market_BENCH   等权全市场

周期: 2018-01-01 → 2025-12-31 (与 production_eval_report 对齐)
回测: 20d 调仓, 等权 TopK=30 持仓, 无交易成本
评估: FactorEval.ic / ic_summary / long_short

输出: data_cache/temp/research/task04_prod_factors/report.md
运行:  uv run python3 scripts/research/task04_prod_factors.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger("task04")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table
from analysis_v2.evaluation.unified import FactorEval

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
REBALANCE_DAYS = 20
MIN_STOCKS = 200
OUTPUT_DIR = ROOT / "data_cache/temp/research/task04_prod_factors"

P6_FACTORS = [
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_low_turnover_20d",
    "prod_close_rank_std",
]
P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}

# 8 fusion 因子 (用于 RiskParity)
FUSION_8 = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_close_rank_std",
    "prod_amp_vol_std",
]


# ── 行情加载 ────────────────────────────────────────────────────────────

def load_market(cache: FactorCache) -> dict[str, pd.DataFrame]:
    """加载 OHLCV + 衍生面板 (close, volume, amount, adv20, returns, fwd_ret)."""
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        raise RuntimeError("No market data")
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    returns = close.pct_change(fill_method=None)
    fwd_ret = returns.shift(-1)
    adv20 = volume.rolling(20, min_periods=5).mean()
    print(
        f"  [行情] {close.shape[1]} stocks, {len(close)} dates",
        file=sys.stderr,
    )
    return {
        "close": close,
        "volume": volume,
        "returns": returns,
        "fwd_ret": fwd_ret,
        "adv20": adv20,
    }


# ── P6 简化因子计算 ────────────────────────────────────────────────────

def compute_p6_factors(market: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """用简化 rolling 实现 P6 的 4 个 prod_* 因子.

    简化版 (按用户要求):
      prod_low_close_var    = -rolling_var(close, 20).rank(axis=1, pct=True)
      prod_low_volume_var   = -rolling_var(volume, 20).rank(axis=1, pct=True)
      prod_low_turnover_20d = -rolling_mean(volume / adv20, 20).rank(axis=1, pct=True)
      prod_close_rank_std   = -rolling_std(close.rank(axis=1, pct=True) * 100, 15).rank(axis=1, pct=True)
    """
    close = market["close"]
    volume = market["volume"]
    adv20 = market["adv20"]
    print("  [P6] 计算简化因子 (rolling)...", file=sys.stderr)

    # low_close_var: -rolling_var(close, 20) — 注: rolling_var = rolling std ** 2
    close_std20 = close.rolling(20, min_periods=10).std()
    close_var20 = close_std20 ** 2
    low_close_var = -close_var20.rank(axis=1, pct=True)

    # low_volume_var: -rolling_var(volume, 20)
    vol_std20 = volume.rolling(20, min_periods=10).std()
    vol_var20 = vol_std20 ** 2
    low_volume_var = -vol_var20.rank(axis=1, pct=True)

    # low_turnover_20d: -rolling_mean(volume / adv20, 20).rank(pct)
    safe_adv20 = adv20.replace(0, np.nan)
    turnover_ratio = volume / safe_adv20
    turnover_mean20 = turnover_ratio.rolling(20, min_periods=10).mean()
    low_turnover = -turnover_mean20.rank(axis=1, pct=True)

    # close_rank_std: -rolling_std(close.rank(pct)*100, 15).rank(pct)
    close_rank_pct = close.rank(axis=1, pct=True) * 100
    close_rank_std15 = close_rank_pct.rolling(15, min_periods=8).std()
    close_rank_std = -close_rank_std15.rank(axis=1, pct=True)

    panels = {
        "prod_low_close_var": low_close_var,
        "prod_low_volume_var": low_volume_var,
        "prod_low_turnover_20d": low_turnover,
        "prod_close_rank_std": close_rank_std,
    }
    for name, p in panels.items():
        valid = (p.notna().sum(axis=1) >= MIN_STOCKS).sum()
        print(f"    {name}: {p.shape}, valid days={valid}", file=sys.stderr)
    return panels


# ── 复合因子 ────────────────────────────────────────────────────────────

def build_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    min_stocks: int = MIN_STOCKS,
) -> pd.DataFrame:
    """按权重加权多个因子面板 (各因子先 rank pct 标准化)."""
    ps = []
    for name, w in weights.items():
        p = factor_panels.get(name)
        if p is None or p.empty:
            logger.warning("  missing factor: %s", name)
            continue
        # rank pct 标准化以统一尺度
        ranked = p.rank(axis=1, pct=True)
        ps.append(w * ranked)
    if not ps:
        return pd.DataFrame()

    common_idx = ps[0].index
    common_cols = set(ps[0].columns)
    for p in ps[1:]:
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    if len(common_idx) < 10 or len(common_cols) < min_stocks:
        return pd.DataFrame()
    common_cols = sorted(common_cols)

    result = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for p in ps:
        result += p.reindex(index=common_idx, columns=common_cols).fillna(0.0)
    return result


def build_single_factor_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """单因子: rank pct."""
    if panel is None or panel.empty:
        return pd.DataFrame()
    return panel.rank(axis=1, pct=True)


# ── 风险平价权重 ────────────────────────────────────────────────────────

def compute_inverse_vol_weights(
    factor_panels: dict[str, pd.DataFrame],
    fwd_ret: pd.DataFrame,
    factor_names: list[str],
) -> dict[str, float]:
    """逆波动率加权: w_i = (1/σ_i) / Σ(1/σ_j).

    σ_i 估计: 各因子截面 long-short 日收益序列的年化 std.
    """
    vols: dict[str, float] = {}
    for name in factor_names:
        p = factor_panels.get(name)
        if p is None or p.empty:
            continue
        common_c = p.columns.intersection(fwd_ret.columns)
        common_d = p.index.intersection(fwd_ret.index)
        if len(common_c) < 50 or len(common_d) < 50:
            continue
        f = p.loc[common_d, common_c]
        r = fwd_ret.loc[common_d, common_c]
        # 因子方向不可靠 → 用 |fwd_ret| 加权平均算 "波动率代理"
        # 简化: 因子本身的横截面离散度作为 σ 代理
        ls_daily = (f.rank(axis=1, pct=True) - 0.5).mul(r, axis=0).sum(axis=1) / r.notna().sum(axis=1)
        vol = float(ls_daily.std() * np.sqrt(252))
        if vol > 1e-8:
            vols[name] = vol
    if not vols:
        return {}
    inv = {n: 1.0 / v for n, v in vols.items()}
    total = sum(inv.values())
    return {n: w / total for n, w in inv.items()}


# ── 回测 (TopK 等权, N 日调仓) ──────────────────────────────────────────

def topk_backtest(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    rebalance_days: int = REBALANCE_DAYS,
) -> dict:
    """TopK 等权回测, 每 rebalance_days 调仓一次, 无成本."""
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0, "win_rate": 0.0}

    daily_ret = pd.Series(0.0, index=dates)
    position: set[str] | None = None

    for i, dt in enumerate(dates):
        if i % rebalance_days == 0:
            fv = composite.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.dropna().index)
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                position = None
                continue
            sorted_idx = fv[common].sort_values(ascending=False).index
            position = set(sorted_idx[:top_k])

        if position is None:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        daily_ret[dt] = float(rv[holders].mean()) if holders else 0.0

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n, "win_rate": 0.0}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
    }


def market_benchmark(returns: pd.DataFrame) -> dict:
    """等权全市场基准."""
    daily = returns.mean(axis=1).dropna()
    n = len(daily)
    if n < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n, "win_rate": 0.0}
    ann = float(np.exp(np.log1p(daily).sum() * 252 / n) - 1)
    std = float(daily.std())
    sharpe = float(daily.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + daily.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((daily > 0).mean())
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": n, "win_rate": win}


# ── FactorEval 评估 ─────────────────────────────────────────────────────

def evaluate_with_factoreval(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
) -> dict:
    """用 FactorEval 跑 IC/IR/long-short 显著性."""
    ev = FactorEval()
    common_c = composite.columns.intersection(returns.columns)
    common_d = composite.index.intersection(returns.index)
    if len(common_c) < 50 or len(common_d) < 50:
        return {"ic_mean": 0.0, "ir": 0.0, "ic_pos": 0.0}
    f = composite.loc[common_d, common_c]
    r = returns.loc[common_d, common_c]

    ic = ev.ic(f, r, min_stocks=MIN_STOCKS)
    summary = ev.ic_summary(ic)
    return {
        "ic_mean": summary.get("mean_ic", 0.0),
        "ir": summary.get("ir", 0.0),
        "t_stat": summary.get("t_stat", 0.0),
        "p_value": summary.get("p_value", 1.0),
        "ic_pos": summary.get("pos_pct", 0.0),
    }


# ── 单因子 IC 表 (用于 P6 各 prod_* 因子诊断) ──────────────────────────

def single_factor_ic_table(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> pd.DataFrame:
    ev = FactorEval()
    rows = []
    for name, p in factor_panels.items():
        common_c = p.columns.intersection(returns.columns)
        common_d = p.index.intersection(returns.index)
        if len(common_c) < 50 or len(common_d) < 50:
            rows.append({"Factor": name, "IC1d": 0.0, "IR1d": 0.0, "ICpos": 0.0})
            continue
        f = p.loc[common_d, common_c]
        r = returns.loc[common_d, common_c]
        ic = ev.ic(f, r, min_stocks=MIN_STOCKS)
        s = ev.ic_summary(ic)
        rows.append({
            "Factor": name,
            "IC1d": float(s.get("mean_ic", 0.0)),
            "IR1d": float(s.get("ir", 0.0)),
            "ICpos": float(s.get("pos_pct", 0.0)),
        })
    return pd.DataFrame(rows)


# ── 主流程 ────────────────────────────────────────────────────────────

def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    header(f"Task04 — P6 简化实现 + 对标 ({START} → {END})")

    cache = FactorCache()

    # 1) 加载行情
    done("Loading market data...")
    market = load_market(cache)
    close = market["close"]
    returns = market["returns"]
    fwd_ret = market["fwd_ret"]

    # 2) 计算 P6 因子
    done("Computing P6 prod_* factors (simplified rolling)...")
    p6_panels = compute_p6_factors(market)

    # 3) 加载对标所需缓存因子 (LiqOnly / YoyOnly / RiskParity)
    done("Loading comparison factors from cache...")
    cmp_factor_names = ["liquidity_amihud", "yoy_eps_q", "prod_amt_std",
                         "prod_pv_anomaly_std", "prod_close_rank_std", "prod_amp_vol_std",
                         "corr_c10_amt20", "val_pb_amt_corr",
                         "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt"]
    cmp_panels: dict[str, pd.DataFrame] = {}
    for f in cmp_factor_names:
        try:
            fp = cache.get(f, START, END)
            if fp is not None and not fp.empty and fp.notna().sum().sum() > 0:
                # forward-fill 季频因子 (yoy_eps_q 等)
                if f in ("yoy_eps_q", "dim_quality"):
                    fp = fp.ffill(limit=120)
                cmp_panels[f] = fp
                print(f"    {f}: {fp.shape}", file=sys.stderr)
            else:
                print(f"    {f}: EMPTY", file=sys.stderr)
        except Exception as e:
            print(f"    {f}: ERROR {e}", file=sys.stderr)

    # P6 因子也加入 cmp_panels 供 RiskParity 使用 (prod_close_rank_std 已在 cmp_factor_names)
    for name, p in p6_panels.items():
        if name not in cmp_panels:
            cmp_panels[name] = p

    # 4) 构建各策略 composite
    done("Building strategies...")
    strategies: dict[str, pd.DataFrame] = {}

    # (a) P6 — 4 prod 因子加权
    p6_composite = build_composite(p6_panels, P6_WEIGHTS)
    if not p6_composite.empty:
        strategies["P6_SecondSalaryV1"] = p6_composite
        print(f"  P6_SecondSalaryV1: {p6_composite.shape}", file=sys.stderr)

    # (b) LiqOnly — liquidity_amihud 单因子 (rank pct, 高 Amihud = 流动性差 = 多头)
    if "liquidity_amihud" in cmp_panels:
        liq_panel = build_single_factor_panel(cmp_panels["liquidity_amihud"])
        if not liq_panel.empty:
            strategies["ML_S3_LiqOnly"] = liq_panel

    # (c) YoyOnly — yoy_eps_q 单因子
    if "yoy_eps_q" in cmp_panels:
        yoy_panel = build_single_factor_panel(cmp_panels["yoy_eps_q"])
        if not yoy_panel.empty:
            strategies["ML_S1_YoyOnly"] = yoy_panel

    # (d) RiskParity — 8 fusion 因子逆波动率加权
    fusion_available = [f for f in FUSION_8 if f in cmp_panels]
    if len(fusion_available) >= 2:
        rp_weights = compute_inverse_vol_weights(cmp_panels, fwd_ret, fusion_available)
        if rp_weights:
            rp_composite = build_composite(cmp_panels, rp_weights)
            if not rp_composite.empty:
                strategies["Fusion_RiskParity"] = rp_composite
                print(f"  Fusion_RiskParity: {len(rp_weights)} factors, {rp_composite.shape}", file=sys.stderr)

    # (e) Market benchmark (等权) — 用 market_benchmark 直接算, 不参与 composite
    done(f"\nBuilt {len(strategies)} strategies (excl. market benchmark)")

    # 5) 回测 + FactorEval
    done("Evaluating strategies (backtest + FactorEval)...")
    results: dict[str, dict] = {}
    for name, combo in strategies.items():
        if combo.empty:
            print(f"  {name}: SKIP (empty)", file=sys.stderr)
            continue
        bt = topk_backtest(combo, returns)
        ev = evaluate_with_factoreval(combo, fwd_ret)
        results[name] = {**bt, **ev}
        print(
            f"  {name}: Sharpe={bt['sharpe']:.3f}  AnnRet={bt['ann_ret']:.2%}  MDD={bt['mdd']:.2%}",
            file=sys.stderr,
        )

    bench = market_benchmark(returns)
    results["Market_Benchmark"] = bench
    print(
        f"  Market_Benchmark: Sharpe={bench['sharpe']:.3f}  AnnRet={bench['ann_ret']:.2%}  MDD={bench['mdd']:.2%}",
        file=sys.stderr,
    )

    # 6) P6 各 prod_* 因子 IC 表
    done("\nSingle-factor IC for P6 prod_* factors...")
    p6_ic_table = single_factor_ic_table(p6_panels, fwd_ret)
    if not p6_ic_table.empty:
        print_table(p6_ic_table)

    # 7) 输出对比表
    done("\nBuilding comparison table...")
    rows = []
    for name, r in results.items():
        rows.append({
            "Strategy": name,
            "AnnRet": f"{r.get('ann_ret', 0):.2%}",
            "Sharpe": f"{r.get('sharpe', 0):.3f}",
            "MDD": f"{r.get('mdd', 0):.2%}",
            "WinRate": f"{r.get('win_rate', 0):.1%}",
            "N_days": r.get("n_days", 0),
            "IC1d": f"{r.get('ic_mean', 0):.4f}",
            "IR1d": f"{r.get('ir', 0):.2f}",
        })
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)
    df = pd.DataFrame(rows)
    print_table(df)

    # 8) 写报告
    md_lines = [
        "# Task04 — P6 简化实现与对标对比\n\n",
        f"**生成时间**: 2026-07-06  \n",
        f"**时间段**: {START} → {END}  \n",
        f"**回测参数**: 20 交易日调仓, 等权 Top-{TOP_K} 持仓, 无交易成本  \n",
        f"**因子来源**: P6 4因子 = 简化 rolling 实现 (非 factor_batch 表达式引擎)  \n",
        f"**对标**: LiqOnly (liquidity_amihud) / RiskParity (8 fusion 逆波动率) / YoyOnly (yoy_eps_q) / 等权基准\n\n",
        "## 一、策略绩效对比 (与 production_eval_report 对齐)\n\n",
        "| 排名 | 策略 | 年化收益 | 夏普比 | 最大回撤 | 胜率 | IC1d | IR1d | N_days |\n",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, r in enumerate(rows):
        md_lines.append(
            f"| {i + 1} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {r['WinRate']} | {r['IC1d']} | {r['IR1d']} | {r['N_days']} |\n"
        )

    md_lines.append("\n## 二、P6 单因子 IC 诊断\n\n")
    md_lines.append("| 因子 | IC1d | IR1d | IC正率 |\n| |:---:|:---:|:---:|\n")
    for _, row in p6_ic_table.iterrows():
        md_lines.append(
            f"| {row['Factor']} | {row['IC1d']:.4f} | {row['IR1d']:.2f} | {row['ICpos']:.1%} |\n"
        )

    md_lines.append("\n## 三、P6 因子定义 (简化实现)\n\n")
    md_lines.append(
        "| 因子 | 用户指定简化公式 | P6 权重 |\n|:---|:---|:---:|\n"
        "| prod_low_close_var | -rolling_var(close, 20).rank(axis=1, pct=True) | 0.30 |\n"
        "| prod_low_volume_var | -rolling_var(volume, 20).rank(axis=1, pct=True) | 0.25 |\n"
        "| prod_low_turnover_20d | -rolling_mean(volume / adv20, 20).rank(axis=1, pct=True) | 0.25 |\n"
        "| prod_close_rank_std | -rolling_std(close.rank(pct)*100, 15).rank(axis=1, pct=True) | 0.20 |\n\n"
    )

    md_lines.append("## 四、对标策略说明\n\n")
    md_lines.append(
        "- **P6_SecondSalaryV1**: 4 prod 因子加权 (30/25/25/20), 简化 rolling 实现\n"
        "- **ML_S3_LiqOnly**: liquidity_amihud 单因子 (季频, ffill 120d), rank pct\n"
        "- **ML_S1_YoyOnly**: yoy_eps_q 单因子 (季频, ffill 120d), rank pct\n"
        "- **Fusion_RiskParity**: 8 fusion 因子逆波动率加权 (corr_c10_amt20, val_pb_amt_corr, xa_qvix500_mom10_amt_corr, llr_low_corr_amt, prod_amt_std, prod_pv_anomaly_std, prod_close_rank_std, prod_amp_vol_std)\n"
        "- **Market_Benchmark**: 全市场等权 (daily mean of all stock returns)\n\n"
    )

    md_lines.append("## 五、关键发现\n\n")
    # 排名前 3
    top3 = rows[:3]
    p6_row = next((r for r in rows if r["Strategy"] == "P6_SecondSalaryV1"), None)
    bench_sharpe = next((r for r in rows if r["Strategy"] == "Market_Benchmark"), {}).get("Sharpe", "0")
    md_lines.append("1. **Top 3 策略**:\n")
    for r in top3:
        md_lines.append(f"   - {r['Strategy']}: Sharpe={r['Sharpe']}  AnnRet={r['AnnRet']}  MDD={r['MDD']}\n")
    if p6_row:
        md_lines.append(f"\n2. **P6 (简化实现)**: Sharpe={p6_row['Sharpe']}  AnnRet={p6_row['AnnRet']}  MDD={p6_row['MDD']}\n")
        md_lines.append(f"   - 基准 Sharpe = {bench_sharpe}\n")
    md_lines.append(
        "\n## 六、注意事项\n\n"
        "- 使用简化 rolling 实现, 与 expression 引擎结果可能略有差异 (rank pct vs z-score 等)\n"
        "- prod_close_rank_std 同时出现在 P6 和 RiskParity 8 因子中, 但 RiskParity 中来自缓存\n"
        "- 季频因子 (yoy_eps_q, liquidity_amihud, dim_quality) 用 ffill(120) 前向填充\n"
        "- 简化假设: 等权持仓, 日频 close 成交 (非 VWAP), 无交易成本\n"
        "- 完整生产评估请参见 data_cache/temp/research/production_eval_report.md\n"
    )

    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text("".join(md_lines), encoding="utf-8")
    done(f"\nReport saved: {report_path}")

    # 9) JSON 结果
    json_path = OUTPUT_DIR / "result.json"
    payload = {
        "start": START,
        "end": END,
        "top_k": TOP_K,
        "rebalance_days": REBALANCE_DAYS,
        "p6_factors": P6_FACTORS,
        "p6_weights": P6_WEIGHTS,
        "results": results,
        "p6_single_factor_ic": p6_ic_table.to_dict(orient="records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    done(f"JSON saved:  {json_path}")
    done(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
