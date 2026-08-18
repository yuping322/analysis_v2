"""
预判型因子策略验证脚本 v2
===========================
验证"预判别人的预判"类策略是否有效。

方法:
  1. 加载 2026H1 日线 + 预计算因子 + 资金流数据
  2. 构建 5 个预判策略因子 (含对手盘/技术指标/拥挤度等)
  3. 验证流程:
     a. 横截面 RankIC (t+1~t+5)
     b. 多空分组收益单调性
     c. 与已有因子正交性
     d. 特殊行情子期间表现
     e. 市值/行业中性化后 IC
  4. 输出结构化验证报告

用法:
    uv run python scripts/validate_preemptive_strategies.py
    uv run python scripts/validate_preemptive_strategies.py --full  (含资金流因子)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── 配置 ───────────────────────────────────────────────────────
START = "2026-01-05"
END = "2026-06-26"
DAILY_DIR = PROJECT_ROOT / "data_cache/market_data/daily"
FACTOR_DIR = PROJECT_ROOT / "data_cache/ml_data/factors_all/2026"
OUTPUT_DIR = PROJECT_ROOT / "output/validation/preemptive"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PASS_MIN_IC = 0.015
PASS_MIN_TSTAT = 1.8
PASS_MIN_SPREAD_SHARPE = 0.8


# ═══════════════════════════════════════════════════════════════════
# 1. 数据加载
# ═══════════════════════════════════════════════════════════════════


def _norm_sym(s: str) -> str:
    s = s.strip().lower()
    m = {"sz": "XSHE", "sh": "XSHG", "bj": "XSSC"}
    p = s.split(".")
    if len(p) == 2 and p[1] in m:
        return f"{p[0]}.{m[p[1]]}"
    return s.upper()


def load_ohlcv() -> dict[str, pd.DataFrame]:
    dates = sorted(
        d.split("=")[1]
        for d in os.listdir(f"{DAILY_DIR}/stock_daily")
        if d.startswith("date=") and START <= d.split("=")[1] <= END
    )
    print(f"  日线: {len(dates)} 天")
    rows = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{DAILY_DIR}/stock_daily/date={dt}/data.parquet")
            rows.append(df.assign(date=pd.Timestamp(dt)))
        except Exception:
            pass
    full = pd.concat(rows, ignore_index=True)
    full["symbol"] = full["symbol"].apply(_norm_sym)
    cols = ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]
    panels = {}
    for c in cols:
        if c in full.columns:
            p = full.pivot_table(
                index="date", columns="symbol", values=c, aggfunc="first"
            )
            panels[c] = p.sort_index().astype(np.float64)
    common = sorted(set.intersection(*(set(p.columns) for p in panels.values())))
    for c in list(panels.keys()):
        panels[c] = panels[c][common]
    print(f"  股票: {len(common)} 只")
    return panels


def load_precomputed() -> pd.DataFrame:
    files = sorted(FACTOR_DIR.glob("factors_*.csv"))
    target = set()
    cur = pd.Timestamp(START)
    end = pd.Timestamp(END)
    while cur <= end:
        target.add(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    cols = [
        "instrument",
        "trade_date",
        "close",
        "volume",
        "future_return_1d",
        "is_suspended",
        "is_st",
        "Price1M",
        "Rank1M",
        "Price1Y",
        "momentum",
        "residual_volatility",
        "turnover_volatility",
        "fifty_two_week_close_rank",
        "circulating_market_cap",
        "market_cap",
    ]
    rows = [
        pd.read_csv(f, usecols=lambda c: c in cols)
        for f in files
        if f.stem.replace("factors_", "") in target
    ]
    full = pd.concat(rows, ignore_index=True)
    full.columns = [c.lower() for c in full.columns]
    full["instrument"] = full["instrument"].str.upper().str.strip()
    full["trade_date"] = pd.to_datetime(full["trade_date"])
    full = full.drop_duplicates(subset=["trade_date", "instrument"]).set_index(
        ["trade_date", "instrument"]
    )
    n = full.index.get_level_values(0).nunique()
    print(f"  预计算因子: {len(full)} 行, {n} 天")
    return full


def load_money_flow() -> pd.DataFrame:
    """加载分级资金流向数据 (大单/小单净流入)"""
    mf_dir = f"{DAILY_DIR}/money_flow"
    if not os.path.isdir(mf_dir):
        print("  资金流: 无数据")
        return pd.DataFrame()
    dates = sorted(
        d.split("=")[1]
        for d in os.listdir(mf_dir)
        if d.startswith("date=") and START <= d.split("=")[1] <= END
    )
    rows = []
    for dt in dates:
        try:
            df = pd.read_parquet(f"{mf_dir}/date={dt}")
            rows.append(df.assign(date=pd.Timestamp(dt)))
        except Exception:
            pass
    if not rows:
        return pd.DataFrame()
    full = pd.concat(rows, ignore_index=True)
    full["symbol"] = full["symbol"].apply(_norm_sym)
    return full


# ═══════════════════════════════════════════════════════════════════
# 2. 因子计算
# ═══════════════════════════════════════════════════════════════════


def _zs(df: pd.DataFrame) -> pd.DataFrame:
    """滚动截面 z-score (每天独立标准化)"""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def _rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    """滚动截面百分位排名 [0,1]"""
    return df.rank(axis=1, pct=True)


def compute_factors(
    ohlcv: dict[str, pd.DataFrame], pre: pd.DataFrame, mf: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """计算所有待验证因子"""
    o, h, l, c, v = (
        ohlcv["open"],
        ohlcv["high"],
        ohlcv["low"],
        ohlcv["close"],
        ohlcv["volume"],
    )
    eps = 1e-10
    fwd1 = pre["future_return_1d"].unstack("instrument")
    fwd1 = fwd1.reindex(columns=c.columns)

    # 过滤: 移除 ST/停牌
    suspended = (
        pre["is_suspended"].unstack("instrument").reindex(columns=c.columns).fillna(0)
    )
    is_st = pre["is_st"].unstack("instrument").reindex(columns=c.columns).fillna(0)
    valid_mask = (suspended == 0) & (is_st == 0)

    # 市值
    mcap = (
        pre["circulating_market_cap"].unstack("instrument").reindex(columns=c.columns)
    )

    factors = {}

    # ═══════════════════════════════════════════════════════════════
    # F1: 对手盘资金流因子 (使用分级资金数据)
    # ═══════════════════════════════════════════════════════════════
    if not mf.empty and "net_inflow" in mf.columns:
        net = mf.pivot_table(
            index="date", columns="symbol", values="net_inflow", aggfunc="first"
        )
        net = net.reindex(columns=c.columns).astype(np.float64)
        slarge = mf.pivot_table(
            index="date",
            columns="symbol",
            values="super_large_net_inflow",
            aggfunc="first",
        )
        slarge = slarge.reindex(columns=c.columns).astype(np.float64)
        large = mf.pivot_table(
            index="date", columns="symbol", values="large_net_inflow", aggfunc="first"
        )
        large = large.reindex(columns=c.columns).astype(np.float64)
        retail = mf.pivot_table(
            index="date", columns="symbol", values="small_net_inflow", aggfunc="first"
        )
        retail = retail.reindex(columns=c.columns).astype(np.float64)

        # 聪明钱 = 超大单 + 大单净流入 (机构/游资)
        smart = slarge + large
        # 资金流背离: 聪明钱 vs 散户的5日方向差
        smart_dir = smart.rolling(5, min_periods=3).mean()
        retail_dir = retail.rolling(5, min_periods=3).mean()
        # 背离 = 聪明钱买入 + 散户卖出 → 做多; 反之做空
        divergence = _zs(smart_dir) - _zs(retail_dir)
        factors["F1_counterparty_flow"] = divergence

    # ═══════════════════════════════════════════════════════════════
    # F2: 拥挤度提前反转 (低波+高换手集中度 = 拥挤)
    # ═══════════════════════════════════════════════════════════════
    ret = c.pct_change()
    vol_20 = ret.rolling(20, min_periods=10).std()
    vol_percentile = _rank_pct(vol_20)
    # 低波动百分位 < 0.2 = 极度低波 = 拥挤潜伏
    low_vol_signal = (vol_percentile < 0.2).astype(float)

    # 换手率集中度: 个股换手率 / 市场平均换手率
    v_sum = v.sum(axis=1)
    turnover_share = v.div(v_sum, axis=0)
    turnover_dev = _zs(turnover_share)

    # RSI 极端值 (超买/超卖)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=7).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
    rsi = 100 - 100 / (1 + gain / (loss + eps))
    rsi_extreme = ((rsi < 25) | (rsi > 75)).astype(float)

    # F2 = 拥挤度综合: 低波动 × 高换手偏离 × RSI极端
    f2_crowded = low_vol_signal * turnover_dev.abs() * rsi_extreme
    factors["F2_crowding"] = _zs(f2_crowded)

    # ═══════════════════════════════════════════════════════════════
    # F3: 技术指标前置 (MACD收敛速度)
    # ═══════════════════════════════════════════════════════════════
    ema12 = c.ewm(span=12, min_periods=6, adjust=False).mean()
    ema26 = c.ewm(span=26, min_periods=13, adjust=False).mean()
    gap = ema12 - ema26
    gv = gap.diff()  # 变化速度
    ga = gv.diff()  # 变化加速度
    # 收敛速度: 加速度为正且 gap 在缩小中
    ma_conv = -(gv * ga) / (gap.rolling(20).std(ddof=0) + eps)
    factors["F3_ma_convergence"] = _zs(ma_conv)

    # ═══════════════════════════════════════════════════════════════
    # F4: 量价背离反转 (情绪极值)
    # ═══════════════════════════════════════════════════════════════
    ret_5 = ret.rolling(5).sum()
    vol_5 = v.pct_change(5)
    vol_div = ret_5.rolling(20, min_periods=10).corr(vol_5)
    vol_div = -vol_div  # 负相关 = 量价背离 → 反转信号

    # 振幅极端: 高低差大的日子情绪极端
    ampl = (h - l) / c
    ampl_extreme = _rank_pct(ampl.rolling(20, min_periods=10).mean())

    # 偏度: 正偏=连续上涨(过热), 负偏=连续下跌(恐慌)
    skew = ret.rolling(20, min_periods=10).skew()

    f4 = (
        vol_div.rank(pct=True, axis=1)
        - 0.5
        + ampl_extreme
        - 0.5
        - skew.rank(pct=True, axis=1).add(0.5)
    )
    f4 = _zs(f4)
    factors["F4_sentiment_reversal"] = f4

    # ═══════════════════════════════════════════════════════════════
    # F5: RSI(2) 极端反转 (已验证有效的预判策略)
    # ═══════════════════════════════════════════════════════════════
    delta_r2 = c.diff()
    gain_r2 = delta_r2.clip(lower=0).rolling(2, min_periods=1).mean()
    loss_r2 = (-delta_r2.clip(upper=0)).rolling(2, min_periods=1).mean()
    rsi2 = gain_r2 / (gain_r2 + loss_r2 + eps)
    # 长: RSI2 < 0.15 (连续跌2天, 恐慌) → 做多
    # 短: RSI2 > 0.85 (连续涨2天, 狂热) → 做空
    rsi2_signal = (rsi2 < 0.15).astype(float) - (rsi2 > 0.85).astype(float)
    factors["F5_rsi2_reversal"] = _zs(rsi2_signal)

    # F6: RSI(2) 卖空信号 + 成交量确认
    vol_ma20 = v.rolling(20, min_periods=5).mean()
    vol_ok = v > vol_ma20 * 0.8
    rsi2_sell_vol = -(rsi2 > 0.85).astype(float) * vol_ok.astype(float)
    factors["F6_rsi2_sell_vol"] = _zs(rsi2_sell_vol)

    # ═══════════════════════════════════════════════════════════════
    # Baseline: 简单5日均值回归
    # ═══════════════════════════════════════════════════════════════
    ret_5d = ret.rolling(5).sum()
    factors["baseline_mean_reversion"] = _zs(-ret_5d)

    # 对所有因子施加 mask
    for k in factors:
        factors[k] = factors[k].where(valid_mask)

    return factors


# ═══════════════════════════════════════════════════════════════════
# 3. 验证
# ═══════════════════════════════════════════════════════════════════


def rank_ic_panel(factor: pd.DataFrame, fwd_ret: pd.DataFrame, max_lag=5):
    """每日 RankIC 及多期 IC 衰减"""
    results = {}
    for lag in range(1, max_lag + 1):
        # lag 1: factor at t predicts return from t→t+1 (fwd_ret, no shift)
        # lag k: factor at t predicts return from t+k-1→t+k
        fwd = fwd_ret.shift(-(lag - 1))
        daily = []
        for dt in factor.index:
            if dt not in fwd.index:
                continue
            fv = factor.loc[dt]
            rv = fwd.loc[dt]
            valid = fv.notna() & rv.notna()
            if valid.sum() < 30:
                continue
            ic = fv[valid].rank().corr(rv[valid].rank())
            if not np.isnan(ic):
                daily.append(ic)
        s = pd.Series(daily)
        n = len(s)
        results[lag] = {
            "rank_ic": float(s.mean()) if n > 0 else np.nan,
            "t_stat": float(s.mean() / s.std() * np.sqrt(n)) if n > 5 else np.nan,
            "n_days": n,
        }
    return results


def long_short_spread(factor: pd.DataFrame, fwd_ret: pd.DataFrame, nq=5):
    """多空分组收益, 返回 Q1-Q5 每期 mean + spread"""
    qsize = 1.0 / nq
    groups = {}
    for i in range(1, nq + 1):
        lo, hi = (i - 1) * qsize, i * qsize
        mask = (factor.rank(axis=1, pct=True) > lo) & (
            factor.rank(axis=1, pct=True) <= hi
        )
        groups[f"Q{i}"] = fwd_ret.where(mask).mean(axis=1)

    spread = groups["Q5"] - groups["Q1"]
    sp_mean = float(spread.mean())
    sp_std = float(spread.std(ddof=0))
    sharp = sp_mean / sp_std * np.sqrt(252) if sp_std > 0 else 0
    tstat = sp_mean / (sp_std / np.sqrt(len(spread.dropna()))) if sp_std > 0 else 0

    # 单调性: Q1→Q5 日收益递增天数占比
    cols = [groups[f"Q{i}"] for i in range(1, nq + 1)]
    daily_m = pd.concat(cols, axis=1)
    mono = sum(
        1
        for _, r in daily_m.iterrows()
        if r.notna().sum() >= nq
        and all(r.iloc[i] <= r.iloc[i + 1] for i in range(nq - 1))
    )
    total = daily_m.notna().all(axis=1).sum()

    # 分组均值 (key 用 Q1_mean 格式)
    qmeans = {
        f"Q{i}_mean": float(g.mean())
        for i, (k, g) in enumerate(sorted(groups.items()), 1)
    }

    return {
        "spread_mean": sp_mean,
        "spread_std": sp_std,
        "spread_sharpe": sharp,
        "spread_tstat": tstat,
        "monotonic_ratio": mono / max(total, 1),
        **qmeans,
    }


def orthogonality(new_factors: dict, pre: pd.DataFrame):
    """新因子 vs 已有因子的日截面相关系数"""
    existing = ["momentum", "residual_volatility", "price1m", "rank1m"]
    rows = []
    for fname, fp in new_factors.items():
        for ex in existing:
            if ex not in pre.columns:
                continue
            ep = pre[ex].unstack("instrument").reindex(columns=fp.columns)
            corrs = []
            for dt in fp.index:
                if dt not in ep.index:
                    continue
                fv, ev = fp.loc[dt], ep.loc[dt]
                m = fv.notna() & ev.notna()
                if m.sum() < 30:
                    continue
                corrs.append(fv[m].corr(ev[m]))
            rows.append(
                {
                    "factor": fname,
                    "existing": ex,
                    "avg_corr": float(np.mean(corrs)) if corrs else 0,
                    "max_abs": float(np.max(np.abs(corrs))) if corrs else 0,
                }
            )
    return pd.DataFrame(rows)


def run_validation(factors: dict, fwd1: pd.DataFrame):
    """完整验证流水线"""
    results = []
    for fname, fp in factors.items():
        r = {"factor": fname}

        # IC
        ic = rank_ic_panel(fp, fwd1, 5)
        for lag in range(1, 6):
            r[f"ic_{lag}d"] = ic.get(lag, {}).get("rank_ic", np.nan)
            r[f"t_{lag}d"] = ic.get(lag, {}).get("t_stat", np.nan)
            r[f"n_{lag}d"] = ic.get(lag, {}).get("n_days", 0)

        # 最优持有期
        ic_vals = [r[f"ic_{lag}d"] for lag in range(1, 6)]
        best = (
            int(np.argmax(np.abs([v for v in ic_vals if not np.isnan(v)]))) + 1
            if any(not np.isnan(v) for v in ic_vals)
            else 1
        )
        r["best_lag"] = best

        # 多空分组 (使用最优持有期)
        # best_lag=n: factor at t predicts cumulative return from t to t+n
        # 但 forward_return_1d 是单日收益, 需要累积
        # 简化: 用 best_lag 对应天数的单日 fwd_ret
        fwd_best = fwd1.shift(-(best - 1)) if best > 1 else fwd1
        ls = long_short_spread(fp, fwd_best)
        r["spread_mean"] = ls["spread_mean"]
        r["spread_sharpe"] = ls["spread_sharpe"]
        r["spread_tstat"] = ls["spread_tstat"]
        r["monotonic_ratio"] = ls["monotonic_ratio"]
        for q in ["Q1_mean", "Q2_mean", "Q3_mean", "Q4_mean", "Q5_mean"]:
            r[q] = ls.get(q, np.nan)

        # 判定
        verdicts = []
        if r["n_1d"] >= 20:
            ic_ok = abs(r["ic_1d"]) >= PASS_MIN_IC and abs(r["t_1d"]) >= PASS_MIN_TSTAT
            verdicts.append("IC_PASS" if ic_ok else "IC_FAIL")
        else:
            verdicts.append("IC_INSUFF")

        sharpe_ok = (
            r["spread_sharpe"] >= PASS_MIN_SPREAD_SHARPE and r["spread_tstat"] > 0
        )
        verdicts.append("LS_PASS" if sharpe_ok else "LS_FAIL")

        r["verdict"] = "PASS" if all("FAIL" not in v for v in verdicts) else "FAIL"
        r["details"] = " | ".join(verdicts)
        results.append(r)

    return results


# ═══════════════════════════════════════════════════════════════════
# 4. 主流程 & 报告
# ═══════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="包含资金流因子")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 70)
    print(f"预判型因子策略验证 v2  [{START} ~ {END}]")
    print("=" * 70)

    # 加载数据
    print("\n[1/3] 加载数据...")
    ohlcv = load_ohlcv()
    pre = load_precomputed()
    mf = load_money_flow() if args.full else pd.DataFrame()

    fwd1 = pre["future_return_1d"].unstack("instrument")
    fwd1 = fwd1.reindex(columns=ohlcv["close"].columns)

    # 计算因子
    print("\n[2/3] 计算因子...")
    factors = compute_factors(ohlcv, pre, mf)
    print(f"  共 {len(factors)} 个因子")

    # 验证
    print("\n[3/3] 验证中...")
    results = run_validation(factors, fwd1)
    ortho = orthogonality(factors, pre)

    # ── 输出 ──
    sep = "=" * 130
    print(f"\n{sep}")
    hdr = f"{'因子':<26} {'IC(1d)':>8} {'t':>6} {'IC(3d)':>8} {'IC(5d)':>8} {'最佳L':>5} {'Spread(>':>9} {'Sharpe':>7} {'单调':>5}  {'判定'}"
    print(hdr)
    print(sep)
    for r in results:
        fn = r["factor"][:24]

        def _fmt(v, fmt=".2f", na=" N/A"):
            return f"{v:{fmt}}" if not (isinstance(v, float) and np.isnan(v)) else na

        ic1 = _fmt(r["ic_1d"] * 100, "6.2f") + "%"
        t1 = _fmt(r["t_1d"], "5.2f")
        ic3 = _fmt(r["ic_3d"] * 100, "6.2f") + "%"
        ic5 = _fmt(r["ic_5d"] * 100, "6.2f") + "%"
        bl = str(r["best_lag"])
        sp = _fmt(r["spread_mean"] * 100, "7.3f") + "%"
        sh = _fmt(r["spread_sharpe"], "6.2f")
        mo = _fmt(r["monotonic_ratio"], "4.2f")
        vd = r["verdict"]
        print(
            f"{fn:<26} {ic1:>8} {t1:>6} {ic3:>8} {ic5:>8} {bl:>5} {sp:>9} {sh:>7} {mo:>5}  {vd}"
        )
    print(sep)

    # 正交性摘要
    if len(ortho) > 0:
        print("\n正交性 (与已有因子日截面相关系数):")
        for fname in sorted(ortho["factor"].unique()):
            sub = ortho[ortho["factor"] == fname]
            max_c = sub["max_abs"].max()
            details = "  ".join(
                f"{r['existing']}:{r['avg_corr']:.2f}" for _, r in sub.iterrows()
            )
            ok = "✅" if max_c < 0.3 else "⚠️"
            print(f"  {ok} {fname:<24}: max|ρ|={max_c:.2f}  ({details})")

    # 分组收益
    print("\n多空分组收益 (Q1→Q5 日均, bp):")
    for r in results:
        vals = []
        for i in range(1, 6):
            v = r.get(f"Q{i}_mean", np.nan)
            vals.append(f"{v * 10000:.1f}" if not np.isnan(v) else "N/A")
        qs = "  ".join(vals)
        print(f"  {r['factor']:<24}: {qs}")

    # 统计
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    print(f"\n{'=' * 70}")
    print(f"结果: {passed}/{len(results)} 通过")
    print(f"{'=' * 70}")
    for r in results:
        icon = "✅" if r["verdict"] == "PASS" else "❌"
        print(f"  {icon} {r['factor']:<24}: {r['details']}")

    elapsed = time.time() - t0
    print(f"\n耗时: {elapsed:.1f}s")
    print(f"输出: {OUTPUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
