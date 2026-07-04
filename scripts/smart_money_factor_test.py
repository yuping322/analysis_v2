#!/usr/bin/env python3
"""
scripts/smart_money_factor_test.py — 聪明钱因子在 A 股市场的有效性验证

复用现有基础设施: AutoDataSource → 分钟数据, FactorEval → IC 评估
计算文档中所有可行的聪明钱因子变体，输出截面 IC 报告。

用法:
  uv run python3 scripts/smart_money_factor_test.py
"""

import numpy as np
import pandas as pd
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from analysis_v2.data.router import AutoDataSource
from analysis_v2.evaluation.unified import FactorEval
from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

def info(m): print(f"  [INFO] {m}")
def warn(m): print(f"  [WARN] {m}")
def fail(m): print(f"  [FAIL] {m}")

# ── 因子变体 ──
VARIANTS = {
    "S0":   "原始 S=|R|/√V",
    "S1":   "成交量 S=V",
    "S2":   "排名和 S=rank|R|+rank(V)",
    "S3":   "对数调整 S=|R|/ln(V)",
    "S6":   "指数衰减 S=|R|×e^(-2/V)",
    "COMP": "方案2: 量价确认复合",
}

STOCKS = [
    "600519.SH","000858.SZ","600036.SH","601318.SH","000333.SZ",
    "600900.SH","002415.SZ","600276.SH","000002.SZ","600887.SH",
    "601166.SH","000001.SZ","600030.SH","002714.SZ","300750.SZ",
    "600809.SH","000568.SZ","601899.SH","600585.SH","002304.SZ",
    "300059.SZ","002475.SZ","600309.SH","603259.SH","601857.SH",
    "600028.SH","601088.SH","601728.SH","600941.SH","002594.SZ",
]

WINDOW = 160   # 15min × 160 = 10 交易日
THRESH = 0.2   # 聪明钱成交量占比


def factor_one(df, variant):
    """对单只股票计算聪明钱因子."""    
    avg_p = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    ret = (df["close"] - df["open"]) / df["open"]
    abs_ret = ret.abs()
    vol = df["volume"].values.astype(np.float64)
    avg_pv = avg_p.values
    abs_rv = abs_ret.values
    n = len(df)
    
    if variant == "S0":
        S = abs_rv / np.sqrt(vol + 1e-10)
    elif variant == "S1":
        S = vol.copy()
    elif variant == "S2":
        rr = np.argsort(np.argsort(abs_rv))
        vr = np.argsort(np.argsort(vol))
        S = (rr + vr + 2).astype(np.float64)
    elif variant == "S3":
        S = abs_rv / np.log(vol + 1.001)
    elif variant == "S6":
        S = abs_rv * np.exp(-2.0 / (vol + 1e-10))
    elif variant == "COMP":
        S = np.sign(ret.values) * abs_rv * 0.5 * np.log1p(vol)
    else:
        raise ValueError(variant)
    
    q = np.full(n, np.nan)
    for i in range(WINDOW, n):
        s, e = i - WINDOW, i
        w_p, w_v, w_S = avg_pv[s:e], vol[s:e], S[s:e]
        si = np.argsort(-w_S)
        sv, sp = w_v[si], w_p[si]
        cv = np.cumsum(sv)
        tv = cv[-1]
        mask = cv <= tv * THRESH
        if not mask.any():
            continue
        smart = np.sum(sp[mask] * sv[mask]) / np.sum(sv[mask])
        total = np.sum(w_p * w_v) / tv
        q[i] = smart / total
    
    if variant == "COMP":
        q = -q
    
    return pd.Series(q, index=df.index)


def download_all(source):
    """顺序下载 (akshare V8 引擎非线程安全)."""
    results = {}
    for i, s in enumerate(STOCKS):
        try:
            d = source.get_stock_minute(s, "2026-07-01", "15min")
            if d is not None and len(d) > WINDOW + 5:
                results[s] = d
                info(f"[{i+1}/{len(STOCKS)}] OK {s}: {len(d)} rows")
            else:
                info(f"[{i+1}/{len(STOCKS)}] -- {s}: no data")
        except Exception as e:
            info(f"[{i+1}/{len(STOCKS)}] XX {s}: {e}")
    return results


def to_daily_panel(series_dict):
    """因子序列 → (date × symbol) 日频面板."""
    daily = {}
    for sym, s in series_dict.items():
        d = s.dropna().resample("D").last().dropna()
        daily[sym] = d
    panel = pd.DataFrame(daily).sort_index()
    return panel


def main():
    header("聪明钱因子验证", f"30只大市值股 15min数据 窗口{WINDOW}")
    
    info("Step 1: 下载分钟数据...")
    source = AutoDataSource()
    raw = download_all(source)
    info(f"成功: {len(raw)}/{len(STOCKS)}")
    
    if len(raw) < 10:
        fail("数据不足")
        return
    
    variants = ["S0", "S1", "S2", "S3", "S6", "COMP"]
    
    info("\nStep 2: 计算因子...")
    panels = {}
    for v in variants:
        t0 = time.time()
        series = {}
        for sym, df in raw.items():
            q = factor_one(df, v)
            if q.notna().sum() > 5:
                series[sym] = q
        panels[v] = to_daily_panel(series)
        info(f"{v}: {panels[v].shape} ({time.time()-t0:.1f}s)")
    
    info("\nStep 3: IC 评估 (FactorEval)...")
    cache = FactorCache()
    eval_obj = FactorEval()
    
    results = {}
    for v in variants:
        panel = panels[v]
        start = str(panel.index[0].date())
        end   = str(panel.index[-1].date())
        ohlcv = cache.load_market_panel(start, end)
        common = panel.index.intersection(ohlcv["close"].index)
        if len(common) < 10:
            info(f"{v}: {len(common)} days → skip")
            continue
        
        fp = panel.loc[common]
        ret = ohlcv["close"].loc[common].pct_change().shift(-1)
        fp, ret = fp.align(ret, join="inner")
        if fp.shape[0] < 10 or fp.shape[1] < 5:
            info(f"{v}: dims {fp.shape} → skip")
            continue
        
        ic_s = eval_obj.ic(fp, ret).dropna()
        if len(ic_s) < 5:
            continue
        
        stats = {
            "dates": len(ic_s),
            "stocks": fp.shape[1],
            "ic_mean": ic_s.mean(),
            "ic_std": ic_s.std(),
            "ic_ir": ic_s.mean() / ic_s.std() if ic_s.std() > 1e-8 else 0.0,
            "ic_pos_ratio": (ic_s > 0).mean(),
        }
        results[v] = stats
        info(f"{v}: IC={stats['ic_mean']:.4f} IR={stats['ic_ir']:.2f} "
             f"pos={stats['ic_pos_ratio']:.0%} n={stats['dates']}")
    
    # 输出
    print(f"\n{'='*72}")
    print(f"  聪明钱因子截面 IC 评估结果")
    print(f"{'='*72}")
    print(f"  {'变体':>6}  {'IC均值':>8} {'IC_IR':>7} {'正比例':>7} {'天数':>6} {'股票数':>6}  描述")
    print(f"  {'-'*66}")
    for v, r in sorted(results.items(), key=lambda x: -abs(x[1]["ic_mean"])):
        desc = VARIANTS.get(v, "")
        print(f"  {v:>6}  {r['ic_mean']:>8.4f} {r['ic_ir']:>7.2f} "
              f"{r['ic_pos_ratio']:>7.0%} {r['dates']:>6} {r['stocks']:>6}  {desc}")
    print(f"{'='*72}")
    
    # 方向解读
    if "S0" in results:
        s0 = results["S0"]["ic_mean"]
        if s0 < 0:
            warn(f"S0 IC={s0:.4f}  负值: 高Q→低收益, 符合聪明钱逢高出货逻辑")
        else:
            info(f"S0 IC={s0:.4f}  正值: 可能代表动量效应")
    
    if results:
        best = max(results, key=lambda v: abs(results[v]["ic_mean"]))
        br = results[best]
        info(f"最佳: {best} ({VARIANTS[best]}) IC={br['ic_mean']:.4f} IR={br['ic_ir']:.2f}")


if __name__ == "__main__":
    main()
