#!/usr/bin/env python3
"""
scripts/smart_money_factor_test.py — 聪明钱因子在 A 股市场的有效性验证

复用现有基础设施: DataSourceContext → 分钟数据, FactorEval → IC 评估
计算文档中所有可行的聪明钱因子变体，输出截面 IC 报告 (多周期)。

用法:
  uv run python3 scripts/smart_money_factor_test.py
"""

import logging
import time

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header
from analysis_v2.data.context import DataSourceContext

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def info(m):
    print(f"  [INFO] {m}")


def warn(m):
    print(f"  [WARN] {m}")


def fail(m):
    print(f"  [FAIL] {m}")


VARIANTS = {
    "S0": "原始 S=|R|/V",
    "S1": "成交量 S=V",
    "S2": "排名和 S=rank|R|+rank(V)",
    "S3": "对数调整 S=|R|/ln(V)",
    "S6": "指数衰减 S=|R|×e^(-2/V)",
    "COMP": "方案2: 量价确认复合",
}

STOCKS = [
    "600519.SH",
    "000858.SZ",
    "600036.SH",
    "601318.SH",
    "000333.SZ",
    "600900.SH",
    "002415.SZ",
    "600276.SH",
    "000002.SZ",
    "600887.SH",
    "601166.SH",
    "000001.SZ",
    "600030.SH",
    "002714.SZ",
    "300750.SZ",
    "600809.SH",
    "000568.SZ",
    "601899.SH",
    "600585.SH",
    "002304.SZ",
    "300059.SZ",
    "002475.SZ",
    "600309.SH",
    "603259.SH",
    "601857.SH",
    "600028.SH",
    "601088.SH",
    "601728.SH",
    "600941.SH",
    "002594.SZ",
]

WINDOW = 160  # 15min × 160 = 10 交易日
THRESH = 0.2  # 聪明钱成交量占比
HORIZONS = [1, 5, 10, 20]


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
                info(f"[{i + 1}/{len(STOCKS)}] OK {s}: {len(d)} rows")
            else:
                info(f"[{i + 1}/{len(STOCKS)}] -- {s}: no data")
        except Exception as e:
            info(f"[{i + 1}/{len(STOCKS)}] XX {s}: {e}")
    return results


def to_daily_panel(series_dict):
    """因子序列 → (date × symbol) 日频面板."""
    daily = {}
    for sym, s in series_dict.items():
        d = s.dropna().resample("D").last().dropna()
        daily[sym] = d
    panel = pd.DataFrame(daily).sort_index()
    panel.columns = [str(c).lower() for c in panel.columns]
    return panel


def eval_horizon(eval_obj, fp, close_panel, h, min_stocks=15):
    """评估 h 日收益的截面 IC."""
    ret = close_panel.pct_change(h).shift(-h)
    common_dates = fp.index.intersection(ret.index)
    if len(common_dates) < 10:
        return None
    fp_a = fp.loc[common_dates]
    ret_a = ret.loc[common_dates]
    common_cols = fp_a.columns.intersection(ret_a.columns)
    fp_a = fp_a[common_cols]
    ret_a = ret_a[common_cols]
    if fp_a.shape[0] < 10 or fp_a.shape[1] < 5:
        return None

    ic_s = eval_obj.ic(fp_a, ret_a, min_stocks=min_stocks).dropna()
    if len(ic_s) < 5:
        return None
    return {
        "horizon": h,
        "dates": len(ic_s),
        "stocks": fp_a.shape[1],
        "ic_mean": ic_s.mean(),
        "ic_std": ic_s.std(),
        "ic_ir": ic_s.mean() / ic_s.std() if ic_s.std() > 1e-8 else 0.0,
        "ic_pos_ratio": (ic_s > 0).mean(),
    }


def main():
    header("聪明钱因子验证", f"30只大市值股 15min数据 窗口{WINDOW} 周期{HORIZONS}")

    info("Step 1: 下载分钟数据...")
    source = DataSourceContext.get_data_source()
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
        info(f"{v}: {panels[v].shape} ({time.time() - t0:.1f}s)")

    info("\nStep 3: 获取行情面板...")
    cache = FactorCache()
    all_dates = set()
    for v in panels.values():
        if v.shape[0] > 0:
            all_dates.add(str(v.index[0].date()))
            all_dates.add(str(v.index[-1].date()))
    start = min(all_dates)
    end = max(all_dates)
    ohlcv = cache.load_market_panel(start, end)
    close_panel = ohlcv["close"]
    info(f"行情: {close_panel.shape} ({start} ~ {end})")

    info("\nStep 4: 多周期 IC 评估...")
    eval_obj = FactorEval()

    results = {}
    for v in variants:
        panel = panels[v]
        common_dates = panel.index.intersection(close_panel.index)
        if len(common_dates) < 10:
            info(f"{v}: 日期覆盖不足 {len(common_dates)} -> skip")
            continue

        fp_full = panel.loc[common_dates]
        common_cols = fp_full.columns.intersection(close_panel.columns)
        fp = fp_full[common_cols]

        v_results = {}
        for h in HORIZONS:
            stats = eval_horizon(eval_obj, fp, close_panel, h)
            if stats:
                v_results[h] = stats
                info(
                    f"{v} h={h:2d}: IC={stats['ic_mean']:.4f} IR={stats['ic_ir']:.2f} "
                    f"pos={stats['ic_pos_ratio']:.0%} n={stats['dates']}"
                )

        if v_results:
            results[v] = v_results

    # output
    print(f"\n{'=' * 80}")
    print("  聪明钱因子截面 IC 评估结果 (多周期)")
    print(f"{'=' * 80}")
    for h in HORIZONS:
        subs = [(v, r.get(h)) for v, r in results.items() if r.get(h)]
        if not subs:
            continue
        print(f"\n  -- 周期 = {h}日 --")
        print(
            f"  {'变体':>6}  {'IC均值':>8} {'IC_IR':>7} {'正比例':>7} {'天数':>6} {'股票':>6}  描述"
        )
        print(f"  {'-' * 66}")
        for v, r in sorted(subs, key=lambda x: -abs(x[1]["ic_mean"])):
            desc = VARIANTS.get(v, "")
            print(
                f"  {v:>6}  {r['ic_mean']:>8.4f} {r['ic_ir']:>7.2f} "
                f"{r['ic_pos_ratio']:>7.0%} {r['dates']:>6} {r['stocks']:>6}  {desc}"
            )

    print("\n  -- 多周期摘要 --")
    print(f"  {'变体':>6}  ", end="")
    for h in HORIZONS:
        print(f"{'IC_h' + str(h):>8}  ", end="")
    print("  说明")
    print(f"  {'-' * 70}")
    for v in sorted(results.keys()):
        desc = VARIANTS.get(v, "")
        print(f"  {v:>6}  ", end="")
        for h in HORIZONS:
            r = results[v].get(h)
            if r:
                print(f"{r['ic_mean']:>+8.4f}  ", end="")
            else:
                print(f"{'--':>8}  ", end="")
        print(f"  {desc}")

    # conclusion
    print("\n  -- 结论 --")
    max_abs_ic = max(
        (abs(r["ic_mean"]) for v_r in results.values() for r in v_r.values()), default=0
    )
    max_ir = max(
        (abs(r["ic_ir"]) for v_r in results.values() for r in v_r.values()), default=0
    )
    info(f"最大 |IC| = {max_abs_ic:.4f}, 最大 |IR| = {max_ir:.2f}")
    if max_abs_ic > 0.02 and max_ir > 0.5:
        info("发现潜在预测信号，建议进一步分析")
    else:
        info("所有变体在所有周期上 |IC| < 0.02 且 |IR| < 0.5")
        warn("聪明钱因子在 A 股大市值池 + 15min 数据上未发现显著预测能力")
        warn("可能原因: 30只样本不足 / A股微观结构不匹配 / 缺少taker_buy数据")
    print()


if __name__ == "__main__":
    main()
