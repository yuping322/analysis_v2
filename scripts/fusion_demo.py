"""
Fusion Demo — 融合管线验证 + 回测对比

方案：
  1. 用 FactorCache 加载真实因子（wide format: date×symbol）
  2. ICWeightedCombiner / IRWeightedCombiner / InverseVolCombiner / RiskParityCombiner
     各自独立执行验证
  3. Kalman 滤波 + STR 因子 + LabelBuilder extreme 验证
  4. 回测对比：等权 baseline vs IC加权 vs IR加权（用 multi_factor_backtest）
"""

from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

FACTOR_NAMES = [
    "corr_c10_amt20", "val_pb_amt_corr", "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt", "prod_amt_std",
]


def load_demo_context(start="2024-01-01", end="2024-06-30", top_n=80):
    """加载真实因子（wide format）+ 行情。"""
    from analysis_v2.core import FactorCache
    from analysis_v2.ml.platform.protocols.context import Context

    cache = FactorCache()
    factors = {}
    for fn in FACTOR_NAMES:
        p = cache.get(fn, start, end)
        if p is not None and not p.empty:
            factors[fn] = p

    if len(factors) < 2:
        raise RuntimeError(f"因子不足: {len(factors)}")

    # 对齐 stock 集合
    common_symbols = sorted(set.intersection(*[set(p.columns) for p in factors.values()]))
    common_symbols = common_symbols[:top_n]
    common_dates = sorted(set.intersection(*[set(p.index) for p in factors.values()]))

    # 构造 wide factor_panel: 一个因子一列（wide format 因子名作为后缀）
    # ICWeightedCombiner 需要 factor_panel 是 date×symbol 形式（每列代表一个因子信号）
    # 这里我们传已经合成的 multi-factor score
    # 更直接的: 每个因子单独作为一列，用 stack → 合成
    panels = {}
    for fn, df in factors.items():
        panels[fn] = df.reindex(index=common_dates, columns=common_symbols)

    # 行情数据
    ohlcv = cache.load_market_panel(start, end)
    if isinstance(ohlcv, dict):
        close = ohlcv.get("close")
    else:
        close = ohlcv.get("close", ohlcv.iloc[:, 0]) if ohlcv is not None else None

    if close is None:
        raise RuntimeError("行情数据不可用")

    close_wide = close.reindex(index=common_dates, columns=common_symbols)
    returns_wide = close_wide.pct_change(-1).shift(-1)

    # 等权合成因子面板: 所有因子等权平均（date×symbol）
    fp_wide = sum(panels.values()) / len(panels)

    return Context(
        panels={
            # 用于 ICWeightedCombiner: 必须是 date×symbol（等权合成后）
            "factor_panel": (fp_wide, None),
            # 原始因子面板（用于 multi_factor_backtest 的 dict 格式）
            "factors_dict": panels,
            "close_panel": (close_wide, None),
            "returns_panel": (returns_wide, None),
            "market_data": (close_wide, None),
        },
        metadata={"start": start, "end": end},
    ), common_symbols, common_dates


def test_kalman_filter(fp_wide_raw):
    """独立的 Kalman 滤波测试。"""
    from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import kalman_filter_factors

    # flatten to flat format for kalman
    df = fp_wide_raw.reset_index().melt(id_vars="index", var_name="stock_id", value_name="val")
    df = df.rename(columns={"index": "date"})
    df["date"] = df["date"].astype(str)

    t0 = time.perf_counter()
    result = kalman_filter_factors(df, ["val"])
    elapsed = time.perf_counter() - t0
    return f"{elapsed:.3f}s"


def test_label_builder_extreme(ctx):
    """独立的 LabelBuilder extreme 测试。"""
    from analysis_v2.ml.platform.ml.label_builder import LabelBuilder

    lb = LabelBuilder()
    t0 = time.perf_counter()
    try:
        result = lb(ctx)
        elapsed = time.perf_counter() - t0
        n_valid = result["label"].notna().sum()
        return f"n_valid={n_valid}/{len(result)} {elapsed:.3f}s"
    except Exception as e:
        return f"跳过 ({e})"


def test_str_factor(ctx):
    """独立的 STR 因子测试。"""
    from analysis_v2.ml.platform.components.fusion import STRFactorComponent

    t0 = time.perf_counter()
    str_comp = STRFactorComponent(window=5, delta=1.0, output_name="str")
    result = str_comp(ctx)
    elapsed = time.perf_counter() - t0
    return f"shape={result.shape} {elapsed:.3f}s"


def test_combiners(ctx):
    """测试 4 种融合方式，每个独立计算 IC。"""
    from analysis_v2.ml.platform.components.fusion import (
        ICWeightedCombiner, IRWeightedCombiner,
        InverseVolCombiner, RiskParityCombiner,
    )
    from analysis_v2.evaluation.unified import FactorEval

    f = ctx.panel("factor_panel")
    r = ctx.panel("returns_panel")
    eval_tool = FactorEval()
    results = []

    combiners = [
        ("IC加权", ICWeightedCombiner(
            factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("IR加权", IRWeightedCombiner(
            factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("逆波动率", InverseVolCombiner(
            factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("风险平价", RiskParityCombiner(
            factor_cols=FACTOR_NAMES, output_name="alpha")),
    ]

    for name, combiner in combiners:
        t0 = time.perf_counter()
        try:
            alpha = combiner(ctx).iloc[:, 0]
            elapsed = time.perf_counter() - t0
            valid = alpha.notna()
            if valid.sum() < 10:
                results.append(f"{name:12s} n_valid={valid.sum()} {elapsed:.3f}s")
                continue

            ic = eval_tool.ic(alpha.to_frame("a"), r)
            summary = eval_tool.ic_summary(ic)
            ic_mean = summary.get("mean_ic", np.nan)
            ic_std = summary.get("std_ic", np.nan)
            ic_ir = summary.get("ir", np.nan)
            ic_pos = summary.get("pos_pct", np.nan)
            results.append(
                f"{name:12s} IC={ic_mean:+.4f} SD={ic_std:.4f} IR={ic_ir:.2f} "
                f"POS={ic_pos:.0%} {elapsed:.3f}s"
            )
        except Exception as e:
            results.append(f"{name:12s} FAILED: {e}")

    return results


def backtest_comparison(start="2024-01-01", end="2024-12-31"):
    """回测对比：等权 vs IC加权 vs IR加权。"""
    from analysis_v2.core import FactorCache
    from analysis_v2.backtesting.multi_factor import multi_factor_backtest

    cache = FactorCache()

    factors = {}
    for fn in FACTOR_NAMES:
        p = cache.get(fn, start, end)
        if p is not None and not p.empty:
            factors[fn] = p
    ohlcv_dict = cache.load_market_panel(start, end)
    if isinstance(ohlcv_dict, dict):
        ohlcv = ohlcv_dict.get("close")
    else:
        ohlcv = ohlcv_dict

    if ohlcv is None or len(factors) < 2:
        return []

    schemes = [
        ("等权(baseline)", "equal"),
        ("IC加权融合", "ic_ir"),
        ("IR加权融合", "ic_ir_v2"),
    ]

    rows = []
    for name, scheme in schemes:
        t0 = time.perf_counter()
        try:
            bt = multi_factor_backtest(
                ohlcv=ohlcv, factors=factors,
                factor_names=list(factors.keys()),
                weight_scheme=scheme,
            )
            elapsed = time.perf_counter() - t0
            ann = getattr(bt, "annual_return", 0) or 0
            sharpe = getattr(bt, "sharpe_ratio", 0) or 0
            mdd = abs(getattr(bt, "max_drawdown", 0) or 0)
            rows.append((name, ann, sharpe, mdd, elapsed))
        except Exception as e:
            rows.append((name, 0, 0, 0, str(e)[:30]))

    return rows


if __name__ == "__main__":
    print("=" * 60)
    print("Fusion Pipeline Demo")
    print("=" * 60)

    # Part 1: 基础组件
    print("\n1. 基础组件")
    print("-" * 40)
    ctx, symbols, dates = load_demo_context()
    print(f"  因子数: {len(FACTOR_NAMES)}   |  股票: {len(symbols)}   |  日期: {len(dates)}")

    # Kalman
    print(f"  KalmanFilter:       {test_kalman_filter(next(iter(ctx.panel('factors_dict').values())))}")
    # STR
    print(f"  STRFactor:          {test_str_factor(ctx)}")
    # LabelBuilder
    print(f"  LabelBuilder(extr): {test_label_builder_extreme(ctx)}")

    # Part 2: 融合方式 IC 对比
    print("\n2. 融合方式 IC 对比")
    print("-" * 40)
    for r in test_combiners(ctx):
        print(f"  {r}")

    # Part 3: 回测对比
    print("\n3. 回测对比")
    print("-" * 40)
    bt_rows = backtest_comparison()
    if bt_rows:
        for name, ann, sharpe, mdd, elapsed in bt_rows:
            el = f"{elapsed:.1f}s" if isinstance(elapsed, float) else f"({elapsed})"
            print(f"  {name:20s} Ann={ann:.2%} Sharpe={sharpe:.2f} MDD={mdd:.2%} {el}")
    else:
        print("  (数据不足，跳过)")

    print()
    print("完成")
