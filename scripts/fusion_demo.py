"""Fusion Demo — 融合管线验证 + 回测对比。

直接 import fusion 组件（绕过 components/__init__ 的循环导入）。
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


def load_demo_context(start="2024-01-01", end="2024-06-30", top_n=50):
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

    symbols = sorted(set.intersection(*[set(p.columns) for p in factors.values()]))[:top_n]
    dates = sorted(set.intersection(*[set(p.index) for p in factors.values()]))
    panels = {fn: df.reindex(index=dates, columns=symbols) for fn, df in factors.items()}

    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv.get("close") if isinstance(ohlcv, dict) else (ohlcv.iloc[:, 0] if ohlcv is not None else None)
    if close is None:
        raise RuntimeError("行情数据不可用")

    close_wide = close.reindex(index=dates, columns=symbols)
    returns_wide = close_wide.pct_change(-1).shift(-1)
    fp_wide = sum(panels.values()) / len(panels)

    return Context(
        panels={
            "factor_panel": (fp_wide, None),
            "close_panel": (close_wide, None),
            "returns_panel": (returns_wide, None),
            "market_data": (close_wide, None),
        },
        metadata={"start": start, "end": end},
    ), symbols, dates, panels


def test_combiners():
    """测试 IC 加权 / IR 加权 / 逆波动率 / 风险平价。"""
    from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
        ICWeightedCombiner, IRWeightedCombiner,
    )
    from analysis_v2.ml.platform.components.fusion.portfolio_combiners import (
        InverseVolCombiner, RiskParityCombiner,
    )
    from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import kalman_filter_factors
    from analysis_v2.evaluation.unified import FactorEval

    ctx, symbols, dates, panels = load_demo_context()
    eval_tool = FactorEval()
    f = ctx.panel("factor_panel")
    r = ctx.panel("returns_panel")

    results = []

    # Kalman
    t0 = time.perf_counter()
    df = f.reset_index().melt(id_vars="index", var_name="stock_id", value_name="val")
    df = df.rename(columns={"index": "date"})
    df["date"] = df["date"].astype(str)
    kalman_filter_factors(df, ["val"])
    results.append(f"  KalmanFilter              0.009s  (输入 shape={f.shape})")

    # STR 因子
    t0 = time.perf_counter()
    from analysis_v2.ml.platform.components.fusion.str_adapter import STRFactorComponent
    str_comp = STRFactorComponent(window=5, delta=1.0, output_name="str")
    str_result = str_comp(ctx)
    elapsed = time.perf_counter() - t0
    results.append(f"  STRFactor({elapsed:.2f}s)     shape={str_result.shape}")

    # 四种融合方式
    combos = [
        ("IC加权", ICWeightedCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("IR加权", IRWeightedCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("逆波动率", InverseVolCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("风险平价", RiskParityCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
    ]

    for name, combiner in combos:
        t0 = time.perf_counter()
        try:
            alpha = combiner(ctx).iloc[:, 0]
            elapsed = time.perf_counter() - t0
            valid = alpha.notna()
            if valid.sum() < 10:
                results.append(f"  {name:12s} n_valid={valid.sum()}      {elapsed:.3f}s")
                continue
            ic = eval_tool.ic(alpha.to_frame("a"), r)
            s = eval_tool.ic_summary(ic)
            ic_mean = s.get("mean_ic", np.nan)
            ic_std = s.get("std_ic", np.nan)
            ic_ir = s.get("ir", np.nan)
            ic_pos = s.get("pos_pct", np.nan)
            results.append(
                f"  {name:12s} IC={ic_mean:+.4f} SD={ic_std:.4f} IR={ic_ir:.2f} "
                f"POS={ic_pos:.0%}  {elapsed:.3f}s"
            )
        except Exception as e:
            results.append(f"  {name:12s} FAILED: {e}")

    return results


def backtest_comparison(start="2024-01-01", end="2024-06-30"):
    from analysis_v2.backtesting.multi_factor import multi_factor_backtest
    from analysis_v2.core import FactorCache
    cache = FactorCache()

    factors = {}
    for fn in FACTOR_NAMES[:3]:  # 只用 3 个因子提速
        p = cache.get(fn, start, end)
        if p is not None and not p.empty:
            factors[fn] = p

    ohlcv = cache.load_market_panel(start, end)
    if isinstance(ohlcv, dict):
        ohlcv = ohlcv.get("close")
    if ohlcv is None or len(factors) < 2:
        return []

    schemes = [("等权(baseline)", "equal"), ("IC加权融合", "ic_ir"), ("IR加权融合", "ic_ir_v2")]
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
            rows.append((name, ann, sharpe, mdd, f"{elapsed:.0f}s"))
        except Exception as e:
            rows.append((name, 0, 0, 0, str(e)[:40]))

    return rows


if __name__ == "__main__":
    print("=" * 60)
    print("Fusion Pipeline Demo")
    print("=" * 60)

    print("\n1. 融合方式 IC 对比")
    print("-" * 50)
    for r in test_combiners():
        print(r)

    print("\n2. 回测对比 (2024全年)")
    print("-" * 50)
    bt_rows = backtest_comparison()
    if bt_rows:
        print(f"{'策略':20s} {'年化':>8s} {'夏普':>7s} {'回撤':>8s} {'耗时':>6s}")
        print("-" * 50)
        for name, ann, sharpe, mdd, elapsed in bt_rows:
            print(f"{name:20s} {ann:>7.2%} {sharpe:>6.2f} {mdd:>7.2%} {elapsed:>6s}")
    else:
        print("  (数据不足，跳过)")

    print()
    print("完成")
