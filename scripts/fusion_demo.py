"""
Fusion Demo — 融合管线验证 + 回测对比

目标：
  1. 验证 KalmanFilterComponent / LabelBuilder(extreme) / STRFactorComponent
     这三个改进可独立使用
  2. 验证 IC加权/IR加权/逆波动率/风险平价 四种融合方式能跑出结果
  3. 跑回测对比：等权 baseline vs IC加权 vs IR加权 vs 逆波动率 vs 风险平价
  4. 输出对比表格
"""

from __future__ import annotations

import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

FACTOR_NAMES = [
    "corr_c10_amt20", "prod_amt_std", "prod_pv_anomaly_std",
    "prod_close_rank_std", "prod_amp_vol_std",
]


def load_demo_context(start="2024-01-01", end="2024-06-30"):
    """加载真实因子和行情，构造 Context。"""
    from analysis_v2.core import FactorCache
    from analysis_v2.ml.platform.protocols.context import Context

    cache = FactorCache()

    # 加载因子
    factor_panels = {}
    for fn in FACTOR_NAMES:
        panel = cache.get(fn, start, end)
        if panel is not None and not panel.empty:
            factor_panels[fn] = panel

    if len(factor_panels) < 2:
        raise RuntimeError(f"因子不足: {len(factor_panels)}")

    # 对齐公共股票集
    common_symbols = sorted(set.intersection(
        *[set(p.columns) for p in factor_panels.values()]
    ))[:80]
    common_dates = sorted(set.intersection(
        *[set(p.index) for p in factor_panels.values()]
    ))

    # 构建 panel: 每个因子一列，行是 MultiIndex(date, symbol)
    idx = pd.MultiIndex.from_product([common_dates, common_symbols], names=["datetime", "symbol"])
    wide = pd.DataFrame(index=idx, columns=list(factor_panels.keys()), dtype=float)
    for fn, panel in factor_panels.items():
        wide[fn] = panel[common_symbols].stack().reindex(idx)

    # 行情和收益
    ohlcv = cache.load_market_panel(start, end)
    if isinstance(ohlcv, dict):
        close = ohlcv.get("close")
    else:
        close = ohlcv.get("close", ohlcv.iloc[:, 0]) if ohlcv is not None else None

    if close is None:
        raise RuntimeError("行情数据不可用")

    close_wide = close.reindex(index=common_dates, columns=common_symbols)
    returns_wide = close_wide.pct_change(-1).shift(-1)

    return Context(
        panels={
            "factor_panel": (wide, None),
            "close_panel": (close_wide, None),
            "returns_panel": (returns_wide, None),
            "market_data": (close_wide, None),
        },
        metadata={"start": start, "end": end},
    )


def demo_pipeline():
    """验证四种融合管线可以独立执行。"""
    from analysis_v2.ml.platform.components.fusion import (
        ICWeightedCombiner, IRWeightedCombiner,
        InverseVolCombiner, RiskParityCombiner,
    )
    from analysis_v2.ml.platform.ml.preprocessing import KalmanFilterComponent
    from analysis_v2.ml.platform.ml.label_builder import LabelBuilder

    ctx = load_demo_context()

    print("=" * 60)
    print("Part 1: 融合管线独立验证")
    print("=" * 60)

    results = []

    # 1. KalmanFilterComponent
    print("\n1. KalmanFilterComponent (波动率因子去噪)")
    from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import kalman_filter_factors

    fp = ctx.panel("factor_panel").reset_index()
    fp = fp.rename(columns={"datetime": "date", "symbol": "stock_id"})
    if "date" in fp.columns:
        fp["date"] = fp["date"].astype(str)
    factor_cols = [c for c in FACTOR_NAMES if c in fp.columns]
    t0 = time.perf_counter()
    fp_kf = kalman_filter_factors(fp, factor_cols)
    elapsed = time.perf_counter() - t0
    print(f"  用时 {elapsed:.3f}s, 输入 shape={fp.shape}, 输出 shape={fp_kf.shape}")
    results.append(("KalmanFilter", elapsed))

    # 2. LabelBuilder extreme
    print("\n2. LabelBuilder extreme (极端样本训练标签)")
    t0 = time.perf_counter()
    try:
        lb = LabelBuilder(label_type="extreme", extreme_pct=0.10, horizon=5)
        lb_result = lb(ctx)
        elapsed = time.perf_counter() - t0
        n_valid = lb_result["label"].notna().sum()
        print(f"  用时 {elapsed:.3f}s, n_valid={n_valid}/{len(lb_result)}")
        results.append(("LabelBuilderExtreme", elapsed))
    except Exception as e:
        print(f"  ⚠️ {e} (可能需要 market_data MultiIndex)")
        results.append(("LabelBuilderExtreme", None))

    # 3-6: 四种融合方式
    print("\n3-6: 融合方式对比")
    combiners = [
        ("IC加权 (全期IC均值)", ICWeightedCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("IR加权 (稳定性优先)", IRWeightedCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("逆波动率 (低波优先)", InverseVolCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
        ("风险平价 (去相关)", RiskParityCombiner(factor_cols=FACTOR_NAMES, output_name="alpha")),
    ]

    from analysis_v2.evaluation.unified import FactorEval
    eval_tool = FactorEval()

    f = ctx.panel("factor_panel")
    r = ctx.panel("returns_panel")

    for name, combiner in combiners:
        t0 = time.perf_counter()
        try:
            alpha = combiner(ctx).iloc[:, 0]
            elapsed = time.perf_counter() - t0

            # 评估 IC
            ic = eval_tool.ic(alpha.to_frame("a"), r)
            summary = eval_tool.ic_summary(ic)
            ic_mean = summary.get("mean_ic", np.nan)
            ic_ir = summary.get("ir", np.nan)
            ic_pos = summary.get("pos_pct", np.nan)
            print(f"  {name:20s} | IC={ic_mean:+.4f} | IR={ic_ir:.2f} | POS={ic_pos:.0%} | {elapsed:.3f}s")
            results.append((name, elapsed))
        except Exception as e:
            print(f"  {name:20s} | FAILED: {e}")
            results.append((name, None))

    # 7. STR因子（从 close 面板在线计算）
    print(f"\n7. STR因子 (Salience Theory)")
    from analysis_v2.ml.platform.components.fusion import STRFactorComponent

    try:
        t0 = time.perf_counter()
        str_comp = STRFactorComponent(window=5, delta=1.0, output_name="str")
        str_result = str_comp(ctx)
        elapsed = time.perf_counter() - t0
        print(f"  shape={str_result.shape} | {elapsed:.3f}s")
        results.append(("STRFactor", elapsed))
    except Exception as e:
        print(f"  FAILED: {e}")
        results.append(("STRFactor", None))

    print()
    for name, elapsed in results:
        el = f"{elapsed:.3f}s" if elapsed else "跳过"
        print(f"  {name:30s} {el}")


def backtest_comparison():
    """跑回测对比：等权 vs IC加权 vs IR加权 vs 逆波动率 vs 风险平价。"""
    from analysis_v2.core import FactorCache
    from analysis_v2.backtesting.multi_factor import multi_factor_backtest

    print("\n" + "=" * 60)
    print("Part 2: 回测对比 (2024全年)")
    print("=" * 60)

    cache = FactorCache()
    start, end = "2024-01-01", "2024-12-31"

    factors = {}
    for fn in FACTOR_NAMES:
        panel = cache.get(fn, start, end)
        if panel is not None and not panel.empty:
            factors[fn] = panel

    ohlcv_dict = cache.load_market_panel(start, end)
    if isinstance(ohlcv_dict, dict):
        ohlcv = ohlcv_dict.get("close")
    else:
        ohlcv = ohlcv_dict

    if ohlcv is None or (hasattr(ohlcv, "empty") and ohlcv.empty):
        print("  行情数据不可用，跳过回测")
        return

    schemes = [
        ("等权 (baseline)", "equal"),
        ("IC加权融合", "ic_ir"),
        ("IR加权融合", "ic_ir_v2"),
    ]

    print(f"{'方案':22s} {'年化':>8s} {'夏普':>7s} {'最大回撤':>8s}")
    print("-" * 48)

    for name, scheme in schemes:
        t0 = time.perf_counter()
        try:
            bt = multi_factor_backtest(
                ohlcv=ohlcv,
                factors=factors,
                factor_names=list(factors.keys()),
                weight_scheme=scheme,
            )
            elapsed = time.perf_counter() - t0
            ann = getattr(bt, "annual_return", 0) or getattr(bt, "ann_ret", 0) or 0
            sharpe = getattr(bt, "sharpe_ratio", 0) or getattr(bt, "sharpe", 0) or 0
            mdd = abs(getattr(bt, "max_drawdown", 0) or 0)
            print(f"{name:22s} {ann:>7.2%} {sharpe:>6.2f} {mdd:>7.2%}")
        except Exception as e:
            print(f"{name:22s} FAILED: {e}")

    print("\n回测对比完成")


if __name__ == "__main__":
    demo_pipeline()
    backtest_comparison()
