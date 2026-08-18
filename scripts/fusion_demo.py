"""Fusion Demo — 完全绕过循环导入。

方案：用 sys.path hack + importlib.util 直接加载 py 文件。
"""

import importlib
import importlib.util
import logging
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

FACTOR_NAMES = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "prod_amt_std",
]

# ── 直接加载 fusion 模块文件（绕过 components/__init__.py）──
_BASE = (
    Path(__file__).resolve().parents[1]
    / "analysis_v2"
    / "ml"
    / "platform"
    / "components"
    / "fusion"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # 先把 components.fusion 包放好
    top = "analysis_v2.ml.platform.components.fusion"
    if top not in sys.modules:
        sys.modules[top] = type(sys)(top)
    sys.modules[f"{top}.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


_wm = _load_module("weighted_combiners", _BASE / "weighted_combiners.py")
_pm = _load_module("portfolio_combiners", _BASE / "portfolio_combiners.py")
ICWeightedCombiner = _wm.ICWeightedCombiner
IRWeightedCombiner = _wm.IRWeightedCombiner
InverseVolCombiner = _pm.InverseVolCombiner
RiskParityCombiner = _pm.RiskParityCombiner
LedoitWolfMinVarianceOptimizer = _pm.LedoitWolfMinVarianceOptimizer

KF_path = (
    Path(__file__).resolve().parents[1]
    / "analysis_v2"
    / "ml"
    / "platform"
    / "ml"
    / "preprocessing"
    / "factor_preprocessor.py"
)
_kf_mod = _load_module("factor_preprocessor", KF_path)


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

    symbols = sorted(set.intersection(*[set(p.columns) for p in factors.values()]))[
        :top_n
    ]
    dates = sorted(set.intersection(*[set(p.index) for p in factors.values()]))
    panels = {
        fn: df.reindex(index=dates, columns=symbols) for fn, df in factors.items()
    }

    ohlcv = cache.load_market_panel(start, end)
    close = (
        ohlcv.get("close")
        if isinstance(ohlcv, dict)
        else (ohlcv.iloc[:, 0] if ohlcv is not None else None)
    )
    if close is None:
        msg = "行情数据不可用"
        raise RuntimeError(msg)

    close_wide = close.reindex(index=dates, columns=symbols)
    returns_wide = close_wide.pct_change(-1).shift(-1)
    fp_wide = sum(panels.values()) / len(panels)

    return (
        Context(
            panels={
                "factor_panel": (fp_wide, None),
                "close_panel": (close_wide, None),
                "returns_panel": (returns_wide, None),
                "market_data": (close_wide, None),
            },
            metadata={"start": start, "end": end},
        ),
        symbols,
        dates,
        panels,
    )


def test():
    from analysis_v2.evaluation.unified import FactorEval

    ctx, _symbols, _dates, panels = load_demo_context()
    eval_tool = FactorEval()
    f = ctx.panel("factor_panel")
    r = ctx.panel("returns_panel")

    print("=" * 50)

    # 1. Kalman
    df = f.reset_index().melt(id_vars="index", var_name="stock_id", value_name="val")
    df = df.rename(columns={"index": "date"})
    df["date"] = df["date"].astype(str)
    _kf_mod.kalman_filter_factors(df, ["val"])
    print(f"1. KalmanFilter:      ✅  (输入 {f.shape})")

    # 2. STR
    _str_mod = _load_module("str_adapter", _BASE / "str_adapter.py")
    t0 = time.perf_counter()
    str_comp = _str_mod.STRFactorComponent(window=5, delta=1.0, output_name="str")
    str_r = str_comp(ctx)
    print(
        f"2. STRFactor:         ✅  shape={str_r.shape} ({time.perf_counter() - t0:.2f}s)"
    )

    # 3. IC加权 / IR加权
    for name, combiner in [
        ("IC加权", ICWeightedCombiner(output_name="alpha")),
        ("IR加权", IRWeightedCombiner(output_name="alpha")),
        ("逆波动率", InverseVolCombiner(output_name="alpha")),
        ("风险平价", RiskParityCombiner(output_name="alpha")),
    ]:
        t0 = time.perf_counter()
        try:
            alpha = combiner(ctx).iloc[:, 0]
            elapsed = time.perf_counter() - t0
            valid = alpha.notna()
            if valid.sum() < 10:
                print(f"3. {name}:          n_valid={valid.sum()} ({elapsed:.3f}s)")
                continue
            ic = eval_tool.ic(alpha.to_frame("a"), r)
            s = eval_tool.ic_summary(ic)
            print(
                f"3. {name}:          IC={s['mean_ic']:+.4f} IR={s['ir']:.2f} POS={s['pos_pct']:.0%} ({elapsed:.3f}s)"
            )
        except Exception as e:
            print(f"3. {name}:          FAILED: {e}")

    # 4. 每因子独立 IC
    print("\n4. 各因子独立 IC:")
    print(f"  {'因子':25s} {'IC':>8s} {'IR':>6s} {'POS':>6s}")
    print("  " + "-" * 48)
    for fn in FACTOR_NAMES:
        pw = panels[fn].reindex(index=f.index)
        common = pw.dropna(how="all").index.intersection(r.index)
        if len(common) < 10:
            continue
        try:
            ic_ser = eval_tool.ic(pw.loc[common], r.loc[common])
            s = eval_tool.ic_summary(ic_ser)
            print(
                f"  {fn:25s} {s['mean_ic']:>+8.4f} {s['ir']:>6.2f} {s['pos_pct']:>6.0%}"
            )
        except:
            pass

    print("\n全部完成 ✅")


if __name__ == "__main__":
    test()
