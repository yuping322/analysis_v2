#!/usr/bin/env python3
"""P2 正交叠加 — STR+CGO+动量分解 正交化后融合。

对比 baseline(等权8因子) vs 三种正交叠加方案:
  - A: 等权三因子(原始值)
  - B: 等权三因子(正交化后)
  - C: IC-IR加权三因子(正交化后)

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_02_p2_orth_stack.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from sklearn.linear_model import LinearRegression

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

START, END = "2024-01-01", "2026-06-01"

BASELINE_FACTORS = [
    "ma_5",
    "ma_10",
    "ma_20",
    "rsi_6",
    "rsi_14",
    "atr_14",
    "force_index",
    "amt_1m_3m",
]


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    ret = close.pct_change().iloc[1:]
    abs_r = ret.abs() ** delta
    numerator = (abs_r * np.sign(ret)).rolling(window, min_periods=window).sum()
    denominator = abs_r.rolling(window, min_periods=window).sum()
    return (numerator / denominator.replace(0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )


def compute_cgo_simplified(close: pd.DataFrame) -> pd.DataFrame:
    """简化 CGO: (close / 126d MA - 1) * 100, clip to [-50, 50]

    与 fuse_03 一致。126 个交易日 ≈ 半年，替代原始 100 日加权成本价，
    避免逐列逐行循环的脆弱性和性能问题。
    """
    cost_ma = close.rolling(126, min_periods=60).mean()
    return ((close / cost_ma - 1) * 100).clip(-50, 50)


def compute_momentum_decomposition_simplified(
    close: pd.DataFrame,
    open_: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """简化动量分解: 日内收益×波动 + 隔夜收益×(1-波动)

    与 fuse_03 一致，避免复杂的 cross-sectional 对齐问题。
    无 open 时回退到 20 日收益的 5 日均线。
    """
    if open_ is not None:
        intraday_ret = (close / open_ - 1).fillna(0)
        overnight_ret = (open_ / close.shift(1) - 1).fillna(0)
        vol_60d = close.pct_change().rolling(60, min_periods=20).std().fillna(0)
        intra_signal = (intraday_ret * vol_60d).rolling(20).mean()
        overnight_signal = (overnight_ret * (1 - vol_60d)).rolling(20).mean()
        return intra_signal + overnight_signal
    return (close / close.shift(20) - 1).rolling(5).mean()


def cross_section_rank(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


def align_panels(*panels: pd.DataFrame) -> list[pd.DataFrame]:
    common_idx = sorted(
        set.intersection(*(set(p.index) for p in panels if not p.empty))
    )
    common_cols = sorted(
        set.intersection(*(set(p.columns) for p in panels if not p.empty))
    )
    if not common_idx or not common_cols:
        return [pd.DataFrame() for _ in panels]
    return [p.loc[common_idx, common_cols] for p in panels]


def orthogonalize(target: pd.DataFrame, explainers: list[pd.DataFrame]) -> pd.DataFrame:
    common_symbols = sorted(
        set(target.columns) & set.intersection(*(set(e.columns) for e in explainers))
    )
    common_dates = sorted(
        set(target.index) & set.intersection(*(set(e.index) for e in explainers))
    )
    if len(common_dates) < 10 or len(common_symbols) < 10:
        return pd.DataFrame()

    result = pd.DataFrame(index=common_dates, columns=common_symbols, dtype=float)
    for dt in common_dates:
        y = target.loc[dt, common_symbols].values.astype(float)
        xs = np.column_stack(
            [e.loc[dt, common_symbols].values.astype(float) for e in explainers]
        )
        valid = ~(np.isnan(y) | np.isnan(xs).any(axis=1))
        if valid.sum() < 10:
            continue
        y_v, x_v = y[valid], xs[valid]
        lr = LinearRegression()
        lr.fit(x_v, y_v)
        resid = y_v - lr.predict(x_v)
        resid_full = np.full(len(y), np.nan)
        resid_full[valid] = resid
        result.loc[dt] = resid_full
    return result.dropna(how="all").astype(float)


def eval_factor(
    eval_obj: FactorEval, factor: pd.DataFrame, returns: pd.DataFrame, label: str
) -> dict:
    common = factor.index.intersection(returns.index)
    if len(common) < 10:
        return {
            "version": label,
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }
    f = factor.loc[common]
    r = returns.loc[common]
    ic = eval_obj.ic(f, r)
    s = eval_obj.ic_summary(ic)
    ls = eval_obj.long_short(f, r)
    ls_mean = ls.dropna().mean()
    ls_ann = ls_mean * 252
    return {
        "version": label,
        "mean_ic": s["mean_ic"],
        "ir": s["ir"],
        "ls_ann": round(ls_ann, 6),
        "pos_pct": s["pos_pct"],
        "n_dates": s["n_days"],
    }


def compute_baseline(
    cache: FactorCache,
    eval_obj: FactorEval,
    returns: pd.DataFrame,
    universe: list[str] | None = None,
) -> dict:
    panels = cache.get_many(BASELINE_FACTORS, START, END, return_format="dict")
    panels = {k: v for k, v in panels.items() if not v.empty}
    if len(panels) < 3:
        return {
            "version": "baseline_8factors",
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }

    common_symbols = sorted(
        set.intersection(*(set(v.columns) for v in panels.values()))
    )
    if universe is not None:
        common_symbols = sorted(set(common_symbols) & set(universe))
    common_dates = sorted(
        set.intersection(*(set(v.index) for v in panels.values()), set(returns.index))
    )
    if len(common_dates) < 10 or len(common_symbols) < 50:
        return {
            "version": "baseline_8factors",
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }

    names = list(panels.keys())
    composite = sum(
        panels[n].loc[common_dates, common_symbols].rank(axis=1, pct=True)
        for n in names
    ) / len(names)
    r = returns.loc[common_dates, common_symbols]
    ic = eval_obj.ic(composite, r)
    s = eval_obj.ic_summary(ic)
    ls = eval_obj.long_short(composite, r)
    ls_mean = ls.dropna().mean()
    ls_ann = ls_mean * 252
    return {
        "version": "baseline_8factors",
        "mean_ic": s["mean_ic"],
        "ir": s["ir"],
        "ls_ann": round(ls_ann, 6),
        "pos_pct": s["pos_pct"],
        "n_dates": s["n_days"],
    }


def main():
    header("P2 — 正交叠加: STR+CGO+动量分解")
    print(f"  数据区间: {START} ~ {END}")
    print(f"  baseline: 等权 {len(BASELINE_FACTORS)} 个 qlib_alpha158 因子")
    print()

    cache = FactorCache()
    eval_obj = FactorEval()

    header("加载行情数据")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    open_p = ohlcv.get("open")
    print(f"    close: {len(close)} dates × {len(close.columns)} symbols")

    # 限缩至日均成交额最大的 500 只股票
    amount = ohlcv.get("amount", pd.DataFrame())
    if not amount.empty:
        avg_amt = amount.mean()
        top_500 = avg_amt.nlargest(500).index
        for k in ohlcv:
            ohlcv[k] = ohlcv[k].reindex(columns=top_500, fill_value=np.nan)
        close = ohlcv["close"]
    print(f"    截取: {len(close)} dates × {len(close.columns)} symbols")
    print()

    header("计算日收益率")
    returns = cache.daily_returns(START, END)
    sym_set = set(close.columns)
    ret_cols = [c for c in returns.columns if c in sym_set]
    returns = returns[ret_cols]
    print(f"    returns: {len(returns)} dates × {len(returns.columns)} symbols")
    print()

    # ── 1. 计算三因子 ──────────────────────────────────────────
    header("计算三行为金融因子")

    subheader("STR (凸显性, w5δ1)")
    str_raw = compute_str(close, window=5, delta=1.0)
    str_rank = cross_section_rank(str_raw)
    print(f"    STR: {str_raw.notna().sum().sum()} 非空")

    subheader("CGO (资本利得突出量, 简化126dMA)")
    cgo_raw = compute_cgo_simplified(close)
    cgo_rank = cross_section_rank(cgo_raw)
    print(f"    CGO: {cgo_raw.notna().sum().sum()} 非空")

    subheader("动量分解 (球队硬币, 简化版)")
    md_raw = compute_momentum_decomposition_simplified(close, open_p)
    md_rank = cross_section_rank(md_raw)
    print(f"    动量分解: {md_raw.notna().sum().sum()} 非空")
    print()

    # ── 2. 对齐 ──────────────────────────────────────────────
    factors_raw_map = {"STR": str_rank, "CGO": cgo_rank, "MD": md_rank}
    aligned = align_panels(*factors_raw_map.values())
    if any(p.empty for p in aligned):
        print("  三因子公共日期/股票为空，终止")
        return
    factors_raw = {}
    for (k, _), p in zip(factors_raw_map.items(), aligned, strict=False):
        factors_raw[k] = p
    # 这里用 close 的所有符号，因为简化 CGO/MD 使用了完整 close，没有其他列不一致问题
    # （简化版 CGO/MD 只需要 close/open，它们长度一致）
    print(
        f"    三因子共同覆盖: {len(factors_raw['STR'])} dates × {len(factors_raw['STR'].columns)} symbols"
    )
    print()

    # ── 3. 正交化 ────────────────────────────────────────────
    header("正交化：STR→CGO+动量分解 回归去公共部分")

    factors_orth = {}
    factors_orth["STR_orth"] = orthogonalize(
        factors_raw["STR"], [factors_raw["CGO"], factors_raw["MD"]]
    )
    factors_orth["CGO_orth"] = orthogonalize(
        factors_raw["CGO"], [factors_raw["STR"], factors_raw["MD"]]
    )
    factors_orth["MD_orth"] = orthogonalize(
        factors_raw["MD"], [factors_raw["STR"], factors_raw["CGO"]]
    )

    subheader("正交化后相关性矩阵")
    stack_raw = pd.concat(
        {k: v.stack() for k, v in factors_raw.items()},
        names=["factor", "date", "symbol"],
    ).unstack("factor")
    stack_orth = pd.concat(
        {k.replace("_orth", ""): v.stack() for k, v in factors_orth.items()},
        names=["factor", "date", "symbol"],
    ).unstack("factor")

    kv(
        "正交化前 平均相关",
        f"{stack_raw.corr().abs().values[np.triu_indices(3, k=1)].mean():.4f}",
    )
    kv(
        "正交化后 平均相关",
        f"{stack_orth.corr().abs().values[np.triu_indices(3, k=1)].mean():.4f}",
    )

    print_table(stack_raw.corr().round(4), "正交化前三因子截面秩相关系数")
    print_table(stack_orth.corr().round(4), "正交化后三因子截面秩相关系数")
    print()

    # ── 4. 融合方案 IC 评估 ─────────────────────────────────
    header("评估各融合方案 IC")

    def align_orth(
        f_raw: dict, f_orth: dict, ret: pd.DataFrame
    ) -> tuple[dict, pd.DataFrame]:
        common_syms = sorted(
            set.intersection(
                *(set(v.columns) for v in f_raw.values()),
                *(set(v.columns) for v in f_orth.values()),
                set(ret.columns),
            )
        )
        common_dts = sorted(
            set.intersection(
                *(set(v.index) for v in f_raw.values()),
                *(set(v.index) for v in f_orth.values()),
                set(ret.index),
            )
        )
        if len(common_dts) < 10 or len(common_syms) < 10:
            return {}, ret.iloc[:0, :0]
        a = {}
        for k, v in f_raw.items():
            a[k] = v.loc[common_dts, common_syms]
        for k, v in f_orth.items():
            a[k] = v.loc[common_dts, common_syms]
        return a, ret.loc[common_dts, common_syms]

    aligned, r_aligned = align_orth(factors_raw, factors_orth, returns)

    orth_cols = ["STR_orth", "CGO_orth", "MD_orth"]
    raw_cols = ["STR", "CGO", "MD"]

    # A: 等权三因子(原始值)
    scheme_a = sum(aligned[c] for c in raw_cols) / 3.0
    # B: 等权三因子(正交化后)
    scheme_b = sum(aligned[c] for c in orth_cols) / 3.0
    # C: IC-IR加权(正交化后)
    ic_irs = []
    for c in orth_cols:
        res = eval_factor(eval_obj, aligned[c], r_aligned, c)
        ic_irs.append((c, res["mean_ic"], res["ir"]))
    ic_irs = [(n, ic, ir) for n, ic, ir in ic_irs if not (np.isnan(ic) or np.isnan(ir))]
    if ic_irs:
        total_ic = sum(abs(ic) * abs(ir) for _, ic, ir in ic_irs)
        weights = {n: abs(ic) * abs(ir) / total_ic for n, ic, ir in ic_irs}
        scheme_c = sum(aligned[n] * w for n, w in weights.items())
        kv("IC-IR权重", {n: round(w, 4) for n, w in weights.items()})
    else:
        scheme_c = pd.DataFrame(
            index=r_aligned.index, columns=r_aligned.columns, dtype=float
        )
    print()

    results = []
    for label, panel in [
        ("A_等权原始值", scheme_a),
        ("B_等权正交化", scheme_b),
        ("C_ICIR加权正交化", scheme_c),
    ]:
        r = eval_factor(eval_obj, panel, r_aligned, label)
        results.append(r)

    bl = compute_baseline(
        cache,
        eval_obj,
        returns,
        universe=list(aligned.get("STR", pd.DataFrame()).columns),
    )
    results.append(bl)

    df = pd.DataFrame(results)
    numeric_cols = ["mean_ic", "ir", "ls_ann", "pos_pct"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("ir", ascending=False, na_position="last")

    print_table(df.round(4), "各方案 IC/IR 对比（按 IR 降序）")
    print()

    summary(
        {
            "Top 方案": df.iloc[0]["version"],
            "mean_IC": f"{df.iloc[0]['mean_ic']:.4f}",
            "IR": f"{df.iloc[0]['ir']:.2f}",
            "L/S年化": f"{df.iloc[0]['ls_ann']:.4f}",
        },
        "最佳表现",
    )
    print()

    done()


if __name__ == "__main__":
    main()
