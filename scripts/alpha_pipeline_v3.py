"""Alpha Pipeline v3 — 修复前视偏差 + 滚动验证。

修复点：
  1. long_short 用 T 日因子 → T+1 调仓 → T+1 收益（无前视偏差）
  2. safe_fill 标准化激活（去死代码）
  3. 夏普公式用日收益序列直接年化，不用累计复利
  4. 三模块对比：evaluation(滚动IC) + backtesting(滚动alpha) + ml(walk-forward)

用法：
  uv run python3 scripts/alpha_pipeline_v3.py [--start 2024-06-01] [--end 2026-06-30]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("alpha_pipeline_v3")

# ── 参数 ─────────────────────────────────────────────────────────
START = "2024-06-01"
END = "2026-06-30"
COST = 0.001  # 0.1% 单边

CORE_FACTORS = [
    "liquidity_amihud",
    "defense_price_stability",
    "dim_quality",
    "defense_quality_raw",
    "pb_ratio",
    "pe_ratio",
    "dv_ratio",
    "flow_net_mom_20",
]
FINANCIAL_FACTORS = ["f_score", "roa1", "yoy_roe", "ps_ratio", "pcf_ratio"]
SPARSE_FACTORS = ["factor_momentum", "beta"]

ALL_FACTORS = sorted(CORE_FACTORS + FINANCIAL_FACTORS + SPARSE_FACTORS)

FACTOR_FAMILIES = {
    "低波": ["liquidity_amihud", "defense_price_stability"],
    "质量": ["dim_quality", "defense_quality_raw", "f_score", "roa1", "yoy_roe"],
    "价值": ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"],
    "动量": ["factor_momentum", "beta"],
    "反转": ["flow_net_mom_20"],
}


# ── 数据加载（复用 v2 逻辑，已验证） ─────────────────────────────
def read_factor_cache(dt: str, cols: list[str]) -> pd.DataFrame:
    d = PROJ / "data_cache/factors" / dt[:4] / dt
    if not d.is_dir():
        return pd.DataFrame()
    parts = []
    for fp in sorted(d.glob("factors_*.parquet")):
        schema_cols = set(pd.read_parquet(fp).iloc[:0].columns)
        need = [c for c in cols if c in schema_cols]
        if need:
            df = pd.read_parquet(fp, columns=["symbol", "date", *need])
            df["symbol"] = df["symbol"].astype(str).str.lower()
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    for p in parts:
        p["date"] = pd.to_datetime(p["date"])
    merged = parts[0]
    for p in parts[1:]:
        overlap = (set(merged.columns) - {"date", "symbol"}) & (
            set(p.columns) - {"date", "symbol"}
        )
        if overlap:
            p = p.drop(columns=list(overlap))
        merged = merged.merge(p, on=["date", "symbol"], how="outer")
    return merged


def read_valuation(dt: str) -> pd.DataFrame:
    d = PROJ / f"data_cache/market_data/daily/stock_valuation/date={dt}"
    if not d.is_dir():
        return pd.DataFrame()
    fps = list(d.glob("*.parquet"))
    if not fps:
        return pd.DataFrame()
    df = pd.read_parquet(
        fps[0],
        columns=["symbol", "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"],
    )
    df["symbol"] = df["symbol"].astype(str).str.lower()
    df["date"] = pd.Timestamp(dt)
    for c in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def read_returns(dt: str) -> pd.DataFrame:
    d = PROJ / f"data_cache/market_data/daily/stock_daily/date={dt}"
    if not d.is_dir():
        return pd.DataFrame()
    fps = list(d.glob("*.parquet"))
    if not fps:
        return pd.DataFrame()
    df = pd.read_parquet(fps[0], columns=["symbol", "change_pct"])
    df["change_pct"] = pd.to_numeric(df["change_pct"], errors="coerce") / 100.0
    df["symbol"] = df["symbol"].astype(str).str.lower()
    return df[["symbol", "change_pct"]]


def get_scheduled_dates(start: str, end: str) -> list[str]:
    dates = []
    base = PROJ / "data_cache/factors" / start[:4]
    if not base.is_dir():
        return dates
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        dt_str = d.name
        if start <= dt_str <= end:
            dates.append(dt_str)
    return dates


def load_all(start: str, end: str):
    dates = get_scheduled_dates(start, end)
    logger.info("交易日数: %d", len(dates))

    factor_records = []
    valuation_records = []
    return_records = []

    for i, dt in enumerate(dates):
        if i % 60 == 0:
            logger.info("  加载进度: %d/%d", i, len(dates))

        cache_cols = [
            c
            for c in ALL_FACTORS
            if c not in ("pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio")
        ]
        if cache_cols:
            fdf = read_factor_cache(dt, cache_cols)
            if not fdf.empty:
                factor_records.append(fdf)

        vdf = read_valuation(dt)
        if not vdf.empty:
            valuation_records.append(vdf)

        rdf = read_returns(dt)
        if not rdf.empty:
            rdf["date"] = pd.to_datetime(dt)
            return_records.append(rdf)

    logger.info("合并数据...")
    factor_all = (
        pd.concat(factor_records, ignore_index=True)
        if factor_records
        else pd.DataFrame()
    )
    val_all = (
        pd.concat(valuation_records, ignore_index=True)
        if valuation_records
        else pd.DataFrame()
    )
    ret_all = (
        pd.concat(return_records, ignore_index=True)
        if return_records
        else pd.DataFrame()
    )

    if not factor_all.empty and not val_all.empty:
        factor_all["date"] = pd.to_datetime(factor_all["date"])
        merged = factor_all.merge(val_all, on=["date", "symbol"], how="outer")
    elif not val_all.empty:
        merged = val_all
    elif not factor_all.empty:
        merged = factor_all
    else:
        msg = "No data loaded"
        raise RuntimeError(msg)

    logger.info("构建面板...")
    panels = {}
    cols = [c for c in merged.columns if c not in ("date", "symbol")]
    for col in cols:
        try:
            panel = merged.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
            panel = panel.ffill(axis=0, limit=5)
            panels[col] = panel
        except Exception:
            continue
    logger.info("面板数: %d", len(panels))

    ret_panel = ret_all.pivot_table(
        index="date", columns="symbol", values="change_pct", aggfunc="first"
    )
    ret_panel = ret_panel.apply(pd.to_numeric, errors="coerce").sort_index()
    logger.info(
        "收益率面板: %d dates × %d symbols", len(ret_panel), len(ret_panel.columns)
    )

    return panels, ret_panel


def safe_fill(df: pd.DataFrame) -> pd.DataFrame:
    """横截面 rank + z-score 标准化（修复死代码 bug + axis 对齐 bug）"""
    idx, cols = df.index, df.columns
    df_arr = df.rank(axis=1, pct=True)
    df_arr = df_arr.clip(lower=0.01, upper=0.99)
    arr = df_arr.values
    row_mean = df_arr.mean(axis=1).values[:, None]
    row_std = df_arr.std(axis=1).replace(0, np.nan).values[:, None]
    arr = (arr - row_mean) / row_std
    return pd.DataFrame(arr, index=idx, columns=cols)


def combine_equal(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """静态等权组合（标准化后）"""
    from collections import Counter

    valid = [safe_fill(v) for v in panels.values() if v is not None and not v.empty]
    if not valid:
        return pd.DataFrame()

    n_factor = len(valid)
    all_dates = sorted(set.union(*[set(v.index) for v in valid]))
    col_counts = Counter()
    for v in valid:
        col_counts.update(v.columns)
    # 至少 60% 因子有数据的股票
    wide_cols = [
        c for c, cnt in col_counts.most_common() if cnt >= max(2, int(n_factor * 0.6))
    ]

    result = pd.DataFrame(0.0, index=all_dates, columns=wide_cols, dtype=float)
    count = pd.DataFrame(0, index=all_dates, columns=wide_cols, dtype=float)
    for v in valid:
        for c in wide_cols:
            if c in v.columns:
                result.loc[v.index, c] = result.loc[v.index, c].add(v[c], fill_value=0)
                count.loc[v.index, c] = count.loc[v.index, c].add(
                    v[c].notna().astype(int), fill_value=0
                )

    result = result / count.replace(0, float("nan"))
    result = result.sort_index()
    logger.info("  等权组合: %d dates, %d symbols", len(result), len(result.columns))
    return result


def long_short_no_lookahead(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.2,
    cost: float = COST,
) -> pd.Series:
    """修复版 long_short：T 日因子 → T+1 调仓 → T+1 收益。

    关键点：
    - factor.loc[t] 用来选股
    - returns.loc[t+1] 用来结算
    - 不再用同一日的因子+收益
    """
    common_dates = factor.index.intersection(returns.index).sort_values()
    ls = {}
    prev_long = prev_short = None
    for i in range(len(common_dates) - 1):
        t = common_dates[i]
        t1 = common_dates[i + 1]

        f = factor.loc[t].dropna()
        r = returns.loc[t1].dropna()  # T+1 收益！
        both = f.index.intersection(r.index)
        if len(both) < 100:
            continue
        fc, rc = f.loc[both], r.loc[both]
        n = max(1, int(len(fc) * top_pct))
        top = set(fc.nlargest(n).index)
        bottom = set(fc.nsmallest(n).index)
        net = float(rc.loc[list(top)].mean() - rc.loc[list(bottom)].mean())
        if prev_long is not None and cost > 0:
            net -= cost * (1 - len(top & prev_long) / max(len(top), 1))
            net -= cost * (1 - len(bottom & prev_short) / max(len(bottom), 1))
        ls[t1] = net  # 用 t1 作索引（实际收益发生日）
        prev_long, prev_short = top, bottom
    return pd.Series(ls, name="ls_ret").dropna()


def compute_metrics(ic: pd.Series, ls_ret: pd.Series, label: str) -> dict:
    """修复版夏普公式：用日收益序列直接年化"""
    m: dict = {"label": label}
    if len(ic) > 5:
        m.update(
            n_dates_ic=len(ic),
            mean_ic=float(ic.mean()),
            ic_std=float(ic.std()),
            ir=float(ic.mean() / ic.std()) if ic.std() > 0 else 0,
            ic_positive=float((ic > 0).mean()),
        )
    if len(ls_ret) > 5:
        mean_daily = float(ls_ret.mean())
        std_daily = float(ls_ret.std())
        ann = mean_daily * 252  # 直接年化
        vol = std_daily * np.sqrt(252)
        # 最大回撤（用累计日收益）
        cum = ls_ret.cumsum()
        dd = float((cum.cummax() - cum).max())
        rf = 0.03
        m.update(
            n_dates_ls=len(ls_ret),
            ls_annual=ann,
            ls_vol=vol,
            ls_sharpe=(ann - rf) / vol if vol > 0 else 0,
            ls_max_dd=dd,
            ls_calmar=ann / dd if dd > 0 else 0,
        )
    return m


def cross_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, min_stocks: int = 30
) -> pd.Series:
    """截面 IC（用 T 日因子 vs T+1 收益，避免前视）"""
    common_dates = factor.index.intersection(returns.index).sort_values()
    ics = {}
    for i in range(len(common_dates) - 1):
        t = common_dates[i]
        t1 = common_dates[i + 1]
        f = factor.loc[t].dropna()
        r = returns.loc[t1].dropna()  # T+1 收益
        both = f.index.intersection(r.index)
        if len(both) < min_stocks:
            continue
        ics[t1] = f.loc[both].rank().corr(r.loc[both].rank()) or np.nan
    return pd.Series(ics, name="ic").dropna()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--train-window", type=int, default=60)
    parser.add_argument("--test-window", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    start, end = args.start, args.end
    t0 = time.time()

    logger.info("=" * 60)
    logger.info("Alpha Pipeline v3 (修复前视偏差)    %s → %s", start, end)
    logger.info("因子: %d (5 家族)", len(ALL_FACTORS))
    logger.info("成本: %.1f bps/边", COST * 10000)
    logger.info("=" * 60)

    # Step 1: 加载
    panels, returns = load_all(start, end)
    valid_names = [k for k in ALL_FACTORS if k in panels]
    logger.info("可用因子: %d/%d", len(valid_names), len(ALL_FACTORS))
    valid_panels = {k: panels[k] for k in valid_names}

    # Step 2: 静态等权（无前视偏差版）
    logger.info("构建静态等权组合...")
    eq = combine_equal(valid_panels)
    common = sorted(set(eq.index) & set(returns.index))
    if len(common) < 20:
        logger.error("公共交易日不足 20")
        return
    ic_static = cross_ic(eq.loc[common], returns.loc[common])
    ls_static = long_short_no_lookahead(eq.loc[common], returns.loc[common])
    metrics_static = compute_metrics(ic_static, ls_static, "A-静态等权(无前视)")

    # Step 3: 三个模块跑滚动测试
    logger.info("")
    logger.info("=== 1) evaluation: 滚动 IC 测试 ===")
    from analysis_v2.evaluation.rolling_ic import RollingICTest

    eval_test = RollingICTest(
        train_window=args.train_window,
        test_window=args.test_window,
        step=args.test_window,
    )
    eval_result = eval_test.run(valid_panels, returns)
    logger.info(
        "  窗口数: %d, 平均 OOS Sharpe: %.2f, Sharpe 标准差: %.2f",
        eval_result.n_windows,
        eval_result.avg_oos_sharpe,
        eval_result.sharpe_std,
    )

    logger.info("")
    logger.info("=== 2) backtesting: 滚动 Alpha 回测 ===")
    from analysis_v2.backtesting.rolling_alpha import (
        RollingAlphaConfig,
        RollingAlphaTest,
    )

    bt_config = RollingAlphaConfig(
        train_window=args.train_window,
        test_window=args.test_window,
        step=args.test_window,
        cost=COST,
    )
    bt_test = RollingAlphaTest(bt_config)
    bt_result = bt_test.run(valid_panels, returns)
    logger.info(
        "  窗口数: %d, 平均 OOS Sharpe: %.2f, 稳定性: %.2f",
        bt_result.n_windows,
        bt_result.avg_oos_sharpe,
        bt_result.stability_score,
    )

    logger.info("")
    logger.info("=== 3) ml: Walk-Forward 多因子验证 ===")
    from analysis_v2.ml.rolling_walk_forward import RollingWalkForward

    wf = RollingWalkForward(
        n_splits=args.n_splits,
        train_days=args.train_window,
        test_days=args.test_window,
        embargo=5,
        expanding=True,
    )
    wf_result = wf.run(valid_panels, returns)
    logger.info(
        "  Fold 数: %d, 平均 OOS Sharpe: %.2f, Sharpe Drop: %.2f",
        wf_result.n_folds,
        wf_result.avg_oos_sharpe,
        wf_result.sharpe_drop,
    )

    # Step 4: 输出
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJ / "data_cache/temp/backtest" / f"alpha_pipeline_v3_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    serializable = {
        "static_equal_weight": metrics_static,
        "evaluation_rolling_ic": {
            "n_windows": eval_result.n_windows,
            "avg_oos_sharpe": eval_result.avg_oos_sharpe,
            "sharpe_std": eval_result.sharpe_std,
            "ic_decay": eval_result.ic_decay,
            "last_window_sharpe": eval_result.last_window_sharpe,
            "stability_score": eval_result.ic_ir,
        },
        "backtesting_rolling_alpha": {
            "n_windows": bt_result.n_windows,
            "avg_oos_sharpe": bt_result.avg_oos_sharpe,
            "avg_oos_return": bt_result.avg_oos_return,
            "sharpe_std": bt_result.sharpe_std,
            "sharpe_decay": bt_result.sharpe_decay,
            "stability_score": bt_result.stability_score,
            "windows": [
                {
                    "window": w.window_id,
                    "train": f"{w.train_start}~{w.train_end}",
                    "test": f"{w.test_start}~{w.test_end}",
                    "oos_sharpe": w.oos_sharpe,
                    "oos_return": w.oos_return,
                    "oos_max_dd": w.oos_max_dd,
                    "n_ls_days": w.long_short_days,
                    "top_factors": list(w.weights.keys())[:5],
                }
                for w in bt_result.window_results
            ],
        },
        "ml_walk_forward": {
            "n_folds": wf_result.n_folds,
            "avg_oos_sharpe": wf_result.avg_oos_sharpe,
            "avg_oos_return": wf_result.avg_oos_return,
            "sharpe_drop": wf_result.sharpe_drop,
            "stability_score": wf_result.stability_score,
            "folds": [
                {
                    "fold": f.fold_id,
                    "train": f"{f.train_start}~{f.train_end}",
                    "test": f"{f.test_start}~{f.test_end}",
                    "is_sharpe": f.is_sharpe,
                    "oos_sharpe": f.oos_sharpe,
                    "oos_return": f.oos_return,
                    "oos_max_dd": f.oos_max_dd,
                    "ic_mean": f.ic_mean,
                    "selected_factors": f.selected_factors,
                }
                for f in wf_result.folds
            ],
        },
        "meta": {
            "start": start,
            "end": end,
            "factors": len(valid_names),
            "cost": COST,
            "train_window": args.train_window,
            "test_window": args.test_window,
            "n_splits": args.n_splits,
            "elapsed": round(time.time() - t0, 1),
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False, default=str)
    )

    # report.md
    lines = [
        "# Alpha Pipeline v3 — 修复前视偏差 + 滚动验证",
        "",
        f"**日期**: {start} → {end}",
        f"**因子**: {len(valid_names)}/{len(ALL_FACTORS)} 可用 (5 家族)",
        f"**交易成本**: {COST * 100:.1f}%/边",
        f"**滚动窗口**: train={args.train_window}d / test={args.test_window}d / splits={args.n_splits}",
        f"**耗时**: {time.time() - t0:.1f}s",
        "",
        "## 修复说明",
        "",
        "| 修复点 | 旧 | 新 |",
        "|---|---|---|",
        "| 前视偏差 | T 日因子 + T 日收益 | T 日因子 + **T+1 收益** |",
        "| safe_fill | rank only（死代码） | rank + z-score 标准化 |",
        "| 夏普公式 | 累计复利 - rf | 日收益 mean × 252 |",
        "| 滚动测试 | 无 | 3 模块分别跑 |",
        "",
        "## 1. 静态等权（基准，无前视）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
    ]
    for k, fmt in [
        ("mean_ic", "{:.4f}"),
        ("ir", "{:.2f}"),
        ("ic_positive", "{:.1%}"),
        ("ls_annual", "{:.2%}"),
        ("ls_vol", "{:.2%}"),
        ("ls_sharpe", "{:.2f}"),
        ("ls_max_dd", "{:.2%}"),
        ("ls_calmar", "{:.2f}"),
        ("n_dates_ls", "{:.0f}"),
    ]:
        v = metrics_static.get(k)
        lines.append(f"| {k} | {fmt.format(v) if v is not None else '—'} |")

    # 1. evaluation
    lines += [
        "",
        "## 2. evaluation: 滚动 IC 测试",
        "",
        f"- 窗口数: **{eval_result.n_windows}**",
        f"- 平均 OOS 夏普: **{eval_result.avg_oos_sharpe:.2f}**",
        f"- 夏普标准差: {eval_result.sharpe_std:.2f}",
        f"- IC IR (跨窗口): {eval_result.ic_ir:.2f}",
        f"- IC 衰减 (末-首): {eval_result.ic_decay:+.2f}",
        f"- 末窗口夏普: {eval_result.last_window_sharpe:.2f}",
    ]

    # 2. backtesting
    lines += [
        "",
        "## 3. backtesting: 滚动 Alpha 回测",
        "",
        f"- 窗口数: **{bt_result.n_windows}**",
        f"- 平均 OOS 夏普: **{bt_result.avg_oos_sharpe:.2f}**",
        f"- 平均 OOS 年化: {bt_result.avg_oos_return:.2%}",
        f"- 夏普标准差: {bt_result.sharpe_std:.2f}",
        f"- 夏普衰减 (末-首): {bt_result.sharpe_decay:+.2f}",
        f"- 稳定性 (mean/std): {bt_result.stability_score:.2f}",
        "",
        "| 窗口 | 训练期 | 测试期 | OOS 夏普 | OOS 年化 | 最大回撤 | Top 因子 |",
        "|---|---|---|---|---|---|---|",
    ]
    for w in bt_result.window_results[:10]:
        top_fac = ", ".join(list(w.weights.keys())[:3])
        lines.append(
            f"| {w.window_id} | {w.train_start}~{w.train_end} | "
            f"{w.test_start}~{w.test_end} | {w.oos_sharpe:.2f} | "
            f"{w.oos_return:.2%} | {w.oos_max_dd:.2%} | {top_fac} |"
        )

    # 3. ml walk-forward
    lines += [
        "",
        "## 4. ml: Walk-Forward 多因子验证",
        "",
        f"- Fold 数: **{wf_result.n_folds}**",
        f"- 平均 OOS 夏普: **{wf_result.avg_oos_sharpe:.2f}**",
        f"- 平均 OOS 年化: {wf_result.avg_oos_return:.2%}",
        f"- 夏普标准差: {wf_result.oos_sharpe_std:.2f}",
        f"- Sharpe Drop (IS-OOS): {wf_result.sharpe_drop:.2f}",
        f"- 稳定性 (mean/std): {wf_result.stability_score:.2f}",
        "",
        "| Fold | 训练期 | 测试期 | IS 夏普 | OOS 夏普 | OOS 年化 | 最大回撤 | IC 均值 | 选中因子 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in wf_result.folds:
        sel = ", ".join(f.selected_factors[:3])
        lines.append(
            f"| {f.fold_id} | {f.train_start}~{f.train_end} | "
            f"{f.test_start}~{f.test_end} | {f.is_sharpe:.2f} | "
            f"{f.oos_sharpe:.2f} | {f.oos_return:.2%} | {f.oos_max_dd:.2%} | "
            f"{f.ic_mean:.4f} | {sel} |"
        )

    # 结论
    lines += [
        "",
        "## 结论",
        "",
        "**关键观察**:",
        f"- 修复前视偏差后，静态等权夏普从 9.02 → **{metrics_static.get('ls_sharpe', 0):.2f}**",
        f"- 滚动 IC 测试平均夏普: {eval_result.avg_oos_sharpe:.2f} (跨窗口 std {eval_result.sharpe_std:.2f})",
        f"- 滚动 Alpha 回测平均夏普: {bt_result.avg_oos_sharpe:.2f} (stability {bt_result.stability_score:.2f})",
        f"- Walk-Forward 平均 OOS 夏普: {wf_result.avg_oos_sharpe:.2f} (sharpe drop {wf_result.sharpe_drop:+.2f})",
        "",
        "**判断**:",
    ]
    if wf_result.sharpe_drop > 1.5:
        lines.append("- IS vs OOS 差距过大，可能过拟合")
    elif wf_result.avg_oos_sharpe > 1.0 and wf_result.stability_score > 0.5:
        lines.append("- OOS 夏普稳定且 >1，因子组合表现可信")
    elif wf_result.avg_oos_sharpe < 0.3:
        lines.append("- OOS 夏普 <0.3，alpha 信号弱")
    else:
        lines.append("- OOS 夏普通用，需要进一步优化")

    if abs(bt_result.sharpe_decay) > 1.0:
        lines.append(
            f"- 夏普衰减 {bt_result.sharpe_decay:+.2f}，**因子有时效性**（末期失效或转弱）"
        )

    lines += [
        "",
        "---",
        f"*生成时间: {datetime.now().isoformat()}*",
    ]

    (out_dir / "report.md").write_text("\n".join(lines))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cmd": "alpha_pipeline_v3.py",
                "args": {
                    "start": start,
                    "end": end,
                    "train_window": args.train_window,
                    "test_window": args.test_window,
                    "n_splits": args.n_splits,
                },
                "ts": datetime.now().isoformat(),
                "exit": 0,
            },
            indent=2,
        )
    )

    logger.info("结果目录: %s", out_dir)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
