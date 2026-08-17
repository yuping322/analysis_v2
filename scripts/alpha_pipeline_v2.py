"""Alpha Pipeline v2 — 五类稳健因子 + 动态权重 + Regime 风控

三层对比：静态等权 / 滚动 IC 动态权重 / 动态权重 + Regime 仓位门控
日期范围 2 年，扣交易成本。

用法：
  uv run python3 scripts/alpha_pipeline_v2.py [--start 2024-06-01] [--end 2026-06-30]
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
logger = logging.getLogger("alpha_pipeline")

# ── 参数 ─────────────────────────────────────────────────────────
START = "2024-06-01"
END = "2026-06-30"
COST = 0.001  # 0.1% 单边
REGIME_POS = {
    "cluster_upside": 1.0,
    "rotation_speculative": 0.5,
    "risk_off_defensive": 0.6,
    "calm": 0.8,
}

# 五类因子（已确认存在于 factors/ 或 market_data 中）
# 五类因子 — 覆盖度分三层
# 核心层 (>=4000 股票): 可跑动态权重
CORE_FACTORS = [
    "liquidity_amihud",
    "defense_price_stability",  # 低波
    "dim_quality",
    "defense_quality_raw",  # 质量
    "pb_ratio",
    "pe_ratio",
    "dv_ratio",  # 价值
    "flow_net_mom_20",  # 反转
]
# 财务层 (2000+ 股票)
FINANCIAL_FACTORS = ["f_score", "roa1", "yoy_roe", "ps_ratio", "pcf_ratio"]
# 稀缀层 (<2000 股票)
SPARSE_FACTORS = ["factor_momentum", "beta"]

ALL_FACTORS = sorted(CORE_FACTORS + FINANCIAL_FACTORS + SPARSE_FACTORS)

FACTOR_FAMILIES = {
    "低波": ["liquidity_amihud", "defense_price_stability"],
    "质量": ["dim_quality", "defense_quality_raw", "f_score", "roa1", "yoy_roe"],
    "价值": ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"],
    "动量": ["factor_momentum", "beta"],
    "反转": ["flow_net_mom_20"],
}


def read_factor_cache(dt: str, cols: list[str]) -> pd.DataFrame:
    """从 FactorCache 的按天 parquet 目录读取一天的因子"""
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

    # 策略 A 文件: factors_strategy_a.parquet (liquidity_amihud, dim_quality, defense_*, flow_net_mom_20)
    # 策略 A_novel: (momentum-like)
    # financial: (f_score, roa1, yoy_roe, beta, altman_z)
    # additional parquets may also have needed columns

    if not parts:
        return pd.DataFrame()
    # 标准化日期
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
    """从 stock_valuation 日数据读取估值因子"""
    d = PROJ / f"data_cache/market_data/daily/stock_valuation/date={dt}"
    if not d.is_dir():
        return pd.DataFrame()
    fps = list(d.glob("*.parquet"))
    if not fps:
        return pd.DataFrame()
    df = pd.read_parquet(
        fps[0],
        columns=[
            "symbol",
            "date",
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "dv_ratio",
        ],
    )
    df["symbol"] = df["symbol"].astype(str).str.lower()
    df["date"] = pd.to_datetime(df["date"])
    # 处理无穷大和极端值
    for c in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    return df


def read_returns(dt: str) -> pd.DataFrame:
    """读取一天的收益率"""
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
    """获取交易日列表"""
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
    """加载全部因子、估值、收益率"""
    dates = get_scheduled_dates(start, end)
    logger.info("交易日数: %d", len(dates))

    factor_records = []
    valuation_records = []
    return_records = []

    for i, dt in enumerate(dates):
        if i % 60 == 0:
            logger.info("  加载进度: %d/%d", i, len(dates))

        # 因子缓存中的列（排除估值因子）
        cache_cols = [
            c
            for c in ALL_FACTORS
            if c not in ("pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio")
        ]
        if cache_cols:
            fdf = read_factor_cache(dt, cache_cols)
            if not fdf.empty:
                factor_records.append(fdf)

        # 估值
        vdf = read_valuation(dt)
        if not vdf.empty:
            valuation_records.append(vdf)

        # 收益
        rdf = read_returns(dt)
        if not rdf.empty:
            rdf["date"] = pd.to_datetime(dt)
            return_records.append(rdf)

    logger.info("合并数据...")

    # 合并因子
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

    # 合并因子+估值
    if not factor_all.empty and not val_all.empty:
        factor_all["date"] = pd.to_datetime(factor_all["date"])
        merged = factor_all.merge(val_all, on=["date", "symbol"], how="outer")
    elif not val_all.empty:
        merged = val_all
    elif not factor_all.empty:
        merged = factor_all
    else:
        logger.error("无数据！")
        msg = "No data loaded"
        raise RuntimeError(msg)

    # 构建面板
    logger.info("构建面板...")
    panels = {}
    cols = [c for c in merged.columns if c not in ("date", "symbol")]
    for col in cols:
        try:
            panel = merged.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
            # 前向填充（最多 5 天）
            panel = panel.ffill(axis=0, limit=5)
            panels[col] = panel
        except Exception:
            continue
    logger.info("面板数: %d", len(panels))

    # 收益率面板
    ret_panel = ret_all.pivot_table(
        index="date", columns="symbol", values="change_pct", aggfunc="first"
    )
    ret_panel = ret_panel.apply(pd.to_numeric, errors="coerce").sort_index()
    logger.info(
        "收益率面板: %d dates × %d symbols", len(ret_panel), len(ret_panel.columns)
    )

    return panels, ret_panel


def load_regime_state(start: str, end: str) -> pd.DataFrame | None:
    """加载并分类市场状态"""
    paths = [
        PROJ / "data_cache/temp/evaluation/market_analysis/state_panel.parquet",
        PROJ / "data_cache/temp/research/market_state/state_panel.parquet",
    ]
    for path in paths:
        if path.exists():
            panel = pd.read_parquet(path)
            panel = panel[
                panel["date"].between(pd.to_datetime(start), pd.to_datetime(end))
            ]
            if panel.empty:
                continue
            from analysis_v2.evaluation.statistics.regime.market_state import (
                StateConfig,
                classify_market_state,
            )

            cfg = StateConfig(min_state_days=5)
            return classify_market_state(panel, cfg)
    logger.warning("No state_panel — regime gating disabled")
    return None


def safe_fill(df: pd.DataFrame) -> pd.DataFrame:
    """横截面 rank 标准化"""
    df = df.rank(axis=1, pct=True)
    df = df.clip(lower=0.01, upper=0.99)
    return (df - df.mean(axis=1)) / df.std(axis=1).replace(0, np.nan)


def combine_equal(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """静态等权"""
    from collections import Counter

    valid = [safe_fill(v) for v in panels.values() if v is not None and not v.empty]
    if not valid:
        return pd.DataFrame()

    n_factor = len(valid)
    all_dates = sorted(set.union(*[set(v.index) for v in valid]))
    col_counts = Counter()
    for v in valid:
        col_counts.update(v.columns)
    wide_cols = [
        c for c, cnt in col_counts.most_common() if cnt >= max(2, int(n_factor * 0.4))
    ]
    if not wide_cols:
        wide_cols = [c for c, cnt in col_counts.most_common(100)]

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


def combine_dynamic(
    panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """动态权重：rolling IC 权重加权。简化版。"""
    from analysis_v2.core.ic_core import cross_sectional_ic as cs_ic

    if names is None:
        names = [
            k
            for k in CORE_FACTORS
            if k in panels and panels[k] is not None and not panels[k].empty
        ]
    if len(names) < 2:
        return combine_equal(panels)

    # Per-factor IC
    ics = {}
    for name in names:
        p = safe_fill(panels[name])
        ic = cs_ic(p, returns, min_stocks=30)
        ics[name] = ic.dropna()

    ic_df = pd.DataFrame(ics)
    if ic_df.empty or len(ic_df) < 30:
        return combine_equal(panels)

    window = min(60, max(20, int(len(ic_df) * 0.3)))
    weights = ic_df.rolling(window=window, min_periods=20).mean().dropna()
    if weights.empty or len(weights) < 10:
        return combine_equal(panels)

    # Softmax
    arr = weights.values - weights.values.mean(axis=1, keepdims=True)
    arr = np.exp(arr)
    arr = arr / arr.sum(axis=1, keepdims=True)
    weights_norm = pd.DataFrame(arr, index=weights.index, columns=weights.columns)

    # Weighted sum
    all_syms = sorted(set.union(*[set(panels[n].columns) for n in names]))
    combined = pd.DataFrame(0.0, index=weights_norm.index, columns=all_syms)
    coverage = pd.DataFrame(0, index=weights_norm.index, columns=all_syms)

    for name in names:
        w = weights_norm[name]
        p = safe_fill(panels[name]).reindex(
            index=combined.index, columns=combined.columns
        )
        combined += w.values[:, None] * p.fillna(0).values
        coverage += (~p.isna()).astype(int)

    combined = combined.where(coverage > 0, np.nan)
    logger.info(
        "  动态权重(%d因子, w=%d): %d d x %d s",
        len(names),
        window,
        len(combined),
        combined.notna().any(axis=0).sum(),
    )
    return combined


def compute_regime_gate(
    regime: pd.DataFrame | None, dates: pd.DatetimeIndex
) -> pd.Series:
    if regime is None:
        return pd.Series(1.0, index=dates)
    rm = regime.set_index("date")["state"]
    pos = pd.Series(
        [REGIME_POS.get(rm.get(d, "calm"), 0.8) for d in dates], index=dates
    )
    logger.info("Regime 平均仓位: %.1f%%", pos.mean() * 100)
    return pos


def cross_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, min_stocks: int = 30
) -> pd.Series:
    """截面 IC 序列"""
    common_dates = factor.index.intersection(returns.index)
    ics = {}
    for d in common_dates:
        f = factor.loc[d].dropna()
        r = returns.loc[d].dropna()
        both = f.index.intersection(r.index)
        if len(both) < min_stocks:
            continue
        ics[d] = f.loc[both].rank().corr(r.loc[both].rank()) or np.nan
    return pd.Series(ics, name="ic").dropna()


def long_short(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.2,
    cost: float = COST,
) -> pd.Series:
    """多空收益（扣成本）"""
    common_dates = factor.index.intersection(returns.index)
    ls = {}
    prev_long = prev_short = None
    for d in common_dates:
        f = factor.loc[d].dropna()
        r = returns.loc[d].dropna()
        both = f.index.intersection(r.index)
        if len(both) < 100:
            continue
        fc, rc = f.loc[both], r.loc[both]
        n = max(1, int(len(fc) * top_pct))
        top = set(fc.nlargest(n).index)
        bottom = set(fc.nsmallest(n).index)
        net = rc.loc[list(top)].mean() - rc.loc[list(bottom)].mean()
        if prev_long is not None and cost > 0:
            net -= cost * (1 - len(top & prev_long) / max(len(top), 1))
            net -= cost * (1 - len(bottom & prev_short) / max(len(bottom), 1))
        ls[d] = net
        prev_long, prev_short = top, bottom
    return pd.Series(ls, name="ls_ret").dropna()


def compute_metrics(ic: pd.Series, ls_ret: pd.Series, label: str) -> dict:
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
        tot = float(ls_ret.sum())
        n = max(len(ls_ret), 1)
        ann = (1 + tot) ** (252 / n) - 1
        vol = float(ls_ret.std() * np.sqrt(252))
        dd = float((ls_ret.cumsum().cummax() - ls_ret.cumsum()).max())
        rf = 0.03
        m.update(
            n_dates_ls=n,
            ls_total=tot,
            ls_annual=ann,
            ls_vol=vol,
            ls_sharpe=(ann - rf) / vol if vol > 0 else 0,
            ls_max_dd=dd,
            ls_calmar=ann / dd if dd > 0 else 0,
        )
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    args = parser.parse_args()

    start, end = args.start, args.end
    t0 = time.time()

    logger.info("=" * 60)
    logger.info("Alpha Pipeline v2    %s → %s", start, end)
    logger.info("因子: %d (5 家族)", len(ALL_FACTORS))
    logger.info("成本: %.1f bps/边", COST * 10000)
    logger.info("=" * 60)

    # Step 1: 加载
    panels, returns = load_all(start, end)
    valid_names = [k for k in ALL_FACTORS if k in panels]
    logger.info("可用因子: %d/%d", len(valid_names), len(ALL_FACTORS))
    valid_panels = {k: panels[k] for k in valid_names}

    # Step 2: Regime
    regime = load_regime_state(start, end)

    # Step 3: 三档组合
    logger.info("构建组合...")
    eq = combine_equal(valid_panels)
    dy = combine_dynamic(valid_panels, returns)
    pos = (
        compute_regime_gate(regime, dy.index)
        if regime is not None
        else pd.Series(1.0, index=dy.index)
    )
    dy_reg = dy.multiply(pos, axis=0)

    # Step 4: 评估
    logger.info("评估...")
    configs = [("A-静态等权", eq), ("B-动态权重", dy), ("C-动态+Regime", dy_reg)]
    results = {}
    for label, pf in configs:
        common = pf.index.intersection(returns.index)
        if len(common) < 20:
            continue
        ic = cross_ic(pf.loc[common], returns.loc[common])
        ls = long_short(pf.loc[common], returns.loc[common])
        results[label] = compute_metrics(ic, ls, label)
        logger.info(
            "  %s: IC=%.4f  Sharpe=%.2f  n=%d",
            label,
            results[label].get("mean_ic", 0),
            results[label].get("ls_sharpe", 0),
            len(common),
        )

    # Step 5: 输出
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJ / "data_cache/temp/backtest" / f"alpha_pipeline_v2_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    ser = {
        k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float))}
        for k, v in results.items()
    }
    ser["meta"] = {
        "start": start,
        "end": end,
        "factors": len(valid_names),
        "cost": COST,
        "elapsed": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(ser, indent=2, ensure_ascii=False))

    # 单因子 IC 分析
    from analysis_v2.core.ic_core import cross_sectional_ic as _cs_ic

    single_ics = {}
    for name in valid_names:
        ic = _cs_ic(safe_fill(panels[name]), returns, min_stocks=30).dropna()
        single_ics[name] = (
            {
                "mean_ic": float(ic.mean()),
                "n_dates": len(ic),
                "ir": float(ic.mean() / ic.std()) if ic.std() > 0 else 0,
            }
            if len(ic) > 5
            else {}
        )

    # report.md
    lines = [
        "# Alpha Pipeline v2 — 三档对比报告",
        "",
        f"**日期**: {start} → {end}",
        f"**因子**: {len(valid_names)}/{len(ALL_FACTORS)} 可用 (5 家族)",
        f"**交易成本**: {COST * 100:.1f}%/边",
        f"**耗时**: {time.time() - t0:.1f}s",
        "",
        "## 因子可用性",
        "",
        "| 家族 | 因子 | IC 均值 |",
        "|---|---|---|",
    ]
    for fam, members in FACTOR_FAMILIES.items():
        for m in members:
            ok = "✅" if m in valid_names else "❌"
            ic_info = single_ics.get(m, {})
            ic_val = ic_info.get("mean_ic", None)
            ic_str = f"{ic_val:.4f}" if ic_val is not None else "N/A"
            lines.append(f"| {fam} | {ok} `{m}` | {ic_str} |")
    lines += [
        "",
        "## 三档对比",
        "",
        "| 指标 | 静态等权 (A) | 动态权重 (B) | 动态+Regime (C) |",
        "|---|---|---|---|",
    ]

    row_spec = [
        ("IC 均值", "mean_ic", "{:.4f}"),
        ("IC IR", "ir", "{:.2f}"),
        ("IC 正值率", "ic_positive", "{:.1%}"),
        ("多空年化", "ls_annual", "{:.2%}"),
        ("多空波动", "ls_vol", "{:.2%}"),
        ("夏普比", "ls_sharpe", "{:.2f}"),
        ("最大回撤", "ls_max_dd", "{:.2%}"),
        ("Calmar", "ls_calmar", "{:.2f}"),
        ("IC 天数", "n_dates_ic", "{:.0f}"),
        ("LS 天数", "n_dates_ls", "{:.0f}"),
    ]
    for name, key, fmt in row_spec:
        row = [name]
        for label in ["A-静态等权", "B-动态权重", "C-动态+Regime"]:
            m = results.get(label, {})
            v = m.get(key)
            row.append(fmt.format(v) if v is not None else "—")
        lines.append("| " + " | ".join(row) + " |")

    # 最佳
    best = max(results, key=lambda k: results[k].get("ls_sharpe", -999))
    lines += [
        "",
        "## 结论",
        "",
        f"**最佳**: {best}",
        "",
        f"- IC: {results[best].get('mean_ic', 0):.4f} (IR {results[best].get('ir', 0):.2f})",
        f"- 多空年化: {results[best].get('ls_annual', 0):.2%}",
        f"- 夏普: {results[best].get('ls_sharpe', 0):.2f}",
        f"- 最大回撤: {results[best].get('ls_max_dd', 0):.2%}",
        "",
        "---",
        f"*生成时间: {datetime.now().isoformat()}*",
    ]

    (out_dir / "report.md").write_text("\n".join(lines))
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cmd": "alpha_pipeline_v2.py",
                "args": {"start": start, "end": end},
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
