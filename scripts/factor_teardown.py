"""单因子拆解 — 在 2025 + 2026H1 两段分别评估每个候选因子。

按以下维度评分：
  - IC 均值 + IR
  - 跨期稳定性（2025 vs 2026H1 的 IC 一致性）
  - 单因子 long-short 夏普（无前视偏差）
  - 衰减：早期窗口 vs 末期窗口 IC 差

输出：data_cache/temp/research/factor_teardown_<ts>/{result.json, report.md}
"""

from __future__ import annotations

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

PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("factor_teardown")

ALL_FACTORS = [
    "liquidity_amihud",
    "defense_price_stability",
    "dim_quality",
    "defense_quality_raw",
    "f_score",
    "roa1",
    "yoy_roe",
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    "dv_ratio",
    "factor_momentum",
    "beta",
    "flow_net_mom_20",
]

FACTOR_FAMILIES = {
    "低波": ["liquidity_amihud", "defense_price_stability"],
    "质量": ["dim_quality", "defense_quality_raw", "f_score", "roa1", "yoy_roe"],
    "价值": ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio"],
    "动量": ["factor_momentum", "beta"],
    "反转": ["flow_net_mom_20"],
}

PERIODS = [
    ("2025_full", "2025-01-01", "2025-12-31"),
    ("2026_h1", "2026-01-01", "2026-07-03"),
]


def read_factor_cache(dt: str, cols: list[str]) -> pd.DataFrame:
    d = PROJ / "data_cache/factors" / dt[:4] / dt
    if not d.is_dir():
        return pd.DataFrame()
    parts = []
    for fp in sorted(d.glob("factors_*.parquet")):
        try:
            schema_cols = set(pd.read_parquet(fp).iloc[:0].columns)
        except Exception:
            continue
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
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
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
    base = PROJ / "data_cache/factors"
    if not base.is_dir():
        return dates
    for year_dir in sorted(base.iterdir()):
        if not year_dir.is_dir():
            continue
        for d in sorted(year_dir.iterdir()):
            if not d.is_dir():
                continue
            dt_str = d.name
            if start <= dt_str <= end:
                dates.append(dt_str)
    return dates


def load_period(start: str, end: str):
    dates = get_scheduled_dates(start, end)
    factor_records, val_records, ret_records = [], [], []
    cache_cols = [
        c
        for c in ALL_FACTORS
        if c not in ("pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "dv_ratio")
    ]
    for dt in dates:
        fdf = read_factor_cache(dt, cache_cols)
        if not fdf.empty:
            factor_records.append(fdf)
        vdf = read_valuation(dt)
        if not vdf.empty:
            val_records.append(vdf)
        rdf = read_returns(dt)
        if not rdf.empty:
            rdf["date"] = pd.to_datetime(dt)
            ret_records.append(rdf)

    factor_all = (
        pd.concat(factor_records, ignore_index=True)
        if factor_records
        else pd.DataFrame()
    )
    val_all = (
        pd.concat(val_records, ignore_index=True) if val_records else pd.DataFrame()
    )
    if not factor_all.empty and not val_all.empty:
        factor_all["date"] = pd.to_datetime(factor_all["date"])
        merged = factor_all.merge(val_all, on=["date", "symbol"], how="outer")
    elif not val_all.empty:
        merged = val_all
    elif not factor_all.empty:
        merged = factor_all
    else:
        return {}, pd.DataFrame()

    panels = {}
    for col in [c for c in merged.columns if c not in ("date", "symbol")]:
        try:
            p = merged.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            p = p.apply(pd.to_numeric, errors="coerce").sort_index().ffill(limit=5)
            panels[col] = p
        except Exception:
            continue

    ret = pd.concat(ret_records, ignore_index=True)
    ret_panel = ret.pivot_table(
        index="date", columns="symbol", values="change_pct", aggfunc="first"
    )
    ret_panel = ret_panel.apply(pd.to_numeric, errors="coerce").sort_index()
    return panels, ret_panel


def standardize(panel: pd.DataFrame) -> pd.DataFrame:
    idx, cols = panel.index, panel.columns
    arr = panel.rank(axis=1, pct=True).clip(lower=0.01, upper=0.99)
    a = arr.values
    rm = arr.mean(axis=1).values[:, None]
    rs = arr.std(axis=1).replace(0, np.nan).values[:, None]
    return pd.DataFrame((a - rm) / rs, index=idx, columns=cols)


def cross_ic_no_lookahead(
    factor: pd.DataFrame, returns: pd.DataFrame, min_stocks: int = 30
) -> pd.Series:
    common = factor.index.intersection(returns.index).sort_values()
    ics = {}
    for i in range(len(common) - 1):
        t, t1 = common[i], common[i + 1]
        f = factor.loc[t].dropna()
        r = returns.loc[t1].dropna()
        both = f.index.intersection(r.index)
        if len(both) < min_stocks:
            continue
        ics[t1] = f.loc[both].rank().corr(r.loc[both].rank()) or np.nan
    return pd.Series(ics).dropna()


def long_short_no_lookahead(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.2,
    cost: float = 0.001,
) -> pd.Series:
    common = factor.index.intersection(returns.index).sort_values()
    ls = {}
    prev_long = prev_short = None
    for i in range(len(common) - 1):
        t, t1 = common[i], common[i + 1]
        f = factor.loc[t].dropna()
        r = returns.loc[t1].dropna()
        both = f.index.intersection(r.index)
        if len(both) < 100:
            continue
        fc, rc = f.loc[both], r.loc[both]
        n = max(1, int(len(fc) * top_pct))
        top, bottom = set(fc.nlargest(n).index), set(fc.nsmallest(n).index)
        net = float(rc.loc[list(top)].mean() - rc.loc[list(bottom)].mean())
        if prev_long is not None and cost > 0:
            net -= cost * (1 - len(top & prev_long) / max(len(top), 1))
            net -= cost * (1 - len(bottom & prev_short) / max(len(bottom), 1))
        ls[t1] = net
        prev_long, prev_short = top, bottom
    return pd.Series(ls).dropna()


def rolling_ic_series(
    factor: pd.DataFrame, returns: pd.DataFrame, window: int = 60
) -> pd.Series:
    """每 mode 内部滚动 IC，看时间衰减"""
    full_ic = cross_ic_no_lookahead(factor, returns, min_stocks=30)
    if len(full_ic) < 5:
        return pd.Series(dtype=float)
    return (
        full_ic.rolling(window=window, min_periods=max(10, window // 2)).mean().dropna()
    )


def metrics(ic: pd.Series, ls: pd.Series) -> dict:
    m = {}
    if len(ic) > 5:
        m["mean_ic"] = float(ic.mean())
        m["ic_std"] = float(ic.std())
        m["ic_ir"] = float(ic.mean() / ic.std()) if ic.std() > 0 else 0
        m["ic_pos_rate"] = float((ic > 0).mean())
        m["n_ic_days"] = len(ic)
    if len(ls) > 5:
        mean_d, std_d = float(ls.mean()), float(ls.std())
        ann = mean_d * 252
        vol = std_d * np.sqrt(252)
        cum = ls.cumsum()
        dd = float((np.maximum.accumulate(cum.values) - cum.values).max())
        m["ls_annual"] = ann
        m["ls_vol"] = vol
        m["ls_sharpe"] = (ann - 0.03) / vol if vol > 0 else 0
        m["ls_max_dd"] = dd
        m["ls_calmar"] = ann / dd if dd > 0 else 0
        m["n_ls_days"] = len(ls)
    return m


def main():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("单因子拆解 — %d 因子 × %d 期", len(ALL_FACTORS), len(PERIODS))
    logger.info("=" * 60)

    results: dict[str, dict] = {}
    for name in ALL_FACTORS:
        results[name] = {
            "family": next((f for f, ms in FACTOR_FAMILIES.items() if name in ms), "?")
        }

    for pid, start, end in PERIODS:
        logger.info("加载 %s: %s → %s", pid, start, end)
        panels, returns = load_period(start, end)
        if not panels:
            continue

        for name in ALL_FACTORS:
            if name not in panels or panels[name] is None or panels[name].empty:
                results[name].setdefault(pid, {})
                continue
            panel = standardize(panels[name])
            ic = cross_ic_no_lookahead(panel, returns, min_stocks=30)
            ls = long_short_no_lookahead(panel, returns, top_pct=0.2, cost=0.001)
            rwindow_ic = rolling_ic_series(panel, returns, window=60)
            m = metrics(ic, ls)

            # 衰减：早期窗口均值 vs 末期窗口均值
            n = len(ic)
            quarter1 = ic.iloc[: n // 4].mean() if n >= 12 else np.nan
            quarter4 = ic.iloc[-n // 4 :].mean() if n >= 12 else np.nan
            m["ic_q1"] = (
                float(quarter1)
                if quarter1 is not None and not np.isnan(quarter1)
                else None
            )
            m["ic_q4"] = (
                float(quarter4)
                if quarter4 is not None and not np.isnan(quarter4)
                else None
            )
            m["ic_decay"] = (
                m["ic_q4"] - m["ic_q1"]
                if m["ic_q1"] is not None and m["ic_q4"] is not None
                else None
            )

            results[name][pid] = m

    # ── 评分 ──────────────────────────────────────────────────
    # 一个因子"值得沉淀"的判定：
    # 1) 两段 平均 IC 同号且都 > 0.005
    # 2) 至少一段 Sharpe > 0.5
    # 3) 衰减不过快（|decay| < IC 均值 50%）
    # 4) IC 正值率两段都 > 50%

    for name, info in results.items():
        m1 = info.get("2025_full", {})
        m2 = info.get("2026_h1", {})

        if not m1 or not m2:
            info["verdict"] = "数据不全"
            info["score"] = -1
            continue

        ic1 = m1.get("mean_ic", 0) or 0
        ic2 = m2.get("mean_ic", 0) or 0
        sh1 = m1.get("ls_sharpe", 0) or 0
        sh2 = m2.get("ls_sharpe", 0) or 0
        pos1 = m1.get("ic_pos_rate", 0.5) or 0.5
        pos2 = m2.get("ic_pos_rate", 0.5) or 0.5
        decay1 = m1.get("ic_decay") or 0
        decay2 = m2.get("ic_decay") or 0

        score = 0
        verdict = []

        if ic1 > 0.005 and ic2 > 0.005:
            score += 2
            verdict.append("✅ 两段 IC 同正且 >5bps")
        elif ic1 > 0.005 or ic2 > 0.005:
            score += 1
            verdict.append("⚠️ 单段 IC 显著")
        else:
            verdict.append("❌ 两段 IC 弱")

        avg_sh = (sh1 + sh2) / 2
        if avg_sh > 0.8:
            score += 2
            verdict.append(f"✅ 平均夏普 {avg_sh:.2f}")
        elif avg_sh > 0.3:
            score += 1
            verdict.append(f"⚠️ 平均夏普 {avg_sh:.2f}")
        else:
            verdict.append(f"❌ 平均夏普 {avg_sh:.2f}")

        if pos1 > 0.5 and pos2 > 0.5:
            score += 1
            verdict.append("✅ 两段正值率 >50%")

        avg_decay = (abs(decay1) + abs(decay2)) / 2
        avg_ic = (abs(ic1) + abs(ic2)) / 2
        if avg_ic > 0 and avg_decay / avg_ic < 0.5:
            score += 1
            verdict.append("✅ 衰减可控")
        else:
            verdict.append("⚠️ 衰减大")

        # 跨期一致性
        if ic1 > 0 and ic2 > 0 and abs(ic1 - ic2) < 0.02:
            score += 1
            verdict.append("✅ 两期方向一致")
        else:
            verdict.append("⚠️ 两期方向不一致")

        if score >= 5:
            info["verdict"] = "沉淀"
        elif score >= 3:
            info["verdict"] = "观察"
        else:
            info["verdict"] = "剔除"
        info["score"] = score
        info["verdict_details"] = verdict

    # ── 输出 ──────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJ / "data_cache/temp/research" / f"factor_teardown_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    (out_dir / "result.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str)
    )

    # report.md
    lines = [
        "# 单因子拆解 — 沉淀判定",
        "",
        "**评估期**: 2025 全年 + 2026 H1",
        f"**因子数**: {len(ALL_FACTORS)}",
        "**评分维度**: IC 显著性 / 平均夏普 / 正值率 / 衰减 / 跨期一致性",
        f"**耗时**: {time.time() - t0:.1f}s",
        "",
        "## 评分判定标准",
        "",
        "| 维度 | 得分 |",
        "|---|---|",
        "| 两段 IC 都 >5bps | +2 |",
        "| 单段 IC 显著 | +1 |",
        "| 平均夏普 >0.8 | +2 |",
        "| 平均夏普 0.3-0.8 | +1 |",
        "| 两段正值率都 >50% | +1 |",
        "| 衰减可控（<IC 50%） | +1 |",
        "| 两期方向一致 | +1 |",
        "",
        "**结论阈值**: ≥5 沉淀, 3-4 观察, ≤2 剔除",
        "",
        "## 完整数据表",
        "",
        "| 家族 | 因子 | 25IC | 26IC | 25Sharpe | 26Sharpe | 25衰减 | 26衰减 | 评分 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def _fmt(v, fmt_str="+.4f"):
        return f"{v:{fmt_str}}" if v is not None else "N/A"

    for name in ALL_FACTORS:
        info = results[name]
        m1 = info.get("2025_full", {})
        m2 = info.get("2026_h1", {})
        verdict = info.get("verdict", "—")
        score = info.get("score", -1)
        verdict_mark = {"沉淀": "🟢", "观察": "🟡", "剔除": "🔴", "数据不全": "⚪"}.get(
            verdict, ""
        )
        lines.append(
            f"| {info['family']} | `{name}` | "
            f"{_fmt(m1.get('mean_ic'))} | {_fmt(m2.get('mean_ic'))} | "
            f"{_fmt(m1.get('ls_sharpe'), '+.2f')} | {_fmt(m2.get('ls_sharpe'), '+.2f')} | "
            f"{_fmt(m1.get('ic_decay'))} | {_fmt(m2.get('ic_decay'))} | "
            f"{score} | {verdict_mark} {verdict} |"
        )

    # 沉淀列表
    sediment = [
        (name, info) for name, info in results.items() if info.get("verdict") == "沉淀"
    ]
    observe = [
        (name, info) for name, info in results.items() if info.get("verdict") == "观察"
    ]
    drop = [
        (name, info) for name, info in results.items() if info.get("verdict") == "剔除"
    ]

    lines += [
        "",
        "## 沉淀清单（推荐保留 + 入库）",
        "",
    ]
    if sediment:
        lines += [
            "| 家族 | 因子 | 25IC | 26IC | 25Sharpe | 26Sharpe | 评分细节 |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, info in sediment:
            m1 = info.get("2025_full", {})
            m2 = info.get("2026_h1", {})
            details = "<br>".join(info.get("verdict_details", []))
            lines.append(
                f"| {info['family']} | `{name}` | "
                f"{m1.get('mean_ic', 0):+.4f} | {m2.get('mean_ic', 0):+.4f} | "
                f"{m1.get('ls_sharpe', 0):+.2f} | {m2.get('ls_sharpe', 0):+.2f} | {details} |"
            )
    else:
        lines.append("（无）")

    lines += ["", "## 观察清单（暂缓，待更多数据）", ""]
    if observe:
        lines += ["| 因子 | 25 IC/Sharpe | 26 IC/Sharpe | 评分 |", "|---|---|---|---|"]
        for name, info in observe:
            m1 = info.get("2025_full", {})
            m2 = info.get("2026_h1", {})
            lines.append(
                f"| `{name}` | "
                f"{m1.get('mean_ic', 0):+.4f} / {m1.get('ls_sharpe', 0):+.2f} | "
                f"{m2.get('mean_ic', 0):+.4f} / {m2.get('ls_sharpe', 0):+.2f} | "
                f"{info.get('score', 0)} |"
            )
    else:
        lines.append("（无）")

    lines += ["", "## 剔除清单", ""]
    if drop:
        lines += ["| 因子 | 主因 |", "|---|---|"]
        for name, info in drop:
            bad = [d for d in info.get("verdict_details", []) if d.startswith("❌")]
            lines.append(f"| `{name}` | {bad[0] if bad else '综合评分低'} |")
    else:
        lines.append("（无）")

    # 系统库注册建议
    lines += [
        "",
        "## 系统库入库建议",
        "",
        "`factors/registry.py` 推荐注册以下因子为生产因子（前缀 `prod_`）：",
        "",
        "```python",
    ]
    for name, info in sediment:
        family = info["family"]
        m1 = info.get("2025_full", {})
        m2 = info.get("2026_h1", {})
        ic1 = m1.get("mean_ic", 0)
        ic2 = m2.get("mean_ic", 0)
        lines.append(f"# {name}  (家族={family}, 25IC={ic1:+.4f}, 26IC={ic2:+.4f})")
    if sediment:
        sed_names = [n for n, _ in sediment]
        lines.append("")
        lines.append("FACTOR_REGISTRY = {")
        for name in sed_names:
            lines.append(
                f'    "{name}": FactorMeta(family="{results[name]["family"]}"),'
            )
        lines.append("}")
    lines.append("```")
    lines += ["", "---", f"*生成时间: {datetime.now().isoformat()}*"]

    (out_dir / "report.md").write_text("\n".join(lines))
    logger.info("结果目录: %s", out_dir)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
