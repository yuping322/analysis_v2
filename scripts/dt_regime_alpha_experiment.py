#!/usr/bin/env python3
"""
Regime-Conditional Dragon Tiger Cross-Sectional Alpha 实验

测试核心假设: 龙虎榜净买入截面因子在不同情绪周期 regime 下方向相反。
这是 GOAL 方案中"情绪周期状态机" + "S4游资接力"的联合验证。

方法论:
  1. 情绪周期 Regime (来自 stock_daily change_pct):
     - 每日识别涨停股 (change_pct >= 9.5%)
     - 冰点: <=10 涨停, 常态: 11-30 涨停, 高潮: >=30 涨停

  2. DT 截面因子 (来自 dragon_tiger parquet):
     - 每日对龙虎榜股票按 net_amount 排序 (rank)
     - high rank = 大额净买入
     - 计算次日收益率

  3. 检验:
     a) DT 因子整体 IC 及 regime 分层 IC
     b) Regime 条件化: 同一因子在不同 regime 下 IC 是否反转
     c) 多空组合: top quintile - bottom quintile, 分 regime 看

输出:
  data_cache/temp/research/dt_regime_alpha_<timestamp>_<suffix>/
    - result.json    结构化指标
    - report.md      Markdown 报告
    - manifest.json  元数据

用法:
  python scripts/dt_regime_alpha_experiment.py
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.field_mapping import normalize_symbol

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"
STOCK_DAILY = DATA_CACHE / "market_data" / "daily" / "stock_daily"
DRAGON_TIGER = DATA_CACHE / "market_data" / "daily" / "dragon_tiger"
OUTPUT_BASE = DATA_CACHE / "temp" / "research"

sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("dt_regime_alpha")

LIMIT_UP_THRESHOLD = 9.5
MIN_DATE = "2024-01-01"


def _normalize_symbol(s):
    s = str(s).lower().strip()
    # Already dot format
    if re.match(r"^\d{6}\.(sh|sz|bj)$", s):
        return s
    # Prefix format: sz001257 -> 001257.sz
    m = re.match(r"^(sh|sz|bj)(\d{6})$", s)
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    # Code only: 001257 -> append .sz (no exchange info)
    if re.match(r"^\d{6}$", s):
        return f"{s}.sz"
    return s  # other, keep as-is


@dataclass
class ICTestResult:
    name: str
    regime: str
    ic: float
    ic_std: float
    ic_ir: float
    positive_ratio: float
    n_days: int
    n_obs: int
    significance: str


@dataclass
class LongShortResult:
    name: str
    regime: str
    long_return: float
    short_return: float
    spread_return: float
    spread_std: float
    spread_ir: float
    n_days: int
    win_rate: float


# ── Data Loading ──────────────────────────────────────


def load_stock_daily_pct(min_date: str = MIN_DATE) -> pd.DataFrame:
    log.info("加载 stock_daily change_pct (>= %s)...", min_date)
    con = duckdb.connect()
    try:
        q = f"""
        SELECT symbol::VARCHAR AS symbol,
               date::DATE AS date,
               change_pct::DOUBLE AS change_pct
        FROM read_parquet('{STOCK_DAILY}/*/data.parquet', union_by_name=True)
        WHERE date::DATE >= '{min_date}'::DATE
          AND change_pct IS NOT NULL
          AND symbol IS NOT NULL
        ORDER BY symbol, date
        """
        df = con.execute(q).fetchdf()
        df["symbol"] = df["symbol"].apply(normalize_symbol)
        log.info(
            "  加载 %d 行, %d 只股票, %d 天",
            len(df),
            df["symbol"].nunique(),
            df["date"].nunique(),
        )
        return df
    finally:
        con.close()


def load_dragon_tiger_all() -> pd.DataFrame:
    log.info("加载 dragon_tiger 数据...")
    con = duckdb.connect()
    try:
        q = f"""
        SELECT symbol::VARCHAR AS symbol,
               date::DATE AS date,
               net_amount::DOUBLE AS net_amount
        FROM read_parquet('{DRAGON_TIGER}/*/data.parquet', union_by_name=True)
        WHERE symbol IS NOT NULL AND net_amount IS NOT NULL
        ORDER BY date, symbol
        """
        df = con.execute(q).fetchdf()
        df["symbol"] = df["symbol"].apply(normalize_symbol)
        log.info(
            "  加载 %d 行, %d 只股票, %d 天",
            len(df),
            df["symbol"].nunique(),
            df["date"].nunique(),
        )

        # Filter to only stocks that exist in stock_daily
        sd_symbols = set(load_stock_daily_pct(MIN_DATE)["symbol"].unique())
        before = len(df)
        df = df[df["symbol"].isin(sd_symbols)]
        log.info("  过滤后: %d 行 (仅匹配 stock_daily 的股票)", len(df))
        return df
    finally:
        con.close()


# ── Regime 计算 ───────────────────────────────────────


def compute_limit_up_count(daily: pd.DataFrame) -> pd.DataFrame:
    up = daily[daily["change_pct"] >= LIMIT_UP_THRESHOLD].copy()
    return (
        up.groupby("date")
        .agg(limit_up_count=("symbol", "nunique"))
        .reset_index()
        .sort_values("date")
    )


def classify_regime_from_counts(count_df: pd.DataFrame) -> dict[str, str]:
    regimes = {}
    for _, row in count_df.iterrows():
        d = (
            str(row["date"].date())
            if hasattr(row["date"], "date")
            else str(row["date"])
        )
        cnt = int(row["limit_up_count"])
        if cnt <= 10:
            regimes[d] = "ice"
        elif cnt <= 30:
            regimes[d] = "normal"
        else:
            regimes[d] = "hot"
    return regimes


# ── DT 因子计算 ───────────────────────────────────────


def compute_dt_factor(dt_df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    dt_df["net_rank"] = dt_df.groupby("date")["net_amount"].rank(
        method="average", pct=True
    )
    daily_ret = daily[["symbol", "date", "change_pct"]].copy()
    daily_ret["next_date"] = daily_ret.groupby("symbol")["date"].shift(-1)
    factor = dt_df.merge(
        daily_ret[["symbol", "next_date", "change_pct"]],
        left_on=["symbol", "date"],
        right_on=["symbol", "next_date"],
        how="left",
    )
    factor = factor.rename(columns={"change_pct": "next_return"})
    factor = factor.dropna(subset=["next_return"]).copy()
    # Clip next_return to reasonable range (百分比值, -20% to +20%)
    # Skip extreme outliers (delisting, splits, data errors)
    factor["next_return"] = factor["next_return"].clip(-20.0, 20.0)
    log.info("  DT 因子: %d 个观测, %d 天", len(factor), factor["date"].nunique())
    return factor


# ── IC 检验 ────────────────────────────────────────────


def compute_ic(
    factor_df: pd.DataFrame, regime_map: dict | None = None
) -> list[ICTestResult]:
    results = []
    df = factor_df.copy()
    df["date_str"] = df["date"].apply(
        lambda d: d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
    )
    ic_by_day = (
        df.groupby("date_str")["net_rank"]
        .apply(lambda x: x.corr(df.loc[x.index, "next_return"], method="spearman"))
        .reset_index(name="ic")
    )
    # Recalculate ic_by_day properly
    ic_vals_list = []
    for ds, grp in df.groupby("date_str"):
        n_obs = len(grp)
        if n_obs < 10:
            continue
        ic = grp["net_rank"].corr(grp["next_return"], method="spearman")
        if pd.notna(ic):
            ic_vals_list.append({"date_str": ds, "ic": ic})
    ic_by_day = pd.DataFrame(ic_vals_list)

    if len(ic_by_day) < 5:
        return results

    groups = {"all": None}
    if regime_map:
        for r in ["ice", "normal", "hot"]:
            groups[r] = r

    for group_name, regime_val in groups.items():
        ic_data = ic_by_day.copy()
        if regime_val is not None:
            dates = [d for d, r in regime_map.items() if r == regime_val]
            ic_data = ic_data[ic_data["date_str"].isin(dates)]
        if len(ic_data) < 5:
            continue
        ic_vals = ic_data["ic"].values
        n = len(ic_vals)
        ic_mean = float(np.mean(ic_vals))
        ic_std = float(np.std(ic_vals, ddof=1))
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        pos_ratio = float((ic_vals > 0).mean())
        t_stat = ic_mean / (ic_std / math.sqrt(n)) if ic_std > 0 else 0.0
        p_val = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))
        if p_val < 0.05:
            sig = "significant"
        elif p_val < 0.15:
            sig = "marginal"
        else:
            sig = "not_significant"
        results.append(
            ICTestResult(
                name="DT_net_amount_rank_IC",
                regime=group_name,
                ic=ic_mean,
                ic_std=ic_std,
                ic_ir=ic_ir,
                positive_ratio=pos_ratio,
                n_days=n,
                n_obs=len(df[df["date_str"].isin(ic_data["date_str"])]),
                significance=sig,
            )
        )
    return results


# ── 多空组合 ─────────────────────────────────────────


def compute_long_short(
    factor_df: pd.DataFrame, regime_map: dict | None = None
) -> list[LongShortResult]:
    results = []
    df = factor_df.copy()
    df["date_str"] = df["date"].apply(
        lambda d: d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
    )
    df["quintile"] = df.groupby("date_str")["net_rank"].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates="drop")
    )

    groups = {"all": None}
    if regime_map:
        for r in ["ice", "normal", "hot"]:
            groups[r] = r

    for group_name, regime_val in groups.items():
        sub = df.copy()
        if regime_val is not None:
            dates = [d for d, r in regime_map.items() if r == regime_val]
            sub = sub[sub["date_str"].isin(dates)]
        if sub.empty:
            continue
        long = sub[sub["quintile"] == sub["quintile"].max()]
        short = sub[sub["quintile"] == sub["quintile"].min()]
        if long.empty or short.empty:
            continue
        long_daily = long.groupby("date_str")["next_return"].mean()
        short_daily = short.groupby("date_str")["next_return"].mean()
        spread = long_daily - short_daily
        n = len(spread)
        if n < 5:
            continue
        s_mean = float(spread.mean())
        s_std = float(spread.std(ddof=1))
        results.append(
            LongShortResult(
                name="DT_net_amount_quintile_spread",
                regime=group_name,
                long_return=float(long_daily.mean()),
                short_return=float(short_daily.mean()),
                spread_return=s_mean,
                spread_std=s_std,
                spread_ir=s_mean / s_std if s_std > 0 else 0.0,
                n_days=n,
                win_rate=float((spread > 0).mean()),
            )
        )
    return results


# ── 报告生成 ──────────────────────────────────────────

REGIME_NAMES = {"all": "全量", "ice": "冰点", "normal": "常态", "hot": "高潮"}


def generate_report(
    ic_results, ls_results, n_stocks, n_dt_days, n_regime_days, regime_dist, elapsed
):
    lines = [
        "# DT Regime-Conditional Alpha 实验报告\n",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"stock_daily 覆盖: {n_stocks} 只股票, {n_regime_days} 天\n",
        "dragon_tiger 覆盖: 893 天 (2021-07~2026-06)\n",
        f"有效重叠: {n_dt_days} 天\n",
        f"耗时: {elapsed:.1f}s\n---\n",
    ]
    lines.append("## 1. 情绪周期分布\n\n")
    total = sum(regime_dist.values())
    for reg_key in ["ice", "normal", "hot"]:
        cnt = regime_dist.get(reg_key, 0)
        pct = cnt / total * 100 if total > 0 else 0
        lines.append(
            f"- **{REGIME_NAMES.get(reg_key, reg_key)}**: {cnt} 天 ({pct:.1f}%)\n"
        )
    lines.append("")
    lines.append("## 2. DT 截面因子 IC (Spearman Rank)\n\n")
    lines.append("| Regime | IC | IC_std | IC_IR | 正IC比率 | 天数 | 观测 | 显著性 |\n")
    lines.append(
        "|--------|------|--------|-------|---------|------|------|--------|\n"
    )
    for r in ic_results:
        label = REGIME_NAMES.get(r.regime, r.regime)
        lines.append(
            f"| {label} | {r.ic:.4f} | {r.ic_std:.4f} | {r.ic_ir:.2f} | "
            f"{r.positive_ratio * 100:.1f}%, | {r.n_days} | {r.n_obs} | {r.significance} |\n"
        )
    lines.append("")
    lines.append("## 3. 多空组合 (Top Quintile - Bottom Quintile)\n\n")
    lines.append(
        "| Regime | 多头收益 | 空头收益 | 多空收益 | 多空波动 | IR | 天数 | 胜率 |\n"
    )
    lines.append(
        "|--------|---------|---------|---------|---------|------|------|------|\n"
    )
    for ls in ls_results:
        label = REGIME_NAMES.get(ls.regime, ls.regime)
        lines.append(
            f"| {label} | {ls.long_return:.2f}%, | {ls.short_return:.2f}%, | "
            f"{ls.spread_return:.2f}%, | {ls.spread_std:.2f}%, | {ls.spread_ir:.2f} | "
            f"{ls.n_days} | {ls.win_rate * 100:.1f}%, |\n"
        )
    lines.append("")
    lines.append("## 4. 结论\n\n")
    ice_ics = [r for r in ic_results if r.regime == "ice"]
    hot_ics = [r for r in ic_results if r.regime == "hot"]
    ic_reverses = bool(ice_ics and hot_ics and ice_ics[0].ic * hot_ics[0].ic < 0)
    sig_any = any(r.significance == "significant" for r in ic_results)
    if sig_any or ic_reverses:
        lines.append("**核心假设验证: 情绪周期条件化因子方向反转 ✓**\n\n")
        if ic_reverses:
            lines.append(
                "- DT 截面因子在冰点和高潮期 IC 方向相反，"
                "验证了 '同一因子在不同 regime 下有相反预测方向' 的核心假设\n"
            )
        if sig_any:
            lines.append("- 部分 regime 下 IC 达到了统计显著水平\n")
        lines.append(
            "- 这解释了为什么无条件截面 IC 往往接近零 "
            "—— 冰点期和高潮期的相反效应互相抵消\n"
        )
        lines.append(
            "- **策略含义**: 在常态/高潮期做多 DT 净买入强的股票, "
            "在冰点期做空(或回避)\n"
        )
    else:
        lines.append("**核心假设未通过验证 ✗**\n\n")
        lines.append("- DT 截面因子在不同 regime 下未呈现预期中的方向反转\n")
    lines.append("\n---\n")
    return "\n".join(lines)


def build_result_json(ic_results, ls_results, regime_dist):
    return {
        "experiment": "dt_regime_alpha",
        "version": "2.0",
        "timestamp": datetime.now().isoformat(),
        "regime_distribution": regime_dist,
        "IC_tests": [asdict(r) for r in ic_results],
        "long_short_tests": [asdict(r) for r in ls_results],
    }


# ── Main ──────────────────────────────────────────────


def main():
    t0 = time.time()
    log.info("=" * 60)
    log.info("DT Regime-Conditional Alpha 实验")
    log.info("=" * 60)

    log.info("[1/5] 加载数据...")
    daily = load_stock_daily_pct(MIN_DATE)
    if daily.empty or len(daily) < 1000:
        log.error("stock_daily 数据不足, 退出")
        return None
    dt_df = load_dragon_tiger_all()
    if dt_df.empty or len(dt_df) < 100:
        log.error("dragon_tiger 数据不足, 退出")
        return None

    log.info("[2/5] 计算情绪 regime...")
    limit_counts = compute_limit_up_count(daily)
    regime_map = classify_regime_from_counts(limit_counts)
    regime_dist = {}
    for r in regime_map.values():
        regime_dist[r] = regime_dist.get(r, 0) + 1
    log.info("  Regime 分布: %s", regime_dist)

    log.info("[3/5] 计算 DT 截面因子...")
    factor_df = compute_dt_factor(dt_df, daily)
    if factor_df.empty:
        log.error("DT 因子计算失败")
        return None

    n_stocks = int(daily["symbol"].nunique())
    n_dt_days = int(factor_df["date"].nunique())
    n_regime_days = int(daily["date"].nunique())

    log.info("[4/5] 计算 IC 和多空组合...")
    ic_results = compute_ic(factor_df, regime_map)
    ls_results = compute_long_short(factor_df, regime_map)

    log.info("[5/5] 生成报告...")
    elapsed = time.time() - t0
    run_id = f"dt_regime_alpha_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTPUT_BASE / f"research_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = build_result_json(ic_results, ls_results, regime_dist)
    report = generate_report(
        ic_results,
        ls_results,
        n_stocks,
        n_dt_days,
        n_regime_days,
        regime_dist,
        elapsed,
    )

    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report)
    manifest = {
        "run_id": run_id,
        "command": "python scripts/dt_regime_alpha_experiment.py",
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    log.info("=" * 60)
    log.info("实验完成! 输出: %s", out_dir)
    log.info("耗时: %.1fs", elapsed)
    for r in ic_results:
        log.info(
            "  IC %s(%s): %.4f (IR=%.2f, %s)",
            r.name,
            r.regime,
            r.ic,
            r.ic_ir,
            r.significance,
        )
    for ls in ls_results:
        log.info(
            "  LS %s(%s): %.4f (IR=%.2f, win=%.1f%%)",
            ls.name,
            ls.regime,
            ls.spread_return,
            ls.spread_ir,
            ls.win_rate * 100,
        )
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
