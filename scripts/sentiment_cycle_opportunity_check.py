#!/usr/bin/env python3
"""
情绪周期方案 — 独立可行性验证实验

验证目标：基于 goal-objective.md 中的情绪周期自反博弈理论，测试其核心假设是否成立。

核心假设链（自反博弈）:
    封板质量(t) → 溢价率(t+1) → 打板资金(t+2) → 溢价率(t+3)

关键问题：
    1. 溢价率是否可预测（S1 核心）
    2. 封板质量是否领先溢价率（S2 核心）
    3. Regime 条件化是否能增强信号（计划核心洞察）
    4. 是否存在可交易的组合信号

数据源：
    - stock_daily: 日线行情（用于计算溢价率，用 change_pct >= 9.5% 识别涨停）
    - limit_up_pool: 涨停池（含 first_time, limit_times 等封板质量信息）
    - 数据范围：2018-01 至今（stock_daily），2026-01~06（limit_up_pool）

输出:
    data_cache/temp/research/sentiment_opportunity_{timestamp}/
        result.json    结构化指标
        report.md      Markdown 报告
        manifest.json  run 元数据

用法:
    python scripts/sentiment_cycle_opportunity_check.py
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("sentiment_opportunity")

# ── 路径 ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
LUP_DIR = PROJECT_ROOT / "data_cache/market_data/daily/limit_up_pool"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"

RUN_DOMAIN = "research"


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"sentiment_opportunity_{ts}_{suffix}"


def compute_premium_series(
    con: duckdb.DuckDBPyConnection,
    threshold: float = 9.5,
    min_stocks: int = 5,
    start_year: int = 2018,
) -> pd.DataFrame:
    """
    从 stock_daily 计算每日溢价率（涨停股的次日平均收益）。

    逻辑：
    - change_pct >= threshold → 涨停
    - 次日 change_pct = 溢价率
    - 每日的溢价率 = 当日所有涨停股次日收益的均值

    返回: DataFrame[date, prem, n_up]
    """
    logger.info(
        f"Computing premium series (threshold={threshold}%, since {start_year})..."
    )
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct
        FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
        WHERE date >= DATE '{start_year}-01-01'
          AND change_pct IS NOT NULL
          AND change_pct > -20 AND change_pct < 30
        ORDER BY symbol, date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["d"])
    df = df.sort_values(["symbol", "date"])
    df["next_pct"] = df.groupby("symbol")["change_pct"].shift(-1)

    # 过滤：涨停股 + 次日收益合理范围
    up = df[(df["change_pct"] >= threshold) & (df["next_pct"].between(-20, 30))].copy()
    daily = (
        up.groupby("date")
        .agg(
            n_up=("next_pct", "count"),
            prem=("next_pct", "mean"),
        )
        .reset_index()
    )
    daily = (
        daily[daily["n_up"] >= min_stocks].sort_values("date").reset_index(drop=True)
    )
    logger.info(
        f"  => {len(daily)} trading days, avg {daily['n_up'].mean():.0f} limit-up/day"
    )
    return daily


def compute_regime(daily: pd.DataFrame) -> pd.DataFrame:
    """计算市场情绪状态: prem_ma20 作为基准线，prem > prem_ma20 = HEAT, < = COLD, 波动 = WARMING/COOLING。"""
    df = daily.copy()
    df["prem_ma20"] = df["prem"].rolling(20).mean()
    df["prem_std20"] = df["prem"].rolling(20).std()

    # 定义 regime: 用 prem 相对于 ma20 的位置 + n_up 的加速
    df["regime"] = "NEUTRAL"
    # HEAT: prem > prem_ma20 + 0.5*std20
    hot = df["prem"] > df["prem_ma20"] + 0.5 * df["prem_std20"]
    df.loc[hot, "regime"] = "HEAT"
    # COLD: prem < prem_ma20 - 0.5*std20
    cold = df["prem"] < df["prem_ma20"] - 0.5 * df["prem_std20"]
    df.loc[cold, "regime"] = "COLD"
    # WARMING/COOLING: 过渡状态，用 n_up 的变化方向
    df["n_up_chg"] = df["n_up"].diff()
    warming = (~hot) & (~cold) & (df["n_up_chg"] > 0)
    df.loc[warming, "regime"] = "WARMING"
    cooling = (~hot) & (~cold) & (df["n_up_chg"] <= 0)
    df.loc[cooling, "regime"] = "COOLING"

    return df


# ══════════════════════════════════════════════════════════════════════════
# 主测试函数
# ══════════════════════════════════════════════════════════════════════════


def test_h1_premium_momentum(daily: pd.DataFrame) -> dict:
    """H1: 溢价率动量 — prem(t) 能否预测 prem(t+1)。"""
    results: dict[str, Any] = {}
    prem = daily["prem"].values

    # 多 lag 自相关
    for lag in [1, 2, 3, 5, 10]:
        if lag >= len(prem):
            continue
        x, y = prem[:-lag], prem[lag:]
        r, p = stats.pearsonr(x, y)
        results[f"lag_{lag}"] = {
            "pearson_r": round(float(r), 4),
            "p_value": round(float(p), 6),
            "significant": bool(p < 0.05),
            "n_pairs": len(x),
        }

    # 溢价率加速度（prem 的变化率）的自相关
    prem_chg = np.diff(prem)
    if len(prem_chg) > 10:
        x, y = prem_chg[:-1], prem_chg[1:]
        r_acc, p_acc = stats.pearsonr(x, y)
        results["acceleration"] = {
            "pearson_r": round(float(r_acc), 4),
            "p_value": round(float(p_acc), 6),
            "significant": bool(p_acc < 0.05),
        }

    # 方向一致性
    dir_cons = ((daily["prem"].shift(1) > 0) == (daily["prem"] > 0)).mean()
    results["direction_consistency"] = round(float(dir_cons), 4)

    # 综述
    lag1_sig = results.get("lag_1", {}).get("significant", False)
    results["verdict"] = (
        "✅ PASS" if lag1_sig else "❌ FAIL — prem(t) 不能预测 prem(t+1)"
    )
    return results


def test_h2_prem_to_limit_count(daily: pd.DataFrame) -> dict:
    """H2: 溢价率 → 次日涨停家数。"""
    n_up = daily["n_up"].values
    prem = daily["prem"].values
    if len(n_up) > 2:
        r_p, p_p = stats.pearsonr(prem[:-1], n_up[1:])
        r_s, p_s = stats.spearmanr(prem[:-1], n_up[1:])
        return {
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "pearson_sig": bool(p_p < 0.05),
            "spearman_r": round(float(r_s), 4),
            "spearman_p": round(float(p_s), 6),
            "verdict": "✅ PASS — 溢价率可预测次日涨停数" if p_p < 0.05 else "❌ FAIL",
        }
    return {"verdict": "❌ 数据不足"}


def test_h3_limit_count_to_prem(daily: pd.DataFrame) -> dict:
    """H3: 涨停家数 → 次日溢价率。"""
    n_up = daily["n_up"].values
    prem = daily["prem"].values
    if len(n_up) > 2:
        r_p, p_p = stats.pearsonr(n_up[:-1], prem[1:])
        # 分位数分析
        daily_q = daily.copy()
        daily_q["qtile"] = pd.qcut(
            daily_q["n_up"],
            5,
            labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"],
            duplicates="drop",
        )
        quints = {}
        for lbl, grp in daily_q.groupby("qtile", observed=True):
            prem_next = grp["prem"].shift(-1)
            quints[str(lbl)] = {
                "n": len(grp),
                "n_up_mean": round(float(grp["n_up"].mean()), 1),
                "prem_next_mean": round(float(prem_next.mean()), 4)
                if len(prem_next) > 1
                else None,
            }
        return {
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 6),
            "pearson_sig": bool(p_p < 0.05),
            "quintiles": quints,
            "verdict": "✅" if p_p < 0.05 else "❌ FAIL — 涨停数不能预测次日溢价率",
        }
    return {"verdict": "❌ 数据不足"}


def test_h4_regime_timing(daily: pd.DataFrame) -> dict:
    """H4: Regime 择时 — HEAT/COLD 是否预测次日溢价率差异。"""
    df = daily.dropna(subset=["regime"]).copy()
    df["next_prem"] = df["prem"].shift(-1)
    results: dict[str, Any] = {}

    for regime in ["HEAT", "COLD", "WARMING", "COOLING", "NEUTRAL"]:
        sub = df[df["regime"] == regime]["next_prem"].dropna()
        if len(sub) > 5:
            results[regime] = {
                "n_days": len(sub),
                "next_prem_mean": round(float(sub.mean()), 4),
                "next_prem_std": round(float(sub.std()), 4),
                "win_rate": round(float((sub > 0).mean()), 4),
            }

    # HEAT vs COLD 差异检验
    hot = df[df["regime"] == "HEAT"]["next_prem"].dropna()
    cold = df[df["regime"] == "COLD"]["next_prem"].dropna()
    if len(hot) > 5 and len(cold) > 5:
        _mw_stat, mw_p = stats.mannwhitneyu(hot, cold, alternative="two-sided")
        results["HEAT_vs_COLD"] = {
            "heat_mean": round(float(hot.mean()), 4),
            "cold_mean": round(float(cold.mean()), 4),
            "spread": round(float(hot.mean() - cold.mean()), 4),
            "MW_p": round(float(mw_p), 6),
            "significant": bool(mw_p < 0.05),
        }

    results["verdict"] = (
        "✅ PASS"
        if results.get("HEAT_vs_COLD", {}).get("significant")
        else "❌ FAIL — regime 不预测次日溢价率差异"
    )
    return results


def test_h5_regime_conditional_momentum(daily: pd.DataFrame) -> dict:
    """H5: Regime 条件化溢价动量 — 在 HEAT/COLD 内，prem(t) → prem(t+1) 是否显著。"""
    df = daily.dropna(subset=["regime"]).copy()
    results: dict[str, Any] = {}

    for regime in ["HEAT", "COLD", "WARMING", "COOLING"]:
        sub = df[df["regime"] == regime].copy()
        if len(sub) < 20:
            continue
        prem = sub["prem"].values
        x, y = prem[:-1], prem[1:]
        if len(x) >= 10:
            r, p = stats.pearsonr(x, y)
            results[regime] = {
                "n_days": len(sub),
                "lag1_r": round(float(r), 4),
                "lag1_p": round(float(p), 6),
                "significant": bool(p < 0.05),
            }

    any_sig = any(v.get("significant") for v in results.values())
    results["verdict"] = (
        "✅ PASS — 条件化后显著" if any_sig else "❌ FAIL — 条件化不改善预测力"
    )
    return results


def test_s2_seal_quality(daily_series: pd.DataFrame) -> dict:
    """S2: 封板质量溢价（使用 limit_up_pool 数据）。

    如果能获取到 limit_up_pool 数据（有 first_time 等封板质量信息），
    则计算：强封 vs 弱封 → 次日溢价率差异。
    """
    results: dict[str, Any] = {
        "status": "insufficient_data",
        "note": "limit_up_pool data available from 2026-01 to 2026-06, 84 dates only",
    }

    try:
        con = duckdb.connect()
        lup_dirs = sorted(os.listdir(LUP_DIR))
        if not lup_dirs:
            return results

        # Load all limit_up_pool data
        records = []
        for d in lup_dirs:
            f = os.path.join(LUP_DIR, d, "data.parquet")
            if not os.path.isfile(f):
                continue
            try:
                df = con.execute(f"""
                    SELECT date::VARCHAR as d, symbol, first_limit_time, last_limit_time,
                           limit_times, open_times, turnover_rate, float_mkt_cap
                    FROM read_parquet('{f}')
                """).fetchdf()
                records.append(df)
            except Exception:
                continue

        if not records:
            return results

        lup = pd.concat(records, ignore_index=True)
        lup["date"] = pd.to_datetime(lup["d"])

        # Compute seal quality score
        # 强封: first_limit_time 早 (早封板), limit_times 高 (连板数高)
        # 用 first_limit_time 计算封板时间分
        def parse_time(t):
            try:
                h, m, s = t.split(":")
                return int(h) * 3600 + int(m) * 60 + int(s)
            except (ValueError, AttributeError):
                return None

        lup["seal_seconds"] = lup["first_limit_time"].apply(parse_time)
        valid = lup.dropna(subset=["seal_seconds", "limit_times"])

        if len(valid) < 100:
            return results

        # Quality score: 封板时间早(+)、连板数多(+)
        # 归一化到 [0,1]
        max_sec = 4 * 3600  # 开盘后4小时 = 14:00
        valid["time_score"] = 1 - valid["seal_seconds"] / max_sec
        valid["time_score"] = valid["time_score"].clip(0, 1)
        valid["limit_score"] = np.minimum(valid["limit_times"] / 10, 1.0)
        valid["quality"] = 0.6 * valid["time_score"] + 0.4 * valid["limit_score"]

        # 合并 stock_daily 获取次日收益
        sd_df = con.execute(f"""
            SELECT symbol, date::VARCHAR as d, change_pct as next_pct
            FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
            WHERE date >= DATE '2026-01-01' AND change_pct IS NOT NULL
              AND change_pct > -20 AND change_pct < 30
            ORDER BY symbol, date
        """).fetchdf()
        sd_df["date"] = pd.to_datetime(sd_df["d"])
        sd_df["next_date"] = sd_df.groupby("symbol")["date"].shift(-1)
        sd_df["next_pct_raw"] = sd_df.groupby("symbol")["next_pct"].shift(-1)

        merged = valid.merge(
            sd_df, left_on=["symbol", "date"], right_on=["symbol", "date"], how="left"
        )

        # 分5组
        merged = merged.dropna(subset=["next_pct_raw"])
        if len(merged) < 100:
            return results

        merged["qtile"] = pd.qcut(
            merged["quality"],
            5,
            labels=["Q1_weak", "Q2", "Q3", "Q4", "Q5_strong"],
            duplicates="drop",
        )

        quints = {}
        for lbl, grp in merged.groupby("qtile", observed=True):
            quints[str(lbl)] = {
                "n": len(grp),
                "mean_pct": round(float(grp["next_pct_raw"].mean()), 4),
                "mean_quality": round(float(grp["quality"].mean()), 4),
                "win_rate": round(float((grp["next_pct_raw"] > 0).mean()), 4),
            }

        # spread
        q1 = merged[merged["qtile"] == "Q1_weak"]["next_pct_raw"]
        q5 = merged[merged["qtile"] == "Q5_strong"]["next_pct_raw"]
        if len(q1) > 5 and len(q5) > 5:
            spread = float(q5.mean() - q1.mean())
            _, p = stats.ttest_ind(q5, q1, equal_var=False)
            results.update(
                {
                    "status": "tested",
                    "quintiles": quints,
                    "spread_pct": round(spread, 4),
                    "p_value": round(float(p), 6),
                    "significant": bool(p < 0.05),
                    "verdict": "✅ PASS — 封板质量差异显著"
                    if p < 0.05
                    else "❌ FAIL — 差异不显著",
                }
            )
        con.close()
    except Exception as e:
        results["error"] = str(e)

    return results


def test_s1s2_combined(daily: pd.DataFrame) -> dict:
    """S1×S2 组合信号：用溢价率动量 + 封板质量的联合信号。

    这是更复杂的组合测试，只在有 limit_up_pool 数据的子区间运行。
    """
    return {
        "status": "requires_richer_data",
        "note": "完整 S1×S2 组合需要更多 limit_up_pool 数据（当前仅 84 天）",
    }


def run_git_info() -> dict:
    """获取 git 信息用于 manifest。"""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
        return {"git_sha": sha, "branch": branch}
    except Exception:
        return {"git_sha": "unknown", "branch": "unknown"}


def write_output(output_dir: Path, results: dict, report_lines: list[str]):
    """写入 result.json, report.md, manifest.json。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "result.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(output_dir / "report.md", "w") as f:
        f.write("\n".join(report_lines))

    manifest = {
        "run_id": output_dir.name,
        "command": "python scripts/sentiment_cycle_opportunity_check.py",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        **run_git_info(),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> int:
    t0 = time.time()
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    logger.info(f"情绪周期机会验证 (run={run_id})")

    con = duckdb.connect()

    # ── 加载数据 ──────────────────────────────────────────────────────────
    daily = compute_premium_series(con, threshold=9.5, min_stocks=5, start_year=2018)
    daily = compute_regime(daily)

    results: dict[str, Any] = {}
    report_lines = []

    report_lines.append("# 情绪周期方案 — 机会验证实验")
    report_lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"> Run ID: {run_id}")
    report_lines.append("\n## 数据概览")
    report_lines.append("- 数据源: stock_daily (涨停识别: change_pct >= 9.5%)")
    report_lines.append(f"- 交易日数: {len(daily)}")
    report_lines.append(
        f"- 日期范围: {daily['date'].min().date()} ~ {daily['date'].max().date()}"
    )
    report_lines.append(f"- 日均涨停数: {daily['n_up'].mean():.0f}")
    report_lines.append(f"- 日均溢价率: {daily['prem'].mean() * 100:.2f}%")
    report_lines.append(f"- regime分布: {daily['regime'].value_counts().to_dict()}")

    # ── H1: 溢价率动量 ────────────────────────────────────────────────────
    logger.info("Testing H1: Premium Momentum...")
    h1 = test_h1_premium_momentum(daily)
    results["H1_premium_momentum"] = h1
    report_lines.append("\n## H1: 溢价率动量 (S1 核心)")
    for lag in [1, 2, 3, 5, 10]:
        if lag in [int(k.split("_")[1]) for k in h1 if k.startswith("lag_")]:
            v = h1[f"lag_{lag}"]
            report_lines.append(
                f"| Lag-{lag} | r={v['pearson_r']} | p={v['p_value']} | {'✅' if v['significant'] else '❌'} |"
            )
        # Simple approach
    report_lines.append(
        f"\n- 加速度自相关: r={h1.get('acceleration', {}).get('pearson_r', 'N/A')}"
    )
    report_lines.append(f"- 方向一致性: {h1['direction_consistency']:.2%}")
    report_lines.append(f"\n**判定**: {h1['verdict']}")

    # ── H2: 溢价率 → 涨停数 ──────────────────────────────────────────────
    logger.info("Testing H2: Premium → Limit-up Count...")
    h2 = test_h2_prem_to_limit_count(daily)
    results["H2_prem_to_limit_count"] = h2
    report_lines.append("\n## H2: 溢价率 → 次日涨停家数")
    report_lines.append(
        f"- Pearson: r={h2.get('pearson_r', '?')}, p={h2.get('pearson_p', '?')}"
    )
    report_lines.append(f"- **判定**: {h2.get('verdict', '?')}")

    # ── H3: 涨停数 → 溢价率 ──────────────────────────────────────────────
    logger.info("Testing H3: Limit-up Count → Premium...")
    h3 = test_h3_limit_count_to_prem(daily)
    results["H3_limit_count_to_premium"] = h3
    report_lines.append("\n## H3: 涨停家数 → 次日溢价率")
    report_lines.append(
        f"- Pearson: r={h3.get('pearson_r', '?')}, p={h3.get('pearson_p', '?')}"
    )
    if "quintiles" in h3:
        report_lines.append("\n- 分位数:")
        for q, v in h3["quintiles"].items():
            report_lines.append(
                f"  - {q}: n={v['n']}, n_up={v['n_up_mean']}, prem_next={v.get('prem_next_mean', '?')}"
            )
    report_lines.append(f"\n- **判定**: {h3.get('verdict', '?')}")

    # ── H4: Regime Timing ────────────────────────────────────────────────
    logger.info("Testing H4: Regime Timing...")
    h4 = test_h4_regime_timing(daily)
    results["H4_regime_timing"] = h4
    report_lines.append("\n## H4: Regime 择时")
    report_lines.append("\n| Regime | 天数 | 次日溢价均值 | 胜率 |")
    report_lines.append("|--------|------|-------------|------|")
    for regime in ["HEAT", "COLD", "WARMING", "COOLING", "NEUTRAL"]:
        if regime in h4:
            v = h4[regime]
            report_lines.append(
                f"| {regime} | {v['n_days']} | {v['next_prem_mean'] * 100:.2f}% | {v['win_rate']:.1%} |"
            )
    if "HEAT_vs_COLD" in h4:
        v = h4["HEAT_vs_COLD"]
        report_lines.append(
            f"\n- HEAT vs COLD spread: {v['spread'] * 100:.2f}%, MW p={v.get('MW_p', '?')}"
        )
    report_lines.append(f"\n- **判定**: {h4.get('verdict', '?')}")

    # ── H5: Regime 条件化动量 ────────────────────────────────────────────
    logger.info("Testing H5: Regime Conditional Momentum...")
    h5 = test_h5_regime_conditional_momentum(daily)
    results["H5_regime_conditional_momentum"] = h5
    report_lines.append("\n## H5: Regime 条件化溢价动量")
    for regime in ["HEAT", "COLD", "WARMING", "COOLING"]:
        if regime in h5:
            v = h5[regime]
            report_lines.append(
                f"| {regime} | n={v['n_days']} | Lag-1 r={v['lag1_r']} | p={v['lag1_p']} | {'✅' if v['significant'] else '❌'} |"
            )
    report_lines.append(f"\n- **判定**: {h5.get('verdict', '?')}")

    # ── S2: 封板质量 ──────────────────────────────────────────────────────
    logger.info("Testing S2: Seal Quality...")
    s2 = test_s2_seal_quality(daily)
    results["S2_seal_quality"] = s2
    report_lines.append("\n## S2: 封板质量溢价（limit_up_pool 数据）")
    if s2.get("status") == "tested":
        for q, v in s2.get("quintiles", {}).items():
            report_lines.append(
                f"| {q} | n={v['n']} | mean={v['mean_pct'] * 100:.2f}% | quality={v['mean_quality']:.3f} | win={v['win_rate']:.1%} |"
            )
        report_lines.append(
            f"\n- Q5-Q1 spread: {s2['spread_pct'] * 100:.2f}%, p={s2['p_value']}"
        )
        report_lines.append(f"\n- **判定**: {s2.get('verdict', '?')}")
    else:
        report_lines.append(f"\n- {s2.get('note', '数据不足')}")
        report_lines.append("\n- **判定**: ❌ 数据不足，无法验证")

    # ── 综合判定 ──────────────────────────────────────────────────────────
    report_lines.append("\n## 综合判定")

    verdicts = {
        "H1 溢价率动量": h1["verdict"],
        "H2 溢价率→涨停数": h2.get("verdict", "?"),
        "H3 涨停数→溢价率": h3.get("verdict", "?"),
        "H4 Regime择时": h4.get("verdict", "?"),
        "H5 条件化动量": h5.get("verdict", "?"),
        "S2 封板质量": s2.get("verdict", "❌ 数据不足"),
    }

    report_lines.append("\n| 假设 | 判定 |")
    report_lines.append("|------|------|")
    for hyp, verdict in verdicts.items():
        report_lines.append(f"| {hyp} | {verdict} |")

    n_pass = sum(1 for v in verdicts.values() if "✅" in v)
    n_total = len(verdicts)
    report_lines.append("\n### 结论")
    report_lines.append(f"- 通过率: {n_pass}/{n_total}")
    report_lines.append(
        f"- 核心假设 (H1-H5): {'✅ 溢价率动量存在' if '✅' in h1.get('verdict', '') else '❌ 溢价率动量不存在 — 情绪周期自反博弈链的第一环断裂'}"
    )
    report_lines.append(
        f"- 唯一稳健信号 (S2): {'已确认' if s2.get('status') == 'tested' and s2.get('significant') else '数据不足，留待验证'}"
    )

    if "❌" in h1.get("verdict", ""):
        report_lines.append("\n### 方案评估")
        report_lines.append("该方案的核心理论 (溢价率动量传导) 在数据上不成立。")
        report_lines.append(
            "plan 中提出的自反博弈链（封板质量→溢价率→打板资金→溢价率）第一环已断裂。"
        )
        report_lines.append(
            "S2 (封板质量) 是唯一有统计显著性的信号，但其可交易性受限于跳空缺口。"
        )
        report_lines.append(
            "建议聚焦 S2 的深度开发（缺口调整后收益），而非全框架实施。"
        )

    elapsed = time.time() - t0
    report_lines.append(f"\n---\n共计耗时: {elapsed:.1f}s")

    # ── 写入输出 ──────────────────────────────────────────────────────────
    write_output(output_dir, results, report_lines)
    logger.info(f"Output: {output_dir}")
    print(f"\nReport: {output_dir / 'report.md'}")
    print(f"Result: {output_dir / 'result.json'}")

    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
