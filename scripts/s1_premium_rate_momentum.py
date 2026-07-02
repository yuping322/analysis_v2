#!/usr/bin/env python3
"""
S1 — 溢价率动量传导 (Premium Rate Momentum Transmission)

验证假设：昨日涨停股的今日平均涨跌幅（溢价率）能否预测次日的打板情绪。

核心验证链路:
  封板质量(t) → 溢价率(t+1) → 打板资金(t+2)

本篇聚焦第一段：溢价率(t) → 溢价率(t+1) 的动量自相关检验。

数据来源:
  - data_cache/market_data/daily/limit_data/    涨停跌停明细
  - data_cache/market_data/daily/stock_daily/    日线行情（含涨跌幅）

用法:
  python scripts/s1_premium_rate_momentum.py [--output-dir DIR] [--min-up-stocks N]

输出:
  data_cache/temp/research/s1_premium_momentum_{timestamp}/
    ├── result.json    结构化指标
    ├── report.md      Markdown 报告
    └── manifest.json  run 元数据
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("s1_premium_momentum")

# ── 路径常量 ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIMIT_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "limit_data"
STOCK_DAILY = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"

RUN_DOMAIN = "research"


# ── 数据提取 ──────────────────────────────────────────────────────────────


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"s1_premium_momentum_{ts}_{suffix}"


def get_trading_calendar(con: duckdb.DuckDBPyConnection) -> list[str]:
    """从 stock_daily 提取全量交易日历（去重排序）。"""
    sd = STOCK_DAILY
    dates = con.execute(
        f"""
        SELECT DISTINCT date::VARCHAR as d
        FROM read_parquet('{sd}/*/data.parquet', union_by_name=True)
        ORDER BY d
    """
    ).fetchdf()
    return dates["d"].tolist()


def get_limit_up_dates(
    con: duckdb.DuckDBPyConnection, min_stocks: int = 20
) -> pd.DataFrame:
    """
    提取每日涨停股票列表。

    返回: DataFrame[date, symbol, limit_times, float_mkt_cap]
    过滤: limit_type ∈ {'涨停', 'up'}，且当日涨停家数 >= min_stocks
    """
    ld = LIMIT_DATA
    # 逐个日期分区读取并过滤
    records: list[dict[str, Any]] = []
    date_dirs = sorted(os.listdir(ld))
    for d in date_dirs:
        if not d.startswith("date="):
            continue
        f = os.path.join(ld, d, "data.parquet")
        if not os.path.isfile(f):
            continue
        date_str = d.replace("date=", "")
        try:
            df = con.execute(
                f"""
                SELECT
                    '{date_str}'::VARCHAR as date,
                    symbol,
                    limit_times,
                    float_mkt_cap
                FROM read_parquet('{f}')
                WHERE limit_type::VARCHAR IN ('涨停', 'up')
                LIMIT 10000
            """
            ).fetchdf()
            if len(df) >= min_stocks:
                records.append(df)
        except Exception:
            continue

    if not records:
        return pd.DataFrame(columns=["date", "symbol", "limit_times", "float_mkt_cap"])

    return pd.concat(records, ignore_index=True)


def get_next_day_change(
    con: duckdb.DuckDBPyConnection,
    symbols: list[str],
    date: str,
    next_date: str,
) -> pd.Series:
    """获取一批股票在指定日期的涨跌幅。"""
    if not symbols:
        return pd.Series(dtype=float)

    # 构建 IN 子句
    placeholders = ", ".join(f"'{s}'" for s in symbols)
    sd = STOCK_DAILY
    try:
        df = con.execute(
            f"""
            SELECT change_pct
            FROM read_parquet('{sd}/date={next_date}/data.parquet',
                              union_by_name=True)
            WHERE symbol IN ({placeholders})
              AND change_pct IS NOT NULL
              AND NOT isnan(change_pct)
        """
        ).fetchdf()
        return df["change_pct"]
    except Exception as e:
        logger.warning("get_next_day_change(%s -> %s): %s", date, next_date, e)
        return pd.Series(dtype=float)


def compute_daily_premium(
    con: duckdb.DuckDBPyConnection,
    limit_up_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    对每日涨停股票，计算其下一个交易日的涨跌幅（溢价率）。

    返回: DataFrame[
        date,              # 涨停日
        next_date,         # 观察日
        up_count,          # 涨停家数
        premium_mean,      # 平均溢价率
        premium_median,    # 中位溢价率
        premium_std,       # 溢价率标准差
        pos_ratio,         # 上涨占比
        neg_ratio,         # 下跌占比
        continue_up,       # 继续涨停数
        continue_up_ratio,  # 连板延续率
        limit_times_mean,  # 平均连板
        sample_size,       # 有数据个数
    ]

    每行代表：{date} 涨停股票在 {next_date} 的溢价表现
    """
    dates = sorted(limit_up_df["date"].unique())
    cal = get_trading_calendar(con)
    cal_set = set(cal)

    rows = []
    for i, d in enumerate(dates):
        # 找下一个交易日
        d_dt = datetime.strptime(d, "%Y-%m-%d")
        next_d = None
        for j in range(i + 1, len(dates)):
            nd = dates[j]
            nd_dt = datetime.strptime(nd, "%Y-%m-%d")
            if (nd_dt - d_dt).days <= 3:
                # 也可能是相邻日期
                pass
            # 用 trading calendar 找最近的后续日期
        # 直接查 calendar
        d_idx = cal.index(d) if d in cal_set else -1
        if d_idx < 0 or d_idx >= len(cal) - 1:
            continue
        next_d = cal[d_idx + 1]

        # 提取当日涨停股票
        today_up = limit_up_df[limit_up_df["date"] == d]
        symbols = today_up["symbol"].tolist()
        if not symbols:
            continue

        # 查下一日涨跌幅
        changes = get_next_day_change(con, symbols, d, next_d)

        if len(changes) == 0:
            continue

        # 统计连板（涨幅>=9.9%视为又涨停了）
        cont_up = (changes >= 9.9).sum()

        rows.append(
            {
                "date": d,
                "next_date": next_d,
                "up_count": len(symbols),
                "premium_mean": float(changes.mean()),
                "premium_median": float(changes.median()),
                "premium_std": float(changes.std()),
                "premium_min": float(changes.min()),
                "premium_max": float(changes.max()),
                "pos_ratio": float((changes > 0).mean()),
                "neg_ratio": float((changes < 0).mean()),
                "continue_up": int(cont_up),
                "continue_up_ratio": float(cont_up / len(changes)),
                "limit_times_mean": float(today_up["limit_times"].mean() or 0),
                "sample_size": len(changes),
            }
        )

    return pd.DataFrame(rows)


# ── 统计分析 ──────────────────────────────────────────────────────────────


def test_momentum(premium: pd.Series) -> dict[str, Any]:
    """
    H1: 溢价率动量自相关检验。
    检验 premium(t) 和 premium(t+1) 的相关性。
    """
    if len(premium) < 3:
        return {"error": "insufficient data"}

    p_t = premium.iloc[:-1].values
    p_t1 = premium.iloc[1:].values

    # Pearson correlation
    corr_pearson, p_pearson = stats.pearsonr(p_t, p_t1)

    # Spearman rank correlation
    corr_spearman, p_spearman = stats.spearmanr(p_t, p_t1)

    # Autocorrelation at lag 1
    acf_lag1 = np.corrcoef(p_t, p_t1)[0, 1]

    # Sign一致性检验（方向预测能力）
    sign_agreement = (np.sign(p_t) == np.sign(p_t1)).mean()

    return {
        "n_pairs": len(p_t),
        "pearson_r": float(corr_pearson),
        "pearson_p": float(p_pearson),
        "spearman_rho": float(corr_spearman),
        "spearman_p": float(p_spearman),
        "autocorr_lag1": float(acf_lag1),
        "sign_agreement": float(sign_agreement),
    }


def test_predict_up_count(
    premium: pd.Series, up_counts: pd.Series
) -> dict[str, Any]:
    """
    H2: 溢价率预测次日涨停家数。
    premium(t) → up_count(t+1)
    """
    if len(premium) < 2 or len(up_counts) < 2:
        return {"error": "insufficient data"}

    # 对齐: premium(t) 对应 up_counts(t+1)
    # premium的最后一个没有对应的下一日 up_count
    p = premium.iloc[:-1].values
    uc = up_counts.iloc[1:].values

    if len(p) < 2:
        return {"error": "insufficient data after alignment"}

    try:
        corr, p_val = stats.pearsonr(p, uc)
    except Exception:
        corr, p_val = np.nan, np.nan

    try:
        rho, rho_p = stats.spearmanr(p, uc)
    except Exception:
        rho, rho_p = np.nan, np.nan

    # 方向预测：正溢价 → 次日涨停家数增多？
    dir_hit = ((p > 0) == (uc > uc.mean())).mean()

    return {
        "n_pairs": len(p),
        "pearson_r": float(corr) if not np.isnan(corr) else None,
        "pearson_p": float(p_val) if not np.isnan(p_val) else None,
        "spearman_rho": float(rho) if not np.isnan(rho) else None,
        "spearman_p": float(rho_p) if not np.isnan(rho_p) else None,
        "direction_hit_rate": float(dir_hit),
    }


def classify_regime(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """按溢价率分位将每日划分为情绪状态。"""
    if len(df) < 5:
        df["regime"] = "unknown"
        return df

    q33 = df["premium_mean"].quantile(0.33)
    q66 = df["premium_mean"].quantile(0.66)

    conditions = [
        df["premium_mean"] > q66,
        df["premium_mean"] > q33,
    ]
    choices = ["warm", "neutral"]
    df["regime"] = np.select(conditions, choices, default="cold")
    df["regime_num"] = df["regime"].map({"cold": -1, "neutral": 0, "warm": 1})
    return df


def test_regime_transition(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    H3: 溢价率状态转移的持续性。
    检验冷/热状态的马尔可夫转移概率: warm(t) → warm(t+1) 的概率
    """
    if "regime" not in df.columns or len(df) < 3:
        return {"error": "insufficient data"}

    df = df.sort_values("date").reset_index(drop=True)
    regimes = df["regime"].values

    # 转移计数
    trans = {}
    for i in range(len(regimes) - 1):
        key = f"{regimes[i]}→{regimes[i+1]}"
        trans[key] = trans.get(key, 0) + 1

    # 计算持续概率
    sustain = {}
    for r in ["warm", "cold", "neutral"]:
        total = sum(v for k, v in trans.items() if k.startswith(f"{r}→"))
        same = trans.get(f"{r}→{r}", 0)
        sustain[r] = round(same / total, 3) if total > 0 else 0.0

    # 溢价率 自身的一阶动量 vs 反转
    p = df["premium_mean"].values
    auto_corr = np.corrcoef(p[:-1], p[1:])[0, 1] if len(p) >= 3 else 0.0

    return {
        "n_dates": len(df),
        "transition_counts": trans,
        "sustain_prob": sustain,
        "autocorrelation": float(auto_corr),
    }


# ── 输出 ──────────────────────────────────────────────────────────────────


def write_report(results: dict[str, Any], output_dir: Path) -> str:
    """生成 Markdown 报告。"""
    lines = []
    lines.append("# S1 溢价率动量传导 — 初步验证报告\n")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 数据概要
    df = results.get("daily_premium", pd.DataFrame())
    lines.append("## 数据概要\n")
    if len(df) > 0:
        lines.append(f"- 分析日期范围: {df['date'].min()} → {df['date'].max()}")
        lines.append(f"- 有效交易日: {len(df)}")
        lines.append(f"- 平均涨停家数: {df['up_count'].mean():.0f}")
        lines.append(f"- 日均有数据样本: {df['sample_size'].mean():.0f}")
        lines.append("")
        lines.append("| 指标 | 均值 | 标准差 | 最小值 | 25% | 50% | 75% | 最大值 |")
        lines.append("|------|------|--------|--------|-----|-----|-----|--------|")
        for col, label in [
            ("premium_mean", "溢价率均值(%)"),
            ("premium_median", "溢价率中位(%)"),
            ("premium_std", "溢价率标准差"),
            ("pos_ratio", "上涨占比"),
            ("continue_up_ratio", "连板延续率"),
            ("up_count", "涨停家数"),
        ]:
            s = df[col]
            lines.append(
                f"| {label} | {s.mean():.3f} | {s.std():.3f} | {s.min():.3f} | "
                f"{s.quantile(0.25):.3f} | {s.median():.3f} | {s.quantile(0.75):.3f} | "
                f"{s.max():.3f} |"
            )
        lines.append("")

    # H1 动量检验
    h1 = results.get("h1_momentum", {})
    lines.append("## H1: 溢价率动量自相关检验\n")
    lines.append("假设：premium(t) → premium(t+1) 存在正自相关（动量延续）\n")
    if "error" not in h1:
        lines.append(f"| 指标 | 值 | p值 | 显著性 |")
        lines.append(f"|------|-----|-----|--------|")
        sig = "**显著**" if h1.get("pearson_p", 1) < 0.05 else "不显著"
        lines.append(
            f"| Pearson r | {h1['pearson_r']:.4f} | {h1['pearson_p']:.4f} | {sig} |"
        )
        sig = "**显著**" if h1.get("spearman_p", 1) < 0.05 else "不显著"
        lines.append(
            f"| Spearman ρ | {h1['spearman_rho']:.4f} | {h1['spearman_p']:.4f} | {sig} |"
        )
        lines.append(f"| 自相关系数(lag1) | {h1['autocorr_lag1']:.4f} | — | — |")
        lines.append(f"| 方向一致率 | {h1['sign_agreement']:.2%} | — | — |")
        lines.append(f"| 样本对 | {h1['n_pairs']} | — | — |")
        lines.append("")
        if h1.get("pearson_p", 1) < 0.05 and h1.get("pearson_r", 0) > 0:
            lines.append(
                "✅ **初步结论：溢价率存在显著正自相关，动量假设成立。**"
            )
        elif h1.get("pearson_p", 1) < 0.05 and h1.get("pearson_r", 0) < 0:
            lines.append("⚠️ **溢价率存在显著负自相关（均值回复），与动量假设相反。**")
        else:
            lines.append("ℹ️ 溢价率自相关不显著，需要更多数据或更细粒度的因子构造。")
        lines.append("")

    # H2 预测涨停家数
    h2 = results.get("h2_predict_up_count", {})
    lines.append("## H2: 溢价率 → 次日涨停家数\n")
    lines.append("假设：今日溢价率越高，明日打板热情越高（涨停家数增多）\n")
    if "error" not in h2:
        lines.append(f"| 指标 | 值 | p值 | 显著性 |")
        lines.append(f"|------|-----|-----|--------|")
        sig = "**显著**" if h2.get("pearson_p", 1) < 0.05 else "不显著"
        lines.append(
            f"| Pearson r | {h2['pearson_r']:.4f} | {h2['pearson_p']:.4f} | {sig} |"
        )
        sig = "**显著**" if h2.get("spearman_p", 1) < 0.05 else "不显著"
        lines.append(
            f"| Spearman ρ | {h2['spearman_rho']:.4f} | {h2['spearman_p']:.4f} | {sig} |"
        )
        lines.append(f"| 方向命中率 | {h2['direction_hit_rate']:.2%} | — | — |")
        lines.append(f"| 样本对 | {h2['n_pairs']} | — | — |")
        lines.append("")

    # H3 状态转移
    h3 = results.get("h3_regime_transition", {})
    lines.append("## H3: 情绪状态转移持续性\n")
    lines.append("假设：溢价率高/低状态具有持续性（动量在 regime 级别存在）\n")
    if "error" not in h3:
        lines.append(f"- 状态持续概率:")
        for r, prob in h3.get("sustain_prob", {}).items():
            lines.append(f"  - {r}: {prob:.1%}")
        lines.append(f"- 整体自相关系数: {h3.get('autocorrelation', 0):.4f}")
        lines.append(f"- 状态转移矩阵:")
        for k, v in sorted(h3.get("transition_counts", {}).items()):
            lines.append(f"  - {k}: {v}次")
        lines.append("")

    # 总结
    lines.append("## 总结与下一步\n")
    lines.append(
        "### 发现\n"
        "- 如溢价率自相关显著为正 → S1动量传导逻辑可行，可进一步构建时序信号\n"
        "- 如自相关显著为负 → 溢价率是均值回复的，需用反转逻辑（涨停后卖出），而非动量\n"
        "- 如不显著 → 需要更复杂的因子构造（分连板数分层、叠加封板质量等）\n"
    )
    lines.append(
        "### 下一步\n"
        "1. **S2 封板质量领先溢价**: 将涨停股票按封板时间/封板资金分档，"
        "检验高质量封板组是否溢价更高\n"
        "2. **Regime条件化**: 在情绪周期不同阶段分别检验溢价率的动量/反转效应\n"
        "3. **兑现链检验**: 溢价率(t) → 打板资金(t+1) → 封板成功率(t+2)\n"
    )

    report = "\n".join(lines)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def write_manifest(cmd: str, args: dict[str, Any], output_dir: Path) -> None:
    manifest = {
        "run_id": output_dir.name,
        "domain": RUN_DOMAIN,
        "command": cmd,
        "parameters": args,
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
        "git_sha": os.popen("git rev-parse HEAD 2>/dev/null").read().strip(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ── 主流程 ────────────────────────────────────────────────────────────────


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """运行整个实验并返回结果字典。"""
    t0 = time.time()
    con = duckdb.connect()

    logger.info("获取交易日历...")
    cal = get_trading_calendar(con)
    logger.info(f"交易日历: {len(cal)} 日, {cal[0]} → {cal[-1]}")

    logger.info(f"提取涨停数据(最少{args.min_up_stocks}只股票/日)...")
    limit_up_df = get_limit_up_dates(con, min_stocks=args.min_up_stocks)
    logger.info(f"提取结果: {len(limit_up_df)} 行, {limit_up_df['date'].nunique()} 日")
    if len(limit_up_df) == 0:
        logger.error("无可用涨停数据，请检查数据下载状态")
        con.close()
        return {"error": "no limit-up data available"}

    dates_with_up = sorted(limit_up_df["date"].unique())
    logger.info(f"有涨停数据的日期: {dates_with_up}")

    logger.info("计算每日溢价率...")
    daily_premium = compute_daily_premium(con, limit_up_df)
    logger.info(f"溢价率计算结果: {len(daily_premium)} 日")
    if len(daily_premium) < 3:
        logger.warning(f"溢价率数据不足: {len(daily_premium)} 行")
        con.close()
        return {"error": f"insufficient premium rate data: {len(daily_premium)} rows"}

    # 打印预览
    logger.info("\n" + daily_premium.to_string())

    logger.info("H1: 溢价率动量检验...")
    h1 = test_momentum(daily_premium["premium_mean"])

    logger.info("H2: 溢价率→次日涨停家数预测...")
    h2 = test_predict_up_count(
        daily_premium["premium_mean"], daily_premium["up_count"]
    )

    logger.info("H3: 情绪状态转移...")
    df_regime = classify_regime(daily_premium)
    h3 = test_regime_transition(df_regime)

    con.close()

    elapsed = time.time() - t0
    results = {
        "run_id": args.run_id,
        "elapsed_seconds": round(elapsed, 2),
        "data_summary": {
            "limit_up_dates": len(dates_with_up),
            "effective_dates": len(daily_premium),
            "date_range": (
                f"{daily_premium['date'].min()} → {daily_premium['date'].max()}"
                if len(daily_premium) > 0
                else "N/A"
            ),
            "avg_up_count": round(float(daily_premium["up_count"].mean()), 1),
            "avg_sample_size": round(float(daily_premium["sample_size"].mean()), 1),
        },
        "h1_momentum": h1,
        "h2_predict_up_count": h2,
        "h3_regime_transition": h3,
        "daily_premium_df": daily_premium.to_dict("records"),
    }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="S1 — 溢价率动量传导验证实验"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出目录 (默认: data_cache/temp/research/s1_premium_momentum_{ts})",
    )
    parser.add_argument(
        "--min-up-stocks",
        type=int,
        default=20,
        help="每日最低涨停家数 (默认: 20)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 到 stdout",
    )
    args = parser.parse_args()

    # 输出目录
    run_id = _run_id()
    args.run_id = run_id
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"实验输出目录: {output_dir}")
    logger.info(f"参数: min_up_stocks={args.min_up_stocks}")

    results = run_experiment(args)

    if "error" in results:
        logger.error(f"实验失败: {results['error']}")
        write_manifest("s1_premium_rate_momentum", vars(args), output_dir)
        # Update manifest with failure
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            manifest["exit_code"] = 1
            manifest["error"] = results["error"]
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2)
            )
        results_summary = {"error": results["error"], "run_id": run_id}
        (output_dir / "result.json").write_text(
            json.dumps(results_summary, ensure_ascii=False, indent=2)
        )
        if args.json:
            print(json.dumps(results_summary, ensure_ascii=False))
        return 1

    # 写入报告
    report = write_report(results, output_dir)

    # 写入结构化结果
    results_export = {
        "run_id": results["run_id"],
        "elapsed_seconds": results["elapsed_seconds"],
        "data_summary": results["data_summary"],
        "h1_momentum": results["h1_momentum"],
        "h2_predict_up_count": results["h2_predict_up_count"],
        "h3_regime_transition": results["h3_regime_transition"],
        # Don't include full data frame in JSON to keep it manageable
    }
    (output_dir / "result.json").write_text(
        json.dumps(results_export, ensure_ascii=False, indent=2)
    )

    write_manifest("s1_premium_rate_momentum", vars(args), output_dir)

    if args.json:
        print(json.dumps(results_export, ensure_ascii=False))

    logger.info(f"完成! 耗时 {results['elapsed_seconds']:.1f}s")
    logger.info(f"报告: {output_dir / 'report.md'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
