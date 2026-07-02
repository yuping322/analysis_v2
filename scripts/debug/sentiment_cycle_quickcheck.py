#!/usr/bin/env python3
"""
sentiment_cycle_quickcheck.py - Sentiment Cycle Quick Check (S1)

验证 S1（溢价率动量传导）核心假设：
  1. 溢价率存在时序动量（自相关）
  2. 今日溢价率(t) -> 明日打板情绪(t+1) 有预测力
  3. 炸板率领先溢价率（封板质量作为先行信号）

限制: 东方财富 API 仅提供近 30 个交易日的涨停池数据。

用法:
  uv run python scripts/debug/sentiment_cycle_quickcheck.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import math

import akshare as ak
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("sentiment_cycle_quickcheck")


# =====================================================================
# 1. Data Fetcher — 直接使用 akshare
# =====================================================================


def fetch_one_day(date_str: str) -> dict[str, Any]:
    """Fetch all available limit-up data for a single day (YYYYMMDD)."""
    rec: dict[str, Any] = {"date": date_str}

    # Today's limit-up pool
    try:
        df = ak.stock_zt_pool_em(date=date_str)
        if df is not None and not df.empty:
            rec["limit_count"] = int(len(df))
            if "连板数" in df.columns:
                lc = df["连板数"].fillna(0).astype(int)
                rec["market_height"] = int(lc.max())
                rec["top_heights"] = sorted(lc.tolist(), reverse=True)[:5]
            if "封板资金" in df.columns:
                amt = df["封板资金"].fillna(0).astype(float)
                rec["total_limit_amount"] = round(float(amt.sum()), 2)
                rec["avg_limit_amount"] = round(float(amt.mean()), 2)
        else:
            rec["limit_count"] = 0
            rec["market_height"] = 0
            rec["top_heights"] = []
            rec["total_limit_amount"] = 0.0
            rec["avg_limit_amount"] = 0.0
    except Exception as e:
        logger.debug("stock_zt_pool_em(%s) error: %s", date_str, e)
        rec["limit_count"] = 0
        rec["market_height"] = 0
        rec["top_heights"] = []
        rec["total_limit_amount"] = 0.0
        rec["avg_limit_amount"] = 0.0

    # Yesterday's limit-up stocks' performance today (premium rate)
    try:
        df = ak.stock_zt_pool_previous_em(date=date_str)
        if df is not None and not df.empty and "涨跌幅" in df.columns:
            chg = df["涨跌幅"].astype(float).dropna()
            rec["premium_mean"] = round(float(chg.mean()), 4)
            rec["premium_median"] = round(float(chg.median()), 4)
            rec["premium_pos_ratio"] = round(float((chg > 0).mean()), 4)
            rec["premium_neg10_ratio"] = round(float((chg < -10).mean()), 4)
            rec["premium_count"] = int(len(chg))
        else:
            rec["premium_mean"] = None
            rec["premium_median"] = None
            rec["premium_pos_ratio"] = None
            rec["premium_neg10_ratio"] = None
            rec["premium_count"] = 0
    except Exception as e:
        logger.debug("stock_zt_pool_previous_em(%s) error: %s", date_str, e)
        rec["premium_mean"] = None

    # Blasted board pool
    try:
        df = ak.stock_zt_pool_zbgc_em(date=date_str)
        if df is not None and not df.empty:
            rec["blast_count"] = int(len(df))
            total = (rec.get("limit_count", 0) or 0) + rec["blast_count"]
            rec["blast_rate"] = round(rec["blast_count"] / total, 4) if total > 0 else 0.0
        else:
            rec["blast_count"] = 0
            rec["blast_rate"] = 0.0
    except Exception:
        rec["blast_count"] = 0
        rec["blast_rate"] = 0.0

    return rec


def build_date_list(n_days_back: int = 40) -> list[str]:
    """Build a list of recent weekdays (crude proxy for trading days)."""
    today = datetime.now()
    dates = []
    for i in range(n_days_back, -1, -1):
        d = today - timedelta(days=i)
        if d.weekday() < 5:  # Mon-Fri
            dates.append(d.strftime("%Y%m%d"))
    return dates


def fetch_all(n_days_back: int = 45) -> pd.DataFrame:
    """Build the daily sentiment metrics dataset from available API data."""
    dates = build_date_list(n_days_back)
    logger.info("Fetching data for %d weekdays in last %d days...", len(dates), n_days_back)

    records = []
    n = len(dates)
    for i, date_str in enumerate(dates):
        if (i + 1) % 5 == 0 or i == 0:
            logger.info("  [%d/%d] %s", i + 1, n, date_str)
        rec = fetch_one_day(date_str)
        # Only keep days with data
        if rec.get("limit_count", 0) > 0 or rec.get("premium_mean") is not None:
            records.append(rec)
        if (i + 1) % 10 == 0:
            time.sleep(0.5)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").sort_index()
    return df


# =====================================================================
# 2. Analysis
# =====================================================================


def compute_autocorr(series: pd.Series, max_lag: int = 10) -> dict[str, Any]:
    results = {}
    for lag in range(1, max_lag + 1):
        if len(series) <= lag + 2:
            continue
        corr = series.autocorr(lag=lag)
        n = len(series)
        se = 1.0 / max(np.sqrt(n - lag - 1), 1e-10)
        z = (
            np.arctanh(corr)
            if abs(corr) < 0.999
            else np.arctanh(0.999 * np.sign(corr))
        )
        p_val = 2 * (1 - stats.norm.cdf(abs(z / se))) if se > 0 else 1.0
        results[f"lag_{lag}"] = {
            "correlation": float(corr) if not np.isnan(corr) else None,
            "p_value": float(p_val),
            "significant_005": bool(p_val < 0.05) if not np.isnan(corr) else False,
        }
    return results


def compute_lead_lag(x: pd.Series, y: pd.Series, max_lead: int = 5) -> dict[str, Any]:
    results = {}
    for lead in range(0, max_lead + 1):
        if lead == 0:
            common = x.dropna().align(y.dropna(), join="inner")
            if len(common[0]) < 8:
                continue
            corr, p_val = stats.pearsonr(common[0], common[1])
            n_obs = len(common[0])
        else:
            aligned = pd.concat({"x": x.shift(lead), "y": y}, axis=1).dropna()
            if len(aligned) < 8:
                continue
            corr, p_val = stats.pearsonr(aligned["x"], aligned["y"])
            n_obs = len(aligned)
        results[f"lead_{lead}"] = {
            "correlation": float(corr) if not np.isnan(corr) else None,
            "p_value": float(p_val),
            "significant_005": bool(p_val < 0.05) if not np.isnan(corr) else False,
            "n_obs": n_obs,
        }
    return results


def run_regression(y: pd.Series, x_vars: dict[str, pd.Series]) -> dict[str, Any]:
    X = pd.DataFrame(x_vars).dropna()
    y_aligned = y[X.index]
    if len(X) < 8 or len(y_aligned) < 8:
        return {"error": f"insufficient data ({len(X)} rows)"}
    Xc = np.column_stack([np.ones(len(X)), X.values])
    coeffs, res, rank, s = np.linalg.lstsq(Xc, y_aligned.values, rcond=None)
    n, k = Xc.shape
    mse = res[0] / (n - k) if len(res) > 0 and n > k else 0.0
    se = np.sqrt(mse * np.diag(np.linalg.inv(Xc.T @ Xc)))
    t = coeffs / se if all(s_ > 0 for s_ in se) else np.zeros_like(coeffs)
    p = 2 * (1 - stats.t.cdf(np.abs(t), n - k))
    ss_total = np.sum((y_aligned - y_aligned.mean()) ** 2)
    r2 = float(1 - res[0] / ss_total) if len(res) > 0 and n > k and ss_total > 0 else None
    return {
        "r_squared": r2,
        "n_obs": n,
        "coeff_intercept": float(coeffs[0]),
        "coeff_intercept_p": float(p[0]),
        "coeffs": {
            n_: {
                "coefficient": float(coeffs[i + 1]),
                "p_value": float(p[i + 1]),
                "significant_005": bool(p[i + 1] < 0.05),
            }
            for i, n_ in enumerate(x_vars.keys())
        },
    }


def classify_regime(df: pd.DataFrame, window: int = 10) -> pd.Series:
    pm = df["premium_mean"]
    ma = pm.rolling(window, min_periods=5).mean()
    std = pm.rolling(window, min_periods=5).std()
    z = ((pm - ma) / std.replace(0, np.nan)).fillna(0)
    conds = [z < -1.5, (z >= -1.5) & (z < -0.5), (z >= -0.5) & (z < 0.5),
             (z >= 0.5) & (z < 1.5), z >= 1.5]
    return pd.Series(np.select(conds, ["ice", "warm_up", "hot", "cooling", "crash"],
                                default="hot"), index=df.index, name="regime")


def _pval_stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# =====================================================================
# 3. Reporter
# =====================================================================

def gen_report(df: pd.DataFrame, results: dict) -> str:
    lines = ["# Sentiment Cycle Quick Check — S1 Premium Rate Momentum", ""]
    lines.append(f"验证窗口: {df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}")
    lines.append(f"有效交易日: {len(df)}")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 1. Data summary
    lines.append("## 1. 数据概览\n")
    lines.append("| 指标 | 均值 | 标准差 | 最小值 | 25% | 75% | 最大值 |")
    lines.append("|------|------|--------|--------|-----|-----|--------|")
    cols = [("premium_mean", "溢价率(均值%)"), ("limit_count", "涨停家数"),
            ("market_height", "最高连板"), ("blast_rate", "炸板率"),
            ("premium_pos_ratio", "溢价为正比例"), ("premium_neg10_ratio", "跌超10%比例")]
    for c, lbl in cols:
        if c not in df.columns: continue
        s = df[c].dropna()
        if len(s) == 0: continue
        lines.append(f"| {lbl} | {s.mean():.2f} | {s.std():.2f} | {s.min():.2f} | "
                      f"{s.quantile(0.25):.2f} | {s.quantile(0.75):.2f} | {s.max():.2f} |")
    lines.append("")

    # 2. Autocorrelation
    lines.append("## 2. 溢价率自相关（动量检验）\n")
    lines.append("核心假设：溢价率存在正自相关（赚钱效应自我强化）。\n")
    acf = results.get("autocorr", {})
    if acf:
        lines.append("| Lag | 自相关系数 | p-value | 显著 |")
        lines.append("|-----|-----------|---------|------|")
        for k in sorted(acf):
            v = acf[k]
            if v.get("correlation") is None: continue
            lines.append(f"| {k.replace('lag_','Lag ')} | {v['correlation']:.4f}{_pval_stars(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'Yes' if v['significant_005'] else 'No'} |")
    lines.append("")
    j1 = _judge_acf(acf)
    lines.append(f"> {j1}\n")

    # 3. Lead-lag
    lines.append("## 3. 溢价率 -> 涨停家数 领先滞后\n")
    lines.append("S1 假设：溢价率(t) -> 涨停家数(t+1) 正相关。\n")
    ll = results.get("lead_lag", {})
    if ll:
        lines.append("| Lead | 相关 | p-value | 显著 | N |")
        lines.append("|------|------|---------|------|---|")
        for k in sorted(ll, key=lambda x: int(x.split("_")[1])):
            v = ll[k]
            if v.get("correlation") is None: continue
            lines.append(f"| {k.replace('lead_','T+')} | {v['correlation']:.4f}{_pval_stars(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'Yes' if v['significant_005'] else 'No'} | {v['n_obs']} |")
    lines.append("")
    j2 = _judge_lead(ll)
    lines.append(f"> {j2}\n")

    # 4. Regression
    lines.append("## 4. 线性回归：涨停家数 = f(溢价率t-1, 炸板率t-1)\n")
    reg = results.get("regression", {})
    if reg.get("error"):
        lines.append(f"> {reg['error']}\n")
    else:
        lines.append(f"R² = {reg.get('r_squared','N/A')}, N = {reg.get('n_obs','N/A')}\n")
        lines.append("| 变量 | 系数 | p-value | 显著 |")
        lines.append("|------|------|---------|------|")
        lines.append(f"| Intercept | {reg.get('coeff_intercept',0):.4f} | {reg.get('coeff_intercept_p',1):.4f} | - |")
        for vn, vd in reg.get("coeffs",{}).items():
            lines.append(f"| {vn} | {vd['coefficient']:.4f}{_pval_stars(vd['p_value'])} | {vd['p_value']:.4f} | {'Yes' if vd['significant_005'] else 'No'} |")
        lines.append("")
        r2 = reg.get("r_squared")
        if r2 is not None:
            lines.append("> " + ("模型有一定解释力。" if r2 > 0.10 else "模型解释力弱，但有信号。" if r2 > 0.03 else "模型几乎无解释力，线性假设不成立。") + "\n")

    # 5. Regime
    lines.append("## 5. 情绪周期状态分布\n")
    if "regime" in df.columns:
        rc = df["regime"].value_counts()
        labels = {"ice":"冰点","warm_up":"发酵","hot":"高潮","cooling":"退潮","crash":"崩溃"}
        lines.append("| 状态 | 天数 | 占比 |")
        lines.append("|------|------|------|")
        for rn in labels:
            lines.append(f"| {labels[rn]} | {rc.get(rn,0)} | {rc.get(rn,0)/max(len(df),1)*100:.1f}% |")
        lines.append("")
        lines.append("| 状态 | 平均溢价率 | 涨停家数 | 最高连板 | 炸板率 |")
        lines.append("|------|-----------|---------|---------|--------|")
        for rn in labels:
            sub = df[df["regime"]==rn]
            if len(sub)==0: continue
            lines.append(f"| {labels[rn]} | {sub['premium_mean'].mean():.2f}% | {sub['limit_count'].mean():.0f} | {sub['market_height'].mean():.1f} | {sub['blast_rate'].mean():.2f} |")
        lines.append("")

    # 6. Blast lead
    lines.append("## 6. 炸板率先行性\n")
    lines.append("检验：炸板率(t) -> 溢价率(t+1) 负相关？\n")
    bll = results.get("blast_lead_lag", {})
    if bll:
        lines.append("| Lead | 相关 | p-value | 显著 |")
        lines.append("|------|------|---------|------|")
        for k in sorted(bll, key=lambda x: int(x.split("_")[1])):
            v = bll[k]
            if v.get("correlation") is None: continue
            lines.append(f"| {k.replace('lead_','T+')} | {v['correlation']:.4f}{_pval_stars(v['p_value'])} | {v['p_value']:.4f} | {'Yes' if v['significant_005'] else 'No'} |")
        lines.append("")

    # 7. Conclusion
    lines.append("## 7. 综合结论\n")
    lines.append(f"数据说明：本实验基于东方财富免费 API 可获取的最近交易数据：")
    lines.append(f"- 涨停池 (stock_zt_pool_em): {df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')}")
    lines.append(f"- 昨日涨停今表现 (stock_zt_pool_previous_em): 同上")
    lines.append(f"- 炸板池 (stock_zt_pool_zbgc_em): 最近 30 个交易日")
    lines.append("")
    lines.append(f"> 注意：由于东方财富 API 限制，历史数据仅回溯约 30 个交易日，")
    lines.append(f"> 样本量 {len(df)} 不足以做严格统计推断，但可观察方向性信号。\n")
    for l in _verdict(results, df):
        lines.append(l)
    lines.append("")
    return "\n".join(lines)


def _judge_acf(acf: dict) -> str:
    l1 = acf.get("lag_1", {})
    if l1.get("correlation") is None:
        return "数据不足以判断自相关。"
    r = l1["correlation"]
    if l1.get("significant_005"):
        return f"溢价率 Lag-1 自相关 = {r:.4f}* — 存在日频动量，自反馈基础成立。"
    return f"溢价率 Lag-1 自相关 = {r:.4f} — 不显著，日频动量较弱。"


def _judge_lead(ll: dict) -> str:
    l0 = ll.get("lead_0", {})
    l1 = ll.get("lead_1", {})
    l2 = ll.get("lead_2", {})
    parts = []
    for ld, nm in [(l0, "同期"), (l1, "T+1"), (l2, "T+2")]:
        if ld.get("correlation") is not None:
            parts.append(f"{nm}: r={ld['correlation']:.4f}{'*' if ld['significant_005'] else ''}")
    if not parts:
        return "数据不足。"
    if l1.get("significant_005") and l1["correlation"] > 0:
        return f"T+1 显著正相关! 溢价率对次日打板情绪有预测力。{' | '.join(parts)}"
    if l1.get("significant_005") and l1["correlation"] < 0:
        return f"T+1 显著负相关（高潮即退潮）。{' | '.join(parts)}"
    return f"T+1 不显著，但同期相关可能反映今日关联。{' | '.join(parts)}"


def _verdict(results: dict, df: pd.DataFrame) -> list[str]:
    acf = results.get("autocorr", {})
    ll = results.get("lead_lag", {})
    reg = results.get("regression", {})
    tags = []
    l1 = acf.get("lag_1", {})
    if l1.get("significant_005") and l1.get("correlation", 0) > 0.10:
        tags.append(("PASS", "溢价率动量存在"))
    elif l1.get("significant_005"):
        tags.append(("WEAK", "溢价率动量弱"))
    else:
        tags.append(("FAIL", "溢价率动量不显著"))

    p1 = ll.get("lead_1", {})
    if p1.get("significant_005") and p1.get("correlation", 0) > 0.05:
        tags.append(("PASS", "溢价率->次日涨停有预测力"))
    elif p1.get("significant_005"):
        tags.append(("WEAK", "预测力弱"))
    elif p1.get("correlation") is not None and p1["correlation"] < 0:
        tags.append(("INV", "溢价率高反减少涨停(反向)"))
    else:
        tags.append(("FAIL", "无预测力"))

    r2 = reg.get("r_squared")
    if r2 is not None:
        tags.append(("WEAK" if r2 > 0.03 else "FAIL", f"R²={r2:.3f}"))

    lines = []
    icon = {"PASS": "+", "WEAK": "~", "FAIL": "-", "INV": "!"}
    for t, msg in tags:
        lines.append(f"- [{icon[t]}] {msg}")
    lines.append("")

    n_good = sum(1 for t, _ in tags if t in ("PASS",))
    if n_good >= 2:
        lines.append("**判断: S1 溢价率动量传导假设有初步支持，建议进入下一阶段。**")
    elif n_good >= 1:
        lines.append("**判断: S1 部分支持，但信号偏弱，建议 regime 条件化后再评估。**")
    else:
        lines.append("**判断: S1 线性框架下未观察到显著信号，需检查非线性/日内/池定义。**")

    lines.append("")
    lines.append("> **注意**: 样本量有限 (N={df_len})，以上结论仅作方向参考。".format(df_len=len(df)))
    lines.append("> 完整验证需获取更长周期的限价接池数据（tushare/joinquant 等商业数据源）。")
    lines.append("> 若线性传导不成立，方案中的 regime 分层 IC 和截面选股可能仍是正确的路径。")
    return lines


# =====================================================================
# Main
# =====================================================================

def main() -> int:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # Run ID
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"s1_quickcheck_{ts}_{uuid.uuid4().hex[:6]}"

    from analysis_v2.core.config import TEMP_REPORTS_DIR
    output_dir = TEMP_REPORTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run ID: %s  Output: %s", run_id, output_dir)

    # Fetch data
    df = fetch_all(n_days_back=45)
    if df.empty:
        logger.error("No data fetched")
        return 1

    logger.info("Dataset: %d rows x %d cols", len(df), len(df.columns))
    df.to_parquet(output_dir / "sentiment_metrics.parquet")

    # Clean
    df_clean = df.dropna(subset=["premium_mean"]).copy()
    logger.info("Rows with premium data: %d", len(df_clean))

    # Analysis
    res: dict[str, Any] = {}
    res["summary"] = {
        "date_range": f"{df_clean.index[0].strftime('%Y-%m-%d')} -> {df_clean.index[-1].strftime('%Y-%m-%d')}",
        "n_trading_days": len(df_clean), "n_total": len(df), "run_id": run_id,
    }

    res["autocorr"] = compute_autocorr(df_clean["premium_mean"], max_lag=10)
    res["lead_lag"] = compute_lead_lag(df_clean["premium_mean"], df_clean["limit_count"], max_lead=5)
    if "blast_rate" in df_clean.columns:
        res["blast_lead_lag"] = compute_lead_lag(df_clean["blast_rate"], df_clean["premium_mean"], max_lead=5)
    res["regression"] = run_regression(
        df_clean["limit_count"],
        {"premium_t-1": df_clean["premium_mean"].shift(1), "blast_t-1": df_clean["blast_rate"].shift(1)},
    )
    res["regime"] = {"window": 10}
    regime = classify_regime(df_clean, window=10)
    df_clean["regime"] = regime
    res["regime"]["distribution"] = regime.value_counts().to_dict()

    res["timetaken_s"] = time.time() - t0

    # Save
    report = gen_report(df_clean, res)
    (output_dir / "report.md").write_text(report)
    (output_dir / "result.json").write_text(
        json.dumps(res, indent=2, default=str, ensure_ascii=False))
    (output_dir / "manifest.json").write_text(
        json.dumps({"run_id": run_id, "domain": "research", "command": "sentiment_cycle_quickcheck",
                     "exit_code": 0, "timetaken_s": round(res["timetaken_s"], 1),
                     "timestamp": datetime.now().isoformat()}, indent=2))

    # Summary
    elapsed = time.time() - t0
    logger.info("Done in %.1fs", elapsed)
    print(f"\n--- Results: {output_dir} ---\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
