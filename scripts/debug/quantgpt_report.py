#!/usr/bin/env python3
"""QuantGPT 因子接入完整评估 — 可复现的最终报告

从原始数据加载 → 因子IC计算 → 多方案回测 → 汇总报告。
所有结果保存在 output/research/quantgpt_report/，附带完整日志。

用法:
    uv run python scripts/debug/quantgpt_report.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("output/research/quantgpt_report/run.log", mode="w")],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

QUANTGPT_OUTPUT = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output")
OUTPUT_DIR = PROJECT_ROOT / "output" / "research" / "quantgpt_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
N_TOP = 50
INITIAL = 1_000_000
COMMISSION = 0.0003

# 所有因子列（排除元数据列）
META_COLS = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount", "Unnamed: 0"}

# 需要剔除的动量类因子（IC持续为负）
MOMENTUM_KEYWORDS = ["动量", "Mom", "趋势", "长期"]

# Pool配置
POOL_CONFIGS = {
    "csi500": QUANTGPT_OUTPUT / "v2_factors_weekly_csi500",
    "hs300": QUANTGPT_OUTPUT / "v2_factors_weekly_hs300",
    "csi1000": QUANTGPT_OUTPUT / "v2_factors_weekly_csi1000",
    "sz50": QUANTGPT_OUTPUT / "v2_factors_weekly_sz50",
    "csi2000": QUANTGPT_OUTPUT / "v2_factors_weekly_csi2000",
    "all_a": QUANTGPT_OUTPUT / "v2_factors_weekly_all_a",
}


# =====================================================================
# 数据加载
# =====================================================================
def load_pool(pool: str) -> pd.DataFrame:
    """加载一个池子的全部周频因子数据。"""
    d = POOL_CONFIGS[pool]
    chunks = []
    for f in sorted(d.iterdir()):
        if not f.name.endswith(".csv") or "manifest" in f.name:
            continue
        df = pd.read_csv(f)
        if "stock_id" not in df.columns and "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["stock_id"] = df["stock_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"])
        chunks.append(df)
    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(subset=["stock_id", "date"], keep="last")
    full = full.sort_values(["date", "stock_id"]).reset_index(drop=True)
    return full


def get_factor_cols(df: pd.DataFrame) -> list[str]:
    """获取因子列名列表。"""
    return sorted(set(df.columns) - META_COLS)


def filter_low_missing(df: pd.DataFrame, cols: list[str], threshold: float = 0.50) -> list[str]:
    """筛选缺失率低于阈值的因子。"""
    return [c for c in cols if df[c].isna().mean() < threshold]


# =====================================================================
# 因子IC计算
# =====================================================================
def compute_factor_ics(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """计算每个因子的全周期截面 rank IC。"""
    records = []
    for c in cols:
        ic_list = []
        for date, g in df.groupby("date", sort=True):
            x = g[[c, "pchg"]].dropna()
            if len(x) < 10:
                continue
            r, _ = stats.spearmanr(x[c], x["pchg"])
            if not np.isnan(r):
                ic_list.append(r)
        mean_ic = float(np.mean(ic_list)) if ic_list else 0.0
        std_ic = float(np.std(ic_list)) if ic_list else 0.0
        ir = mean_ic / std_ic if std_ic > 1e-8 else 0.0
        ic_positive = sum(1 for i in ic_list if i > 0)
        ic_total = len(ic_list)
        records.append({
            "factor": c,
            "ic_mean": round(mean_ic, 6),
            "ic_std": round(std_ic, 6),
            "ic_ir": round(ir, 4),
            "ic_positive_pct": round(ic_positive / ic_total * 100, 1) if ic_total > 0 else 0.0,
            "n_dates": ic_total,
        })
    return pd.DataFrame(records).sort_values("ic_mean", ascending=False)


def is_momentum_factor(name: str) -> bool:
    return any(k in name for k in MOMENTUM_KEYWORDS)


# =====================================================================
# 回测引擎
# =====================================================================
def run_backtest(
    df: pd.DataFrame,
    cols: list[str],
    *,
    monthly: bool = True,
    n_top: int = N_TOP,
    commission: float = COMMISSION,
    impact: float = 0.001,
) -> tuple[pd.Series, pd.Series, pd.Series, list[float], dict]:
    """通用回测引擎。

    Parameters
    ----------
    df : 因子数据（含 stock_id, date, pchg, close + 因子列）
    cols : 使用的因子列表
    monthly : True=月频调仓, False=周频调仓
    commission : 单边佣金费率
    impact : 单边冲击成本

    Returns
    -------
    (ret, bm_ret, exc_ret, portfolio_values, trade_stats)
    """
    # 构建 alpha score（等权rank合成）
    meta_cols = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount", "alpha"}
    available_cols = [c for c in cols if c in df.columns]
    if not available_cols:
        raise ValueError("No valid factor columns")

    df = df.copy()
    rank_list = [df.groupby("date", sort=True)[c].rank(pct=True).fillna(0.5) for c in available_cols]
    df["alpha"] = sum(rank_list) / len(rank_list)

    # pivot
    alpha_w = df.pivot_table(index="date", columns="stock_id", values="alpha", aggfunc="first")
    close_w = df.pivot_table(index="date", columns="stock_id", values="close", aggfunc="first").ffill()

    common_cols = close_w.columns.intersection(alpha_w.columns)
    close_w = close_w[common_cols]
    alpha_w = alpha_w[common_cols]
    common_idx = close_w.index.intersection(alpha_w.index)
    close_w = close_w.loc[common_idx]
    alpha_w = alpha_w.loc[common_idx]

    bm = close_w.pct_change().mean(axis=1).fillna(0)

    # 调仓日
    if monthly:
        months = common_idx.to_period("M").unique()
        rebal_dates = {common_idx[common_idx.to_period("M") == m][0] for m in months}
    else:
        rebal_dates = set(common_idx[1:])

    pv = [INITIAL]
    last_top = []
    churn_log = []
    trade_log = []

    for i in range(1, len(common_idx)):
        prev, curr = common_idx[i - 1], common_idx[i]
        is_rebal = curr in rebal_dates or not last_top

        if is_rebal:
            top = alpha_w.loc[prev].dropna().sort_values(ascending=False).head(n_top).index.tolist()
            if last_top:
                churn = 1 - len(set(top) & set(last_top)) / max(len(top), 1)
                churn_log.append(churn)
            else:
                churn_log.append(1.0)

            trade_log.append({
                "date": str(curr.date()),
                "churn": round(churn_log[-1], 3),
                "n_kept": len(set(top) & set(last_top)) if last_top else 0,
                "n_new": len(set(top) - set(last_top)) if last_top else len(top),
            })
            last_top = top
        else:
            top = last_top

        if not top:
            pv.append(pv[-1])
            continue

        pp = close_w.loc[prev, top].values.astype(float)
        pc = close_w.loc[curr, top].values.astype(float)
        valid = ~(np.isnan(pp) | np.isnan(pc))
        if valid.sum() < 5:
            pv.append(pv[-1])
            continue

        r = np.mean(pc[valid] / pp[valid] - 1)

        # 交易成本
        if churn_log:
            cost = churn_log[-1] * (commission * 2 + impact)
        else:
            cost = 0
        pv.append(pv[-1] * (1 + r - cost))

    ret = pd.Series([pv[i] / pv[i - 1] - 1 for i in range(1, len(pv))], index=common_idx[1:])
    bm_ret = bm.loc[ret.index]
    exc_ret = ret - bm_ret

    trade_stats = {
        "avg_churn": round(float(np.mean(churn_log) * 100), 1) if churn_log else 0,
        "n_rebal": len(trade_log),
        "trade_log": trade_log,
    }

    return ret, bm_ret, exc_ret, pv, trade_stats


# =====================================================================
# 指标计算
# =====================================================================
def compute_metrics(ret: pd.Series, bm_ret: pd.Series, pv: list[float]) -> dict:
    """从收益率序列计算全套指标。"""
    exc = ret - bm_ret
    tr = pv[-1] / pv[0] - 1
    ny = len(ret) / 52
    ar = (1 + tr) ** (1 / ny) - 1 if ny > 0 else 0
    vol = ret.std() * np.sqrt(52)
    sh = ar / vol if vol > 0 else 0
    dd = min(pv / np.maximum.accumulate(pv) - 1)
    cal = ar / abs(dd) if dd != 0 else 0
    win = (ret > 0).mean()

    # Alpha/Beta via regression
    valid = bm_ret.notna() & ret.notna()
    if valid.sum() > 10:
        slope, intercept, _, _, _ = stats.linregress(bm_ret[valid], ret[valid])
    else:
        slope, intercept = 0.0, 0.0

    te = exc.std() * np.sqrt(52)
    ir = exc.mean() * 52 / te if te > 0 else 0

    # 逐年
    yearly = {}
    for year in range(ret.index.year.min(), ret.index.year.max() + 1):
        y_ret = ret[ret.index.year == year]
        if len(y_ret) == 0:
            continue
        y_bm = bm_ret.loc[y_ret.index]
        sr = (1 + y_ret).prod() - 1
        br = (1 + y_bm).prod() - 1
        er = (1 + (y_ret - y_bm)).prod() - 1
        yearly[str(year)] = {
            "strategy_pct": round(sr * 100, 2),
            "benchmark_pct": round(br * 100, 2),
            "excess_pct": round(er * 100, 2),
            "sharpe": round((y_ret.mean() * 52) / (y_ret.std() * np.sqrt(52)), 4) if y_ret.std() > 0 else 0,
            "n_weeks": len(y_ret),
        }

    return {
        "total_return_pct": round(tr * 100, 2),
        "annual_return_pct": round(ar * 100, 2),
        "sharpe": round(sh, 4),
        "max_dd_pct": round(abs(dd) * 100, 2),
        "calmar": round(cal, 4),
        "win_rate_pct": round(win * 100, 1),
        "alpha_annual_pct": round(intercept * 52 * 100, 2),
        "beta": round(slope, 4),
        "info_ratio": round(ir, 4),
        "volatility_pct": round(vol * 100, 2),
        "yearly": yearly,
    }


# =====================================================================
# 主流程
# =====================================================================
def main():
    t0 = time.time()
    logger.info("=" * 80)
    logger.info("QuantGPT 因子接入完整评估 — 可复现报告")
    logger.info("=" * 80)

    results = []

    # ---- Step 1: 加载 csi500 数据 ----
    logger.info("\n[Step 1] 加载数据...")
    df = load_pool("csi500")
    all_cols = get_factor_cols(df)
    good_cols = filter_low_missing(df, all_cols)
    logger.info("  csi500: %d 行, %d 股票, %d 周, %d 因子列 (有效 %d)",
                len(df), df["stock_id"].nunique(), df["date"].nunique(), len(all_cols), len(good_cols))

    meta_cols = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount", "alpha"}

    # ---- Step 2: 因子IC分析 ----
    logger.info("\n[Step 2] 因子 IC 分析...")
    ic_df = compute_factor_ics(df, good_cols)
    ic_df.to_csv(OUTPUT_DIR / "factor_ics.csv", index=False)

    pos_cols = ic_df[ic_df["ic_mean"] > 0]["factor"].tolist()
    strong_cols = ic_df[ic_df["ic_mean"] >= 0.02]["factor"].tolist()
    non_mom_cols = [r["factor"] for _, r in ic_df.iterrows() if not is_momentum_factor(r["factor"])]
    non_mom_pos = [c for c in non_mom_cols if c in pos_cols]

    logger.info("  全因子: %d", len(good_cols))
    logger.info("  正IC: %d", len(pos_cols))
    logger.info("  强因子(IC>=0.02): %d", len(strong_cols))
    logger.info("  非动量: %d", len(non_mom_cols))
    logger.info("  非动量+正IC: %d", len(non_mom_pos))

    # Top15 因子
    logger.info("\n  Top10 因子:")
    for _, r in ic_df.head(10).iterrows():
        logger.info("    IC=%6.4f  IR=%5.2f  %s", r["ic_mean"], r["ic_ir"], r["factor"])

    # ---- Step 3: 所有方案回测 ----
    logger.info("\n[Step 3] 回测所有方案...")

    schemes = {
        # (name, cols, monthly)
        "A1_仅正IC_周频": (pos_cols, False),
        "A2_仅正IC_月频": (pos_cols, True),
        "B1_强因子(IC≥0.02)_周频": (strong_cols, False),
        "B2_强因子(IC≥0.02)_月频": (strong_cols, True),
        "C1_全因子_周频": (good_cols, False),
        "C2_全因子_月频": (good_cols, True),
        "D1_非动量_周频": (non_mom_cols, False),
        "D2_非动量_月频": (non_mom_cols, True),
    }

    for name, (cols, monthly) in schemes.items():
        logger.info("  运行: %s (因子=%d, %s)", name, len(cols), "月频" if monthly else "周频")
        try:
            ret, bm_ret, exc_ret, pv, trade_stats = run_backtest(
                df, cols, monthly=monthly,
            )
            metrics = compute_metrics(ret, bm_ret, pv)
            metrics["name"] = name
            metrics["n_factors"] = len(cols)
            metrics["monthly"] = monthly
            metrics["avg_churn_pct"] = trade_stats["avg_churn"]
            results.append(metrics)
        except Exception as e:
            logger.error("  %s 失败: %s", name, e)

    # ---- Step 4: 汇总表格 ----
    logger.info("\n[Step 4] 汇总...")

    summary_cols = ["name", "annual_return_pct", "sharpe", "max_dd_pct", "calmar",
                    "win_rate_pct", "info_ratio", "volatility_pct", "n_factors", "avg_churn_pct"]
    summary_df = pd.DataFrame(results)[summary_cols].sort_values("sharpe", ascending=False)
    summary_df.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    logger.info("\n%s", "=" * 100)
    logger.info("方案排名 (按夏普)")
    logger.info("%s", "=" * 100)
    for _, r in summary_df.iterrows():
        freq = "月频" if any("月频" in x["name"] for x in results) else "周频"
        logger.info("  %s", "  ".join(str(v) for v in r.values))

    print("\n" + "=" * 100)
    print("最终方案排名")
    print("=" * 100)
    print(summary_df.to_string(index=False))

    # ---- Step 5: 保存完整结果 ----
    full_results = []
    for r in results:
        full_results.append({k: v for k, v in r.items() if k != "yearly"})
        # 逐年单独保存
        yearly_path = OUTPUT_DIR / f"yearly_{r['name']}.json"
        with open(yearly_path, "w") as f:
            json.dump(r.get("yearly", {}), f, indent=2)

    with open(OUTPUT_DIR / "all_results.json", "w") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)

    # ---- Step 6: 最佳方案逐年明细 ----
    best_name = summary_df.iloc[0]["name"]
    best = [r for r in results if r["name"] == best_name][0]
    logger.info("\n最佳方案: %s", best_name)
    logger.info("  年化: %.2f%%, 夏普: %.4f, 回撤: %.2f%%",
                best["annual_return_pct"], best["sharpe"], best["max_dd_pct"])
    logger.info("  逐年:")
    for year in sorted(best.get("yearly", {}).keys()):
        y = best["yearly"][year]
        logger.info("    %s: 策略=%.2f%%, 基准=%.2f%%, 超额=%.2f%%",
                    year, y["strategy_pct"], y["benchmark_pct"], y["excess_pct"])

    elapsed = time.time() - t0
    logger.info("\n完成! 耗时 %.1f 秒", elapsed)
    logger.info("结果保存至: %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
