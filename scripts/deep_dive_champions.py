"""17 个 champion 因子的深度评估脚本。

对每个 champion 跑:
  - IC / IR / t-stat / p-value
  - 分组收益（5 分组）
  - 多空收益
  - 多空夏普 / 最大回撤
  - IC 衰减 / IC 稳定性（滚动 60d IR）
  - 与 close/volume 的相关性

输出: data_cache/temp/evaluation/full_scan_20260708/deep_dive/<factor>/report.md
     data_cache/temp/evaluation/full_scan_20260708/deep_dive/<factor>/metrics.json

Usage:
    python3 scripts/deep_dive_champions.py
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

# 静音噪声
logging.getLogger().setLevel(logging.CRITICAL)
for n in ("FactorCache", "analysis_v2", "analysis_v2.core", "pyarrow"):
    logging.getLogger(n).setLevel(logging.CRITICAL)
    logging.getLogger(n).propagate = False
warnings.filterwarnings("ignore")

logger = logging.getLogger("deep_dive")
logger.setLevel(logging.INFO)
logger.propagate = False
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_fh = logging.FileHandler("logs/deep_dive.log")
_fh.setFormatter(_fmt)
import sys

_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_fh)
logger.addHandler(_sh)

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

START = "2026-01-05"
END = "2026-06-30"
REGISTRY_PATH = Path("data_cache/temp/champions/champions_registry.json")
OUT_BASE = Path("data_cache/temp/evaluation/full_scan_20260708/deep_dive")
OUT_BASE.mkdir(parents=True, exist_ok=True)


def safe_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """两个面板的截面相关：flatten 后做 spearman."""
    if a.empty or b.empty:
        return float("nan")
    common_d = a.index.intersection(b.index)
    common_s = a.columns.intersection(b.columns)
    if len(common_d) < 5 or len(common_s) < 30:
        return float("nan")
    x = a.loc[common_d, common_s].stack()
    y = b.loc[common_d, common_s].stack()
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(x.corr(y, method="spearman"))


def evaluate_one(
    cache: FactorCache,
    evaluator: FactorEval,
    name: str,
    rets: pd.DataFrame,
    close: pd.DataFrame,
    vol: pd.DataFrame,
) -> dict:
    """对单个因子做深度评估."""
    out_dir = OUT_BASE / name
    out_dir.mkdir(parents=True, exist_ok=True)

    f = cache.get(name, START, END)
    if f is None or f.empty:
        logger.warning(f"{name}: no factor data")
        return {"factor": name, "error": "no factor data"}

    # 对齐
    common_d = f.index.intersection(rets.index)
    common_s = f.columns.intersection(rets.columns)
    if len(common_d) < 10 or len(common_s) < 30:
        logger.warning(
            f"{name}: insufficient alignment ({len(common_d)} dates, {len(common_s)} stocks)"
        )
        return {
            "factor": name,
            "error": f"insufficient alignment ({len(common_d)}d, {len(common_s)}s)",
        }

    f_aligned = f.loc[common_d, common_s]
    r_aligned = rets.loc[common_d, common_s]

    # ── IC metrics ──
    try:
        ic_series = evaluator.ic(f_aligned, r_aligned)
        ic_summary = evaluator.ic_summary(ic_series)
    except Exception as e:
        logger.warning(f"{name}: IC failed - {e}")
        ic_series = pd.Series(dtype=float)
        ic_summary = {}

    # ── Quality ──
    try:
        quality = evaluator.quality(f_aligned)
    except Exception:
        quality = {}

    # ── Group returns ──
    try:
        groups = evaluator.group_returns(f_aligned, r_aligned, n_groups=5)
    except Exception as e:
        logger.warning(f"{name}: group returns failed - {e}")
        groups = pd.DataFrame()

    # ── Long-short (already daily returns) ──
    try:
        ls = evaluator.long_short(f_aligned, r_aligned)
        ls = ls.dropna() if hasattr(ls, "dropna") else ls
    except Exception as e:
        logger.warning(f"{name}: long-short failed - {e}")
        ls = pd.Series(dtype=float)

    # ── Sharpe / MaxDD on long-short daily returns ──
    sharpe = float("nan")
    max_dd = float("nan")
    ann_ret = float("nan")
    if not ls.empty and len(ls) > 5:
        daily_ret = ls  # long_short returns daily returns directly
        if daily_ret.std() > 0:
            sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252))
        cum = (1 + daily_ret).cumprod()
        if len(cum) > 0:
            running_max = cum.expanding().max()
            drawdown = (cum - running_max) / running_max.replace(0, np.nan)
            max_dd = float(drawdown.min())
            ann_ret = (
                float(cum.iloc[-1] ** (252 / len(cum)) - 1)
                if cum.iloc[-1] > 0 and len(cum) > 1
                else float("nan")
            )

    # ── Rolling IC IR (60d) ──
    rolling_ir_60d = float("nan")
    if len(ic_series) >= 60:
        rolling_ir = (
            ic_series.rolling(60)
            .apply(lambda x: x.mean() / x.std() if x.std() > 0 else 0, raw=False)
            .dropna()
        )
        if not rolling_ir.empty:
            rolling_ir_60d = float(rolling_ir.mean())

    # ── Correlation with close/volume (cross-sectional) ──
    corr_close = safe_corr(f_aligned, close.loc[common_d, common_s])
    corr_volume = safe_corr(f_aligned, vol.loc[common_d, common_s])

    # ── IC decay (lag 1, 5, 10, 20) ──
    decay = {}
    for lag in [1, 5, 10, 20]:
        try:
            r_lag = rets.shift(-lag).loc[common_d, common_s]
            ic_lag = evaluator.ic(f_aligned, r_lag)
            decay[f"lag_{lag}"] = (
                float(ic_lag.mean()) if hasattr(ic_lag, "mean") else float("nan")
            )
        except Exception:
            decay[f"lag_{lag}"] = float("nan")

    # ── Group returns summary ──
    grp_summary = {}
    if not groups.empty:
        try:
            if isinstance(groups, pd.DataFrame) and "mean" in groups.columns:
                # facade.group_returns returns DataFrame with index=group, columns=[mean,std,sharpe,...]
                grp_summary = {
                    str(g): float(groups.loc[g, "mean"]) for g in groups.index
                }
                if len(groups) >= 2:
                    grp_summary["long_short"] = float(
                        groups.loc[groups.index[-1], "mean"]
                        - groups.loc[groups.index[0], "mean"]
                    )
        except Exception as e:
            logger.warning(f"{name}: group summary failed - {e}")

    # ── 写 metrics + report ──
    metrics = {
        "factor": name,
        "n_dates": len(common_d),
        "n_stocks": len(common_s),
        "ic_mean": float(
            ic_summary.get("mean_ic", ic_summary.get("ic_mean", np.nan))
            if ic_summary
            else np.nan
        ),
        "ic_std": float(
            ic_summary.get("std_ic", ic_summary.get("ic_std", np.nan))
            if ic_summary
            else np.nan
        ),
        "ic_ir": float(
            ic_summary.get("ir", ic_summary.get("ic_ir", np.nan))
            if ic_summary
            else np.nan
        ),
        "t_stat": float(ic_summary.get("t_stat", np.nan) if ic_summary else np.nan),
        "p_value": float(ic_summary.get("p_value", np.nan) if ic_summary else np.nan),
        "ic_pos_ratio": float(
            ic_summary.get("ic_positive_ratio", ic_summary.get("pos_pct", np.nan))
            if ic_summary
            else np.nan
        ),
        "rolling_ir_60d": rolling_ir_60d,
        "coverage": float(quality.get("coverage", np.nan) if quality else np.nan),
        "nan_ratio": float(quality.get("nan_ratio", np.nan) if quality else np.nan),
        "long_short_sharpe": sharpe,
        "long_short_max_dd": max_dd,
        "long_short_annual_return": ann_ret,
        "corr_with_close": corr_close,
        "corr_with_volume": corr_volume,
        "ic_decay": decay,
        "group_returns": grp_summary,
    }

    with open(out_dir / "metrics.json", "w") as fp:
        json.dump(metrics, fp, indent=2, default=str)

    # ── Markdown report ──
    md = [
        f"# {name} — 深度评估报告\n",
        f"**周期**: {START} ~ {END}\n",
        f"**覆盖**: {len(common_d)} 交易日 × {len(common_s)} 标的\n\n",
        "## 1. IC 指标\n\n",
        "| 指标 | 值 |\n|---|---|\n",
        f"| IC mean | {metrics['ic_mean']:.4f} |\n",
        f"| IC std | {metrics['ic_std']:.4f} |\n",
        f"| IC IR | {metrics['ic_ir']:.3f} |\n",
        f"| t-stat | {metrics['t_stat']:.2f} |\n",
        f"| p-value | {metrics['p_value']:.4f} |\n",
        f"| IC positive ratio | {metrics['ic_pos_ratio']:.2%} |\n",
        f"| 60d 滚动 IR 均值 | {metrics['rolling_ir_60d']:.3f} |\n\n",
        "## 2. 数据质量\n\n",
        "| 指标 | 值 |\n|---|---|\n",
        f"| coverage | {metrics['coverage']:.2%} |\n",
        f"| NaN ratio | {metrics['nan_ratio']:.2%} |\n\n",
        "## 3. 多空收益\n\n",
        "| 指标 | 值 |\n|---|---|\n",
        f"| 年化收益 | {metrics['long_short_annual_return']:.2%} |\n",
        f"| 夏普比 | {metrics['long_short_sharpe']:.3f} |\n",
        f"| 最大回撤 | {metrics['long_short_max_dd']:.2%} |\n\n",
        "## 4. IC 衰减\n\n",
        "| Lag | IC |\n|---|---|\n",
    ]
    for lag, val in metrics["ic_decay"].items():
        md.append(f"| {lag} | {val:.4f} |\n")
    md.append("\n## 5. 与市场因子相关性\n\n")
    md.append("| 因子 | Spearman 相关 |\n|---|---|\n")
    md.append(f"| close | {metrics['corr_with_close']:.4f} |\n")
    md.append(f"| volume | {metrics['corr_with_volume']:.4f} |\n\n")
    md.append("\n## 6. 分组收益\n\n")
    if grp_summary:
        md.append("| 分组 | 平均日收益 |\n|---|---|\n")
        for k, v in grp_summary.items():
            md.append(f"| {k} | {v:.4%} |\n")
    else:
        md.append("_分组数据不可用_\n")

    (out_dir / "report.md").write_text("".join(md))

    return metrics


def main() -> None:
    registry = json.loads(REGISTRY_PATH.read_text())
    champions = registry["full_scan_20260708"]["champions"]
    logger.info(f"Deep-diving {len(champions)} champions...")

    cache = FactorCache()
    evaluator = FactorEval()

    # 加载市场数据一次
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    vol = ohlcv["volume"]
    rets = close.pct_change().shift(-1).fillna(0)
    logger.info(f"Market: {close.shape}")

    all_metrics = []
    for i, c in enumerate(champions):
        name = c["name"]
        logger.info(f"\n[{i + 1}/{len(champions)}] {name}")
        try:
            m = evaluate_one(cache, evaluator, name, rets, close, vol)
            all_metrics.append(m)
            logger.info(
                f"  IC={m.get('ic_mean', float('nan')):.4f}  IR={m.get('ic_ir', float('nan')):.3f}  "
                f"Sharpe={m.get('long_short_sharpe', float('nan')):.3f}  "
                f"MaxDD={m.get('long_short_max_dd', float('nan')):.2%}"
            )
        except Exception as e:
            logger.error(f"  {name}: {e}")
            all_metrics.append({"factor": name, "error": str(e)[:200]})

    # ── 汇总报告 ──
    summary_path = OUT_BASE / "_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    # 排序表格
    md = [
        "# 17 Champion 深度评估汇总\n",
        f"**周期**: {START} ~ {END}\n\n",
        "| Rank | Factor | IC Mean | IC IR | t-stat | L/S Sharpe | L/S MaxDD | Coverage | 滚动 60d IR |\n",
        "|------|--------|---------|--------|--------|-----------|-----------|----------|------------|\n",
    ]
    valid = [m for m in all_metrics if "ic_mean" in m]
    valid.sort(key=lambda x: abs(x.get("ic_ir", 0) or 0), reverse=True)
    for i, m in enumerate(valid):
        md.append(
            f"| {i + 1} | {m['factor']} | {m['ic_mean']:.4f} | {m['ic_ir']:.3f} | "
            f"{m['t_stat']:.2f} | {m['long_short_sharpe']:.3f} | "
            f"{m['long_short_max_dd']:.2%} | {m['coverage']:.2%} | "
            f"{m['rolling_ir_60d']:.3f} |\n"
        )
    md.append("\n## 多重共线性矩阵 (因子之间 IC sortOrder 相关)\n\n")
    md.append("> 基于 IC 序列的相关性，|corr| > 0.9 视为高度冗余\n\n")

    # IC 序列两两相关
    ic_dict = {}
    for m in valid:
        name = m["factor"]
        try:
            f = cache.get(name, START, END)
            if f is not None and not f.empty:
                cd = f.index.intersection(rets.index)
                cs = f.columns.intersection(rets.columns)
                ic = evaluator.ic(f.loc[cd, cs], rets.loc[cd, cs])
                if not ic.empty:
                    ic_dict[name] = ic
        except Exception:
            pass

    if len(ic_dict) >= 2:
        ic_df = pd.DataFrame(ic_dict)
        corr = ic_df.corr(method="spearman")
        md.append("| | " + " | ".join(corr.columns) + " |\n")
        md.append("|---|" + "|".join(["---"] * len(corr.columns)) + "|\n")
        for row_name in corr.index:
            row_vals = " | ".join(f"{corr.loc[row_name, c]:.2f}" for c in corr.columns)
            md.append(f"| {row_name} | {row_vals} |\n")

    (OUT_BASE / "_summary.md").write_text("".join(md))
    logger.info(f"\n=== Summary written ===\n  {OUT_BASE / '_summary.md'}")
    logger.info(f"  Individual reports: {OUT_BASE}/<factor>/report.md")


if __name__ == "__main__":
    main()
