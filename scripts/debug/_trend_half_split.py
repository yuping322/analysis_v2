"""计算因子在前/后半段窗口的 IC-IR 趋势。

用于 full_eval HTML 表的"趋势列"：把整个评估窗口按日期中点分两半，分别
算 IC、IC-IR，对比 H2 vs H1 看因子是否"越来越有用"。

用法（独立运行，会写出 CSV）：
    uv run python3 scripts/debug/_trend_half_split.py \
        --eval-dir data_cache/temp/evaluation/evaluation_full-scan_20260723_155845_63b4f7 \
        --top-n 50 \
        --start 2026-01-05 --end 2026-07-21 \
        --out /tmp/trend.csv

API 调用：
    from scripts.debug._trend_half_split import compute_trend_for_factors
    trend_df = compute_trend_for_factors(
        factor_names, results_p1_df, start, end, top_n=50
    )
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 评估窗口复用 _full_eval_v5 默认
DEFAULT_START = "2026-01-05"
DEFAULT_END = "2026-07-21"


def _safe_ic_stats(ic_series: pd.Series) -> tuple[float, float]:
    """从 IC 序列算 (mean_ic, ic_ir)。空或全 NaN → (nan, nan)。"""
    s = ic_series.dropna()
    if len(s) < 5:
        return float("nan"), float("nan")
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    ir = float(mean / std) if std > 1e-12 else float("nan")
    return mean, ir


def compute_trend_for_factors(
    factor_names: list[str],
    results_p1_df: pd.DataFrame | None,
    start: str,
    end: str,
    top_n: int = 50,
    cache=None,
    rets_panel: pd.DataFrame | None = None,
    close_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """对前 top_n 个因子算前/后半段 IC-IR。

    factor_names: 要算的因子清单（按 results_p1 排序后取 top_n）
    results_p1_df: P1 输出，至少有 factor / ic_ir 列；用于排序后取 top_n
    start/end: 评估窗口
    top_n: 仅对前 N 个因子计算（避免长跑）
    cache: 可选 FactorCache；不传就内部新建
    rets_panel / close_panel: 可选预加载面板；不传就从 cache 加载

    Returns:
        DataFrame(factor, ic_h1, ir_h1, ic_h2, ir_h2, delta_ir, n_h1, n_h2)
    """
    if cache is None:
        from analysis_v2.core import FactorCache
        cache = FactorCache()
    if rets_panel is None or close_panel is None:
        ohlcv = cache.load_market_panel(start, end)
        if close_panel is None:
            close_panel = ohlcv.get("close")
        if rets_panel is None:
            if close_panel is None or close_panel.empty:
                raise RuntimeError("load_market_panel 返回空 close 面板")
            rets_panel = close_panel.shift(-1) / close_panel - 1

    # 排序拿 top_n
    if results_p1_df is not None and top_n > 0 and top_n < len(factor_names):
        ranked = results_p1_df.copy()
        ranked["_abs_ir"] = ranked.get("ic_ir", pd.Series([0] * len(ranked))).abs()
        ranked = ranked.sort_values("_abs_ir", ascending=False)
        top_list = ranked["factor"].head(top_n).tolist()
    else:
        top_list = list(factor_names)[:top_n] if top_n > 0 else list(factor_names)

    # 日期中点
    dates = rets_panel.index
    if len(dates) < 10:
        raise RuntimeError(f"returns panel too few dates: {len(dates)}")
    mid = dates[len(dates) // 2]
    rets_h1 = rets_panel.loc[:mid]
    rets_h2 = rets_panel.loc[mid:]
    if len(rets_h1) < 5 or len(rets_h2) < 5:
        raise RuntimeError(f"halves too short: h1={len(rets_h1)}, h2={len(rets_h2)}")

    from analysis_v2.evaluation import FactorEval
    evaluator = FactorEval()

    rows: list[dict] = []
    t0 = time.time()
    for i, name in enumerate(top_list):
        try:
            panel = cache.get(name, start, end)
        except Exception as e:
            logger.warning(f"factor={name} cache.get failed: {type(e).__name__}: {e}")
            rows.append({"factor": name})
            continue
        if panel is None or panel.empty:
            rows.append({"factor": name})
            continue

        rec: dict = {"factor": name}
        for half_label, rets_h in (("h1", rets_h1), ("h2", rets_h2)):
            common_d = panel.index.intersection(rets_h.index)
            common_s = panel.columns.intersection(rets_h.columns)
            if len(common_d) < 5 or len(common_s) < 10:
                rec[f"n_{half_label}"] = len(common_d)
                rec[f"empty_{half_label}"] = 1
                continue
            f_aligned = panel.loc[common_d, common_s]
            r_aligned = rets_h.loc[common_d, common_s]

            # 记录截面有效统计：每日 non-NaN stock 数的中位数 + 截面方差 0 的天数
            daily_counts = f_aligned.notna().sum(axis=1)
            median_stocks = int(daily_counts.median()) if len(daily_counts) else 0
            rec[f"med_stocks_{half_label}"] = median_stocks
            rec[f"n_{half_label}"] = int(len(common_d))

            # 全段 panel 完全空 / 极稀疏 (<30 stock): 直接标 empty，跳过 IC 计算
            if median_stocks < 30:
                rec[f"empty_{half_label}"] = 1
                continue

            try:
                ic_series = evaluator.ic(f_aligned, r_aligned)
            except Exception as e:
                logger.debug(f"ic fail {name}/{half_label}: {e}")
                continue
            mean_ic, ir = _safe_ic_stats(ic_series)
            rec[f"ic_{half_label}"] = mean_ic
            rec[f"ir_{half_label}"] = ir
            # IC 序列有效截面数（FactorEval 可能因截面方差=0 丢弃某些日）
            valid_ic = int(ic_series.notna().sum()) if hasattr(ic_series, "notna") else 0
            rec[f"valid_ic_{half_label}"] = valid_ic
            if valid_ic < 5:
                # IC 算不出（行业 dummy 截面方差 0 / min_stocks 不够）
                rec[f"empty_{half_label}"] = 2

        if "ir_h1" in rec and "ir_h2" in rec:
            rec["delta_ir"] = rec["ir_h2"] - rec["ir_h1"]
        rows.append(rec)

        if (i + 1) % 10 == 0 or (i + 1) == len(top_list):
            elapsed = time.time() - t0
            logger.info(f"  trend [{i+1}/{len(top_list)}] {elapsed:.0f}s")

    return pd.DataFrame(rows)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True,
                    help="full-scan run 目录 (含 results_p1_top.csv)")
    ap.add_argument("--top-n", type=int, default=50,
                    help="仅对前 N 个因子算趋势 (默认 50)")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=DEFAULT_END)
    ap.add_argument("--out", default=None,
                    help="输出 CSV (默认 <eval-dir>/trend_half_split.csv)")
    ap.add_argument("--use-raw-csv", action="store_true",
                    help="用 results_p1.csv (含低 n_dates 因子) 而非 results_p1_top.csv")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    # 优先用 results_p1_top.csv (已过滤 min-dates & coverage, 比 raw 干净得多)
    p1_csv = eval_dir / "results_p1_top.csv" if not args.use_raw_csv else eval_dir / "results_p1.csv"
    if not p1_csv.exists():
        # fallback to raw if _top not present
        fallback = eval_dir / "results_p1.csv"
        if fallback.exists():
            print(f"Warning: {p1_csv} not found, fall back to {fallback}", file=sys.stderr)
            p1_csv = fallback
        else:
            print(f"Error: neither {p1_csv} nor {fallback} found", file=sys.stderr)
            return 1
    p1 = pd.read_csv(p1_csv)
    # 用 P1 已有 |IC-IR| 排序选 top-n
    p1["_abs_ir"] = p1.get("ic_ir", pd.Series([0] * len(p1))).abs()
    p1 = p1.sort_values("_abs_ir", ascending=False)

    factor_names = p1["factor"].tolist()
    trend = compute_trend_for_factors(
        factor_names=factor_names,
        results_p1_df=p1,
        start=args.start,
        end=args.end,
        top_n=args.top_n,
    )
    out_path = Path(args.out) if args.out else eval_dir / "trend_half_split.csv"
    trend.to_csv(out_path, index=False)
    print(f"trend → {out_path} ({len(trend)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
