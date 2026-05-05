"""
DEPRECATED — 请使用新 CLI 替代

本脚本已被 analysis_v2.cli 的 evaluate 子命令替代。

请使用:
    python -m analysis_v2.cli evaluate [options]

新 CLI 优势:
    - 自动发现全部 1200+ 因子（原脚本只找到 44 个）
    - 支持 --factors / --periods / --output 等参数
    - 支持并行评估 (--workers)
    - 支持 CSV / JSON / HTML 三种输出格式
    - YAML 配置文件支持

保留此文件仅供参考，不再维护。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import glob
import logging
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
from analysis_v2.evaluation import Evaluator

FACTORS_DIR = PROJECT_ROOT / "data_cache" / "factors"
MARKET_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
TMP_DATA = PROJECT_ROOT / "tmp" / "_eval_data.pkl"
N_WORKERS = max(1, os.cpu_count() - 1 or 1)


def load_close_panel():
    date_dirs = sorted(glob.glob(str(MARKET_DIR / "date=*")))
    close_series = {}
    for dd in date_dirs:
        date_str = dd.split("date=")[1]
        files = glob.glob(os.path.join(dd, "*.parquet"))
        if not files:
            continue
        df = pd.read_parquet(files[0])
        if "close" not in df.columns or df.empty:
            continue
        close_series[date_str] = df.set_index("symbol")["close"]
    panel = pd.DataFrame(close_series).T
    panel.index = pd.to_datetime(panel.index)
    panel.index.name = "date"
    panel.columns = panel.columns.astype(str)
    panel = panel.sort_index().sort_index(axis=1)
    return panel


def get_factor_names():
    files = sorted(glob.glob(str(FACTORS_DIR / "*" / "*" / "factors.parquet")))
    names: set[str] = set()
    for f in files[::100]:
        df = pd.read_parquet(f)
        names.update(c for c in df.columns if c not in ("date", "symbol"))
    return sorted(names)


def load_all_factor_panels(factor_names: list[str]):
    factor_files = sorted(glob.glob(str(FACTORS_DIR / "*" / "*" / "factors.parquet")))
    raw: dict[str, dict[str, pd.Series]] = {}
    for fp in factor_files:
        try:
            df = pd.read_parquet(fp)
            if df.empty:
                continue
            date_str = str(df["date"].iloc[0])
            idx = df.set_index("symbol")
            raw[date_str] = {f: idx[f].dropna() for f in factor_names if f in idx.columns}
        except Exception:
            continue
    panels: dict[str, pd.DataFrame] = {}
    for fname in factor_names:
        data = {d: sers[fname] for d, sers in raw.items() if fname in sers}
        if not data:
            continue
        panel = pd.DataFrame(data).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel = panel.sort_index().sort_index(axis=1)
        panels[fname] = panel
    return panels


def _init_worker(data_path):
    global _close_panel, _factor_panels
    with open(data_path, "rb") as f:
        _close_panel, _factor_panels = pickle.load(f)


def _evaluate_one(fname):
    global _close_panel, _factor_panels
    from analysis_v2.evaluation import Evaluator
    fp = _factor_panels.get(fname)
    if fp is None or fp.empty:
        return None
    common_dates = fp.index.intersection(_close_panel.index)
    common_stocks = fp.columns.intersection(_close_panel.columns)
    if len(common_dates) < 30 or len(common_stocks) < 10:
        return None
    fp_aligned = fp.loc[common_dates, common_stocks]
    cp_aligned = _close_panel.loc[common_dates, common_stocks]
    try:
        evaluator = Evaluator()
        result = evaluator.evaluate(fp_aligned, cp_aligned, factor_name=fname, periods=[1, 5, 10, 20])
    except Exception as e:
        logger.error(f"{fname} failed: {e}")
        return None
    qg = result.quality_gate
    if qg is None:
        return None
    ic = qg.ic_analysis
    grp = qg.group_analysis
    stb = qg.stability_analysis
    cap = qg.capacity_analysis

    ic1d = ic.ic_mean
    ic_by_p = ic.ic_by_period
    best_period = max(ic_by_p, key=lambda k: abs(ic_by_p[k])) if ic_by_p else 1
    best_ic = ic_by_p.get(best_period, ic1d)

    row = {
        "factor": fname, "status": qg.status,
        "n_dates": len(fp_aligned),
        "n_stocks_avg": int(fp_aligned.notna().sum(axis=1).mean()),
        "ic_1d": ic1d,
        "ic_5d": ic_by_p.get(5, 0),
        "ic_10d": ic_by_p.get(10, 0),
        "ic_20d": ic_by_p.get(20, 0),
        "best_period": best_period, "best_ic": best_ic,
        "ic_std": ic.ic_std, "ic_ir": ic.ic_ir,
        "ic_pos_ratio": ic.ic_positive_ratio, "ic_pvalue": ic.ic_significance,
        "ic_half_life": ic.ic_half_life, "ic_decay": ic.ic_decay,
        "q1_ret": grp.q1_return, "q5_ret": grp.q5_return,
        "spread_ret": grp.spread_return, "ann_spread": grp.annualized_spread,
        "spread_t": grp.spread_t_stat, "max_dd": grp.max_drawdown,
        "monotonicity": grp.monotonicity,
        "roll_ic_mean": stb.rolling_ic_mean, "roll_ic_std": stb.rolling_ic_std,
        "seasonality": stb.seasonality_score, "turnover": stb.turnover_ratio,
        "coverage": cap.coverage_ratio, "avg_stocks": cap.avg_effective_stocks,
    }
    if result.score:
        row["total_score"] = result.score.total_score
        row["grade"] = result.score.grade
        row["score_ic"] = result.score.dimension_scores.get("ic", 0)
        row["score_ir"] = result.score.dimension_scores.get("ir", 0)
        row["score_spread"] = result.score.dimension_scores.get("spread", 0)
        row["score_stability"] = result.score.dimension_scores.get("stability", 0)
        row["score_capacity"] = result.score.dimension_scores.get("capacity", 0)
    if result.overfitting:
        pc = result.overfitting.performance_comparison
        row["is_overfitted"] = result.overfitting.is_overfitted
        row["oof_conf"] = result.overfitting.confidence_level
        row["is_ic"] = pc.is_performance
        row["oos_ic"] = pc.oos_performance
        row["perf_ratio"] = pc.performance_ratio
        row["degradation"] = pc.degradation
    return row


def print_report(df, t_start):
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 280)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    summary_cols = ["factor", "status", "grade", "total_score",
                    "ic_1d", "ic_5d", "ic_10d", "ic_20d", "best_period", "best_ic",
                    "ic_ir", "ann_spread", "monotonicity"]
    available = [c for c in summary_cols if c in df.columns]
    print("\n" + "=" * 120)
    print("RANKED SUMMARY")
    print("=" * 120)
    print(df[available].to_string(index=True))
    print("\n" + "=" * 120)
    print("AGGREGATE STATISTICS")
    print("=" * 120)
    print(f"Total factors:          {len(df)}")
    print(f"Total runtime:          {time.time() - t_start:.0f}s")
    if "total_score" in df.columns:
        print(f"Score range:            {df['total_score'].min():.1f} ~ {df['total_score'].max():.1f} (mean: {df['total_score'].mean():.1f})")
    if "ic_ir" in df.columns:
        pos = (df["ic_ir"] > 0).sum()
        print(f"IC IR > 0:              {pos}/{len(df)} ({pos/len(df)*100:.0f}%)")
    if "grade" in df.columns:
        print(f"Grade distribution:")
        for g, c in df["grade"].value_counts().items():
            print(f"  {g}: {c}")
    if "status" in df.columns:
        print(f"Status distribution:")
        for s, c in df["status"].value_counts().items():
            print(f"  {s}: {c}")
    if "is_overfitted" in df.columns:
        print(f"Overfitted:             {df['is_overfitted'].sum()}/{len(df)}")
    if "total_score" in df.columns:
        print("\n" + "=" * 120)
        print("TOP 10")
        print("=" * 120)
        print(df.head(10)[available].to_string(index=True))
        print("\n" + "=" * 120)
        print("BOTTOM 10")
        print("=" * 120)
        print(df.tail(10)[available].to_string(index=True))


def main():
    t_start = time.time()
    factor_names = get_factor_names()
    logger.info(f"Found {len(factor_names)} factors")

    logger.info("Loading close panel ...")
    close = load_close_panel()
    logger.info(f"Close panel: {close.shape}")

    logger.info("Loading factor panels ...")
    factor_panels = load_all_factor_panels(factor_names)
    logger.info(f"Loaded {len(factor_panels)} factor panels")

    tmp_dir = PROJECT_ROOT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with open(TMP_DATA, "wb") as f:
        pickle.dump((close, factor_panels), f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Data serialized to {TMP_DATA} ({os.path.getsize(TMP_DATA)/1024**2:.0f} MB)")

    valid_factors = [f for f in factor_names if f in factor_panels]
    logger.info(f"Evaluating {len(valid_factors)} factors with {N_WORKERS} workers...")

    with Pool(N_WORKERS, initializer=_init_worker, initargs=(TMP_DATA,)) as pool:
        results = pool.map(_evaluate_one, valid_factors)

    rows = [r for r in results if r is not None]
    df = pd.DataFrame(rows)
    if "total_score" in df.columns:
        df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

    out_path = PROJECT_ROOT / "factor_evaluation_results.csv"
    df.to_csv(out_path, index=False, float_format="%.6f")
    logger.info(f"Saved to {out_path}")

    print_report(df, t_start)

    try:
        TMP_DATA.unlink(missing_ok=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
