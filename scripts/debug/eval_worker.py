"""全量因子评估 Worker — 评估一组因子并输出 CSV"""
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_worker")

GROUP_DIR = Path("/tmp/eval_groups")
OUT_DIR = Path("/tmp/eval_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Date range for evaluation
START_DATE = "2025-01-01"
END_DATE = "2026-06-01"


def _normalize_symbol_format(panel: pd.DataFrame) -> pd.DataFrame:
    """Normalize stock symbol columns to uppercase with market suffix (e.g. '000001.SZ')."""
    new_cols = {}
    for c in panel.columns:
        c_str = str(c).upper()
        # Remove .SH/.SZ suffix if present, then re-add with market code
        if c_str.endswith(".SH") or c_str.endswith(".SZ"):
            c_str = c_str
        elif c_str.endswith(".SHG"):
            c_str = c_str.replace(".SHG", ".SH")
        elif c_str.endswith(".SHE"):
            c_str = c_str.replace(".SHE", ".SZ")
        elif c_str.endswith(".SH"):
            c_str = c_str
        elif c_str.endswith(".SZ"):
            c_str = c_str
        else:
            # No suffix — guess market from first digit
            if c_str.startswith("6") or c_str.startswith("9"):
                c_str = c_str + ".SH"
            elif c_str.startswith("0") or c_str.startswith("3") or c_str.startswith("2"):
                c_str = c_str + ".SZ"
            elif c_str.startswith("4"):
                c_str = c_str + ".BJ"
            else:
                c_str = c_str + ".SH"
        new_cols[c] = c_str
    panel = panel.rename(columns=new_cols)
    # Dedup columns
    panel = panel.loc[:, ~panel.columns.duplicated(keep="first")]
    return panel


def load_data(config, factor_names):
    """加载收盘价和因子面板"""
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(config.data.factor_dir, config.data.market_dir)
    logger.info("Loading close panel...")
    close_panel = loader.load_close_panel(start_date=START_DATE, end_date=END_DATE)
    logger.info(f"Close panel: {close_panel.shape}")
    close_panel = _normalize_symbol_format(close_panel)

    logger.info(f"Loading {len(factor_names)} factor panels...")
    factor_panels = loader.load_factor_panels(
        factor_names, start_date=START_DATE, end_date=END_DATE
    )
    # Normalize symbols in factor panels
    for name in list(factor_panels.keys()):
        factor_panels[name] = _normalize_symbol_format(factor_panels[name])

    logger.info(f"Loaded {len(factor_panels)} factor panels")
    return close_panel, factor_panels


def evaluate_factor(factor_panel, close_panel, factor_name, config):
    """Evaluate single factor: QualityGate + FactorScorer"""
    common_dates = factor_panel.index.intersection(close_panel.index)
    common_stocks = factor_panel.columns.intersection(close_panel.columns)

    min_dates = config.evaluation.min_dates
    min_stocks = config.evaluation.min_stocks

    if len(common_dates) < min_dates or len(common_stocks) < min_stocks:
        return None

    fp_aligned = factor_panel.loc[common_dates, common_stocks]
    cp_aligned = close_panel.loc[common_dates, common_stocks]

    try:
        from analysis_v2.evaluation.panel_utils import build_returns_panel
        from analysis_v2.evaluation.statistics.quality_gate import QualityGate
        from analysis_v2.evaluation.statistics.scoring import FactorScorer

        cfg = config.evaluation
        rp_dict = build_returns_panel(cp_aligned, periods=list(cfg.periods))
        qg = QualityGate({"periods": list(cfg.periods)})
        quality = qg.validate_factor(fp_aligned, rp_dict, factor_name=factor_name)
    except Exception as e:
        logger.debug(f"{factor_name} eval failed: {e}")
        return None

    ic = quality.ic_analysis
    grp = quality.group_analysis
    stb = quality.stability_analysis
    cap = quality.capacity_analysis

    row = {
        "factor": factor_name,
        "status": quality.status,
        "n_dates": len(fp_aligned),
        "n_stocks_avg": int(fp_aligned.notna().sum(axis=1).mean()),
        "ic_mean": ic.ic_mean,
        "ic_std": ic.ic_std,
        "ic_ir": ic.ic_ir,
        "ic_pos_ratio": ic.ic_positive_ratio,
        "ic_pvalue": ic.ic_significance,
        "ic_half_life": ic.ic_half_life,
        "ic_decay": ic.ic_decay,
        "q1_ret": grp.q1_return,
        "q5_ret": grp.q5_return,
        "spread_ret": grp.spread_return,
        "ann_spread": grp.annualized_spread,
        "spread_t": grp.spread_t_stat,
        "max_dd": grp.max_drawdown,
        "monotonicity": grp.monotonicity,
        "roll_ic_mean": stb.rolling_ic_mean,
        "roll_ic_std": stb.rolling_ic_std,
        "seasonality": stb.seasonality_score,
        "turnover": stb.turnover_ratio,
        "coverage": cap.coverage_ratio,
        "avg_stocks": cap.avg_effective_stocks,
    }

    try:
        scorer = FactorScorer(weights=config.scoring.weights)
        score = scorer.score(quality, period=cfg.periods[0], factor_name=factor_name)
        row["total_score"] = score.total_score
        row["grade"] = score.grade
        dims = score.dimension_scores
        row["score_ic"] = dims.get("ic", 0)
        row["score_ir"] = dims.get("ir", 0)
        row["score_spread"] = dims.get("spread", 0)
        row["score_stability"] = dims.get("stability", 0)
        row["score_capacity"] = dims.get("capacity", 0)
    except Exception:
        pass

    return row


def main(group_idx):
    logger.info(f"=== Worker for Group {group_idx} ===")

    group_file = GROUP_DIR / f"group_{group_idx}.json"
    with open(group_file) as f:
        data = json.load(f)
    factor_names = data["factors"]
    logger.info(f"Group {group_idx}: {len(factor_names)} factors")

    from analysis_v2.evaluation.cli.config import EvaluationConfig
    config = EvaluationConfig.defaults()

    close_panel, factor_panels = load_data(config, factor_names)

    results = []
    t0 = time.time()
    for i, fname in enumerate(factor_names):
        fp = factor_panels.get(fname)
        if fp is None or fp.empty:
            logger.debug(f"  [{i+1}/{len(factor_names)}] {fname}: no data")
            continue

        row = evaluate_factor(fp, close_panel, fname, config)
        if row:
            results.append(row)
            logger.info(
                f"  [{i+1}/{len(factor_names)}] {fname}: "
                f"IC={row['ic_mean']:.4f} IR={row['ic_ir']:.4f} "
                f"Score={row.get('total_score', 0):.1f} Grade={row.get('grade', 'N/A')}"
            )
        else:
            logger.debug(f"  [{i+1}/{len(factor_names)}] {fname}: skipped")

    elapsed = time.time() - t0
    logger.info(f"Evaluated {len(results)}/{len(factor_names)} factors in {elapsed:.0f}s")

    df = pd.DataFrame(results)
    if not df.empty and "total_score" in df.columns:
        df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

    out_path = OUT_DIR / f"eval_group_{group_idx}.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df)} results to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python scripts/debug/eval_worker.py <group_idx>")
        sys.exit(1)
    main(int(sys.argv[1]))
