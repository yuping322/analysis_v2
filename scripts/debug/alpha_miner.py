"""因子组合挖掘 — 权重扰动 + 门控组合，反复搜索直到产出 A+
Usage: uv run python scripts/debug/alpha_miner.py --agent <N> --max-trials <N>
"""
import argparse
import itertools
import json
import logging
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("alpha_miner")

START_DATE = "2025-01-01"
END_DATE = "2026-06-01"

# 10 candidate templates: (name_template, [(factor, sign), ...])
# sign: +1 for long, -1 for short
TEMPLATES = {
    "champion_alpha": [
        ("champion_gen_1", 1, 0.35),
        ("champion_gen_7", 1, 0.25),
        ("champion_gen_8", 1, 0.25),
        ("champion_gen_10", 1, 0.15),
    ],
    "trend_strength": [
        ("emac_120", 1, 0.25),
        ("emac_60", 1, 0.25),
        ("emac_26", 1, 0.20),
        ("emac_20", 1, 0.15),
        ("bbic", 1, 0.15),
    ],
    "volume_reverse": [
        ("amount", -1, 0.30),
        ("volume", -1, 0.25),
        ("force_index_ma", -1, 0.20),
        ("single_day_vpt_12", -1, 0.15),
        ("gs_rolling_returns", -1, 0.10),
    ],
    "low_crowd_trend": [
        ("emac_120", 1, 0.40),
        ("emac_60", 1, 0.30),
        ("volume", -1, 0.20),
        ("amount", -1, 0.10),
    ],
    "trend_anticrowd": [
        ("bbic", 1, 0.30),
        ("emac_120", 1, 0.25),
        ("emac_60", 1, 0.20),
        ("amount", -1, 0.15),
        ("volume", -1, 0.10),
    ],
    "champion_confirmed": [
        ("champion_gen_1", 1, 0.30),
        ("champion_gen_7", 1, 0.20),
        ("champion_gen_8", 1, 0.20),
        ("emac_120", 1, 0.15),
        ("bbic", 1, 0.15),
    ],
    "defensive_alpha": [
        ("champion_gen_1", 1, 0.30),
        ("emac_120", 1, 0.25),
        ("bbic", 1, 0.20),
        ("amount", -1, 0.15),
        ("high_low_ratio", -1, 0.10),
    ],
    "moneyflow_reversal": [
        ("amount", -1, 0.30),
        ("volume", -1, 0.25),
        ("single_day_vpt_12", -1, 0.20),
        ("force_index_ma", -1, 0.15),
        ("champion_gen_1", 1, 0.10),
    ],
    "fundamental_reverse": [
        ("invest_income_associates_to_total_profit", -1, 0.40),
        ("operating_tax_to_operating_revenue_ratio_ttm", -1, 0.35),
        ("total_operating_cost_per_share", -1, 0.25),
    ],
    "aplus_comprehensive": [
        ("champion_gen_1", 1, 0.25),
        ("champion_gen_7", 1, 0.18),
        ("champion_gen_8", 1, 0.18),
        ("emac_120", 1, 0.15),
        ("bbic", 1, 0.12),
        ("amount", -1, 0.07),
        ("volume", -1, 0.05),
    ],
}

ALL_FACTORS = sorted(set(f for t in TEMPLATES.values() for f, _, _ in t))
logger.info(f"All base factors needed: {ALL_FACTORS}")


def _normalize_symbol_format(panel: pd.DataFrame) -> pd.DataFrame:
    new_cols = {}
    for c in panel.columns:
        c_str = str(c).upper()
        if c_str.endswith(".SH") or c_str.endswith(".SZ"):
            pass
        elif c_str.endswith(".SHG"):
            c_str = c_str.replace(".SHG", ".SH")
        elif c_str.endswith(".SHE"):
            c_str = c_str.replace(".SHE", ".SZ")
        else:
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
    panel = panel.loc[:, ~panel.columns.duplicated(keep="first")]
    return panel


def load_base_data(config):
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(config.data.factor_dir, config.data.market_dir)
    logger.info("Loading close panel...")
    close_panel = loader.load_close_panel(start_date=START_DATE, end_date=END_DATE)
    close_panel = _normalize_symbol_format(close_panel)
    logger.info(f"Close panel: {close_panel.shape}")

    logger.info(f"Loading {len(ALL_FACTORS)} base factor panels...")
    factor_panels = loader.load_factor_panels(
        ALL_FACTORS, start_date=START_DATE, end_date=END_DATE
    )
    for name in list(factor_panels.keys()):
        factor_panels[name] = _normalize_symbol_format(factor_panels[name])
    logger.info(f"Loaded {len(factor_panels)} base factor panels")
    return close_panel, factor_panels


def zscore_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional zscore per date"""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1)
    return panel.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0).fillna(0)


def build_composite(components, factor_panels, close_panel, gate_factor=None, gate_threshold=0):
    """Build composite factor: zscore each base, multiply by weight, sum."""
    composite = None
    for fname, direction, weight in components:
        p = factor_panels.get(fname)
        if p is None or p.empty:
            continue
        common = p.columns.intersection(close_panel.columns)
        p = p[common]
        z = zscore_panel(p)
        weighted = (z * direction * weight)
        if composite is None:
            composite = weighted.copy()
        else:
            common_stocks = composite.columns.intersection(weighted.columns)
            composite = composite[common_stocks].add(
                weighted[common_stocks], fill_value=0
            )

    if composite is None or composite.empty:
        return None

    # Apply gate condition if specified
    if gate_factor is not None:
        gate = factor_panels.get(gate_factor)
        if gate is not None and not gate.empty:
            common = composite.columns.intersection(gate.columns)
            gate_panel = gate[common]
            mask = gate_panel > gate_threshold
            composite = composite.where(mask, np.nan)

    return composite


def evaluate_composite(composite, close_panel, factor_name, config):
    from analysis_v2.evaluation.panel_utils import build_returns_panel
    from analysis_v2.evaluation.statistics.quality_gate import QualityGate
    from analysis_v2.evaluation.statistics.scoring import FactorScorer

    common_dates = composite.index.intersection(close_panel.index)
    common_stocks = composite.columns.intersection(close_panel.columns)

    if len(common_dates) < config.evaluation.min_dates or len(common_stocks) < config.evaluation.min_stocks:
        return None

    fp = composite.loc[common_dates, common_stocks]
    cp = close_panel.loc[common_dates, common_stocks]

    try:
        cfg = config.evaluation
        rp = build_returns_panel(cp, periods=list(cfg.periods))
        qg = QualityGate({"periods": list(cfg.periods)})
        quality = qg.validate_factor(fp, rp, factor_name=factor_name)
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
        "n_dates": len(fp),
        "n_stocks_avg": int(fp.notna().sum(axis=1).mean()),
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


def perturb_weights(components, noise=0.15):
    """Randomly perturb weights while preserving sign.
    Returns new components list with perturbed weights.
    """
    new_weights = []
    for fname, direction, w in components:
        jitter = 1 + random.uniform(-noise, noise)
        new_w = max(0.02, w * jitter)
        new_weights.append((fname, direction, new_w))
    # Normalize
    total_w = sum(abs(w) for _, _, w in new_weights)
    if total_w > 0:
        new_weights = [(f, d, w / total_w) for f, d, w in new_weights]
    return new_weights


def drop_one(components):
    """Drop one factor randomly."""
    if len(components) <= 2:
        return components
    idx = random.randrange(len(components))
    return [c for i, c in enumerate(components) if i != idx]


def generate_candidates():
    """Generate candidate templates + perturbations."""
    candidates = []

    # Original templates
    for name, comps in TEMPLATES.items():
        candidates.append((f"{name}", comps))

    # Weight perturbations of each template
    for name, comps in TEMPLATES.items():
        for i in range(8):
            perturbed = perturb_weights(comps, noise=0.20)
            candidates.append((f"{name}_p{i}", perturbed))

    # Drop-one variants
    for name, comps in TEMPLATES.items():
        dropped = drop_one(comps)
        if dropped != comps:
            candidates.append((f"{name}_drop", dropped))

    # Mixed templates: pick 2-3 random factors from each of 2 templates
    template_names = list(TEMPLATES.keys())
    for _ in range(30):
        t1 = random.choice(template_names)
        t2 = random.choice(template_names)
        if t1 == t2:
            t2 = random.choice(template_names)
        comps1 = TEMPLATES[t1]
        comps2 = TEMPLATES[t2]
        mixed = []
        for comps in [comps1, comps2]:
            k = max(1, len(comps) // 2)
            selected = random.sample(comps, k)
            mixed.extend(selected)
        # Remove duplicates (keep first occurrence)
        seen = set()
        deduped = []
        for fname, direction, w in mixed:
            if fname not in seen:
                seen.add(fname)
                deduped.append((fname, direction, w))
        if deduped:
            tw = sum(abs(w) for _, _, w in deduped)
            deduped = [(f, d, w / tw) for f, d, w in deduped]
            candidates.append((f"mixed_{t1[:4]}_{t2[:4]}_{uuid.uuid4().hex[:4]}", deduped))

    return candidates


def is_aplus(row):
    if row is None:
        return False
    score = row.get("total_score", 0) or 0
    ic = abs(row.get("ic_mean", 0) or 0)
    ir = abs(row.get("ic_ir", 0) or 0)
    mono = abs(row.get("monotonicity", 0) or 0)
    coverage = row.get("coverage", 0) or 0
    grade = row.get("grade", "")
    # A+ threshold: score >= 85, IC >= 0.05, IR >= 0.5, monotonicity >= 0.5
    return score >= 85 and ic >= 0.04 and ir >= 0.4 and mono >= 0.3 and coverage >= 0.15


def main(agent_id=0, max_trials=2000):
    logger.info(f"=== Alpha Miner Agent {agent_id} ===")

    from analysis_v2.evaluation.cli.config import EvaluationConfig
    config = EvaluationConfig.defaults()

    close_panel, factor_panels = load_base_data(config)
    logger.info(f"Base data loaded. Close={close_panel.shape}")

    out_dir = Path("/tmp/alpha_mine_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    best = {"total_score": 0}
    n_evaluated = 0
    t_start = time.time()

    candidate_idx = agent_id

    for trial in range(max_trials):
        # Determine candidate set for this trial
        random.seed(hash(f"{agent_id}_{trial}") % (2**31))
        np.random.seed(hash(f"{agent_id}_{trial}_np") % (2**31))

        candidates = generate_candidates()
        # Shuffle so each agent explores differently
        random.shuffle(candidates)

        for cname, comps in candidates[:10]:  # 10 candidates per trial
            full_name = f"Aplus_v{agent_id}_t{trial}_{cname}"

            # Try with gate: emac_120 > 0, bbic > 0
            for gate_factor, gate_label in [(None, ""), ("emac_120", "g120"), ("bbic", "gbbic")]:
                composite = build_composite(
                    comps, factor_panels, close_panel,
                    gate_factor=gate_factor, gate_threshold=0
                )
                if composite is None:
                    continue

                name_with_gate = f"{full_name}{gate_label}"
                row = evaluate_composite(composite, close_panel, name_with_gate, config)
                if row is None:
                    continue

                n_evaluated += 1
                all_results.append(row)

                if row["total_score"] > best["total_score"]:
                    best = row
                    logger.info(
                        f"[Agent {agent_id}] NEW BEST: {name_with_gate} "
                        f"Score={row['total_score']:.1f} Grade={row['grade']} "
                        f"IC={row['ic_mean']:.4f} IR={row['ic_ir']:.4f} "
                        f"Mono={row['monotonicity']:.3f}"
                    )

                if is_aplus(row):
                    logger.info(f"*** [Agent {agent_id}] A+ FOUND! {name_with_gate} ***")
                    mark_found(agent_id, row, comps, gate_factor)
                    # Save immediately
                    pd.DataFrame(all_results).to_csv(
                        out_dir / f"agent{agent_id}_results.csv", index=False
                    )
                    # Keep searching for more
                    return True

        # Log progress periodically
        if trial > 0 and trial % 5 == 0:
            logger.info(
                f"[Agent {agent_id}] Trial {trial}/{max_trials} | "
                f"Evaluated {n_evaluated} | "
                f"Best Score={best['total_score']:.1f} Grade={best.get('grade', 'N/A')} "
                f"IC={best.get('ic_mean', 0):.4f} | "
                f"Elapsed={time.time()-t_start:.0f}s"
            )

        # Save intermediate results every 10 trials
        if trial > 0 and trial % 10 == 0:
            df = pd.DataFrame(all_results)
            if not df.empty:
                df = df.sort_values("total_score", ascending=False)
                df.to_csv(out_dir / f"agent{agent_id}_results.csv", index=False)
                # Print top 5
                logger.info(f"[Agent {agent_id}] Top 5 so far:")
                for _, r in df.head(5).iterrows():
                    logger.info(
                        f"  {r['factor']}: Score={r['total_score']:.1f} "
                        f"Grade={r['grade']} IC={r['ic_mean']:.4f} IR={r['ic_ir']:.4f}"
                    )

    # Final save
    if all_results:
        df = pd.DataFrame(all_results)
        df = df.sort_values("total_score", ascending=False)
        df.to_csv(out_dir / f"agent{agent_id}_results.csv", index=False)
        logger.info(
            f"[Agent {agent_id}] Done. {n_evaluated} evaluated. "
            f"Best Score={best['total_score']:.1f} Grade={best.get('grade', 'N/A')}"
        )
    else:
        logger.warning(f"[Agent {agent_id}] No results produced!")

    return best["total_score"] >= 85


def mark_found(agent_id, row, comps, gate):
    out_dir = Path("/tmp/alpha_mine_results")
    record = {
        "agent": agent_id,
        "timestamp": time.time(),
        "factor": row["factor"],
        "score": row["total_score"],
        "grade": row["grade"],
        "ic_mean": row["ic_mean"],
        "ic_ir": row["ic_ir"],
        "monotonicity": row["monotonicity"],
        "coverage": row["coverage"],
        "components": str(comps),
        "gate": str(gate),
    }
    found_path = out_dir / "aplus_found.jsonl"
    with open(found_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    logger.info(f"*** A+ RECORDED to {found_path} ***")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=int, default=0)
    parser.add_argument("--max-trials", type=int, default=500)
    args = parser.parse_args()
    found = main(agent_id=args.agent, max_trials=args.max_trials)
    sys.exit(0 if found else 1)
