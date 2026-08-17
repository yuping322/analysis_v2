"""
因子挖掘：10 个候选组合因子评估 + 权重扰动 + 门控。
每候选独立取日期交集。符号对齐后构建 date×symbol 面板。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── 10 个候选组合定义 ──
CANDIDATES: list[tuple[str, list[tuple[str, float]]]] = [
    (
        "champion_alpha",
        [
            ("champion_gen_1", 0.35),
            ("champion_gen_7", 0.25),
            ("champion_gen_8", 0.25),
            ("champion_gen_10", 0.15),
        ],
    ),
    (
        "mid_trend",
        [
            ("emac_120", 0.25),
            ("emac_60", 0.25),
            ("emac_26", 0.20),
            ("emac_20", 0.15),
            ("bbic", 0.15),
        ],
    ),
    (
        "vol_price_rev_crowd",
        [
            ("amount", -0.30),
            ("volume", -0.25),
            ("force_index_ma", -0.20),
            ("single_day_vpt_12", -0.15),
            ("gs_rolling_returns", -0.10),
        ],
    ),
    (
        "low_crowd_trend",
        [
            ("emac_120", 0.40),
            ("emac_60", 0.30),
            ("volume", -0.20),
            ("amount", -0.10),
        ],
    ),
    (
        "tech_trend_anti_crowd",
        [
            ("bbic", 0.30),
            ("emac_120", 0.25),
            ("emac_60", 0.20),
            ("amount", -0.15),
            ("volume", -0.10),
        ],
    ),
    (
        "champ_tech_confirm",
        [
            ("champion_gen_1", 0.30),
            ("champion_gen_7", 0.20),
            ("champion_gen_8", 0.20),
            ("emac_120", 0.15),
            ("bbic", 0.15),
        ],
    ),
    (
        "defense_alpha",
        [
            ("champion_gen_1", 0.30),
            ("emac_120", 0.25),
            ("bbic", 0.20),
            ("amount", -0.15),
            ("high_low_ratio", -0.10),
        ],
    ),
    (
        "money_flow_reversal",
        [
            ("amount", -0.30),
            ("volume", -0.25),
            ("single_day_vpt_12", -0.20),
            ("force_index_ma", -0.15),
            ("champion_gen_1", 0.10),
        ],
    ),
    (
        "fundamental_anomaly_rev",
        [
            ("invest_income_associates_to_total_profit", -1.0),
            ("total_operating_cost_per_share", -1.0),
        ],
    ),
    (
        "aplus_candidate",
        [
            ("champion_gen_1", 0.25),
            ("champion_gen_7", 0.18),
            ("champion_gen_8", 0.18),
            ("emac_120", 0.15),
            ("bbic", 0.12),
            ("amount", -0.07),
            ("volume", -0.05),
        ],
    ),
]


def load_panels(
    cache_dir: str = "data_cache/factors",
    required_factors: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """加载因子面板，返回 {factor: DataFrame(date×symbol)}."""
    import pyarrow.parquet as pq

    base = Path(cache_dir)
    cols = required_factors or []
    need_close = "close" not in cols
    all_cols = ["symbol"] + cols + (["close"] if need_close else [])

    frames: list[pd.DataFrame] = []
    total_dates = 0
    for year in sorted(base.iterdir()):
        if not year.is_dir() or not year.name.isdigit():
            continue
        for d in sorted(year.iterdir()):
            fp = d / "factors.parquet"
            if not fp.exists():
                continue
            try:
                s = pq.read_schema(str(fp))
                present = [c for c in all_cols if c in s.names]
                if len(present) < len(all_cols):
                    continue
                tbl = pq.read_table(str(fp), columns=present)
                df = tbl.to_pandas()
                df["_date"] = d.name
                frames.append(df)
                total_dates += 1
            except Exception:
                continue

    print(f"  Read {total_dates} dates, {len(frames)} frames")
    if not frames:
        return {}

    full = pd.concat(frames, ignore_index=True)
    # Pivot: date × symbol, values per factor
    panels = {}
    for c in cols:
        p = full.pivot_table(index="_date", columns="symbol", values=c, aggfunc="first")
        # Drop symbols that appear in <50% of dates
        min_obs = int(len(p) * 0.3)
        p = p.dropna(axis=1, thresh=min_obs)
        panels[c] = p

    if need_close:
        close_p = full.pivot_table(
            index="_date", columns="symbol", values="close", aggfunc="first"
        )
        min_obs = int(len(close_p) * 0.3)
        close_p = close_p.dropna(axis=1, thresh=min_obs)
        panels["close"] = close_p

    return panels


def zscore_cs(panel: pd.DataFrame) -> pd.DataFrame:
    m = panel.mean(axis=1)
    s = panel.std(axis=1).replace(0, np.nan)
    return panel.subtract(m, axis=0).div(s, axis=0).fillna(0)


def align_panels(zs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """统一所有面板的日期和股票列."""
    if not zs:
        return zs
    all_dates = sorted(set.intersection(*(set(p.index) for p in zs.values())))
    if "close" in zs:
        common_stocks = sorted(
            set.intersection(
                *(set(p.columns) for p in zs.values()),
                set(zs["close"].columns),
            )
        )
    else:
        common_stocks = sorted(set.intersection(*(set(p.columns) for p in zs.values())))
    aligned = {}
    for name, p in zs.items():
        cs = [s for s in common_stocks if s in p.columns]
        aligned[name] = p.loc[all_dates, cs]
    return aligned


def evaluate_composite(composite: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
    cd = composite.index.intersection(fwd_ret.index)
    cs = composite.columns.intersection(fwd_ret.columns)
    f = composite.loc[cd, cs]
    r = fwd_ret.loc[cd, cs]
    if f.size == 0 or r.size == 0:
        return dict.fromkeys(
            [
                "ic_mean",
                "ic_ir",
                "ic_pos_ratio",
                "monotonicity",
                "coverage",
                "score",
                "n_dates",
                "n_stocks",
            ],
            0.0,
        )

    ic_series = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(ic_series) < 5:
        return dict.fromkeys(
            [
                "ic_mean",
                "ic_ir",
                "ic_pos_ratio",
                "monotonicity",
                "coverage",
                "score",
                "n_dates",
                "n_stocks",
            ],
            0.0,
        )

    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std())
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
    ic_pos = float((ic_series > 0).mean())

    n_q = 5
    f_rank = f.rank(axis=1, pct=True)
    f_q = (f_rank * n_q).clip(0, n_q - 1).astype(int)
    q_vals = np.zeros(n_q)
    for q in range(n_q):
        mask = f_q == q
        v = float(r[mask].mean(axis=1).mean()) if mask.any().any() else 0.0
        q_vals[q] = v if np.isfinite(v) else 0.0
    mono = float((np.diff(q_vals) > 0).mean()) if np.all(np.isfinite(q_vals)) else 0.0

    coverage = float((f.notna().sum(axis=1) > 0).mean())
    score = abs(ic_mean) * 500 + abs(ic_ir) * 100 + mono * 50 + ic_pos * 50

    result = {
        "ic_mean": round(ic_mean, 6),
        "ic_ir": round(ic_ir, 4),
        "ic_pos_ratio": round(ic_pos, 4),
        "monotonicity": round(mono, 4),
        "coverage": round(coverage, 4),
        "score": round(score, 2),
        "n_dates": len(ic_series),
        "n_stocks": f.shape[1],
    }
    for q in range(n_q):
        result[f"Q{q + 1}"] = round(float(q_vals[q]), 6)
    return result


def build_composite(
    zs: dict[str, pd.DataFrame], fw: list[tuple[str, float]]
) -> pd.DataFrame:
    result = None
    for f, w in fw:
        p = zs[f] * w
        if result is None:
            result = p.copy()
        else:
            result = result + p
    return result


def build_composite_gated(
    zs: dict[str, pd.DataFrame],
    fw: list[tuple[str, float]],
    gate_factor: str,
    champ_set: set[str],
) -> pd.DataFrame:
    gate = zs[gate_factor]
    result = None
    for f, w in fw:
        p = zs[f].copy()
        if f in champ_set:
            p[gate <= 0] = 0.0
        p = p * w
        result = p if result is None else result + p
    return result


def weight_perturbation(
    fw: list[tuple[str, float]], factors: set[str], scales: list[float]
) -> list[list[tuple[str, float]]]:
    variants = []
    for factor in sorted(factors):
        for s in scales:
            new_w = [(f, w * s if f == factor else w) for f, w in fw]
            orig_sum = sum(abs(w) for _, w in fw)
            new_sum = sum(abs(w) for _, w in new_w)
            if new_sum > 0 and orig_sum > 0:
                new_w = [(f, w * orig_sum / new_sum) for f, w in new_w]
            variants.append(new_w)
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()

    out_dir = Path("output/composite_mining")
    out_dir.mkdir(parents=True, exist_ok=True)

    champ_set = {
        "champion_gen_1",
        "champion_gen_7",
        "champion_gen_8",
        "champion_gen_10",
    }
    all_results = []
    all_perturb = []
    all_gate = []

    print("=" * 80)
    print(f"Evaluating {len(CANDIDATES)} candidates")
    print("=" * 80)

    for name, fw in CANDIDATES:
        factors_needed = sorted({f for f, _ in fw})
        print(f"\n--- {name} ---")
        print(f"  Factors: {factors_needed}")

        t0 = time.time()
        panels = load_panels(required_factors=[*factors_needed, "close"])
        if len(panels) < 2:
            print("  SKIP: no data loaded")
            continue

        zs = {f: zscore_cs(panels[f]) for f in panels if f != "close"}
        zs["close"] = panels["close"]
        zs = align_panels(zs)

        close = zs.pop("close")
        fwd_ret = close.shift(-1) / close - 1
        fwd_ret = fwd_ret.iloc[:-1]

        composite = build_composite(zs, fw)
        result = evaluate_composite(composite, fwd_ret)
        result["name"] = name
        result["time_s"] = round(time.time() - t0, 2)
        all_results.append(result)

        passed = all(
            [
                result.get("ic_mean", 0) > 0.05,
                result.get("ic_ir", 0) > 0.8,
                result.get("monotonicity", 0) > 0.7,
                result.get("coverage", 0) > 0.3,
                result.get("score", 0) > 90,
            ]
        )
        print(
            f"  IC={result['ic_mean']:.4f} IR={result['ic_ir']:.3f} "
            f"POS={result['ic_pos_ratio']:.2f} MONO={result['monotonicity']:.2f} "
            f"COV={result['coverage']:.2f} SCORE={result['score']:.1f} "
            f"N={result['n_dates']} stocks={result['n_stocks']} t={result['time_s']:.1f}s"
            f"{' ✓ TARGET' if passed else ''}"
        )

        # ── Weight perturbation ──
        if args.perturb:
            pert_factors = {f for f, _ in fw if f in champ_set}
            if pert_factors and len(fw) > 1:
                variants = weight_perturbation(fw, pert_factors, [0.8, 1.0, 1.2])
                for v in variants:
                    comp = build_composite(zs, v)
                    r = evaluate_composite(comp, fwd_ret)
                    w_str = ",".join(f"{f}:{w:.2f}" for f, w in v)
                    r["name"] = f"{name}_pert"
                    r["weights"] = w_str
                    all_perturb.append(r)

        # ── Gated ──
        if args.gate:
            has_champ = any(f in champ_set for f, _ in fw)
            if has_champ:
                for gate_f in ["emac_120", "bbic"]:
                    if gate_f in zs:
                        comp = build_composite_gated(zs, fw, gate_f, champ_set)
                        r = evaluate_composite(comp, fwd_ret)
                        r["name"] = f"{name}_gate_{gate_f}"
                        all_gate.append(r)

    # ── Final ──
    df = pd.DataFrame(all_results)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False)
        df.to_csv(out_dir / "candidate_results.csv", index=False)
    if all_perturb:
        pd.DataFrame(all_perturb).to_csv(
            out_dir / "perturbation_results.csv", index=False
        )
    if all_gate:
        pd.DataFrame(all_gate).to_csv(out_dir / "gate_results.csv", index=False)

    print("\n" + "=" * 80)
    print("FINAL RANKING")
    print("=" * 80)
    for _, row in df.iterrows():
        passed = all(
            [
                row.get("ic_mean", 0) > 0.05,
                row.get("ic_ir", 0) > 0.8,
                row.get("monotonicity", 0) > 0.7,
                row.get("coverage", 0) > 0.3,
                row.get("score", 0) > 90,
            ]
        )
        print(
            f"  {row['name']:30s} | IC={row['ic_mean']:.4f} IR={row['ic_ir']:.3f} "
            f"MONO={row['monotonicity']:.2f} COV={row['coverage']:.2f} "
            f"SCORE={row['score']:.1f} N={row['n_dates']}{' ✓' if passed else ''}"
        )

    print(f"\nResults → {out_dir}/")


if __name__ == "__main__":
    main()
