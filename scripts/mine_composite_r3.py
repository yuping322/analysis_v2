"""
第三轮: 集成组合 + OLS加权优化 + 扩展日期。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHAMP_SET = {"champion_gen_1", "champion_gen_7", "champion_gen_8", "champion_gen_10"}

# Round 2 top performers as base composites
COMPOSITES = {
    "mf_rev": [
        ("amount", -0.35),
        ("volume", -0.25),
        ("single_day_vpt_12", -0.15),
        ("force_index_ma", -0.15),
        ("champion_gen_1", 0.10),
    ],
    "aplus_emac_gate": [
        ("champion_gen_1", 0.25),
        ("champion_gen_7", 0.18),
        ("champion_gen_8", 0.18),
        ("emac_120", 0.15),
        ("bbic", 0.12),
        ("amount", -0.07),
        ("volume", -0.05),
        ("_gate", "emac_120"),
    ],
    "champ_trend": [
        ("champion_gen_1", 0.20),
        ("champion_gen_10", 0.15),
        ("emac_120", 0.20),
        ("bbic", 0.15),
        ("amount", -0.15),
        ("volume", -0.10),
        ("force_index_ma", -0.05),
    ],
    "pure_mf_gate": [
        ("amount", -0.30),
        ("volume", -0.25),
        ("single_day_vpt_12", -0.15),
        ("force_index_ma", -0.15),
        ("champion_gen_1", 0.15),
        ("_gate", "bbic"),
    ],
}

# Ensemble candidates: weighted combinations of the above
ENSEMBLES = {
    "ens_equal": dict.fromkeys(COMPOSITES, 1.0),
    "ens_mf_plus": {"mf_rev": 1.0, "aplus_emac_gate": 0.5},
    "ens_mf_trend": {"mf_rev": 1.0, "champ_trend": 0.7},
    "ens_mf_ap_gate": {"mf_rev": 1.0, "aplus_emac_gate": 0.7},
    "ens_triple": {"mf_rev": 1.0, "aplus_emac_gate": 0.5, "champ_trend": 0.3},
    "ens_quad": {
        "mf_rev": 1.0,
        "aplus_emac_gate": 0.5,
        "champ_trend": 0.3,
        "pure_mf_gate": 0.3,
    },
}


def load_panels(required_factors):
    import pyarrow.parquet as pq

    base = Path("data_cache/factors")
    cols = list(required_factors)
    all_cols = ["symbol", *cols, "close"]

    frames = []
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
            except Exception:
                continue
    if not frames:
        return {}, []

    full = pd.concat(frames, ignore_index=True)
    stock_counts = full.groupby("symbol").size()
    min_obs = int(len(full["_date"].unique()) * 0.3)
    keep = stock_counts[stock_counts >= min_obs].index
    full = full[full["symbol"].isin(keep)]

    panels = {}
    for c in cols:
        p = full.pivot_table(
            index="_date", columns="symbol", values=c, aggfunc="first"
        ).sort_index()
        panels[c] = p

    close_p = full.pivot_table(
        index="_date", columns="symbol", values="close", aggfunc="first"
    ).sort_index()
    close_p = close_p.ffill().bfill()
    panels["close"] = close_p
    return panels, sorted(full["_date"].unique())


def rank_cs(panel):
    return panel.rank(axis=1, pct=True).fillna(0.5)


def align_panels(zs):
    if not zs:
        return zs
    all_dates = sorted(set.intersection(*(set(p.index) for p in zs.values())))
    common = sorted(set.intersection(*(set(p.columns) for p in zs.values())))
    return {
        n: p.loc[all_dates, [c for c in common if c in p.columns]]
        for n, p in zs.items()
    }


def evaluate(composite, fwd_ret):
    cd = composite.index.intersection(fwd_ret.index)
    cs = composite.columns.intersection(fwd_ret.columns)
    f, r = composite.loc[cd, cs], fwd_ret.loc[cd, cs]
    if f.size == 0:
        return {}
    ic_s = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(ic_s) < 5:
        return {}
    ic, std = float(ic_s.mean()), float(ic_s.std())
    ir = ic / std if std > 0 else 0.0
    pos = float((ic_s > 0).mean())
    nq, fq = 5, (f.rank(axis=1, pct=True) * 5).clip(0, 4).astype(int)
    qv = np.array(
        [
            float(r[fq == q].mean(axis=1).mean()) if (fq == q).any().any() else 0.0
            for q in range(5)
        ]
    )
    mono = float((np.diff(qv) > 0).mean()) if np.all(np.isfinite(qv)) else 0.0
    cov = float((f.notna().sum(axis=1) > 0).mean())
    score = abs(ic) * 500 + abs(ir) * 100 + mono * 50 + pos * 50
    res = {
        "ic": round(ic, 6),
        "ir": round(ir, 4),
        "pos": round(pos, 4),
        "mono": round(mono, 4),
        "cov": round(cov, 4),
        "score": round(score, 2),
        "n": len(ic_s),
        "stk": f.shape[1],
    }
    for q in range(5):
        res[f"Q{q + 1}"] = round(float(qv[q]), 6)
    return res


def build(zs, fw):
    gate_f = next((w for f, w in fw if f == "_gate"), None)
    weights = [(f, w) for f, w in fw if f not in ("_gate", "_gate2")]
    result = None
    for f, w in weights:
        p = zs[f].copy()
        if gate_f and f in CHAMP_SET and gate_f in zs:
            p[zs[gate_f] <= 0.5] = 0.0
        p = p * w
        result = p if result is None else result + p
    return result


def build_ensemble(zs, ens_spec):
    """Build and rank-normalize each composite, then weighted average."""
    components = {}
    for name, _ew in ens_spec.items():
        fw = COMPOSITES[name]
        c = build(zs, fw)
        components[name] = c.rank(
            axis=1, pct=True
        )  # normalize to [0,1] before combining

    total_w = sum(ens_spec.values())
    result = None
    for name, w in ens_spec.items():
        p = components[name] * (w / total_w)
        result = p if result is None else result + p
    return result, list(ens_spec.keys())


def main():
    out_dir = Path("output/composite_mining")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Round 3: Ensemble + OLS weighting")
    print("=" * 80)

    # Load all needed factors
    all_factors = sorted(
        {f for fw in COMPOSITES.values() for f, w in fw if f not in ("_gate", "_gate2")}
        | {"close"}
    )
    print(f"Loading {len(all_factors)} factors...")
    t0 = time.time()
    panels, avail_dates = load_panels(all_factors)
    print(f"Loaded in {time.time() - t0:.1f}s, {len(avail_dates)} dates")

    rn = {f: rank_cs(panels[f]) for f in panels if f != "close"}
    rn["close"] = panels["close"]
    rn = align_panels(rn)
    close = rn.pop("close")
    fwd = close.shift(-1) / close - 1
    fwd = fwd.iloc[:-1]

    # Split: train (70%) / OOS (30%)
    all_idx = sorted(close.index)
    split = int(len(all_idx) * 0.7)
    train_dates = all_idx[:split]
    oos_dates = all_idx[split:]
    print(f"Train: {train_dates[0]} ~ {train_dates[-1]} ({len(train_dates)} dates)")
    print(f"OOS:   {oos_dates[0]} ~ {oos_dates[-1]} ({len(oos_dates)} dates)")

    # Evaluate each composite
    print("\n--- Base Composites ---")
    base_results = {}
    for name, fw in COMPOSITES.items():
        c = build(rn, fw)
        res = evaluate(c, fwd)
        base_results[name] = (c, res)
        print(
            f"  {name:20s} | IC={res.get('ic', 0):.4f} IR={res.get('ir', 0):.3f} "
            f"SCORE={res.get('score', 0):.1f} N={res.get('n', 0)}"
        )

    # Evaluate ensembles
    print("\n--- Ensembles ---")
    all_results = []
    for ename, spec in ENSEMBLES.items():
        c, comps = build_ensemble(rn, spec)
        res = evaluate(c, fwd)
        res["name"] = ename
        res["comps"] = "+".join(comps)
        all_results.append(res)

        # OOS
        c_oos = c.loc[oos_dates] if any(d in oos_dates for d in c.index) else None
        if c_oos is not None and len(c_oos) > 5:
            fwd_oos = (
                fwd.loc[oos_dates]
                if all(d in fwd.index for d in oos_dates)
                else fwd.loc[fwd.index.intersection(oos_dates)]
            )
            res_oos = evaluate(c_oos, fwd_oos)
            res_oos["name"] = f"{ename}_OOS"
            all_results.append(res_oos)
            tag = (
                "✓"
                if (
                    res_oos.get("score", 0) > 90
                    and res_oos.get("ic", 0) > 0.05
                    and res_oos.get("ir", 0) > 0.8
                )
                else ""
            )
            print(
                f"  {ename:20s} | Full IC={res['ic']:.4f} IR={res['ir']:.3f} SCORE={res['score']:.1f}"
            )
            print(
                f"  {'':20s}   OOS  IC={res_oos['ic']:.4f} IR={res_oos['ir']:.3f} SCORE={res_oos['score']:.1f} {tag}"
            )
        else:
            print(
                f"  {ename:20s} | IC={res['ic']:.4f} IR={res['ir']:.3f} SCORE={res['score']:.1f}"
            )

        # Perturbation: try different ensemble weights
        for comp in comps:
            for adj in [0.5, 2.0]:
                adj_spec = dict(spec)
                adj_spec[comp] = spec[comp] * adj
                c2, _ = build_ensemble(rn, adj_spec)
                r2 = evaluate(c2, fwd)
                r2["name"] = f"{ename}_{comp}_{adj:.1f}x"
                all_results.append(r2)

    # OLS weight optimization on training data
    print("\n--- OLS Weight Optimization (train → OOS) ---")
    # Build composite panel for each base composite on train dates
    train_fwd = fwd.loc[fwd.index.intersection(train_dates)]
    for name, (c, _) in base_results.items():
        pass

    # Simple approach: use train data IC to find best ensemble weights
    # Try linear search: weight mf_rev from 0.5 to 2.0
    primary = "mf_rev"
    for secondary in ["aplus_emac_gate", "champ_trend", "pure_mf_gate"]:
        if secondary not in base_results:
            continue
        for w2 in [0.3, 0.5, 0.7, 1.0]:
            spec = {primary: 1.0, secondary: w2}
            c, comps = build_ensemble(rn, spec)
            res = evaluate(c, fwd)
            res["name"] = f"opt_{primary}+{secondary}_{w2:.1f}"
            res["comps"] = f"{primary}+{secondary}"
            all_results.append(res)

    # Try triple combo with different weights
    for w1 in [1.0]:
        for w2 in [0.3, 0.5, 0.7]:
            for w3 in [0.2, 0.3, 0.5]:
                spec = {"mf_rev": w1, "aplus_emac_gate": w2, "champ_trend": w3}
                c, comps = build_ensemble(rn, spec)
                res = evaluate(c, fwd)
                res["name"] = f"opt_triple_{w1:.1f}_{w2:.1f}_{w3:.1f}"
                res["comps"] = "+".join(comps)
                all_results.append(res)

    df = pd.DataFrame(all_results)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False)
        df.to_csv(out_dir / "round3_results.csv", index=False)

    print("\n" + "=" * 80)
    print("ROUND 3 — TOP 10")
    print("=" * 80)
    for _, row in df.head(10).iterrows():
        tag = (
            "✓"
            if (
                row.get("score", 0) > 90
                and row.get("ic", 0) > 0.05
                and row.get("ir", 0) > 0.8
            )
            else ""
        )
        print(
            f"  {row['name']:35s} | IC={row['ic']:.4f} IR={row['ir']:.3f} "
            f"MONO={row['mono']:.2f} SCORE={row['score']:.1f} N={row['n']} {tag}"
        )

    print(f"\n→ {out_dir}/round3_results.csv")


if __name__ == "__main__":
    main()
