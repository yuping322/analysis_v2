"""
第二轮挖掘: 基于首轮结果优化 — rank标准化 + 扩展扰动 + 双门控 + 复合组合。
目标: IR>0.8
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── 首轮 Top 候选的改进版 ──
CANDIDATES: list[tuple[str, list[tuple[str, float]]]] = [
    # money_flow_reversal base (best)
    (
        "mf_reversal_v2",
        [
            ("amount", -0.35),
            ("volume", -0.25),
            ("single_day_vpt_12", -0.15),
            ("force_index_ma", -0.15),
            ("champion_gen_1", 0.10),
        ],
    ),
    # money_flow_reversal with more champion
    (
        "mf_reversal_v3",
        [
            ("amount", -0.25),
            ("volume", -0.20),
            ("single_day_vpt_12", -0.15),
            ("force_index_ma", -0.10),
            ("champion_gen_1", 0.15),
            ("champion_gen_7", 0.15),
        ],
    ),
    # defense_alpha + gating built-in
    (
        "defense_bbic_gate",
        [
            ("champion_gen_1", 0.30),
            ("emac_120", 0.25),
            ("bbic", 0.20),
            ("amount", -0.15),
            ("high_low_ratio", -0.10),
            ("_gate", "bbic"),  # special: gate on bbic
        ],
    ),
    # aplus_candidate + emac120 gate
    (
        "aplus_emac_gate",
        [
            ("champion_gen_1", 0.25),
            ("champion_gen_7", 0.18),
            ("champion_gen_8", 0.18),
            ("emac_120", 0.15),
            ("bbic", 0.12),
            ("amount", -0.07),
            ("volume", -0.05),
            ("_gate", "emac_120"),
        ],
    ),
    # aplus_candidate + bbic gate
    (
        "aplus_bbic_gate",
        [
            ("champion_gen_1", 0.25),
            ("champion_gen_7", 0.18),
            ("champion_gen_8", 0.18),
            ("emac_120", 0.15),
            ("bbic", 0.12),
            ("amount", -0.07),
            ("volume", -0.05),
            ("_gate", "bbic"),
        ],
    ),
    # aggressive champion + trend
    (
        "champ_trend_v2",
        [
            ("champion_gen_1", 0.20),
            ("champion_gen_10", 0.15),
            ("emac_120", 0.20),
            ("bbic", 0.15),
            ("amount", -0.15),
            ("volume", -0.10),
            ("force_index_ma", -0.05),
        ],
    ),
    # full champion suite + bbic gate
    (
        "champ_suite_gate",
        [
            ("champion_gen_1", 0.20),
            ("champion_gen_7", 0.15),
            ("champion_gen_8", 0.15),
            ("champion_gen_10", 0.10),
            ("bbic", 0.20),
            ("emac_120", 0.10),
            ("amount", -0.10),
            ("_gate", "bbic"),
        ],
    ),
    # orthogonal: champion + volume reversal + bbic gate
    (
        "champ_vol_rev_gate",
        [
            ("champion_gen_1", 0.25),
            ("champion_gen_7", 0.15),
            ("bbic", 0.15),
            ("amount", -0.20),
            ("volume", -0.15),
            ("force_index_ma", -0.10),
            ("_gate", "bbic"),
        ],
    ),
    # pure gated money flow
    (
        "pure_mf_gate",
        [
            ("amount", -0.30),
            ("volume", -0.25),
            ("single_day_vpt_12", -0.15),
            ("force_index_ma", -0.15),
            ("champion_gen_1", 0.15),
            ("_gate", "bbic"),
        ],
    ),
    # emac120 gate + bbic gate combined (double gate)
    (
        "double_gate",
        [
            ("champion_gen_1", 0.25),
            ("champion_gen_7", 0.15),
            ("champion_gen_8", 0.15),
            ("bbic", 0.20),
            ("amount", -0.15),
            ("volume", -0.10),
            ("_gate", "emac_120"),
            ("_gate2", "bbic"),
        ],
    ),
]

CHAMP_SET = {"champion_gen_1", "champion_gen_7", "champion_gen_8", "champion_gen_10"}


def load_panels(required_factors):
    import pyarrow.parquet as pq

    base = Path("data_cache/factors")
    cols = list(required_factors)
    need_close = "close" not in cols
    all_cols = ["symbol"] + cols + (["close"] if need_close else [])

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
        return {}, None

    full = pd.concat(frames, ignore_index=True)

    # Keep stocks appearing in most dates
    stock_counts = full.groupby("symbol").size()
    min_obs = int(len(full["_date"].unique()) * 0.3)
    keep_stocks = stock_counts[stock_counts >= min_obs].index
    full = full[full["symbol"].isin(keep_stocks)]

    panels = {}
    for c in cols:
        p = full.pivot_table(index="_date", columns="symbol", values=c, aggfunc="first")
        panels[c] = p.sort_index()

    if need_close:
        close_p = full.pivot_table(
            index="_date", columns="symbol", values="close", aggfunc="first"
        )
        close_p = close_p.sort_index()
        # forward fill close then drop leading NaNs
        close_p = close_p.ffill().bfill()
        panels["close"] = close_p

    return panels, full["_date"].unique()


def rank_cs(panel):
    """横截面rank标准化 [0,1]."""
    return panel.rank(axis=1, pct=True).fillna(0.5)


def align_panels(zs):
    if not zs:
        return zs
    all_dates = sorted(set.intersection(*(set(p.index) for p in zs.values())))
    close_p = zs.get("close")
    if close_p is not None:
        common = sorted(set.intersection(*(set(p.columns) for p in zs.values())))
    else:
        common = sorted(set.intersection(*(set(p.columns) for p in zs.values())))
    aligned = {}
    for name, p in zs.items():
        cs = [s for s in common if s in p.columns]
        aligned[name] = p.loc[all_dates, cs]
    return aligned


def evaluate(composite, fwd_ret, name=""):
    cd = composite.index.intersection(fwd_ret.index)
    cs = composite.columns.intersection(fwd_ret.columns)
    f = composite.loc[cd, cs]
    r = fwd_ret.loc[cd, cs]
    if f.size == 0 or r.size == 0:
        return dict.fromkeys(
            ["ic", "ir", "pos", "mono", "cov", "score", "n", "stk"], 0.0
        )

    ic_s = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(ic_s) < 5:
        return dict.fromkeys(
            ["ic", "ir", "pos", "mono", "cov", "score", "n", "stk"], 0.0
        )

    ic = float(ic_s.mean())
    std = float(ic_s.std())
    ir = ic / std if std > 0 else 0.0
    pos = float((ic_s > 0).mean())

    n_q = 5
    fq = (f.rank(axis=1, pct=True) * n_q).clip(0, n_q - 1).astype(int)
    qv = np.zeros(n_q)
    for q in range(n_q):
        mask = fq == q
        qv[q] = float(r[mask].mean(axis=1).mean()) if mask.any().any() else 0.0
    mono = float((np.diff(qv) > 0).mean()) if np.all(np.isfinite(qv)) else 0.0

    cov = float((f.notna().sum(axis=1) > 0).mean())
    score = abs(ic) * 500 + abs(ir) * 100 + mono * 50 + pos * 50

    return {
        "ic": round(ic, 6),
        "ir": round(ir, 4),
        "pos": round(pos, 4),
        "mono": round(mono, 4),
        "cov": round(cov, 4),
        "score": round(score, 2),
        "n": len(ic_s),
        "stk": f.shape[1],
    }


def build(zs, fw):
    champ_gated = {f for f, _ in fw if f in CHAMP_SET}
    gate_f = None
    gate_f2 = None
    weights = []
    for f, w in fw:
        if f == "_gate":
            gate_f = w
        elif f == "_gate2":
            gate_f2 = w
        else:
            weights.append((f, w))

    result = None
    for f, w in weights:
        p = zs[f].copy()
        if gate_f2 and f in champ_gated and gate_f2 in zs:
            p[zs[gate_f2] <= 0.5] = 0.0
        if gate_f and f in champ_gated and gate_f in zs:
            p[zs[gate_f] <= 0.5] = 0.0
        p = p * w
        result = p if result is None else result + p
    return result


def main():
    out_dir = Path("output/composite_mining")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Round 2: Optimized candidates (rank norm + gating built-in)")
    print("=" * 80)

    all_results = []
    for name, fw in CANDIDATES:
        factors = sorted({f for f, w in fw if f not in ("_gate", "_gate2")} | {"close"})
        print(f"\n--- {name} ---")
        print(f"  Factors: {factors}")

        t0 = time.time()
        panels, _ = load_panels(factors)
        if len(panels) < 2:
            print("  SKIP: no data")
            continue

        # Rank normalize
        rn = {f: rank_cs(panels[f]) for f in panels if f != "close"}
        rn["close"] = panels["close"]
        rn = align_panels(rn)

        close = rn.pop("close")
        fwd = close.shift(-1) / close - 1
        fwd = fwd.iloc[:-1]

        composite = build(rn, fw)
        result = evaluate(composite, fwd, name)
        result["name"] = name
        result["t"] = round(time.time() - t0, 2)
        all_results.append(result)

        passed = (
            result["ic"] > 0.05
            and result["ir"] > 0.8
            and result["mono"] > 0.7
            and result["cov"] > 0.3
            and result["score"] > 90
        )
        print(
            f"  IC={result['ic']:.4f} IR={result['ir']:.3f} POS={result['pos']:.2f} "
            f"MONO={result['mono']:.2f} COV={result['cov']:.2f} SCORE={result['score']:.1f} "
            f"N={result['n']} stk={result['stk']} t={result['t']:.1f}s"
            f"{' ✓ TARGET' if passed else ''}"
        )

        # Perturbation on champion weights
        pert_factors = {f for f, _ in fw if f in CHAMP_SET}
        if pert_factors and len([x for x in fw if x[0] not in ("_gate", "_gate2")]) > 1:
            base_w = [x for x in fw if x[0] not in ("_gate", "_gate2")]
            for fac in sorted(pert_factors):
                for s in [0.6, 1.4]:
                    new_w = [(f, w * s if f == fac else w) for f, w in base_w]
                    os_ = sum(abs(w) for _, w in base_w)
                    ns_ = sum(abs(w) for _, w in new_w)
                    if ns_ > 0 and os_ > 0:
                        new_w = [(f, w * os_ / ns_) for f, w in new_w]
                    # rebuild with gates
                    gate_items = [(f, w) for f, w in fw if f in ("_gate", "_gate2")]
                    full_new = new_w + gate_items
                    comp = build(rn, full_new)
                    r = evaluate(comp, fwd)
                    r["name"] = f"{name}_pert{fac}_{s:.1f}x"
                    all_results.append(r)

    df = pd.DataFrame(all_results)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False)
        df.to_csv(out_dir / "round2_results.csv", index=False)

    print("\n" + "=" * 80)
    print("ROUND 2 FINAL")
    print("=" * 80)
    for _, row in df.iterrows():
        passed = (
            row["ic"] > 0.05
            and row["ir"] > 0.8
            and row["mono"] > 0.7
            and row["cov"] > 0.3
            and row["score"] > 90
        )
        print(
            f"  {row['name']:35s} | IC={row['ic']:.4f} IR={row['ir']:.3f} "
            f"MONO={row['mono']:.2f} SCORE={row['score']:.1f} N={row['n']}{' ✓' if passed else ''}"
        )

    print(f"\n→ {out_dir}/round2_results.csv")


if __name__ == "__main__":
    main()
