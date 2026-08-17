"""Extend composite factor evaluation to include 2026 data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core.ic_core import cross_sectional_ic

FACTOR_DIR = Path("data_cache/factors")

OLD_REQUIRED = {
    "amount",
    "volume",
    "close",
    "emac_120",
    "bbic",
    "single_day_vpt_12",
    "force_index_ma",
    "champion_gen_1",
    "champion_gen_7",
    "champion_gen_8",
    "champion_gen_10",
}

NEW_FACTORS = {
    "amount",
    "volume",
    "close",
    "emac_120",
    "bbic",
    "single_day_vpt_12",
    "force_index_ma",
}
NEW_FACTOR_FILES = {
    "amount": "factors_alpha.parquet",
    "volume": "factors_alpha.parquet",
    "close": "factors_alpha.parquet",
    "emac_120": "factors_technical.parquet",
    "bbic": "factors_momentum.parquet",
    "single_day_vpt_12": "factors_momentum.parquet",
    "force_index_ma": "factors_volume.parquet",
}
# Champion factor expressions require raw lag columns
CHAMPION_EXPR = {
    "champion_gen_1": ("market_cap", "amount_ma_5", "raw_valuation_market_cap_lag0", 5),
    "champion_gen_7": (
        "circulating_market_cap",
        "amount_ma_10",
        "raw_valuation_circulating_market_cap_lag0",
        10,
    ),
    "champion_gen_8": (
        "market_cap",
        "amount_ma_10",
        "raw_valuation_market_cap_lag0",
        10,
    ),
    "champion_gen_10": (
        "circulating_market_cap",
        "amount_ma_20",
        "raw_valuation_circulating_market_cap_lag0",
        20,
    ),
}


def compute_amount_ma(raw: dict, n: int) -> pd.Series:
    keys = [f"raw_daily_amount_lag{i}" for i in range(n)]
    vals = [raw[k] for k in keys if k in raw]
    if not vals:
        return pd.Series(np.nan, index=next(iter(raw.values())).index)
    return pd.concat(vals, axis=1).mean(axis=1)


def load_old_date(d: Path) -> pd.DataFrame | None:
    fp = d / "factors.parquet"
    if not fp.exists():
        return None
    names = set(pq.read_schema(fp).names)
    if not OLD_REQUIRED.issubset(names):
        return None
    tbl = pq.read_table(str(fp), columns=list(OLD_REQUIRED | {"symbol"}))
    return tbl.to_pandas().set_index("symbol")


def scan_new_dates():
    """Find 2026 dates with complete new-format factor data + raw data for champion."""
    base = FACTOR_DIR / "2026"
    if not base.exists():
        return []
    good = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        avail = set()
        # Check all factor files including raw
        all_files = set(NEW_FACTOR_FILES.values()) | {"factors_raw.parquet"}
        skip = False
        for fn in all_files:
            fp = d / fn
            if not fp.exists():
                skip = True
                break
            avail.update(set(pq.read_schema(fp).names))
        if skip:
            continue
        needed = NEW_FACTORS | {
            "raw_valuation_market_cap_lag0",
            "raw_valuation_circulating_market_cap_lag0",
        }
        for i in range(20):
            needed.add(f"raw_daily_amount_lag{i}")
        if needed.issubset(avail):
            good.append(d)
    return good


def load_new_date(d: Path) -> pd.DataFrame | None:
    parts = []
    for fn in set(NEW_FACTOR_FILES.values()):
        fp = d / fn
        if not fp.exists():
            return None
        cols = ["symbol"] + [f for f, ff in NEW_FACTOR_FILES.items() if ff == fn]
        actual = set(pq.read_schema(fp).names)
        use = [c for c in cols if c in actual]
        if "symbol" not in use:
            return None
        parts.append(pq.read_table(str(fp), columns=use).to_pandas())
    df = parts[0]
    for p in parts[1:]:
        df = df.merge(p, on="symbol", how="inner")
    df = df.set_index("symbol")

    rp = d / "factors_raw.parquet"
    raw_cols = ["symbol", *sorted(set(mkt_col for _, _, mkt_col, _ in CHAMPION_EXPR.values()))]
    for i in range(20):
        raw_cols.append(f"raw_daily_amount_lag{i}")
    raw_tbl = pq.read_table(str(rp), columns=raw_cols)
    raw_df = raw_tbl.to_pandas().set_index("symbol")
    raw = {c: raw_df[c] for c in raw_df.columns}

    for name, (_, _, mkt_col, n) in CHAMPION_EXPR.items():
        mkt = raw.get(mkt_col)
        if mkt is None:
            continue
        amt_ma = compute_amount_ma(raw, n)
        df[name] = mkt / amt_ma.replace(0, np.nan)
    return df


def main():
    # Load old format dates
    old_dates = []
    for year in sorted(FACTOR_DIR.iterdir()):
        if not year.is_dir() or not year.name.isdigit() or year.name == "2026":
            continue
        for d in sorted(year.iterdir()):
            df = load_old_date(d)
            if df is not None:
                df["_date"] = d.name
                old_dates.append(df)

    # Load new format dates
    new_dirs = scan_new_dates()
    new_frames = []
    for d in new_dirs:
        df = load_new_date(d)
        if df is not None:
            df["_date"] = d.name
            new_frames.append(df)

    print(
        f"Old format dates: {len(old_dates)} ({old_dates[0].iloc[0]['_date']} ~ {old_dates[-1].iloc[0]['_date']})"
        if old_dates
        else "Old format dates: 0"
    )
    print(f"New format 2026 dates: {len(new_dirs)}")
    if new_frames:
        print(
            f"  Range: {new_frames[0].iloc[0]['_date']} ~ {new_frames[-1].iloc[0]['_date']}"
        )
        for fn in new_dirs:
            print(f"    {fn.name}")

    all_parts = old_dates + new_frames
    if not all_parts:
        msg = "No data loaded"
        raise SystemExit(msg)

    full = pd.concat(all_parts, ignore_index=False).reset_index()
    stock_counts = full.groupby("symbol").size()
    min_obs = int(full["_date"].nunique() * 0.3)
    keep = stock_counts[stock_counts >= min_obs].index
    full = full[full["symbol"].isin(keep)]
    print(
        f"\nLoaded {full['_date'].nunique()} dates, {full.symbol.nunique()} symbols, {len(full)} rows"
    )

    factors = sorted(OLD_REQUIRED)
    panels = {}
    for c in factors:
        p = full.pivot_table(
            index="_date", columns="symbol", values=c, aggfunc="first"
        ).sort_index()
        panels[c] = p
    close_p = full.pivot_table(
        index="_date", columns="symbol", values="close", aggfunc="first"
    ).sort_index()
    close_p = close_p.ffill().bfill(axis=1).bfill()
    panels["close"] = close_p

    def rank_cs(panel):
        return panel.rank(axis=1, pct=True).fillna(0.5)

    rn = {f: rank_cs(panels[f]) for f in factors}
    rn["close"] = panels["close"]

    all_dates = sorted(set.intersection(*(set(p.index) for p in list(rn.values()))))
    common = sorted(set.intersection(*(set(p.columns) for p in list(rn.values()))))
    rn = {
        n: p.loc[all_dates, [c for c in common if c in p.columns]]
        for n, p in rn.items()
    }
    close = rn.pop("close")

    fwd = close.shift(-1) / close - 1
    fwd = fwd.iloc[:-1]
    rn_dates = sorted(close.index)
    print(f"Aligned: {len(rn_dates)} dates, {len(common)} symbols")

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
    ENSEMBLES = {"ens_equal": dict.fromkeys(COMPOSITES, 1.0)}
    CHAMP_SET = {
        "champion_gen_1",
        "champion_gen_7",
        "champion_gen_8",
        "champion_gen_10",
    }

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

    def evaluate(composite, fwd_ret):
        cd = composite.index.intersection(fwd_ret.index)
        cs = composite.columns.intersection(fwd_ret.columns)
        f, r = composite.loc[cd, cs], fwd_ret.loc[cd, cs]
        if f.size == 0:
            return {}
        ic_s = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
        if len(ic_s) < 3:
            return {"ic": 0, "ir": 0, "score": 0, "n": 0}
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

    def build_ensemble(zs, spec):
        components = {}
        for name, _ew in spec.items():
            fw = COMPOSITES[name]
            c = build(zs, fw)
            components[name] = c.rank(axis=1, pct=True)
        total_w = sum(spec.values())
        result = None
        for name, w in spec.items():
            p = components[name] * (w / total_w)
            result = p if result is None else result + p
        return result

    print("\n" + "=" * 80)
    print("Composite Factor Evaluation")
    print("=" * 80)

    # Full period
    print(f"\nFULL PERIOD ({rn_dates[0]} ~ {rn_dates[-1]}, {len(rn_dates)} dates)")
    for name, fw in COMPOSITES.items():
        c = build(rn, fw)
        res = evaluate(c, fwd)
        print(
            f"  {name:20s} | IC={res.get('ic', 0):.4f} IR={res.get('ir', 0):.3f} "
            f"MONO={res.get('mono', 0):.2f} SCORE={res.get('score', 0):.1f} N={res.get('n', 0)}"
        )
    ens = build_ensemble(rn, ENSEMBLES["ens_equal"])
    res = evaluate(ens, fwd)
    print(
        f"  {'ens_equal':20s} | IC={res.get('ic', 0):.4f} IR={res.get('ir', 0):.3f} "
        f"MONO={res.get('mono', 0):.2f} SCORE={res.get('score', 0):.1f} N={res.get('n', 0)}"
    )

    # Multi-period evaluation
    for label, ndays in [
        ("LAST 5", 5),
        ("LAST 10", 10),
        ("LAST 20", 20),
        ("LAST 30", 30),
    ]:
        if ndays > len(rn_dates):
            continue
        sub = rn_dates[-ndays:]
        if len(sub) < 3:
            continue
        print(f"\n{label} ({sub[0]} ~ {sub[-1]}, {len(sub)} dates)")
        ens_sub = ens.loc[ens.index.intersection(sub)]
        res = evaluate(ens_sub, fwd)
        q = (ens_sub.rank(axis=1, pct=True) * 5).clip(0, 4).astype(int)
        qv = []
        for i in range(5):
            qv.append(
                fwd.loc[fwd.index.intersection(q.index)][q == i].mean(axis=1).mean()
            )
        print(
            f"  ens_equal | IC={res.get('ic', 0):.4f} IR={res.get('ir', 0):.3f} "
            f"MONO={res.get('mono', 0):.2f} SCORE={res.get('score', 0):.1f}"
        )
        print(f"  Q1~Q5: {[f'{v:.6f}' for v in qv]}")

    # Latest top holdings
    latest = ens.index.max()
    if latest is not None and not pd.isna(latest):
        top20 = ens.loc[latest].dropna().sort_values(ascending=False).head(20)
        print(f"\n{'=' * 80}")
        print(f"Latest top holdings ({latest}):")
        print(f"{'=' * 80}")
        print(top20.to_string())


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nDone in {time.time() - t0:.1f}s")
