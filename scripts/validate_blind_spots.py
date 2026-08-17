"""Glue script: validate 4 blind spots.

Reuses:
  - data: data_cache/market_data/ (macro/industry/dividend/stock parquet)
  - formulas: analysis_v2/factors/macro.py (macro_stress_index, growth/inflation/liquidity regime)
  - regime classifier: analysis_v2/evaluation/regime/classifier.py
  - test method: merged_daily_alpha.csv 13-dim daily alpha + Pearson + BH-FDR
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).parent.parent
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("blindspot")

OUT_DIR = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "blind_spot_validation"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA_FILE = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "merged_daily_alpha.csv"
)
DIM_NAMES = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "Activity",
    "Oscillator",
    "Growth",
    "Leverage",
    "Accounting",
    "Liquidity",
    "Efficiency",
    "CashFlow",
    "Analyst",
]
TECH = ["Defense", "Alpha", "Theme", "Activity", "Oscillator"]


def _read_part_dir(part_dir: Path, cols: list[str] | None = None) -> pd.DataFrame:
    """Read all date=*/data.parquet under part_dir, extract date from path."""
    if not part_dir.exists():
        return pd.DataFrame()
    files = sorted(part_dir.glob("date=*/data.parquet"))
    if not files:
        return pd.DataFrame()
    rows = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            if cols:
                keep = [c for c in cols if c in df.columns]
                df = df[keep]
            date_str = f.parent.name.replace("date=", "")
            df["__date"] = pd.to_datetime(date_str)
            rows.append(df)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def load_alpha():
    a = pd.read_csv(ALPHA_FILE, parse_dates=["date"]).set_index("date")
    bad = a[TECH].apply(lambda r: r.nunique() == 1, axis=1)
    a = a[~bad]
    log.info(f"  alpha_clean: {a.shape} (removed {bad.sum()} bad days)")
    return a


def compute_stress_full() -> pd.Series:
    """Reuse formula from macro.py:MacroStressIndexFactor._compute_macro (line 622-647)."""
    by = _read_part_dir(ROOT / "data_cache" / "market_data" / "daily" / "bond_yield")
    if by.empty:
        return pd.Series(dtype=float)
    # Column name changed over time: yield_10y (pre-2020) vs yield_cn_10y (2020+)
    y10 = by.get("yield_cn_10y", by.get("yield_10y"))
    y1 = by.get("yield_cn_2y", by.get("yield_1y"))
    by["y10"] = pd.to_numeric(y10, errors="coerce")
    by["y1"] = pd.to_numeric(y1, errors="coerce")
    bond = by.groupby("__date").agg({"y10": "mean", "y1": "mean"}).dropna()
    bond["spread"] = bond["y10"] - bond["y1"]
    bond = bond.sort_index()

    sh = _read_part_dir(
        ROOT / "data_cache" / "market_data" / "daily" / "shibor_rate",
        cols=["shibor_overnight"],
    )
    if sh.empty:
        return pd.Series(dtype=float)
    sh["shibor_overnight"] = pd.to_numeric(sh["shibor_overnight"], errors="coerce")
    shibor = sh.groupby("__date")["shibor_overnight"].mean().sort_index()

    df = pd.DataFrame({"spread": bond["spread"], "shibor": shibor}).dropna()
    if len(df) < 252:
        return pd.Series(dtype=float)
    spread_stress = np.clip(-df["spread"] / 1.0, 0, 1)
    shibor_stress = np.clip((df["shibor"] - 1.0) / 2.0, 0, 1)
    stress = (spread_stress * 0.5 + shibor_stress * 0.5) * 100
    return stress.astype(int)


def compute_growth_full() -> pd.Series:
    pmi = _read_part_dir(
        ROOT / "data_cache" / "market_data" / "daily" / "pmi_index",
        cols=["pmi_manufacturing"],
    )
    if pmi.empty:
        return pd.Series(dtype=float)
    pmi["pmi_manufacturing"] = pd.to_numeric(pmi["pmi_manufacturing"], errors="coerce")
    pmi = pmi.groupby("__date")["pmi_manufacturing"].mean().sort_index()
    if len(pmi) < 13:
        return pd.Series(dtype=float)
    pmi3 = pmi.rolling(3).mean()
    pmi12 = pmi.rolling(12).mean()
    r = pd.Series(1, index=pmi.index)
    r[(pmi > 50) & (pmi3 > pmi12)] = 2
    r[(pmi < 50) & (pmi3 < pmi12)] = 0
    return r.dropna()


def compute_inflation_full() -> pd.Series:
    cpi = _read_part_dir(
        ROOT / "data_cache" / "market_data" / "daily" / "cpi_data", cols=["cpi_yoy"]
    )
    if cpi.empty:
        return pd.Series(dtype=float)
    cpi["cpi_yoy"] = pd.to_numeric(cpi["cpi_yoy"], errors="coerce")
    cpi = cpi.groupby("__date")["cpi_yoy"].mean().sort_index()
    r = pd.Series(1, index=cpi.index)
    r[cpi > 3.0] = 2
    r[cpi < 0.0] = 0
    return r.dropna()


def compute_liquidity_full() -> pd.Series:
    m2 = _read_part_dir(
        ROOT / "data_cache" / "market_data" / "daily" / "m2_supply", cols=["m2_yoy"]
    )
    if m2.empty:
        return pd.Series(dtype=float)
    m2["m2_yoy"] = pd.to_numeric(m2["m2_yoy"], errors="coerce")
    m2 = m2.groupby("__date")["m2_yoy"].mean().sort_index()
    r = pd.Series(1, index=m2.index)
    r[m2 > 12.0] = 2
    r[m2 < 8.0] = 0
    return r.dropna()


def classify_market_regime_full() -> pd.Series:
    """Reuse evaluation/regime/classifier.py:classify_regime (start from 2018)."""
    from analysis_v2.indicators.regime import Regime, RegimeConfig

    idir = ROOT / "data_cache" / "market_data" / "daily" / "index_daily"
    if not idir.exists():
        return pd.Series(dtype=object)
    files = sorted(idir.glob("date=*/data.parquet"))
    rows = []
    for f in files:
        try:
            df = pd.read_parquet(f, columns=["index_code", "close"])
            hs = df[df["index_code"].astype(str).str.contains("000300", na=False)]
            if len(hs) > 0:
                rows.append(
                    (f.parent.name.replace("date=", ""), float(hs["close"].iloc[0]))
                )
        except Exception:
            continue
    if len(rows) < 100:
        return pd.Series(dtype=object)
    px = pd.Series(dict(rows)).sort_index()
    px.index = pd.to_datetime(px.index)
    rets = px.pct_change().dropna()
    cfg = RegimeConfig(lookback_days=60)
    ann = rets.rolling(cfg.lookback_days).mean() * 252
    vol = rets.rolling(cfg.lookback_days).std() * np.sqrt(252)
    vt = vol.quantile(cfg.high_vol_percentile)
    bull = ann > cfg.bull_annual_return
    bear = ann < cfg.bear_annual_return
    hv = vol > vt
    out = pd.Series(index=rets.index, dtype=object)
    out[hv & (bull | bear)] = Regime.HIGH_VOL.value
    out[bull & ~hv] = Regime.BULL.value
    out[bear & ~hv] = Regime.BEAR.value
    out[~bull & ~bear & ~hv] = Regime.SIDEWAYS.value
    out[hv & ~bull & ~bear] = Regime.HIGH_VOL.value
    return out


def compute_dividend_factor() -> pd.Series:
    """Market-level daily dividend signal: total cash dividend announced on each day."""
    div_dir = ROOT / "data_cache" / "market_data" / "meta" / "dividend"
    log.info("  loading ex-dividend (market aggregate)...")
    rows = []
    for f in sorted(div_dir.glob("ex_date=*/data.parquet")):
        try:
            df = pd.read_parquet(f, columns=["symbol", "cash_dividend"])
            df["ex_date"] = f.parent.name.replace("ex_date=", "")
            rows.append(df)
        except Exception:
            continue
    if not rows:
        return pd.Series(dtype=float)
    div = pd.concat(rows, ignore_index=True)
    div["ex_date"] = pd.to_datetime(div["ex_date"])
    div = div[div["cash_dividend"] > 0]
    # Daily market total cash dividend (a flow signal)
    daily = div.groupby("ex_date")["cash_dividend"].sum()
    daily.index = pd.to_datetime(daily.index)
    # 60d rolling mean
    daily_ma = daily.rolling(60, min_periods=20).mean()
    return daily_ma.dropna()


def compute_industry_momentum(lookback: int = 20) -> pd.Series:
    idir = ROOT / "data_cache" / "market_data" / "daily" / "industry_daily"
    log.info("  loading industry daily...")
    rows = []
    for f in sorted(idir.glob("date=*/data.parquet")):
        try:
            df = pd.read_parquet(f)
            if "industry_name" in df.columns and "close" in df.columns:
                df["date"] = f.parent.name.replace("date=", "")
                rows.append(df[["date", "industry_name", "close"]])
        except Exception:
            continue
    if not rows:
        return pd.Series(dtype=float)
    data = pd.concat(rows, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    pivot = data.pivot_table(
        index="date", columns="industry_name", values="close", aggfunc="first"
    ).sort_index()
    rets = pivot.pct_change(lookback)
    daily = rets.apply(
        lambda r: (
            (r.nlargest(3).mean() - r.nsmallest(3).mean())
            if r.notna().sum() >= 6
            else np.nan
        ),
        axis=1,
    )
    return daily.dropna()


def rolling_corr(x: pd.Series, y: pd.Series, window: int = 24):
    s = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(s) < 30:
        return {
            "n": len(s),
            "r": np.nan,
            "t": np.nan,
            "p": np.nan,
            "sig_w": 0,
            "tot_w": 0,
        }
    r, p = stats.pearsonr(s["x"], s["y"])
    t = r * np.sqrt((len(s) - 2) / max(1 - r**2, 1e-9))
    sw, tw = 0, 0
    for i in range(window, len(s) + 1):
        w = s.iloc[i - window : i]
        if w["x"].std() < 1e-9 or w["y"].std() < 1e-9:
            continue
        try:
            _wr, wp = stats.pearsonr(w["x"], w["y"])
        except Exception:
            continue
        tw += 1
        if wp < 0.05:
            sw += 1
    return {"n": len(s), "r": r, "t": t, "p": p, "sig_w": sw, "tot_w": tw}


def main():
    log.info("Loading 13-dim daily alpha...")
    alpha = load_alpha()
    log.info(f"  alpha range: {alpha.index.min().date()} -> {alpha.index.max().date()}")

    log.info("[Blind 1a] macro_stress_index (full range)...")
    stress = compute_stress_full()
    log.info(
        f"  stress: {stress.index.min().date()} -> {stress.index.max().date()}, n={len(stress)}"
    )

    log.info("[Blind 1b] market regime classifier (from 2018)...")
    regime = classify_market_regime_full()
    regime_map = {"bull": 2, "sideways": 1, "bear": -1, "high_vol": 0}
    regime_num = regime.map(regime_map)
    if len(regime):
        log.info(f"  regime dist: {dict(regime.value_counts())}")

    log.info("[Blind 4a] growth_regime (PMI)...")
    growth = compute_growth_full()
    log.info(
        f"  growth: {growth.index.min().date()} -> {growth.index.max().date()}, n={len(growth)}"
    )

    log.info("[Blind 4b] inflation_regime (CPI)...")
    inflation = compute_inflation_full()
    log.info(
        f"  inflation: {inflation.index.min().date()} -> {inflation.index.max().date()}, n={len(inflation)}"
    )

    log.info("[Blind 4c] liquidity_regime (M2)...")
    liquidity = compute_liquidity_full()
    log.info(
        f"  liquidity: {liquidity.index.min().date()} -> {liquidity.index.max().date()}, n={len(liquidity)}"
    )

    log.info("[Blind 2] dividend top-bottom (sampling)...")
    div = compute_dividend_factor()
    log.info(
        f"  div: {div.index.min().date() if len(div) else 'EMPTY'} -> {div.index.max().date() if len(div) else 'EMPTY'}, n={len(div)}"
    )

    log.info("[Blind 3] industry top-bottom momentum (20d)...")
    ind = compute_industry_momentum(lookback=20)
    log.info(
        f"  ind: {ind.index.min().date()} -> {ind.index.max().date()}, n={len(ind)}"
    )

    macro_combined = pd.DataFrame({"g": growth, "i": inflation, "l": liquidity}).mean(
        axis=1
    )

    blind_spots = {
        "regime_stress": stress.reindex(alpha.index).ffill(),
        "regime_classifier": regime_num.reindex(alpha.index).ffill(),
        "macro_growth": growth.reindex(alpha.index).ffill(),
        "macro_inflation": inflation.reindex(alpha.index).ffill(),
        "macro_liquidity": liquidity.reindex(alpha.index).ffill(),
        "macro_combined": macro_combined.reindex(alpha.index).ffill(),
        "dividend_topbot": div.reindex(alpha.index).fillna(0),
        "industry_topbot": ind.reindex(alpha.index).fillna(0),
    }

    rows = []
    for bs_name, bs in blind_spots.items():
        bs = bs.dropna()
        if len(bs) < 30:
            log.warning(f"  {bs_name}: too few ({len(bs)}), skip")
            continue
        log.info(f"  testing {bs_name} (n={len(bs)})")
        for dim in DIM_NAMES:
            if dim not in alpha.columns:
                continue
            y = alpha[dim].dropna()
            r = rolling_corr(bs, y, window=24)
            rows.append({"blind_spot": bs_name, "dim": dim, **r})

    df = pd.DataFrame(rows)
    if df.empty:
        log.error("No rows generated")
        return
    df["fdr_q"] = np.nan
    df["fdr_sig"] = False
    for bs in df["blind_spot"].unique():
        m = df["blind_spot"] == bs
        if m.sum() == 0:
            continue
        _, q, _, _ = multipletests(df.loc[m, "p"].fillna(1.0), method="fdr_bh")
        df.loc[m, "fdr_q"] = q
        df.loc[m, "fdr_sig"] = q < 0.05

    df.to_csv(OUT_DIR / "blind_spot_correlation.csv", index=False)
    log.info(f"Saved blind_spot_correlation.csv ({len(df)} rows)")

    summary = []
    for bs in df["blind_spot"].unique():
        s = df[df["blind_spot"] == bs]
        nf = int(s["fdr_sig"].sum())
        nn = int((s["p"] < 0.05).sum())
        best = s.loc[s["t"].abs().idxmax()] if len(s) > 0 else None
        summary.append(
            {
                "blind_spot": bs,
                "n_dims": len(s),
                "n_fdr_sig": nf,
                "n_nom_sig": nn,
                "best_dim": best["dim"] if best is not None else "",
                "best_r": best["r"] if best is not None else np.nan,
                "best_t": best["t"] if best is not None else np.nan,
                "best_p": best["p"] if best is not None else np.nan,
            }
        )
    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT_DIR / "blind_spot_summary.csv", index=False)
    log.info("\n" + sdf.to_string(index=False))

    rep = [
        "# 4 大盲点验证报告\n",
        "## 0 — 验证方法\n",
        "- 数据: `data_cache/market_data/` (宏观/行业/分红/股票日线 parquet)",
        "- 公式复用: `analysis_v2/factors/macro.py` 中 `MacroStressIndexFactor` (line 622-647)、`GrowthRegimeFactor` (line 444-481)、`InflationRegimeFactor` (line 482-512)、`LiquidityRegimeFactor` (line 513-553)",
        "- 市场状态分类复用: `analysis_v2/evaluation/regime/classifier.py:classify_regime`",
        "- 检验方法: `merged_daily_alpha.csv` 13 维日 alpha + Pearson 滚动相关 + BH-FDR",
        "- 数据清洗: 剔除 138 天 5 维同值污染",
        "",
    ]
    rep.append("## 1 — 盲点验证结果汇总\n")
    for _, r in sdf.iterrows():
        verdict = (
            "✅ 有效"
            if r["n_fdr_sig"] >= 1
            else ("⚠️ 弱" if r["n_nom_sig"] >= 1 else "❌ 无效")
        )
        rep.append(f"### {r['blind_spot']}  {verdict}")
        rep.append(
            f"- 显著维度数: FDR={r['n_fdr_sig']}, Nom={r['n_nom_sig']} / {r['n_dims']}"
        )
        if r["best_dim"]:
            rep.append(
                f"- 最佳维度: {r['best_dim']} (r={r['best_r']:+.3f}, t={r['best_t']:+.2f}, p={r['best_p']:.2e})"
            )
        rep.append("")

    rep.append("## 2 — 完整 Pearson 相关矩阵\n")
    pvt = df.pivot_table(
        index="blind_spot", columns="dim", values="r", aggfunc="first"
    ).round(3)
    rep.append(pvt.to_markdown())
    rep.append("\n## 3 — p 值矩阵\n")
    pvp = df.pivot_table(
        index="blind_spot", columns="dim", values="p", aggfunc="first"
    ).round(4)
    rep.append(pvp.to_markdown())
    rep.append("\n## 4 — FDR 显著标记 (✅)\n")
    pvf = df.pivot_table(
        index="blind_spot", columns="dim", values="fdr_sig", aggfunc="first"
    )
    rep.append(pvf.replace({True: "✅", False: ""}).to_markdown())

    (OUT_DIR / "blind_spot_report.md").write_text("\n".join(rep))
    log.info("Saved blind_spot_report.md")
    log.info("DONE")


if __name__ == "__main__":
    main()
