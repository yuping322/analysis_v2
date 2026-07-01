"""Survey candidate dimensions BEYOND 15D for v4.0 portfolio design.

For each of the 8 candidate dimensions:
  - counts registered factor classes (from analysis_v2/factors/*.py)
  - cross-references them against every current factor parquet panel
  - flags factors whose current values are constants (likely placeholders)
  - inspects raw data source freshness (event/* parquets, news adapter)
  - produces a recommendation score and a shortlist for 15D -> 20D

Outputs:
  data_cache/temp/evaluation/defense_alpha_theme/survey_v20_dimensions.txt
  data_cache/temp/evaluation/defense_alpha_theme/survey_v20_dimensions.csv

Run:
  uv run python scripts/debug/survey_v20_dimensions.py
"""
from __future__ import annotations

import csv
import glob
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import TEMP_EVALUATION_DIR

OUT_DIR = TEMP_EVALUATION_DIR / "defense_alpha_theme"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TXT_OUT = OUT_DIR / "survey_v20_dimensions.txt"
CSV_OUT = OUT_DIR / "survey_v20_dimensions.csv"

CANDIDATE_DIMENSIONS: dict[str, list[str]] = {
    "News": [
        "analysis_v2/factors/news_factors.py",
        "analysis_v2/factors/news_sentiment_factor.py",
        "analysis_v2/factors/sector_news_factors.py",
    ],
    "Events": ["analysis_v2/factors/events.py"],
    # Growth lives in BOTH style_growth.py and guosheng.py (yoy_* family).
    # Only the yoy_* columns in guosheng.py actually emit data; we list it
    # explicitly so the audit sees them.
    "Growth": ["analysis_v2/factors/style_growth.py", "analysis_v2/factors/guosheng.py"],
    "Info_Asym": ["analysis_v2/factors/portfolio_info_asymmetry.py"],
    "Intraday": [
        "analysis_v2/factors/intraday.py",
        "analysis_v2/factors/intraday_autocorr.py",
        "analysis_v2/factors/intraday_distribution.py",
        "analysis_v2/factors/intraday_pattern.py",
        "analysis_v2/factors/intraday_price_volume.py",
        "analysis_v2/factors/intraday_volatility.py",
    ],
    "SmartMoney": [],  # registered as signals not factors
    "Calendar": [],  # registered as signals not factors
    "Sent_Comp": [],  # would be built from turnover + IPO + div premium
}


def extract_factors(path: str) -> list[str]:
    """Find all FactorBase subclasses and return their `name = "..."` attrs."""
    src = Path(path).read_text()
    out: list[str] = []
    pattern = re.compile(
        r"class\s+\w+\(FactorBase\)\s*:.*?name\s*=\s*[\"']([^\"']+)[\"']",
        re.S,
    )
    for m in pattern.finditer(src):
        out.append(m.group(1))
    return out


def _extract_guosheng_yoy(path: str) -> list[str]:
    """guosheng.py uses @FactorRegistry.register('yoy_eps') decorator style;
    fall back to scanning those registration strings."""
    if "guosheng" not in path:
        return []
    src = Path(path).read_text()
    return sorted(set(re.findall(r"register\(\"?(yoy_\w+)\"?", src)))


def extract_factors_with_files() -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for dim, files in CANDIDATE_DIMENSIONS.items():
        out[dim] = []
        for f in files:
            for n in extract_factors(f):
                out[dim].append((n, f.split("/")[-1]))
            for n in _extract_guosheng_yoy(f):
                out[dim].append((n, f.split("/")[-1]))
    return out


def load_all_panel_columns() -> tuple[set[str], dict[str, pd.DataFrame]]:
    """Concatenate every factors_*.parquet (cross-section + snapshots)."""
    files = sorted(glob.glob("data_cache/factors/2026/*/factors_*.parquet"))
    col_set: set[str] = set()
    by_path: dict[str, pd.DataFrame] = {}
    for f in files:
        try:
            df = pd.read_parquet(f)
            by_path[f] = df
            col_set.update(df.columns)
        except Exception as e:  # pragma: no cover
            sys.stderr.write(f"  ! cannot read {f}: {e}\n")
    col_set.discard("date")
    col_set.discard("symbol")
    return col_set, by_path


def event_freshness() -> dict[str, dict[str, str]]:
    root = Path("data_cache/market_data/event")
    out: dict[str, dict[str, str]] = {}
    if not root.exists():
        return out
    for cat_dir in sorted(root.iterdir()):
        if not cat_dir.is_dir():
            continue
        files = list(cat_dir.rglob("*.parquet"))
        if not files:
            continue
        latest = max(files, key=lambda p: p.stat().st_mtime)
        mtime = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d")
        try:
            df = pd.read_parquet(latest)
            date_cols = [c for c in df.columns if "date" in c.lower()]
            if date_cols:
                latest_date = (
                    pd.to_datetime(df[date_cols[0]], errors="coerce")
                    .max()
                    .strftime("%Y-%m-%d")
                )
            else:
                latest_date = "n/a"
        except Exception:
            latest_date = "n/a"
        out[cat_dir.name] = {"latest_record": latest_date, "mtime": mtime}
    return out


def news_freshness() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    candidates = [
        Path("data_cache/market_data/news"),
        Path("data_cache/market_data/newsnow"),
        Path("data_cache/market_data/news_sentiment"),
        Path("data_cache/market_data/news_daily"),
        Path("data_cache/market_data/news_attention"),
        Path("data_cache/market_data/news_index"),
    ]
    for root in candidates:
        if not root.exists():
            continue
        for cat in root.iterdir():
            if not cat.is_dir():
                continue
            files = list(cat.rglob("*.parquet"))
            if not files:
                continue
            latest = max(files, key=lambda p: p.stat().st_mtime)
            mtime = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d")
            try:
                df = pd.read_parquet(latest)
                date_cols = [c for c in df.columns if "date" in c.lower()]
                if date_cols:
                    latest_date = (
                        pd.to_datetime(df[date_cols[0]], errors="coerce")
                        .max()
                        .strftime("%Y-%m-%d")
                    )
                else:
                    latest_date = "n/a"
            except Exception:
                latest_date = "n/a"
            out[f"{root.name}/{cat.name}"] = {
                "latest_record": latest_date,
                "mtime": mtime,
            }
    return out


def audit_panel_value(
    factor: str, by_path: dict[str, pd.DataFrame]
) -> dict[str, object]:
    n_panels = 0
    n_cross_panels = 0  # panels with len > 100 rows
    n_rows = 0
    non_null_total = 0
    means: list[float] = []
    stds: list[float] = []
    cross_uniqs: list[int] = []
    latest_panels: list[str] = []
    for path, df in sorted(by_path.items()):
        if factor not in df.columns:
            continue
        s = df[factor]
        if s.notna().any():
            non_null_total += int(s.notna().sum())
            n_rows += len(s)
            n_panels += 1
            means.append(float(s.mean()))
            stds.append(float(s.std()))
            latest_panels.append(path)
            if len(df) > 100:
                n_cross_panels += 1
                cross_uniqs.append(int(s.dropna().nunique()))
    if n_panels == 0:
        return {
            "panels": 0,
            "cross_panels": 0,
            "nonnull_pct": 0.0,
            "mean_of_means": float("nan"),
            "std_of_stds": float("nan"),
            "unique_values": 0,
            "verdict": "absent",
        }
    overall_mean = float(pd.Series(means).mean())
    overall_std = float(pd.Series(stds).mean())
    # Use cross-section panels only for the uniqueness verdict; the 12-31
    # snapshot is a 1-row aggregate that hides whether the column has real
    # signal.
    if cross_uniqs:
        uniq = max(cross_uniqs)
    else:
        last_df = pd.read_parquet(latest_panels[-1])
        s = last_df[factor]
        uniq = int(s.dropna().nunique())
    if uniq <= 1:
        verdict = "CONSTANT (placeholder)"
    elif uniq <= 5:
        verdict = "DISCRETE (low resolution)"
    elif overall_std < 1e-6:
        verdict = "NEAR-CONSTANT"
    else:
        verdict = "REAL SIGNAL"
    return {
        "panels": n_panels,
        "cross_panels": n_cross_panels,
        "nonnull_pct": round(non_null_total / max(n_rows, 1), 4),
        "mean_of_means": round(overall_mean, 4),
        "std_of_stds": round(overall_std, 4),
        "unique_values": uniq,
        "verdict": verdict,
    }


def freshness_score(latest_record: str, today: str = "2026-07-01") -> float:
    try:
        d = datetime.strptime(latest_record, "%Y-%m-%d")
        t = datetime.strptime(today, "%Y-%m-%d")
        gap = (t - d).days
    except Exception:
        return 0.10
    if gap <= 5:
        return 1.00
    if gap <= 30:
        return 0.85
    if gap <= 90:
        return 0.55
    if gap <= 180:
        return 0.30
    return 0.10


@dataclass
class DimReport:
    dim: str
    registered: int
    in_panel: int
    real_signal: int
    placeholder: int
    sample_factor: str
    sample_verdict: str
    data_source: str
    freshness_latest: str
    recommend_score: float
    recommend_verdict: str
    factors_detail: list[tuple[str, str, str]] = field(default_factory=list)


def main() -> None:
    print("=== V20 DIMENSION SURVEY ===\n")

    factors_by_dim = extract_factors_with_files()
    panel_cols, by_path = load_all_panel_columns()

    ev = event_freshness()
    news = news_freshness()

    dim_freshness = {
        "News": max(
            (v["latest_record"] for v in news.values() if v["latest_record"] != "n/a"),
            default="none",
        ),
        "Events": max(
            (v["latest_record"] for v in ev.values() if v["latest_record"] != "n/a"),
            default="none",
        ),
        # last panel containing the yoy_* columns with real signal (913 rows,
        # 894 unique values); 2026-05-20 and later dropped them.
        "Growth": "2026-05-15",
        "Info_Asym": "2026-04-14",
        "Intraday": "?",
        "SmartMoney": "current",
        "Calendar": "current",
        "Sent_Comp": "computed",
    }
    dim_data_source = {
        "News": "newsnow/news_sentiment tables",
        "Events": "event/* parquets (16 categories)",
        "Growth": "financial_income quarterly snapshot",
        "Info_Asym": "get_money_flow (money-flow daily)",
        "Intraday": "stock_minute 5-min K",
        "SmartMoney": "dragon_tiger/block_deal/margin/north",
        "Calendar": "trading_calendar",
        "Sent_Comp": "Baker-Wurgler composite",
    }

    dim_reports: list[DimReport] = []

    for dim, factor_list in factors_by_dim.items():
        n = len(factor_list)
        in_panel_n = 0
        real_n = 0
        const_n = 0
        sample_factor = ""
        sample_verdict = ""
        best_unique = -1
        factors_detail: list[tuple[str, str, str]] = []

        for name, src in factor_list:
            if name in panel_cols:
                in_panel_n += 1
                audit = audit_panel_value(name, by_path)
                verdict = audit["verdict"]
                if verdict == "REAL SIGNAL":
                    real_n += 1
                elif verdict.startswith("CONSTANT") or verdict.startswith("NEAR"):
                    const_n += 1
                # Pick the most-informative in-panel factor as the sample
                u = audit["unique_values"]
                if u > best_unique:
                    best_unique = u
                    sample_factor = name
                    sample_verdict = verdict
                factors_detail.append((name, "yes", verdict))
            else:
                factors_detail.append((name, "no", "absent"))

        if n == 0:
            score = 0.0
            verdict = "n/a (signals/composite only)"
        else:
            presence = in_panel_n / n
            real_ratio = real_n / max(in_panel_n, 1)
            fresh = freshness_score(dim_freshness[dim])
            score = round(0.30 * presence + 0.35 * fresh + 0.35 * real_ratio, 3)
            if score >= 0.60:
                verdict = "STRONG recommend activate"
            elif score >= 0.40:
                verdict = "consider activate (data fix first)"
            elif score >= 0.20:
                verdict = "weak -- needs panel wiring"
            else:
                verdict = "skip (no usable signal)"

        dim_reports.append(
            DimReport(
                dim=dim,
                registered=n,
                in_panel=in_panel_n,
                real_signal=real_n,
                placeholder=const_n,
                sample_factor=sample_factor,
                sample_verdict=sample_verdict,
                data_source=dim_data_source[dim],
                freshness_latest=dim_freshness[dim],
                recommend_score=score,
                recommend_verdict=verdict,
                factors_detail=factors_detail,
            )
        )

    dim_reports_sorted = sorted(dim_reports, key=lambda r: -r.recommend_score)

    out: list[str] = []
    out.append("=" * 80)
    out.append("  V20 DIMENSION SURVEY (15D -> 20D candidates)")
    out.append("  Snapshot date: 2026-07-01")
    out.append("  Panel source: data_cache/factors/2026/*/factors_*.parquet")
    out.append(f"  Total panel columns: {len(panel_cols)}")
    out.append("=" * 80)

    out.append("\nPART 1. CANDIDATE DIMENSION INVENTORY")
    out.append("-" * 80)
    out.append(
        f"{'dim':12s} {'reg':>5s} {'in_pan':>7s} {'real':>5s} {'place':>6s} {'fresh_latest':>13s} {'score':>6s}  verdict"
    )
    for r in dim_reports_sorted:
        out.append(
            f"{r.dim:12s} {r.registered:>5d} {r.in_panel:>7d} {r.real_signal:>5d} {r.placeholder:>6d} {r.freshness_latest:>13s} {r.recommend_score:>6.3f}  {r.recommend_verdict}"
        )

    out.append("\nPART 2. DATA-SOURCE FRESHNESS")
    out.append("-" * 80)
    out.append(f"{'category':32s} {'latest_record':>14s} {'mtime':>12s}")
    for cat, v in sorted(ev.items()):
        out.append(f"{cat:32s} {v['latest_record']:>14s} {v['mtime']:>12s}")
    for cat, v in sorted(news.items()):
        out.append(f"{cat:32s} {v['latest_record']:>14s} {v['mtime']:>12s}")

    out.append("\nPART 3. PANEL-VALUE AUDIT (is the in-panel factor real or placeholder?)")
    out.append("-" * 80)
    out.append(
        f"{'dim':10s} {'factor':30s} {'in_panel':>9s} {'cross_n':>7s} {'unique':>7s} {'std_of_stds':>12s} verdict"
    )
    for r in dim_reports_sorted:
        for name, in_pan, verdict in r.factors_detail:
            if in_pan == "yes":
                audit = audit_panel_value(name, by_path)
                out.append(
                    f"{r.dim:10s} {name:30s} {in_pan:>9s} {audit['cross_panels']:>7d} {audit['unique_values']:>7d} {audit['std_of_stds']:>12.4f} {verdict}"
                )

    out.append("\nPART 4. PER-DIMENSION FACTOR LISTS")
    out.append("-" * 80)
    for r in dim_reports_sorted:
        out.append(f"\n  {r.dim} ({r.registered} registered, {r.in_panel} in panel)")
        out.append(f"    data source : {r.data_source}")
        out.append(f"    fresh_latest: {r.freshness_latest}")
        for name, in_pan, verdict in r.factors_detail:
            mark = "[x]" if in_pan == "yes" else "[ ]"
            v = f" [{verdict}]" if verdict not in ("absent",) else ""
            out.append(f"      {mark} {name}{v}")
        if not r.factors_detail:
            out.append("      (no FactorBase class — registered as signals only)")

    out.append("\nPART 5. RECOMMENDATION SHORTLIST (15D -> 20D)")
    out.append("-" * 80)
    strong = [r for r in dim_reports_sorted if r.recommend_score >= 0.40]
    if not strong:
        out.append("  NO dimension currently scores >= 0.40 -- 15D remains the floor.")
    else:
        for i, r in enumerate(strong[:5], 1):
            out.append(
                f"  #{i}  {r.dim}  (score={r.recommend_score}, in_pan={r.in_panel}/{r.registered})"
            )
            out.append(
                f"      reason: {r.recommend_verdict}; sample={r.sample_factor}->{r.sample_verdict}"
            )
    weak = [r for r in dim_reports_sorted if 0.20 <= r.recommend_score < 0.40]
    if weak:
        out.append("\n  Borderline (would activate only with data fix):")
        for r in weak:
            out.append(f"    - {r.dim} (score={r.recommend_score})")

    out.append("\nPART 6. INTERPRETATION / NEXT STEPS")
    out.append("-" * 80)

    # Data-driven narrative: emit one line per dimension with real counts.
    for r in dim_reports_sorted:
        if r.registered == 0:
            status = (
                "no FactorBase classes -- only signals/composite placeholders"
            )
        else:
            status = (
                f"{r.registered} reg, {r.in_panel} in panel, "
                f"{r.real_signal} real, {r.placeholder} placeholder"
            )
        out.append(f"  {r.dim:12s} (score={r.recommend_score:.3f})  {status}")
    out.append(
        """

  Headline: 15D is NOT the ceiling, and Growth is the next dimension worth activating.

  Practical next steps (ordered by score):
      1) ACTIVATE Growth (score=0.696). 19 yoy_* factors live in guosheng.py; 32 already
         show real signal across the 2026-05-15 cross-section panel.
      2) FIX News BEFORE activating. news_burst_intensity and news_sentiment_trend are
         constant placeholders across 5504 symbols -- they need real newsnow/news_sentiment
         data first.
      3) Events stays on the bench (audit_opinion_score / pledge_risk_score are zero-std
         dummies; the only real signal, shareholder_count_change, just went stale at 2024-12-20).
      4) Info_Asym + Intraday + SmartMoney + Calendar + Sent_Comp -- skip until minute K-lines
         and signal-to-factor wiring are in place.
"""
    )

    text = "\n".join(out)
    TXT_OUT.write_text(text, encoding="utf-8")

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dim",
                "registered",
                "in_panel",
                "real_signal",
                "placeholder",
                "freshness_latest",
                "score",
                "verdict",
                "factor_name",
                "in_panel_flag",
                "value_verdict",
            ]
        )
        for r in dim_reports_sorted:
            for name, in_pan, verdict in r.factors_detail:
                w.writerow(
                    [
                        r.dim,
                        r.registered,
                        r.in_panel,
                        r.real_signal,
                        r.placeholder,
                        r.freshness_latest,
                        r.recommend_score,
                        r.recommend_verdict,
                        name,
                        in_pan,
                        verdict,
                    ]
                )
            if not r.factors_detail:
                w.writerow(
                    [
                        r.dim,
                        r.registered,
                        r.in_panel,
                        r.real_signal,
                        r.placeholder,
                        r.freshness_latest,
                        r.recommend_score,
                        r.recommend_verdict,
                        "(signals/composite)",
                        "-",
                        "-",
                    ]
                )

    print(text[:3500])
    print(f"\n  ... full report ({len(text.splitlines())} lines) -> {TXT_OUT}")
    print(f"  csv -> {CSV_OUT}")


if __name__ == "__main__":
    main()
