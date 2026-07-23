"""mine discover-groups — 6-phase factor group discovery pipeline.

Phases:
  0. Discover   — categorize viable factors from FactorRegistry × FactorDiscovery
  1. Intra-dedup — within each category, drop |corr(IC)| > intra_threshold
  2. Composite  — equal-weight z-score per surviving factor, joined per category
  3. Cross-dedup — drop correlated categories at multiple thresholds
  4. IC eval    — FactorEval.ic() on each threshold group's ensemble
  5. Backtest   — long-short decile portfolio per threshold group

Reuses:
  - analysis_v2.evaluation.pipeline.discovery.FactorDiscovery  (existing, scan parquet)
  - analysis_v2.evaluation.statistics.FactorEval                (replaces scipy.stats.spearmanr)
  - analysis_v2.evaluation.pipeline.loader.DataLoader           (load_factor_panels / close)
  - analysis_v2.cli_commands._shared.list_available_factors (registry categories)

Output dir: data_cache/temp/mining/discover_groups_<run_id>/
  ├─ result.json   structured summary
  ├─ report.md      human-readable report
  └─ manifest.json run metadata
"""

from __future__ import annotations

import datetime
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_MINING_DIR
from analysis_v2.core.run_context import (
    get_run_context,
    has_run_context,
    init_run_context,
)

logger = logging.getLogger(__name__)

DEFAULT_INTRACAT_THRESHOLD = 0.7
DEFAULT_CROSSCAT_THRESHOLDS = [0.65, 0.7, 0.75]
DEFAULT_MAX_FACTORS_PER_CAT = 10
DEFAULT_MIN_DATES = 20
DEFAULT_MIN_STOCKS = 100


# ══════════════════════════════════════════════════════════════════
#  Phase 0: Discover factor categories
# ══════════════════════════════════════════════════════════════════


def _discover_factor_categories(
    fdir: str,
    min_dates: int,
    categories_filter: list[str] | None,
) -> dict[str, list[str]]:
    """Cross-reference Registry categories with cache coverage."""
    from analysis_v2.cli_commands._shared import list_available_factors
    from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery

    reg_df = list_available_factors()
    disc = FactorDiscovery(fdir)
    disc.build_factor_index()
    cache_index = disc._index

    name_to_regcat = dict(zip(reg_df["factor"], reg_df["category"]))

    viable: set[str] = set()
    if cache_index is not None and not cache_index.empty:
        for _, row in cache_index.iterrows():
            if int(row["n_dates"]) >= min_dates:
                viable.add(row["factor_name"])

    by_cat: dict[str, list[str]] = {}
    for fname in viable:
        cat = name_to_regcat.get(fname, "other")
        if cat == "other":
            continue
        if categories_filter and cat not in categories_filter:
            continue
        by_cat.setdefault(cat, []).append(fname)

    by_cat = {k: v for k, v in by_cat.items() if len(v) >= 2}
    return by_cat


# ══════════════════════════════════════════════════════════════════
#  IC helpers via FactorEval (no spearmanr in our code)
# ══════════════════════════════════════════════════════════════════


def _daily_ic_series(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    min_stocks: int,
) -> pd.Series:
    """Daily cross-sectional IC — delegated to FactorEval.ic()."""
    from analysis_v2.evaluation.statistics import FactorEval

    return FactorEval.ic(
        factor_panel, returns_panel, method="rank", min_stocks=min_stocks
    )


def _greedy_dedup(
    metas: list[dict],
    ics: dict[str, pd.Series],
    threshold: float,
) -> tuple[list[dict], dict[str, dict]]:
    """Greedy dedup by IC time-series correlation."""
    selected: list[dict] = []
    removed: dict[str, dict] = {}
    kept: set[str] = set()
    for fm in metas:
        name = fm["name"]
        if name in removed or name not in ics:
            continue
        selected.append(fm)
        kept.add(name)
        ic_this = ics[name]
        for fm2 in metas:
            n2 = fm2["name"]
            if n2 in kept or n2 in removed or n2 not in ics:
                continue
            common = ic_this.index.intersection(ics[n2].index)
            if len(common) < 5:
                continue
            corr = ic_this[common].corr(ics[n2][common])
            if np.isfinite(corr) and abs(corr) > threshold:
                removed[n2] = {
                    "correlated_with": name,
                    "correlation": round(float(corr), 4),
                }
    return selected, removed


# ══════════════════════════════════════════════════════════════════
#  Phase 1: Intra-category dedup
# ══════════════════════════════════════════════════════════════════


def _intra_category_dedup(
    names_by_cat: dict[str, list[str]],
    start: str,
    end: str,
    fdir: str,
    mdir: str,
    threshold: float,
    max_factors: int,
    min_dates: int,
    min_stocks: int,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    from analysis_v2.evaluation.pipeline.loader import DataLoader

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        logger.error("No close data (%s→%s)", start, end)
        return {}, pd.DataFrame()

    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    results: dict[str, list[str]] = {}
    rows: list[dict] = []
    t0 = time.time()

    for cat, factors in sorted(names_by_cat.items(), key=lambda x: -len(x[1])):
        factor_list = factors[:max_factors]
        logger.info("[%s] loading %d/%d factors", cat, len(factor_list), len(factors))
        panels = loader.load_factor_panels(factor_list, start_date=start, end_date=end)
        if not panels:
            continue

        metas: list[dict] = []
        ics: dict[str, pd.Series] = {}
        for name, panel in panels.items():
            ic = _daily_ic_series(panel, returns, min_stocks=min_stocks).dropna()
            if len(ic) >= min_dates:
                ics[name] = ic
                metas.append({"name": name, "score": abs(float(ic.mean()))})

        del panels
        gc.collect()

        if not metas:
            logger.info("[%s] no valid ICs", cat)
            continue

        metas.sort(key=lambda x: x["score"], reverse=True)
        selected, removed = _greedy_dedup(metas, ics, threshold)
        deduped = [s["name"] for s in selected]
        results[cat] = deduped
        rows.append(
            {
                "category": cat,
                "factors_loaded": len(factor_list),
                "valid_ic": len(metas),
                "kept": len(deduped),
                "removed": len(removed),
                "top_ic": round(metas[0]["score"], 4) if metas else 0.0,
            }
        )
        logger.info(
            "[%s] kept %d/%d (top |IC|=%.4f)",
            cat,
            len(deduped),
            len(metas),
            metas[0]["score"] if metas else 0.0,
        )
        del metas, ics, selected, removed
        gc.collect()

    logger.info("Phase 1 done: %d cats in %.1fs", len(results), time.time() - t0)
    return results, pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  Phase 2: Build category composites (equal-weight z-score)
# ══════════════════════════════════════════════════════════════════


def _build_category_composites(
    deduped: dict[str, list[str]],
    start: str,
    end: str,
    fdir: str,
    mdir: str,
    min_stocks: int,
) -> dict[str, pd.Series]:
    from analysis_v2.evaluation.pipeline.loader import DataLoader

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    out: dict[str, pd.Series] = {}
    t0 = time.time()

    for cat, factors in deduped.items():
        if len(factors) < 2:
            continue
        panels = loader.load_factor_panels(factors, start_date=start, end_date=end)
        if len(panels) < 2:
            continue

        date_sets = [set(p.index) for p in panels.values()]
        common_dates = sorted(set.intersection(*date_sets))
        if len(common_dates) < 5:
            del panels
            gc.collect()
            continue

        per_date: dict[Any, pd.Series] = {}
        for dt in common_dates:
            zs = []
            for name, panel in panels.items():
                if dt not in panel.index:
                    continue
                s = panel.loc[dt].dropna()
                if len(s) < min_stocks:
                    continue
                mu, sigma = float(s.mean()), float(s.std())
                if sigma < 1e-10:
                    continue
                zs.append((s - mu) / sigma)
            if zs:
                per_date[dt] = sum(zs) / len(zs)

        if per_date:
            records = []
            for dt, ser in per_date.items():
                for sym, val in ser.items():
                    records.append((dt, sym, float(val)))
            df = pd.DataFrame(records, columns=["date", "symbol", "signal"])
            out[cat] = df.set_index(["date", "symbol"])["signal"]
            logger.info(
                "[%s] composite: %d dates, median %d stocks",
                cat,
                len(per_date),
                int(pd.Series([len(s) for s in per_date.values()]).median()),
            )

        del panels, per_date
        gc.collect()

    logger.info("Phase 2 done: %d composites in %.1fs", len(out), time.time() - t0)
    return out


# ══════════════════════════════════════════════════════════════════
#  Phase 3: Cross-category dedup at multiple thresholds
# ══════════════════════════════════════════════════════════════════


def _cross_category_dedup(
    composites: dict[str, pd.Series],
    thresholds: list[float],
    start: str,
    end: str,
    fdir: str,
    mdir: str,
    min_dates: int,
    min_stocks: int,
) -> dict[float, list[str]]:
    from analysis_v2.evaluation.pipeline.loader import DataLoader

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        logger.error("Phase 3: no close data")
        return {}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    composite_ics: dict[str, pd.Series] = {}
    for cat, comp_s in composites.items():
        dates = sorted(set(comp_s.index.get_level_values("date")) & set(returns.index))
        if len(dates) < min_dates:
            continue
        panel = comp_s.unstack(level="symbol")
        ic = _daily_ic_series(panel, returns, min_stocks=min_stocks).dropna()
        if len(ic) >= min_dates:
            composite_ics[cat] = ic

    logger.info("Phase 3: %d composite IC series", len(composite_ics))
    del returns
    gc.collect()

    groups: dict[float, list[str]] = {}
    for thresh in sorted(thresholds):
        metas = [
            {"name": cat, "score": abs(float(ic.mean()))}
            for cat, ic in composite_ics.items()
        ]
        metas.sort(key=lambda x: x["score"], reverse=True)
        selected, _ = _greedy_dedup(metas, composite_ics, threshold=thresh)
        groups[thresh] = [s["name"] for s in selected]
        logger.info("  T=%.2f: kept %d/%d", thresh, len(groups[thresh]), len(metas))

    return groups


# ══════════════════════════════════════════════════════════════════
#  Phase 4: IC evaluation per threshold group
# ══════════════════════════════════════════════════════════════════


def _evaluate_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
    fdir: str,
    mdir: str,
    min_stocks: int,
) -> dict[str, dict]:
    from analysis_v2.evaluation.statistics import FactorEval

    from analysis_v2.evaluation.pipeline.loader import DataLoader

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        return {}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    out: dict[str, dict] = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            out[str(thresh)] = {"error": "no valid composites"}
            continue

        date_sets = [set(c.index.get_level_values("date")) for c in valid.values()]
        all_dates = sorted(set.intersection(*date_sets))
        all_dates = [d for d in all_dates if d in returns.index]
        if len(all_dates) < 10:
            out[str(thresh)] = {"error": f"only {len(all_dates)} common dates"}
            continue

        ensemble_dict: dict[Any, pd.Series] = {}
        for dt in all_dates:
            vals = []
            for comp_s in valid.values():
                if dt not in comp_s.index.get_level_values("date"):
                    continue
                s = comp_s.xs(dt, level="date").dropna()
                if len(s) >= min_stocks:
                    vals.append(s)
            if vals:
                ensemble_dict[dt] = sum(vals) / len(vals)

        if not ensemble_dict:
            out[str(thresh)] = {"error": "no ensemble dates"}
            continue

        ensemble_panel = pd.DataFrame(ensemble_dict).T
        ic_series = FactorEval.ic(
            ensemble_panel, returns, method="rank", min_stocks=min_stocks
        ).dropna()
        if len(ic_series) < 10:
            out[str(thresh)] = {"error": f"only {len(ic_series)} IC obs"}
            continue

        summary = FactorEval.ic_summary(ic_series)
        out[str(thresh)] = {
            "n_categories": len(valid),
            "n_dates": summary["n_days"],
            "mean_ic": summary["mean_ic"],
            "std_ic": summary["std_ic"],
            "ir": summary["ir"],
            "t_stat": summary["t_stat"],
            "p_value": summary["p_value"],
            "pos_ratio": summary["pos_pct"],
        }

    return out


# ══════════════════════════════════════════════════════════════════
#  Phase 5: Long-short backtest per threshold group
# ══════════════════════════════════════════════════════════════════


def _backtest_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
    fdir: str,
    mdir: str,
    min_stocks: int,
) -> dict[str, dict]:
    from analysis_v2.evaluation.pipeline.loader import DataLoader

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        return {}
    returns_daily = close.pct_change(fill_method=None).fillna(0)
    del close
    gc.collect()

    out: dict[str, dict] = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            continue

        date_sets = [set(c.index.get_level_values("date")) for c in valid.values()]
        all_dates = sorted(set.intersection(*date_sets))
        date_idx = returns_daily.index
        all_dates = [
            d
            for d in all_dates
            if d in date_idx and date_idx.get_loc(d) + 1 < len(date_idx)
        ]
        if len(all_dates) < 20:
            continue

        daily_ls = []
        for dt in all_dates:
            vals = []
            for comp_s in valid.values():
                if dt not in comp_s.index.get_level_values("date"):
                    continue
                s = comp_s.xs(dt, level="date").dropna()
                if len(s) >= min_stocks:
                    vals.append(s)
            if not vals:
                continue
            combined = sum(vals) / len(vals)
            next_dt = date_idx[date_idx.get_loc(dt) + 1]
            next_ret = returns_daily.loc[next_dt]
            common = combined.index.intersection(next_ret.index)
            if len(common) < min_stocks:
                continue
            sig = combined[common]
            rets = next_ret[common]
            n = len(common)
            top_n = max(1, n // 10)
            sorted_sig = sig.sort_values(ascending=False)
            long_ret = float(rets[sorted_sig.head(top_n).index].mean())
            short_ret = float(rets[sorted_sig.tail(top_n).index].mean())
            daily_ls.append(long_ret - short_ret)

        if not daily_ls:
            continue

        ls_series = pd.Series(daily_ls)
        total_ret = float((1 + ls_series).prod() - 1)
        n_years = max(len(ls_series) / 252, 1 / 252)
        ann_ret = (1 + total_ret) ** (1 / n_years) - 1
        vol = float(ls_series.std() * np.sqrt(252))
        sharpe = ann_ret / vol if vol > 0 else 0
        cum = (1 + ls_series).cumprod()
        peak = cum.expanding().max()
        dd = float(((cum - peak) / peak).min())
        win_rate = float((ls_series > 0).mean())

        out[str(thresh)] = {
            "n_categories": len(valid),
            "n_trading_days": int(len(ls_series)),
            "total_return_ls": round(total_ret, 4),
            "annual_return": round(ann_ret, 4),
            "volatility": round(vol, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(dd, 4),
            "win_rate": round(win_rate, 4),
        }

    return out


# ══════════════════════════════════════════════════════════════════
#  Output writers
# ══════════════════════════════════════════════════════════════════


def _write_report(
    out_dir: Path,
    meta: dict,
    names_by_cat: dict[str, list[str]],
    intra_summary: pd.DataFrame,
    deduped: dict[str, list[str]],
    groups: dict[float, list[str]],
    ic_results: dict[str, dict],
    bt_results: dict[str, dict],
) -> None:
    lines: list[str] = []
    lines.append("# mine discover-groups — 报告\n")
    lines.append(
        f"- 区间: {meta['start']} → {meta['end']}"
        f"  | intra-threshold: {meta['intra_threshold']}"
        f"  | cross-thresholds: {meta['cross_thresholds']}\n"
    )
    lines.append(f"- 类别数: {meta['n_categories']}  | 因子总数: {meta['n_factors']}\n")

    lines.append("\n## Phase 0 · 类别发现\n")
    lines.append("| 类别 | 因子数 |")
    lines.append("|------|------|")
    for cat, factors in sorted(names_by_cat.items(), key=lambda x: -len(x[1])):
        lines.append(f"| {cat} | {len(factors)} |")

    if not intra_summary.empty:
        lines.append("\n## Phase 1 · 组内去重\n")
        lines.append("| 类别 | 加载 | 有效IC | 保留 | 去除 | 顶尖|IC| |")
        lines.append("|------|------|------|------|------|--------|")
        for _, r in intra_summary.iterrows():
            lines.append(
                f"| {r['category']} | {r['factors_loaded']} | {r['valid_ic']} | "
                f"{r['kept']} | {r['removed']} | {r['top_ic']} |"
            )

    lines.append("\n## Phase 2 · 类别合成结果\n")
    for cat, factors in sorted(deduped.items()):
        lines.append(f"- **{cat}**: {', '.join(factors)}")

    if groups:
        lines.append("\n## Phase 3 · 跨类去重\n")
        lines.append("| threshold | 保留类别 |")
        lines.append("|-----------|--------|")
        for thresh, kept in sorted(groups.items()):
            lines.append(f"| {thresh:.2f} | {', '.join(kept) if kept else '(空)'} |")

    if ic_results:
        lines.append("\n## Phase 4 · IC 评估\n")
        lines.append(
            "| threshold | n_cats | n_days | mean_ic | std_ic | IR | t_stat |"
            " p_value | pos_ratio |"
        )
        lines.append(
            "|-----------|--------|--------|----------|---------|----|--------|---------|-----------|"
        )
        for thresh, r in sorted(ic_results.items()):
            if "error" in r:
                lines.append(f"| {thresh} | - | - | _{r['error']}_ | | | | | |")
                continue
            lines.append(
                f"| {thresh} | {r['n_categories']} | {r['n_dates']} | "
                f"{r['mean_ic']} | {r['std_ic']} | {r['ir']} | "
                f"{r['t_stat']} | {r['p_value']} | {r['pos_ratio']} |"
            )

    if bt_results:
        lines.append("\n## Phase 5 · 长短回测\n")
        lines.append(
            "| threshold | n_cats | n_days | total_ret | annual | vol |"
            " sharpe | max_dd | win_rate |"
        )
        lines.append(
            "|-----------|--------|--------|-----------|--------|-----|--------|--------|----------|"
        )
        for thresh, r in sorted(bt_results.items()):
            lines.append(
                f"| {thresh} | {r['n_categories']} | {r['n_trading_days']} | "
                f"{r['total_return_ls']} | {r['annual_return']} | {r['volatility']} | "
                f"{r['sharpe']} | {r['max_drawdown']} | {r['win_rate']} |"
            )

    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", "\n".join(lines))


def _write_result_json(
    out_dir: Path,
    payload: dict,
) -> None:
    (out_dir / "result.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def _write_manifest(out_dir: Path, meta: dict) -> None:
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


# ══════════════════════════════════════════════════════════════════
#  Orchestrator
# ══════════════════════════════════════════════════════════════════


def run_discover_groups(
    *,
    start: str,
    end: str,
    intra_threshold: float,
    cross_thresholds: list[float],
    categories: list[str] | None,
    run_all: bool,
    max_factors: int,
    min_dates: int,
    min_stocks: int,
    fdir: str | None,
    mdir: str | None,
    output: str | None,
) -> dict:
    """Run the 6-phase pipeline. Returns the structured result dict."""
    project_root = Path(__file__).resolve().parents[2]
    _fdir = fdir or str(project_root / "data_cache" / "factors")
    _mdir = mdir or str(
        project_root / "data_cache" / "market_data" / "daily" / "stock_daily"
    )

    if output:
        out_dir = Path(output)
    elif has_run_context():
        out_dir = get_run_context().output_dir(TEMP_MINING_DIR)
    else:
        ctx = init_run_context("mine", "discover-groups")
        out_dir = ctx.output_dir(TEMP_MINING_DIR)
        dft = (
            TEMP_MINING_DIR
            / f"discover_groups_{datetime.datetime.now(tz=datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        out_dir = out_dir or dft
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir = out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output dir: %s", out_dir)

    phases_run: list[str] = []
    if run_all:
        phases_run = ["0", "1", "2", "3", "4", "5"]
    else:
        phases_run = ["0", "1", "2", "3"]

    names_by_cat = _discover_factor_categories(
        _fdir, min_dates=min_dates, categories_filter=categories
    )
    n_factors = sum(len(v) for v in names_by_cat.values())
    logger.info("Phase 0: %d cats, %d factors", len(names_by_cat), n_factors)

    meta = {
        "start": start,
        "end": end,
        "intra_threshold": intra_threshold,
        "cross_thresholds": list(cross_thresholds),
        "categories": categories,
        "n_categories": len(names_by_cat),
        "n_factors": n_factors,
        "phases_run": phases_run,
    }

    if "1" not in phases_run:
        _write_result_json(out_dir, {**meta, "names_by_cat": names_by_cat})
        _write_report(out_dir, meta, names_by_cat, pd.DataFrame(), {}, {}, {}, {})
        _write_manifest(out_dir, {**meta, "exit_code": 0})
        return {**meta, "names_by_cat": names_by_cat, "output": str(out_dir)}

    deduped, intra_summary = _intra_category_dedup(
        names_by_cat,
        start=start,
        end=end,
        fdir=_fdir,
        mdir=_mdir,
        threshold=intra_threshold,
        max_factors=max_factors,
        min_dates=min_dates,
        min_stocks=min_stocks,
    )

    if "2" not in phases_run:
        _write_result_json(
            out_dir,
            {
                **meta,
                "names_by_cat": names_by_cat,
                "deduped": deduped,
                "intra_summary": intra_summary.to_dict(orient="records"),
            },
        )
        _write_report(out_dir, meta, names_by_cat, intra_summary, deduped, {}, {}, {})
        _write_manifest(out_dir, {**meta, "exit_code": 0})
        return {
            **meta,
            "names_by_cat": names_by_cat,
            "deduped": deduped,
            "output": str(out_dir),
        }

    composites = _build_category_composites(
        deduped,
        start=start,
        end=end,
        fdir=_fdir,
        mdir=_mdir,
        min_stocks=min_stocks,
    )

    if "3" not in phases_run:
        _write_result_json(
            out_dir,
            {
                **meta,
                "names_by_cat": names_by_cat,
                "deduped": deduped,
                "intra_summary": intra_summary.to_dict(orient="records"),
                "composites": list(composites.keys()),
            },
        )
        _write_report(out_dir, meta, names_by_cat, intra_summary, deduped, {}, {}, {})
        _write_manifest(out_dir, {**meta, "exit_code": 0})
        return {**meta, "composites": list(composites.keys()), "output": str(out_dir)}

    groups = _cross_category_dedup(
        composites,
        cross_thresholds,
        start=start,
        end=end,
        fdir=_fdir,
        mdir=_mdir,
        min_dates=min_dates,
        min_stocks=min_stocks,
    )

    ic_results: dict[str, dict] = {}
    bt_results: dict[str, dict] = {}

    if "4" in phases_run:
        ic_results = _evaluate_groups(
            composites,
            groups,
            start=start,
            end=end,
            fdir=_fdir,
            mdir=_mdir,
            min_stocks=min_stocks,
        )

    if "5" in phases_run:
        bt_results = _backtest_groups(
            composites,
            groups,
            start=start,
            end=end,
            fdir=_fdir,
            mdir=_mdir,
            min_stocks=min_stocks,
        )

    payload = {
        **meta,
        "names_by_cat": names_by_cat,
        "deduped": deduped,
        "intra_summary": intra_summary.to_dict(orient="records"),
        "composites": list(composites.keys()),
        "groups": {str(k): v for k, v in groups.items()},
        "ic_results": ic_results,
        "backtest_results": bt_results,
        "output": str(out_dir),
    }
    _write_result_json(out_dir, payload)
    _write_report(
        out_dir,
        meta,
        names_by_cat,
        intra_summary,
        deduped,
        groups,
        ic_results,
        bt_results,
    )
    _write_manifest(out_dir, {**meta, "exit_code": 0})
    return payload


def _cmd_discover_groups(args: Any) -> int:
    cat_filter = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if getattr(args, "categories", None)
        else None
    )
    cross = [float(x) for x in args.cross_thresholds.split(",")]

    payload = run_discover_groups(
        start=args.start,
        end=args.end,
        intra_threshold=args.intra_threshold,
        cross_thresholds=cross,
        categories=cat_filter,
        run_all=args.run_all,
        max_factors=args.max_factors,
        min_dates=args.min_dates,
        min_stocks=args.min_stocks,
        fdir=getattr(args, "factor_dir", None),
        mdir=getattr(args, "market_dir", None),
        output=getattr(args, "output", None),
    )

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print("\n✓ discover-groups 完成")
        print(f"  类别: {payload['n_categories']}  |  因子: {payload['n_factors']}")
        print(f"  输出: {payload['output']}")
    return 0
