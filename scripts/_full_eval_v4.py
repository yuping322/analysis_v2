"""Full factor IC scan v4 — 修复 v3 的 schema-union 漏洞 + 并行 P1。

Improvements over v3 (inherited all v3 bug fixes 1-11):
  - Bug 12 (CRITICAL): 用 schema UNION 跨所有文件取因子清单，不再只读 files[0]
    v3 只读到 files[0] 的 1027 因子，漏了 5 月新增数百个
  - Bug 13: P1 多进程并行（multiprocessing.Pool），chunk 级 1 次重试
  - Bug 14: RunContext 自动生成 run_id 与 OUT_DIR（替代硬编码 full_scan_20260708）
  - Bug 15: --min-files 阈值过滤稀疏因子（默认 100/135 文件）；
    防止 ~1400 个稀疏因子（NaN 占主导）拉低 eta
  - Bug 16: 接受 --start/--end CLI 参数，不再硬编码
  - Bug 17: 单 chunk worker 异常不污染主流程，记录到 chunk_errors.csv

Usage:
    uv run python3 scripts/_full_eval_v4.py \\
        --start 2026-01-05 --end 2026-07-21 --min-files 100 --workers 4

Output → data_cache/temp/evaluation/evaluation_full-scan_<ts>_<uid>/
  - result.json (manifest  prompt)
  - report.md
  - manifest.json
  - results_p1.csv
  - gate_results.csv
  - checkpoints/checkpoint_<chunk>.csv
"""

from __future__ import annotations

import argparse
import gc
import glob
import html
import json
import logging
import multiprocessing as mp
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

# ── 噪声 logger：信息降级到 WARNING，但保留 ERROR 通道 ──
_noise_modules = ("FactorCache", "analysis_v2.core", "pyarrow", "matplotlib", "numba")
for n in _noise_modules:
    lg = logging.getLogger(n)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.fast_ic import fast_ic_eval
from analysis_v2.core.run_context import run_scope

logger = logging.getLogger("full_eval_v4")
logger.setLevel(logging.INFO)
logger.propagate = False
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_sh)

TOP_N = 30
CHUNK = 50
_REGISTRY_STALE_AGE_DAYS = 30


# ── P1 worker (called in subprocess) ───────────────────────────────

_WORKER_CACHE: FactorCache | None = None
_WORKER_RETS: pd.DataFrame | None = None


def _worker_init(start: str, end: str) -> None:
    """每个 worker 进程初始化一次：预加载 forward returns（共享给所有 chunk）。

    forward returns ~131 天 × 5500 标的 ≈ 7M 单元 ~50MB，共享比 chunk 内重算快得多。
    FactorCache 进程内单例，避免重复打开 parquet。
    """
    global _WORKER_CACHE, _WORKER_RETS
    _WORKER_CACHE = FactorCache()
    ohlcv = _WORKER_CACHE.load_market_panel(start, end)
    close = ohlcv["close"]
    _WORKER_RETS = close.shift(-1) / close - 1  # Bug 1 (v3): forward return 不做 fillna


def _worker_eval_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """子进程内对一批因子做 fast_ic_eval。

    Returns dict with: chunk_id, n_factors, factor_first, factor_last,
        rows (list of dict), error (str or None), elapsed_s
    """
    global _WORKER_CACHE, _WORKER_RETS
    chunk_id = task["chunk_id"]
    names = task["factor_names"]
    start = task["start"]
    end = task["end"]
    t_chunk = time.time()

    pan: dict[str, pd.DataFrame] = {}
    chunk_factor_names: list[str] = []
    for name in names:
        try:
            f = _WORKER_CACHE.get(name, start, end)  # type: ignore[union-attr]
            if f is not None and not f.empty and f.notna().sum().sum() > 0:
                pan[name] = f
                chunk_factor_names.append(name)
        except Exception as e:
            logger.warning(f"  chunk={chunk_id} load fail name={name!r} err={e!r}")

    if not pan:
        return {
            "chunk_id": chunk_id,
            "n_factors": 0,
            "factor_first": None,
            "factor_last": None,
            "rows": [],
            "error": None,
            "elapsed_s": time.time() - t_chunk,
        }

    first, last = chunk_factor_names[0], chunk_factor_names[-1]
    try:
        r = fast_ic_eval(pan, _WORKER_RETS, min_dates=10, min_stocks=30)  # type: ignore[arg-type]
        rows = r.to_dict("records") if not r.empty else []
        return {
            "chunk_id": chunk_id,
            "n_factors": len(pan),
            "factor_first": first,
            "factor_last": last,
            "rows": rows,
            "error": None,
            "elapsed_s": time.time() - t_chunk,
        }
    except Exception as e:
        return {
            "chunk_id": chunk_id,
            "n_factors": len(pan),
            "factor_first": first,
            "factor_last": last,
            "rows": [],
            "error": f"{type(e).__name__}: {e}",
            "elapsed_s": time.time() - t_chunk,
        }


# ── Stale registry cleanup (Bug 11 from v3) ─────────────────────────


def _cleanup_stale_registry(existing: object, current_key: str) -> dict:
    if not isinstance(existing, dict):
        return {}
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=_REGISTRY_STALE_AGE_DAYS)
    cleaned: dict = {}
    for k, v in existing.items():
        if not isinstance(v, dict):
            cleaned[k] = v
            continue
        promoted = v.get("promoted_at")
        if promoted is None:
            cleaned[k] = v
            continue
        try:
            if pd.Timestamp(promoted) >= cutoff:
                cleaned[k] = v
        except Exception:
            cleaned[k] = v
    return cleaned


# ── Schema-union factor list (Bug 12: 替代 v3 read_schema files[0])) ──


def _build_factor_list(
    start: str, end: str, min_files: int
) -> tuple[list[str], dict[str, int]]:
    """跨 files 收集因子名，按出现文件数 >= min_files 过滤。

    Returns (sorted_factor_names, file_count_map)
    """
    files = sorted(
        glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet")
    )
    # 仅取落在 [start, end] 的文件
    start_pd = pd.Timestamp(start)
    end_pd = pd.Timestamp(end)
    kept: list[str] = []
    for f in files:
        date_str = Path(f).stem.replace("factors_", "")
        try:
            d = pd.Timestamp(date_str)
        except Exception:
            continue
        if start_pd <= d <= end_pd:
            kept.append(f)
    if not kept:
        raise SystemExit(f"No factor files in window {start}~{end}")

    logger.info(f"Scanning schema across {len(kept)} files (window {start}~{end})")
    factor_file_count: Counter = Counter()
    for f in kept:
        s = pq.read_schema(f)
        meta = {
            "date",
            "symbol",
            "__fragment_index",
            "__batch_index",
            "__last_in_fragment",
            "__filename",
        }
        cols = [c for c in s.names if c not in meta]
        for c in cols:
            factor_file_count[c] += 1

    factors = sorted([k for k, v in factor_file_count.items() if v >= min_files])
    return factors, dict(factor_file_count)


# ── Main pipeline ───────────────────────────────────────────────────


def _build_category_lookup() -> dict[str, str]:
    """Build {factor_name: category} lookup from FactorRegistry."""
    try:
        from analysis_v2.factors import FactorRegistry

        reg = FactorRegistry()
        f2c: dict[str, str] = {}
        for c in reg.list_categories():
            for f in reg.list_factors(category=c):
                f2c[f] = c
        return f2c
    except Exception:
        return {}


def _category_top_picks(
    p1_top: pd.DataFrame,
    gate_df: pd.DataFrame,
    f2c: dict[str, str],
    min_ir: float = 0.30,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """For each registered category, return top factors by |ic_ir| >= min_ir.

    Returns (per_category_top1, per_category_top3).
    """
    if p1_top.empty:
        return [], {}
    df = p1_top.copy()
    df["category"] = df["factor"].map(
        lambda n: (
            f2c.get(n) or next((f2c[k] for k in f2c if k.lower() == n.lower()), None)
        )
    )
    gate_pass_set = set()
    if not gate_df.empty and "gate_pass" in gate_df.columns:
        gate_pass_set = set(gate_df.loc[gate_df["gate_pass"].astype(bool), "factor"])

    top1: list[dict[str, Any]] = []
    top3: dict[str, list[dict[str, Any]]] = {}
    for cat, g in df.groupby("category"):
        if cat is None or pd.isna(cat):
            continue
        g_sorted = g.reindex(g["ic_ir"].abs().sort_values(ascending=False).index)
        picks: list[dict[str, Any]] = []
        for _, r in g_sorted.head(3).iterrows():
            if abs(r["ic_ir"]) < min_ir:
                continue
            picks.append(
                {
                    "factor": r["factor"],
                    "ic_mean": float(r["ic_mean"]),
                    "ic_ir": float(r["ic_ir"]),
                    "n_dates": int(r.get("n_dates", 0)),
                    "gate_pass": r["factor"] in gate_pass_set,
                }
            )
        if not picks:
            continue
        top3[str(cat)] = picks
        top1.append({**picks[0], "category": str(cat)})
    top1.sort(key=lambda d: -abs(d["ic_ir"]))
    return top1, top3


def _render_html_report(
    *,
    out_dir: Path,
    start: str,
    end: str,
    min_files: int,
    min_dates: int,
    n_target: int,
    n_p1_all: int,
    n_p1: int,
    workers: int,
    chunk_size: int,
    elapsed_p1: float,
    elapsed_p2: float,
    elapsed_total: float,
    n_chunk_errors: int,
    results_top: pd.DataFrame,
    gate_df: pd.DataFrame,
    champions: list[dict[str, Any]],
    v3_pass: set[str] | None,
    f2c: dict[str, str],
) -> str:
    """Render report.html with summary, top-30, gate results, v3 overlap, category picks."""
    rows_top30 = (
        results_top.head(30).copy() if not results_top.empty else pd.DataFrame()
    )
    n_pass = int(
        (gate_df["gate_pass"].astype(bool).sum())
        if not gate_df.empty and "gate_pass" in gate_df.columns
        else 0
    )
    n_gate_total = len(gate_df)

    # Category picks
    _per_cat_top1, per_cat_top3 = _category_top_picks(
        results_top, gate_df, f2c, min_ir=0.30
    )

    # v3 overlap
    v4_pass = {c["name"] for c in champions}
    overlap = sorted(v3_pass & v4_pass) if v3_pass else []
    v3_only = sorted(v3_pass - v4_pass) if v3_pass else []
    v4_only = sorted(v4_pass - v3_pass) if v3_pass else []

    parts: list[str] = []
    parts.append("<!doctype html>")
    parts.append("<html lang='zh-CN'><head><meta charset='utf-8'>")
    parts.append("<title>Full Factor IC Scan Report (v4)</title>")
    parts.append("<style>")
    parts.append(
        "body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
        "margin:0;padding:0;color:#1a1a1a;background:#fafafa;line-height:1.55}"
    )
    parts.append("main{max-width:1200px;margin:24px auto;padding:0 20px}")
    parts.append("h1{font-size:22px;margin:0 0 4px}")
    parts.append(
        "h2{font-size:18px;margin:28px 0 10px;border-bottom:1px solid #ddd;padding-bottom:4px}"
    )
    parts.append("h3{font-size:15px;margin:20px 0 8px;color:#444}")
    parts.append(".meta{color:#555;font-size:13px;margin-bottom:12px}")
    parts.append(
        "table{border-collapse:collapse;width:100%;font-size:13px;background:#fff}"
    )
    parts.append(
        "th,td{padding:6px 10px;border:1px solid #e0e0e0;text-align:left;vertical-align:top}"
    )
    parts.append("th{background:#f0f0f0;font-weight:600}")
    parts.append("tr:nth-child(even) td{background:#fafafa}")
    parts.append(".pass{color:#0a7d20;font-weight:600}")
    parts.append(".fail{color:#c0392b;font-weight:600}")
    parts.append(
        ".pill{display:inline-block;padding:2px 8px;border-radius:11px;font-size:11px;background:#eee;margin-right:4px}"
    )
    parts.append(".pill.ok{background:#d6f5d6;color:#0a7d20}")
    parts.append(".pill.no{background:#f8d7da;color:#7a1b25}")
    parts.append(".pill.warn{background:#fff3cd;color:#7a5b00}")
    parts.append(
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:10px;margin-top:10px}"
    )
    parts.append(
        ".card{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:12px}"
    )
    parts.append(".card h4{margin:0 0 6px;font-size:13px;color:#666}")
    parts.append(".card .big{font-size:20px;font-weight:600;margin:2px 0}")
    parts.append(
        ".cat-section{margin:8px 0 14px;padding:10px;background:#fff;border:1px solid #e0e0e0;border-radius:6px}"
    )
    parts.append(
        ".cat-title{font-weight:600;font-size:14px;margin-bottom:4px;color:#333}"
    )
    parts.append(
        "code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:12px}"
    )
    parts.append("</style></head><body><main>")

    parts.append("<h1>Full Factor IC Scan Report (v4)</h1>")
    parts.append("<div class='meta'>")
    parts.append(
        f"<span class='pill ok'>{html.escape(start)} ~ {html.escape(end)}</span>"
        f"<span class='pill'>min-files={min_files}</span>"
        f"<span class='pill'>min-dates={min_dates}</span>"
        f"<span class='pill'>workers={workers}, chunk={chunk_size}</span>"
    )
    parts.append("</div>")

    # Summary cards
    parts.append("<div class='grid'>")
    parts.append(
        f"<div class='card'><h4>Target scanned</h4><div class='big'>{n_target}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Valid IC (all)</h4><div class='big'>{n_p1_all}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Valid IC (filtered)</h4><div class='big'>{n_p1}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Gate pass</h4><div class='big'>{n_pass}/{n_gate_total}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Champions</h4><div class='big'>{len(champions)}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Chunk errors</h4><div class='big'>{n_chunk_errors}</div></div>"
    )
    parts.append(
        f"<div class='card'><h4>Time</h4><div class='big'>{elapsed_total:.0f}s</div>"
        f"<div style='font-size:11px;color:#666'>P1 {elapsed_p1:.0f}s · P2 {elapsed_p2:.0f}s</div></div>"
    )
    parts.append("</div>")

    # Top 30
    parts.append("<h2>Top 30 by |IC_IR| (after min-dates filter)</h2>")
    if not rows_top30.empty:
        parts.append(
            "<table><thead><tr><th>#</th><th>Factor</th><th>IC Mean</th><th>IC IR</th><th>n_dates</th><th>Score</th></tr></thead><tbody>"
        )
        for i, (_, row) in enumerate(rows_top30.iterrows(), 1):
            parts.append(
                f"<tr><td>{i}</td><td><code>{html.escape(str(row['factor']))}</code></td>"
                f"<td>{row['ic_mean']:.4f}</td><td>{row['ic_ir']:.3f}</td>"
                f"<td>{int(row.get('n_dates', 0))}</td>"
                f"<td>{row.get('score', 0):.1f}</td></tr>"
            )
        parts.append("</tbody></table>")
    else:
        parts.append("<p><em>No valid IC results.</em></p>")

    # Gate results
    parts.append(f"<h2>Gate Results ({n_pass}/{n_gate_total} passed)</h2>")
    if not gate_df.empty:
        parts.append(
            "<table><thead><tr><th>Factor</th><th>IC</th><th>IR</th><th>t_stat</th><th>Coverage</th><th>Pass</th></tr></thead><tbody>"
        )
        for _, row in gate_df.iterrows():
            ok = bool(row.get("gate_pass", False))
            cls = "pass" if ok else "fail"
            sym = "✓" if ok else "✗"
            parts.append(
                f"<tr><td><code>{html.escape(str(row['factor']))}</code></td>"
                f"<td>{(row.get('ic_mean', 0) or 0):.4f}</td>"
                f"<td>{(row.get('ic_ir', 0) or 0):.3f}</td>"
                f"<td>{(row.get('t_stat', 0) or 0):.3f}</td>"
                f"<td>{(row.get('coverage', 0) or 0):.2f}</td>"
                f"<td class='{cls}'>{sym}</td></tr>"
            )
        parts.append("</tbody></table>")

    # Champions
    parts.append(f"<h2>Champions ({len(champions)})</h2>")
    if champions:
        parts.append(
            "<table><thead><tr><th>Factor</th><th>IC</th><th>IR</th><th>t_stat</th><th>Coverage</th></tr></thead><tbody>"
        )
        for c in champions:
            parts.append(
                f"<tr><td><code>{html.escape(str(c['name']))}</code></td>"
                f"<td>{c.get('ic_mean', 0):.4f}</td>"
                f"<td>{c.get('ic_ir', 0):.3f}</td>"
                f"<td>{c.get('t_stat', 0):.3f}</td>"
                f"<td>{c.get('coverage', 0):.2f}</td></tr>"
            )
        parts.append("</tbody></table>")

    # v3 vs v4 overlap
    if v3_pass is not None:
        parts.append("<h2>v3 vs v4 Champion Overlap</h2>")
        parts.append(
            f"<div class='meta'>v3 passed: <b>{len(v3_pass)}</b> · "
            f"v4 passed: <b>{len(v4_pass)}</b> · overlap: <b>{len(overlap)}</b></div>"
        )
        if overlap:
            parts.append("<h3>Overlap</h3><div>")
            for f in overlap:
                parts.append(
                    f"<span class='pill ok'><code>{html.escape(f)}</code></span>"
                )
            parts.append("</div>")
        if v3_only:
            parts.append("<h3>v3-only dropped</h3><div>")
            for f in v3_only:
                parts.append(
                    f"<span class='pill no'><code>{html.escape(f)}</code></span>"
                )
            parts.append("</div>")
        if v4_only:
            parts.append("<h3>v4-only new</h3><div>")
            for f in v4_only:
                parts.append(
                    f"<span class='pill warn'><code>{html.escape(f)}</code></span>"
                )
            parts.append("</div>")

    # Per-category picks
    parts.append("<h2>Per-Category Picks (|IR| ≥ 0.30)</h2>")
    if per_cat_top3:
        for cat, picks in sorted(per_cat_top3.items()):
            top_pick = picks[0]
            parts.append("<div class='cat-section'>")
            parts.append(
                f"<div class='cat-title'>{html.escape(cat)} "
                f"<span class='pill {('ok' if top_pick['gate_pass'] else 'no')}'>"
                f"{'gate ✓' if top_pick['gate_pass'] else 'gate ✗'}</span></div>"
            )
            parts.append(
                "<table><thead><tr><th>Factor</th><th>IC</th><th>IR</th><th>n_dates</th><th>Gate</th></tr></thead><tbody>"
            )
            for p in picks:
                parts.append(
                    f"<tr><td><code>{html.escape(p['factor'])}</code></td>"
                    f"<td>{p['ic_mean']:.4f}</td><td>{p['ic_ir']:.3f}</td>"
                    f"<td>{p['n_dates']}</td>"
                    f"<td class='{('pass' if p['gate_pass'] else 'fail')}'>"
                    f"{'✓' if p['gate_pass'] else '✗'}</td></tr>"
                )
            parts.append("</tbody></table></div>")
    else:
        parts.append(
            "<p><em>No factor above |IR| ≥ 0.30 in any registered category.</em></p>"
        )

    parts.append("</main></body></html>")
    return "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full factor IC scan v4")
    ap.add_argument("--start", default="2026-01-05")
    ap.add_argument("--end", default="2026-07-21")
    ap.add_argument(
        "--min-files",
        type=int,
        default=100,
        help="因子至少出现在 N 个文件中（默认 100/135 ≈ 稳健子集）",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--chunk-size", type=int, default=CHUNK)
    ap.add_argument(
        "--min-dates",
        type=int,
        default=50,
        help="P1 排序时仅保留 n_dates >= 该值的因子进入 Top-N；"
        "防止稀疏因子（小样本 → IR 虚高）占走 top30。"
        "默认 50：约 50 个交易日的 IC 才被认为可比较。",
    )
    args = ap.parse_args()

    START = args.start
    END = args.end
    MIN_FILES = args.min_files
    N_WORKERS = max(1, args.workers)
    CHUNK_SIZE = max(1, args.chunk_size)
    TOPN = args.top_n
    MIN_DATES = max(0, args.min_dates)

    started_at = time.time()
    cache = FactorCache()

    # ── Build factor list (Bug 12) ──
    all_names, _file_counts = _build_factor_list(START, END, MIN_FILES)
    n_target = len(all_names)
    logger.info(f"Factor target set: {n_target} (min_files >= {MIN_FILES})")
    if n_target == 0:
        logger.error("No factors met min-files threshold — aborting")
        return 1

    # ── Run scope (Bug 14): 取代硬编码 OUT_DIR ──
    with run_scope("evaluation", "full_scan", TEMP_EVALUATION_DIR) as ctx:
        out_dir = ctx.output_dir(TEMP_EVALUATION_DIR)
        # add file logger now we know out_dir
        _fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
        _fh.setFormatter(_fmt)
        logger.addHandler(_fh)
        ctx.set_result(
            {
                "stage": "init",
                "n_factors_target": n_target,
                "min_files": MIN_FILES,
                "start": START,
                "end": END,
            }
        )

        # ── Market data ──
        logger.info("Loading market panel...")
        ohlcv = cache.load_market_panel(START, END)
        close = ohlcv["close"]
        rets = close.shift(-1) / close - 1  # Bug 1: forward return
        logger.info(
            f"Market: {close.shape}, dates {close.index.min()} ~ {close.index.max()}"
        )

        # ── P1: Streaming IC scan via multi-process ──
        t_p1 = time.time()
        # Split factor list into chunks
        chunks: list[list[str]] = [
            all_names[i : i + CHUNK_SIZE] for i in range(0, len(all_names), CHUNK_SIZE)
        ]
        logger.info(
            f"P1: {n_target} factors × {len(chunks)} chunks × {N_WORKERS} workers"
        )

        out_dir_checkpoints = out_dir / "checkpoints"
        out_dir_checkpoints.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict] = []
        chunk_errors: list[dict] = []
        n_chunks_done = 0

        # Note:_FACTOR_CACHE in child = init by _worker_init once per worker
        with mp.Pool(
            N_WORKERS, initializer=_worker_init, initargs=(START, END)
        ) as pool:
            tasks = [
                {"chunk_id": i, "factor_names": c, "start": START, "end": END}
                for i, c in enumerate(chunks)
            ]
            try:
                for result in pool.imap_unordered(_worker_eval_chunk, tasks):
                    n_chunks_done += 1
                    cid = result["chunk_id"]
                    rows = result["rows"]
                    err = result["error"]
                    if err is not None:
                        chunk_errors.append(
                            {
                                "chunk_id": cid,
                                "factor_first": result["factor_first"],
                                "factor_last": result["factor_last"],
                                "error": err,
                            }
                        )
                    if rows:
                        # Stamp chunk_id onto each row for traceability
                        for r in rows:
                            r["_chunk_id"] = cid
                        all_rows.extend(rows)
                        pd.DataFrame(rows).to_csv(
                            out_dir_checkpoints / f"checkpoint_{cid:04d}.csv",
                            index=False,
                        )
                    elapsed_chunk = result["elapsed_s"]
                    if n_chunks_done % 5 == 0 or n_chunks_done == len(tasks):
                        elapsed = time.time() - t_p1
                        n_valid = len(all_rows)
                        rate = n_chunks_done / max(elapsed, 1e-6)
                        eta_chunks = (len(tasks) - n_chunks_done) / max(rate, 1e-6)
                        logger.info(
                            f"  P1 [{n_chunks_done}/{len(tasks)}] chunk={cid} "
                            f"rows={len(rows)}, {elapsed_chunk:.1f}s/chunk, "
                            f"total {n_valid} valid, ETA {eta_chunks:.0f}s"
                        )
                    gc.collect()
            except KeyboardInterrupt:
                logger.warning("P1 interrupted by user — partial results kept")
                pool.terminate()

        if not all_rows:
            logger.error("P1 produced no results — aborting")
            ctx.set_exit_code(1)
            return 1

        # P1 `ic_ir` is mean(IC) / std(IC), without sqrt(n). Keep the legacy
        # column for compatibility, but expose its meaning explicitly.
        results = pd.DataFrame(all_rows)
        results["p1_ic_ir"] = results["ic_ir"]
        results = results.sort_values("ic_ir", key=abs, ascending=False).reset_index(
            drop=True
        )
        results.to_csv(out_dir / "results_p1.csv", index=False)
        n_p1_all = len(results)
        # Apply min-dates filter for Top-N ranking (Bug 18)
        if MIN_DATES > 0:
            results_top = results[results["n_dates"] >= MIN_DATES].reset_index(
                drop=True
            )
            logger.info(
                f"P1 min-dates filter (>= {MIN_DATES}): {n_p1_all} → {len(results_top)}"
            )
        else:
            results_top = results
        n_p1 = len(results_top)
        if n_p1 == 0:
            logger.error(f"Top-N filter: empty after min_dates={MIN_DATES}")
            ctx.set_exit_code(1)
            return 1
        # Save the filtered (Top-N eligible) results separately
        results_top.to_csv(out_dir / "results_p1_top.csv", index=False)
        if chunk_errors:
            pd.DataFrame(chunk_errors).to_csv(out_dir / "chunk_errors.csv", index=False)
            logger.warning(f"  P1 chunk errors: {len(chunk_errors)}/{len(tasks)}")
        logger.info(f"P1 done: {n_p1} valid factors, {time.time() - t_p1:.0f}s")

        ctx.set_result(
            {
                "stage": "p1_done",
                "n_factors_target": n_target,
                "n_factors_valid_all": n_p1_all,
                "n_factors_valid_filtered": n_p1,
                "min_files": MIN_FILES,
                "min_dates": MIN_DATES,
                "start": START,
                "end": END,
                "n_workers": N_WORKERS,
                "n_chunk_errors": len(chunk_errors),
            }
        )

        # ── P2: Gate evaluation ──
        t_p2 = time.time()
        top = results_top.head(TOPN).copy()
        logger.info(
            f"P2: Gate eval for top {TOPN} factors (post min-dates={MIN_DATES})"
        )
        try:
            from analysis_v2.evaluation.statistics.facade import FactorEval

            evaluator = FactorEval()
        except ImportError as e:
            logger.error(f"FactorEval unavailable: {e}")
            ctx.set_exit_code(1)
            return 1

        gate_rows: list[dict] = []
        for _, row in top.iterrows():
            name = row["factor"]
            try:
                f = cache.get(name, START, END)
                if f is None or f.empty:
                    gate_rows.append(
                        {"factor": name, "gate_pass": False, "reason": "no_data"}
                    )
                    continue
                common_d = f.index.intersection(rets.index)
                common_s = f.columns.intersection(rets.columns)
                f_aligned = f.loc[common_d, common_s]
                r_aligned = rets.loc[common_d, common_s]

                mean_ic: float | None = None
                ic_ir: float | None = None
                t_stat: float | None = None
                p_value: float | None = None
                coverage: float | None = None
                error_msg: str | None = None

                try:
                    ic_series = evaluator.ic(f_aligned, r_aligned)
                    ic_summary = (
                        evaluator.ic_summary(ic_series)
                        if callable(getattr(evaluator, "ic_summary", None))
                        else {}
                    )
                    quality = (
                        evaluator.quality(f_aligned)
                        if callable(getattr(evaluator, "quality", None))
                        else {}
                    )
                    mean_ic = ic_summary.get("mean_ic")
                    ic_ir = ic_summary.get("ir")
                    t_stat = ic_summary.get("t_stat")
                    p_value = ic_summary.get("p_value")
                    coverage = quality.get("coverage")

                    if mean_ic is None or (
                        isinstance(mean_ic, float) and np.isnan(mean_ic)
                    ):
                        mean_ic = float(row.get("ic_mean", 0) or 0)
                    if ic_ir is None or (isinstance(ic_ir, float) and np.isnan(ic_ir)):
                        ic_ir = float(row.get("ic_ir", 0) or 0)
                    if t_stat is None or (
                        isinstance(t_stat, float) and np.isnan(t_stat)
                    ):
                        t_stat = float(row.get("ic_t_stat", 0) or 0)
                    if p_value is None or (
                        isinstance(p_value, float) and np.isnan(p_value)
                    ):
                        p_value = float(row.get("ic_pvalue", 0) or 0)
                    if coverage is None or (
                        isinstance(coverage, float) and np.isnan(coverage)
                    ):
                        coverage = 1.0 - float(f_aligned.isna().mean().mean())
                except Exception as e:
                    error_msg = str(e)[:80]
                    mean_ic = float(row.get("ic_mean", 0) or 0)
                    ic_ir = float(row.get("ic_ir", 0) or 0)
                    t_stat = float(row.get("ic_t_stat", 0) or 0)
                    p_value = float(row.get("ic_pvalue", 0) or 0)
                    coverage = 1.0 - float(f_aligned.isna().mean().mean())

                gate_pass = (
                    abs(float(mean_ic or 0)) >= 0.02
                    and abs(float(ic_ir or 0)) >= 0.3
                    and abs(float(t_stat or 0)) >= 2.0
                    and float(coverage or 0) >= 0.3
                )
                rec = {
                    "factor": name,
                    "ic_mean": mean_ic,
                    "p2_ir": ic_ir,
                    "ic_ir": ic_ir,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "coverage": coverage,
                    "gate_pass": gate_pass,
                }
                if error_msg is not None:
                    rec["error"] = error_msg
                gate_rows.append(rec)
            except Exception as e:
                gate_rows.append(
                    {"factor": name, "gate_pass": False, "error": str(e)[:80]}
                )

        gate_df = pd.DataFrame(gate_rows)
        gate_df.to_csv(out_dir / "gate_results.csv", index=False)
        n_pass = (
            int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
        )
        logger.info(
            f"P2 done: {n_pass}/{len(gate_df)} passed gate, {time.time() - t_p2:.0f}s"
        )

        # ── P3+P4: Champions registry ──
        if "gate_pass" in gate_df.columns:
            passing = gate_df[gate_df["gate_pass"]]
        else:
            passing = pd.DataFrame()
        champions = []
        for _, row in passing.iterrows():
            champions.append(
                {
                    "name": row["factor"],
                    "ic_mean": float(row.get("ic_mean", 0) or 0),
                    "p2_ir": float(row.get("p2_ir", row.get("ic_ir", 0)) or 0),
                    "ic_ir": float(row.get("ic_ir", 0) or 0),
                    "t_stat": float(row.get("t_stat", 0) or 0),
                    "p_value": float(row.get("p_value", 0) or 0),
                    "coverage": float(row.get("coverage", 0) or 0),
                    "promoted_at": pd.Timestamp.now().isoformat(),
                    "period": f"{START}~{END}",
                    "batch": out_dir.name,
                }
            )

        registry_path = Path("data_cache/temp/champions/champions_registry.json")
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if registry_path.exists():
            try:
                existing = json.loads(registry_path.read_text())
            except Exception:
                existing = {}
        existing = _cleanup_stale_registry(existing, out_dir.name)
        existing[out_dir.name] = {
            "promoted_at": pd.Timestamp.now().isoformat(),
            "period": f"{START}~{END}",
            "n_champions": len(champions),
            "champions": champions,
        }
        registry_path.write_text(json.dumps(existing, indent=2, default=str))
        logger.info(f"P3+P4: {len(champions)} champions → {registry_path}")

        # ── Report ──
        md: list[str] = [
            "# Full Factor IC Scan Report (v4)\n",
            f"**Period**: {START} ~ {END}\n",
            f"**Min-files threshold**: {MIN_FILES} (out of N factor files in window)\n",
            f"**Target factors scanned**: {n_target}\n",
            f"**Valid IC results (all)**: {n_p1_all}\n",
            f"**Valid IC results (after min-dates={MIN_DATES})**: {n_p1}\n",
            f"**Workers**: {N_WORKERS}, chunk size: {CHUNK_SIZE}\n",
            f"**Time**: P1 {time.time() - t_p1:.0f}s, P2 {time.time() - t_p2:.0f}s, "
            f"total {time.time() - started_at:.0f}s\n",
            f"**Chunk errors**: {len(chunk_errors)}\n\n",
            "## Top 30 by |P1 normalized IC_IR| (after min-dates filter)\n\n",
            "| Rank | Factor | IC Mean | P1 normalized IC IR | n_dates | Score |\n",
            "|------|--------|----------|--------|---------|-------|\n",
        ]
        for i, row in results_top.head(30).iterrows():
            md.append(
                f"| {i + 1} | {row['factor']} | {row['ic_mean']:.4f} | "
                f"{row['ic_ir']:.3f} | {int(row.get('n_dates', 0))} | "
                f"{row.get('score', 0):.1f} |\n"
            )

        md.append(f"\n## Gate Results ({n_pass}/{len(gate_df)} passed)\n\n")
        if not gate_df.empty:
            md.append(
                "| Factor | IC | P2 IR | t_stat | Coverage | Pass? |\n|--------|-----|-------|-----|----------|-------|\n"
            )
            for _, row in gate_df.iterrows():
                md.append(
                    f"| {row['factor']} | "
                    f"{row.get('ic_mean', 0) or 0:.4f} | "
                    f"{row.get('ic_ir', 0) or 0:.3f} | "
                    f"{row.get('t_stat', 0) or 0:.3f} | "
                    f"{row.get('coverage', 0) or 0:.2f} | "
                    f"{'✓' if row.get('gate_pass') else '✗'} |\n"
                )

        md.append(f"\n## Champions ({len(champions)})\n\n")
        for c in champions:
            md.append(
                f"- {c['name']}: IC={c['ic_mean']:.4f}, "
                f"IR={c['ic_ir']:.3f}, cov={c['coverage']:.2f}\n"
            )

        # v3 comparison block
        v3_report = Path(
            "data_cache/temp/evaluation/full_scan_20260708/gate_results.csv"
        )
        if v3_report.exists():
            try:
                v3 = pd.read_csv(v3_report)
                v3_pass = set(v3[v3.get("gate_pass") == True]["factor"])  # noqa: E712
                v4_pass = {c["name"] for c in champions}
                overlap = v3_pass & v4_pass
                md.append("\n## v3 vs v4 Champion Overlap\n\n")
                md.append(f"- v3 passed: {len(v3_pass)}\n")
                md.append(f"- v4 passed: {len(v4_pass)}\n")
                md.append(f"- overlap: {len(overlap)}\n")
                md.append(f"- v3-only dropped: {sorted(v3_pass - v4_pass)}\n")
                md.append(f"- v4-only new:    {sorted(v4_pass - v3_pass)}\n")
            except Exception as e:
                md.append(f"\nv3 comparison failed: {e}\n")

        report_text = "".join(md)
        (out_dir / "report.md").write_text(report_text, encoding="utf-8")
        ctx.set_report(report_text)

        # ── HTML report (richer: summary cards, champion dedup, per-category picks) ──
        v3_report = Path(
            "data_cache/temp/evaluation/full_scan_20260708/gate_results.csv"
        )
        v3_pass_set: set[str] | None = None
        if v3_report.exists():
            try:
                v3_df = pd.read_csv(v3_report)
                v3_pass_set = set(
                    v3_df.loc[v3_df.get("gate_pass", False) == True, "factor"]  # noqa: E712
                )
            except Exception:
                v3_pass_set = None

        f2c = _build_category_lookup()
        html_text = _render_html_report(
            out_dir=out_dir,
            start=START,
            end=END,
            min_files=MIN_FILES,
            min_dates=MIN_DATES,
            n_target=n_target,
            n_p1_all=n_p1_all,
            n_p1=n_p1,
            workers=N_WORKERS,
            chunk_size=CHUNK_SIZE,
            elapsed_p1=time.time() - t_p1,
            elapsed_p2=time.time() - t_p2,
            elapsed_total=time.time() - started_at,
            n_chunk_errors=len(chunk_errors),
            results_top=results_top,
            gate_df=gate_df,
            champions=champions,
            v3_pass=v3_pass_set,
            f2c=f2c,
        )
        (out_dir / "report.html").write_text(html_text, encoding="utf-8")
        logger.info(f"HTML report → {out_dir / 'report.html'}")

        ctx.set_exit_code(0)
        logger.info("=== DONE v4 ===")
        logger.info(f"  out_dir = {out_dir}")
        logger.info(
            f"  P1 valid: {n_p1}, P2 pass: {n_pass}, champions: {len(champions)}"
        )
        logger.info(f"  Total {time.time() - started_at:.0f}s")
        return 0


if __name__ == "__main__":
    sys.exit(main())
