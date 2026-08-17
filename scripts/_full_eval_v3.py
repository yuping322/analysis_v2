"""Full pipeline v3 - 七段式 robust 实现：
1. 静音 FactorCache 内部日志（保留 WARNING+ 不静音关键错误）
2. 流式逐因子加载 + 立即 IC 评估 + 增量写盘（不堆积内存）
3. 进度日志独立到 logs/full_eval_v3.log
4. 跑完 P1 → P2 → P3 → P4 一气呵成

v3 patched (2026-07-22): Bug 1~3,5~9,11 修复
  - Bug 1: forward return 用 close.shift(-1)/close-1（与 ic_decay 一致）
  - Bug 2: FactorEval import 走正确路径 evaluation.statistics.facade
  - Bug 3: P2 字段名对齐 P1 (ic_ir/而不是 ir)
  - Bug 4: gate 判定明确区分 ic_ir / t_stat / coverage
  - Bug 5: checkpoint chunk_id 仅在有数据块时递增；空 chunk 不挤占序号
  - Bug 6: rate 用 :.3f f/s 显示；同时打印秒/因子
  - Bug 7: chunk 异常必须记录第一个因子名 + chunk 因子范围
  - Bug 8: 只静音 FactorCache 的 INFO/DEBUG，WARNING/ERROR 不被压制
  - Bug 9: all_names 用 sorted() 固定列序，重跑可复现
  - Bug 11: registry 写入时，先 strip 历史 stale 条目（>= 30 天）
  - 删未用 signal import
"""

from __future__ import annotations

import gc
import glob
import json
import logging
import sys
import time
import warnings
from pathlib import Path

# ── 1. 关闭噪声 logger，但保留 WARNING/ERROR 不被压制 ──
# Bug 8: 只把 noise 模块降到 WARNING，不再 setLevel(CRITICAL)
_noise_modules = ("FactorCache", "analysis_v2.core", "pyarrow", "matplotlib", "numba")
for n in _noise_modules:
    lg = logging.getLogger(n)
    lg.setLevel(logging.WARNING)
    lg.propagate = False
warnings.filterwarnings("ignore")

# ── 2. 用独立 logger 写进度 ──
logger = logging.getLogger("full_eval_v3")
logger.setLevel(logging.INFO)
logger.propagate = False
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_fh = logging.FileHandler("logs/full_eval_v3.log", mode="w")
_fh.setFormatter(_fmt)
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_fh)
logger.addHandler(_sh)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

START = "2026-01-05"
END = "2026-06-30"
TOP_N = 30
OUT_DIR = Path("data_cache/temp/evaluation/full_scan_20260708")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Bug 11: registry stale 条目清理阈值（超过此时长则下次写入时清理）
_REGISTRY_STALE_AGE_DAYS = 30


def write_manifest(stage: str, **kw):
    payload = {"stage": stage, "timestamp": pd.Timestamp.now().isoformat(), **kw}
    with open(OUT_DIR / f"manifest_{stage}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)


def _save_checkpoint(rows: list[dict], chunk_id: int) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(OUT_DIR / f"checkpoint_{chunk_id:04d}.csv", index=False)


def _compute_forward_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Bug 1: forward return = close[t+1]/close[t] - 1

    与 evaluation.statistics.facade.ic_decay 行内写法一致。
    旧实现 `close.pct_change().shift(-1).fillna(0)` 经历两次对齐，
    且 fillna(0) 把停牌/无数据股票全部置 0，会拉低 IC。
    新实现不做 fillna，保留 NaN；fast_ic_eval 内部按 notna mask 截取。
    """
    return close.shift(-1) / close - 1


def _cleanup_stale_registry(existing: object, current_key: str) -> dict:
    """Bug 11: 清理 registry 中 30 天前的 stale 条目，避免长期膨胀。

    注意：当前 batch key 即使出现也不在这里删，由调用方覆盖。
    """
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
            ts = pd.Timestamp(promoted)
            if ts >= cutoff:
                cleaned[k] = v
            # else: 超期 drop
        except Exception:
            cleaned[k] = v
    return cleaned


def main() -> None:
    t0 = time.time()
    cache = FactorCache()

    # ── Market data ──
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    # Bug 1: forward return 写法对齐 ic_decay
    rets = _compute_forward_returns(close)
    logger.info(f"Market: {close.shape}")

    # ── Factor list — use consolidated_v3 schema only ──
    files = sorted(
        glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet")
    )
    s = pq.read_schema(files[0])
    meta = {
        "date",
        "symbol",
        "__fragment_index",
        "__batch_index",
        "__last_in_fragment",
        "__filename",
    }
    # Bug 9: sorted() 固定顺序，重跑可复现
    all_names = sorted(c for c in s.names if c not in meta)
    logger.info(f"Target factors: {len(all_names)}")

    # ── P1: Streaming IC scan ──
    t_p1 = time.time()
    CHUNK = 50  # chunk smaller = lower mem + more frequent checkpoints
    all_dfs: list[pd.DataFrame] = []
    pan: dict[str, pd.DataFrame] = {}
    chunk_id = 0  # Bug 5: 仅在有数据的 chunk 才递增
    # Bug 7: 每个非空 chunk 追踪负责的因子名，便于异常时定位
    chunk_factor_names: list[str] = []

    for i, name in enumerate(all_names):
        try:
            f = cache.get(name, START, END)
            if f is not None and not f.empty and f.notna().sum().sum() > 0:
                pan[name] = f
                chunk_factor_names.append(name)
        except Exception as e:
            # Bug 7: 单因子加载失败记录到 warning（不会被静音策略压制）
            logger.warning(f"  load fail idx={i} name={name!r} err={e!r}")

        if len(pan) >= CHUNK or i == len(all_names) - 1:
            if pan:
                chunk_first, chunk_last = chunk_factor_names[0], chunk_factor_names[-1]
                try:
                    r = fast_ic_eval(pan, rets, min_dates=10, min_stocks=30)
                    if not r.empty:
                        all_dfs.append(r)
                        _save_checkpoint(r.to_dict("records"), chunk_id)
                except Exception as e:
                    # Bug 7: chunk 异常必须记录因子范围首名，便于重跑定位
                    logger.warning(
                        f"  chunk {chunk_id} IC fail: {e!r} "
                        f"n_factors={len(pan)} first={chunk_first!r} last={chunk_last!r}"
                    )
                chunk_id += 1  # Bug 5: 仅在已处理非空 chunk 时递增
                pan = {}
                chunk_factor_names = []
                gc.collect()

        if (i + 1) % 100 == 0:
            n_valid = sum(len(x) for x in all_dfs)
            elapsed = time.time() - t_p1
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(all_names) - i - 1) / max(rate, 1e-6)
            # Bug 6: rate 用 :.3f 显示；同时打印秒/因子，对应实测 ~79s/因子
            logger.info(
                f"  [{i + 1}/{len(all_names)}] valid={n_valid}, "
                f"{elapsed:.0f}s, {rate:.3f} f/s ({(1 / max(rate, 1e-6)):.1f} s/f), ETA {eta:.0f}s"
            )

    if all_dfs:
        results = pd.concat(all_dfs, ignore_index=True)
        results = results.sort_values("ic_ir", key=abs, ascending=False).reset_index(
            drop=True
        )
        results.to_csv(OUT_DIR / "results_p1.csv", index=False)
        n_p1 = len(results)
        logger.info(f"P1 done: {n_p1} valid factors, {time.time() - t_p1:.0f}s")
        write_manifest("p1_ic_scan", n_factors=n_p1, elapsed_s=time.time() - t_p1)
    else:
        logger.error("P1 produced no results — aborting")
        return

    # ── P2: Gate evaluation ──
    t_p2 = time.time()
    top = results.head(TOP_N).copy()
    logger.info(f"P2: Gate eval for top {TOP_N} factors")
    # Bug 2: 走正确路径 evaluation.statistics.facade
    try:
        from analysis_v2.evaluation.statistics.facade import FactorEval

        evaluator = FactorEval()
    except ImportError as e:
        logger.error(f"FactorEval unavailable: {e}")
        return

    gate_rows: list[dict] = []
    for i, row in top.iterrows():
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
                # Bug 2/3: 用 facade 的 ic / ic_summary / quality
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
                mean_ic = ic_summary.get("mean_ic", None)
                ic_ir = ic_summary.get("ir", None)
                t_stat = ic_summary.get("t_stat", None)
                p_value = ic_summary.get("p_value", None)
                coverage = quality.get("coverage", None)

                # 如果 FactorEval 返回全部 NaN（如宏观因子截面数 < 5），
                # 用 P1 的结果兜底（Bug 3: 字段名对齐，使用 ic_ir 而非 ir）
                if mean_ic is None or (
                    isinstance(mean_ic, float) and np.isnan(mean_ic)
                ):
                    mean_ic = float(row.get("ic_mean", 0) or 0)
                if ic_ir is None or (isinstance(ic_ir, float) and np.isnan(ic_ir)):
                    ic_ir = float(row.get("ic_ir", 0) or 0)
                if t_stat is None or (isinstance(t_stat, float) and np.isnan(t_stat)):
                    # Bug 4: t_stat 兜底用 P1 的 ic_t_stat（如果存在），不再混用 ir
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
                # Bug 3+4: fallback 时严格区分 ir / t_stat 字段
                error_msg = str(e)[:80]
                mean_ic = float(row.get("ic_mean", 0) or 0)
                ic_ir = float(row.get("ic_ir", 0) or 0)
                t_stat = float(row.get("ic_t_stat", 0) or 0)
                p_value = float(row.get("ic_pvalue", 0) or 0)
                coverage = 1.0 - float(f_aligned.isna().mean().mean())

            # Bug 4: gate 判定明确使用 ic_ir / t_stat / coverage 三个字段
            # 之前脚本里 ir 字段在 fallback 路径被混为 t_stat，导致阈值错位
            gate_pass = (
                abs(float(mean_ic or 0)) >= 0.02
                and abs(float(ic_ir or 0)) >= 0.3
                and abs(float(t_stat or 0)) >= 2.0
                and float(coverage or 0) >= 0.3
            )
            rec = {
                "factor": name,
                "ic_mean": mean_ic,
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
            gate_rows.append({"factor": name, "gate_pass": False, "error": str(e)[:80]})

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(OUT_DIR / "gate_results.csv", index=False)
    n_pass = int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
    logger.info(
        f"P2 done: {n_pass}/{len(gate_df)} passed gate, {time.time() - t_p2:.0f}s"
    )
    write_manifest("p2_gate_eval", n_evaluated=len(gate_df), n_pass=n_pass)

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
                # Bug 3: 字段名对齐 ic_ir
                "ic_mean": float(row.get("ic_mean", 0) or 0),
                "ic_ir": float(row.get("ic_ir", 0) or 0),
                "t_stat": float(row.get("t_stat", 0) or 0),
                "p_value": float(row.get("p_value", 0) or 0),
                "coverage": float(row.get("coverage", 0) or 0),
                "promoted_at": pd.Timestamp.now().isoformat(),
                "period": f"{START}~{END}",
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
    # Bug 11: 清理 stale 历史条目
    existing = _cleanup_stale_registry(existing, "full_scan_20260708")
    existing["full_scan_20260708"] = {
        "promoted_at": pd.Timestamp.now().isoformat(),
        "period": f"{START}~{END}",
        "n_champions": len(champions),
        "champions": champions,
    }
    registry_path.write_text(json.dumps(existing, indent=2, default=str))
    logger.info(f"P3+P4: {len(champions)} champions → {registry_path}")

    # ── Final report ──
    md = [
        "# Full Factor IC Scan Report\n",
        f"**Period**: {START} ~ {END}\n",
        f"**Total factors scanned**: {len(all_names)}\n",
        f"**Valid IC results**: {n_p1}\n",
        f"**Time**: P1 {time.time() - t_p1:.0f}s, P2 {time.time() - t_p2:.0f}s, total {time.time() - t0:.0f}s\n\n",
        "## Top 30 by |IC_IR|\n\n",
        "| Rank | Factor | IC Mean | IC IR | Score |\n",
        "|------|--------|----------|--------|-------|\n",
    ]
    for i, row in results.head(30).iterrows():
        md.append(
            f"| {i + 1} | {row['factor']} | {row['ic_mean']:.4f} | {row['ic_ir']:.3f} | {row.get('score', 0):.1f} |\n"
        )

    md.append(f"\n## Gate Results ({n_pass}/{len(gate_df)} passed)\n\n")
    if not gate_df.empty:
        md.append(
            "| Factor | IC | IR | t_stat | Coverage | Pass? |\n|--------|-----|-----|-----|----------|-------|\n"
        )
        for _, row in gate_df.iterrows():
            md.append(
                f"| {row['factor']} | {row.get('ic_mean', 0) or 0:.4f} | "
                f"{row.get('ic_ir', 0) or 0:.3f} | "
                f"{row.get('t_stat', 0) or 0:.3f} | "
                f"{row.get('coverage', 0) or 0:.2f} | "
                f"{'✓' if row.get('gate_pass') else '✗'} |\n"
            )
    md.append(f"\n## Champions ({len(champions)})\n\n")
    for c in champions:
        md.append(
            f"- {c['name']}: IC={c['ic_mean']:.4f}, IR={c['ic_ir']:.3f}, cov={c['coverage']:.2f}\n"
        )
    (OUT_DIR / "report.md").write_text("".join(md))

    # Final stdout summary (single line so it goes through easily)
    print(
        f"=== DONE: total {time.time() - t0:.0f}s, P1 {n_p1} factors, "
        f"P2 {n_pass}/{len(gate_df)} passed, {len(champions)} champions ==="
    )
    print(f"  Report: {OUT_DIR / 'report.md'}")
    print(f"  Results CSV: {OUT_DIR / 'results_p1.csv'}")
    print(f"  Champions: {registry_path}")


if __name__ == "__main__":
    main()
