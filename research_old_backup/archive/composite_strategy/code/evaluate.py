"""
evaluate.py — composite factor IC/IR/分组收益 并行评估

从 output/composite_strategy/composites/ 读取预计算复合因子面板,
或从 data_cache/factors/ 直接加载后计算.
使用 FactorEval 做标准评估.

用法:
    # 方法 1: 从已有 parquet 面板读
    uv run python3 scripts/composite_strategy/evaluate.py \\
        --from-parquet output/composite_strategy/composites/*.parquet

    # 方法 2: 从 data_cache 直接计算 (和 compute.py 逻辑相同)
    uv run python3 scripts/composite_strategy/evaluate.py \\
        --start 2024-01-01 --end 2026-06-30

    # 方法 3: 从 FactorCache 读 (需 composite 已被 factor_batch 计算)
    uv run python3 scripts/composite_strategy/evaluate.py --use-cache
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.evaluation.unified import FactorEval
from analysis_v2.core import FactorCache

COMPOSITE_NAMES = ["mf_rev", "aplus_emac_gate", "champ_trend", "pure_mf_gate", "ens_equal"]
OUT_DIR = Path("output/composite_strategy/eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_panel(
    name: str,
    panel: pd.DataFrame,
    close: pd.DataFrame,
    eval_util: FactorEval,
) -> dict:
    """评估单因子面板."""
    t0 = time.time()
    try:
        common_dates = panel.index.intersection(close.index)
        common_stocks = panel.columns.intersection(close.columns)
        f = panel.loc[common_dates, common_stocks]
        c = close.loc[common_dates, common_stocks]

        if f.size < 100:
            return {"factor": name, "error": f"too few data points ({f.size})", "ok": False, "elapsed_s": 0}

        # future return
        returns = c.pct_change(fill_method=None).shift(-1).iloc[:-1]
        f_aligned = f.iloc[:-1]

        ic_series = eval_util.ic(f_aligned, returns).dropna()
        if len(ic_series) < 5:
            return {"factor": name, "error": f"IC series too short ({len(ic_series)})", "ok": False, "elapsed_s": 0}

        ic_mean = float(ic_series.mean())
        ic_std = float(ic_series.std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_pos = float((ic_series > 0).mean())

        nq = 5
        fq = (f_aligned.rank(axis=1, pct=True) * nq).clip(0, nq - 1).fillna(0).astype(int)
        qv = []
        for q in range(nq):
            mask = fq == q
            qv.append(float(returns[mask].mean(axis=1).mean()) if mask.any().any() else 0.0)
        mono = float((np.diff(qv) > 0).mean()) if all(np.isfinite(qv)) else 0.0
        score = abs(ic_mean) * 500 + abs(ic_ir) * 100 + mono * 50 + ic_pos * 50

        result = {
            "factor": name,
            "n_dates": len(ic_series),
            "n_stocks": f_aligned.shape[1],
            "ic_mean": round(ic_mean, 6),
            "ic_ir": round(ic_ir, 4),
            "ic_pos_ratio": round(ic_pos, 4),
            "monotonicity": round(mono, 4),
            "score": round(score, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "ok": True,
        }
        for i in range(5):
            result[f"Q{i+1}"] = round(float(qv[i]), 6)
        return result
    except Exception as e:
        return {"factor": name, "error": str(e), "ok": False, "elapsed_s": round(time.time() - t0, 1)}


def main():
    parser = argparse.ArgumentParser(description="Composite factor IC 评估")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--from-parquet", nargs="*", help="从已有 parquet 文件读, 如 output/composite_strategy/composites/ens_equal.parquet")
    parser.add_argument("--use-cache", action="store_true", help="从 FactorCache 读取 (需 pre-computed)")
    parser.add_argument("--output", default=str(OUT_DIR))
    args = parser.parse_args()

    eval_util = FactorEval()
    cache = FactorCache()
    panels: dict[str, pd.DataFrame] = {}

    print(f"Composite Factor Evaluation")

    if args.from_parquet:
        # 从 parquet 文件读
        for fp_str in args.from_parquet:
            fp = Path(fp_str)
            if not fp.exists():
                print(f"  SKIP {fp}: not found")
                continue
            name = fp.stem
            panel = pd.read_parquet(str(fp))
            panel.index = panel.index.astype(str)
            panels[name] = panel
            print(f"  Loaded {name}: {panel.shape}")
        print(f"  Loaded {len(panels)} panels from parquet")

        # close = cache.load_market_panel(args.start, args.end)["close"]
        close = cache.load_market_panel(args.start, args.end).get("close", pd.DataFrame())

    elif args.use_cache:
        # 从 FactorCache 读
        for name in COMPOSITE_NAMES:
            try:
                p = cache.get(name, args.start, args.end)
                if p is not None and not p.empty:
                    panels[name] = p
                    print(f"  Cache {name}: {p.shape}")
            except Exception as e:
                print(f"  Cache {name}: ERROR {e}")
        print(f"  Got {len(panels)} from cache")
        close = cache.load_market_panel(args.start, args.end).get("close", pd.DataFrame())

    else:
        # 从 raw data 手动计算
        print(f"  Computing composites from raw data ({args.start} ~ {args.end})...")
        # 重用 compute.py 的逻辑
        from scripts.composite_strategy.compute import compute_date_range_concurrent  # noqa
        from scripts.composite_strategy.compute import compute_single_date  # noqa

        FACTOR_DIR = Path("data_cache/factors")
        dates = sorted(
            d.name for year_dir in FACTOR_DIR.iterdir()
            if year_dir.is_dir() and year_dir.name.isdigit()
            for d in year_dir.iterdir()
            if d.is_dir() and args.start <= d.name <= args.end
        )
        print(f"  Dates: {len(dates)}")

        results = compute_date_range_concurrent(dates, {}, args.workers)
        if not results:
            print("ERROR: No results computed!")
            return

        for name in COMPOSITE_NAMES:
            rows = []
            for date, comps in sorted(results.items()):
                if name in comps:
                    series = comps[name]
                    for sym, val in series.items():
                        rows.append({"date": date, "symbol": sym, "value": val})
            if rows:
                df = pd.DataFrame(rows)
                panels[name] = df.pivot_table(index="date", columns="symbol", values="value", aggfunc="first")

        close = cache.load_market_panel(args.start, args.end).get("close", pd.DataFrame())
        print(f"  Computed {len(panels)} composites")

    if not panels:
        print("ERROR: No panels to evaluate!")
        return

    # 统一列名大小写 (close 可能用小写, composite 用大写)
    if not close.empty:
        close.columns = [str(c).upper() for c in close.columns]
        close.index = [str(d)[:10] for d in close.index]

    if close.empty:
        print("WARNING: No close panel from cache, trying manual parquet reads...")
        FACTOR_DIR = Path("data_cache/factors")
        all_stocks = sorted(set.union(*(set(p.columns) for p in panels.values())))
        close_rows = []
        for year_dir in sorted(FACTOR_DIR.iterdir()):
            if not year_dir.is_dir() or not year_dir.name.isdigit():
                continue
            for d in sorted(year_dir.iterdir()):
                dt = d.name
                if dt < args.start or dt > args.end:
                    continue
                rfp = d / "factors_raw_daily.parquet"
                if rfp.exists():
                    try:
                        s = pq.read_schema(str(rfp))
                        if "close" in s.names:
                            tbl = pq.read_table(str(rfp), columns=["symbol", "close"]).to_pandas()
                            if not tbl.empty:
                                series = tbl.set_index("symbol")["close"]
                                series = series.reindex(all_stocks).fillna(method=None)
                                series.name = dt
                                close_rows.append(series)
                    except Exception:
                        pass
        if close_rows:
            close = pd.DataFrame(close_rows).T
            close.index = close.index.astype(str)
            print(f"  Loaded close from parquet: {close.shape}")
        else:
            # 从 factors.parquet (旧格式) 尝试
            for year_dir in sorted(FACTOR_DIR.iterdir()):
                if not year_dir.is_dir() or not year_dir.name.isdigit():
                    continue
                for d in sorted(year_dir.iterdir()):
                    dt = d.name
                    if dt < args.start or dt > args.end:
                        continue
                    fp = d / "factors.parquet"
                    if fp.exists() and "close" in pq.read_schema(str(fp)).names:
                        tbl = pq.read_table(str(fp), columns=["symbol", "close"]).to_pandas()
                        if not tbl.empty:
                            series = tbl.set_index("symbol")["close"].rename(dt)
                            close_rows.append(series)
            if close_rows:
                close = pd.DataFrame(close_rows).T
                print(f"  Loaded close from factors.parquet: {close.shape}")

    if close.empty:
        print("WARNING: No close panel available, skipping IC evaluation")
        for name, p in panels.items():
            print(f"  {name}: {p.shape}, sample={p.iloc[0,:3].tolist() if not p.empty else 'empty'}")
        return

    # ── 并发评估 ──
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(panels)) as pool:
        futures = {pool.submit(evaluate_panel, name, p, close, eval_util): name for name, p in panels.items()}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if res.get("ok"):
                print(f"  ✓ {res['factor']:20s} | IC={res['ic_mean']:.4f} IR={res['ic_ir']:.3f} POS={res['ic_pos_ratio']:.2f} MONO={res['monotonicity']:.2f} SCORE={res['score']:.1f} N={res['n_dates']}")
            else:
                print(f"  ✗ {res['factor']:20s} | ERROR: {res.get('error', '?')}")

    # ── 保存 ──
    df = pd.DataFrame(results)
    if len(df) > 0:
        if "score" in df.columns:
            df = df.sort_values("score", ascending=False)
        out_csv = Path(args.output) / "composite_ic_results.csv"
        df.to_csv(out_csv, index=False)
        print(f"\nSaved: {out_csv}")

        ok_results = {r["factor"]: r for r in results if r.get("ok")}
        if ok_results:
            out_json = Path(args.output) / "composite_ic_results.json"
            out_json.write_text(json.dumps(ok_results, indent=2, ensure_ascii=False))
            print(f"JSON: {out_json}")


if __name__ == "__main__":
    main()
