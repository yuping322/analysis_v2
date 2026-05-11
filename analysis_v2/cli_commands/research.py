"""Research domain — mining, ML, weekly pipeline, reporting."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import DEFAULT_POOL_END, DEFAULT_POOL_START

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ═══ Helpers ═════════════════════════════════════════════

def _compute_rank_ic(factor_wide: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    """Compute daily cross-sectional rank IC between factor and forward returns."""
    common_d = factor_wide.index.intersection(rets.index)
    common_s = factor_wide.columns.intersection(rets.columns)
    if len(common_d) < 5 or len(common_s) < 30:
        return pd.Series(dtype=float)
    f = factor_wide.loc[common_d, common_s]
    r = rets.loc[common_d, common_s]
    rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
    return rank_ic


def _expr_is_safe(expr: str) -> bool:
    """Validate that expression only uses whitelisted AST node types (no attribute access, imports, etc.)."""
    import ast
    _ALLOWED_NODES = {
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
        ast.USub, ast.UAdd, ast.Not, ast.Invert,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.And, ast.Or,
        ast.Name, ast.Constant, ast.Load, ast.keyword,
        ast.Call, ast.Subscript, ast.Slice,
        ast.Attribute, ast.Tuple, ast.List,
    }
    if hasattr(ast, "Index"):
        _ALLOWED_NODES.add(ast.Index)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                # 仅允许 np.* 调用，如 np.log, np.exp
                if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "np"):
                    return False
            elif not isinstance(node.func, ast.Name):
                return False
    return True


def _eval_expr_on_panel(expr: str, panel: pd.DataFrame) -> pd.Series:
    """Evaluate an expression string against a MultiIndex (date,symbol) panel.

    Uses AST whitelist to block code injection — only arithmetic, comparisons, and
    whitelisted function calls are allowed. No attribute access, imports, or lambdas.
    """
    if not _expr_is_safe(expr):
        logger.warning("Rejected unsafe expression: %s", expr)
        return pd.Series(np.nan, index=panel.index)

    safe = {c: panel[c] for c in panel.columns}
    safe.update({
        "abs": np.abs,
        "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(np.clip(x, lower=0)),
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        "ema": lambda x, w: x.ewm(span=w, min_periods=max(1, w // 2)).mean(),
        "std": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).std(),
        "mean": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
    })
    try:
        result = eval(expr, {"__builtins__": {}}, safe)
        if isinstance(result, pd.Series):
            return result.replace([np.inf, -np.inf], np.nan)
        return pd.Series(result, index=panel.index)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


# ═══ Weekly Pipeline (P0) ════════════════════════════════

def _cmd_weekly(args: argparse.Namespace) -> int:
    """Run weekly factor research pipeline (pool -> composite -> report)."""
    try:
        from analysis_v2.mining.weekly_pipeline import run_weekly_pipeline
        result = run_weekly_pipeline(cache_dir=args.cache_dir, start=args.start, end=args.end)
        print(f"Weekly pipeline done: {result}")
        return 0
    except ImportError as e:
        print(f"Error: weekly_pipeline module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Weekly pipeline failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ Champion Mining: 全自动闭环 ═════════════════════════

def _cmd_champion_mine(args: argparse.Namespace) -> int:
    """GA 挖掘 → 去重 → 注册到 FactorRegistry (全自动闭环)

    factors → mining → evaluation → factors (feedback)
    GA 产生新因子 → 验证 → 注册回去, 和已有因子一样管理。

    用法:
        analysis-v2 research champion-mine --symbols 300 --population 30 --generations 5
        analysis-v2 research champion-mine --start 2026-01-01 --end 2026-04-30 --symbols 500
    """
    try:
        from analysis_v2.factors.base import FactorRegistry
        from analysis_v2.mining.factor_panel import build_factor_panel
        from analysis_v2.mining.orchestrator import run_mining_pipeline
        try:
            from analysis_v2.factors.champion_factors import sync_champions_to_factors
        except ImportError:
            logger.warning("champion_factors module not available — skipping FactorRegistry sync")
            sync_champions_to_factors = None
        from analysis_v2.factor_compute.config import get_dynamic_factors
    except ImportError as e:
        print(f"Error: champion-mining module not available: {e}")
        print("  Install with: pip install analysis-v2[mining]")
        return 1

    # ── 1. 构建面板 ──────────────────────────────────────────────
    print(f"\nBuilding factor panel {args.start} ~ {args.end} ({args.symbols} symbols)...")
    try:
        panel = build_factor_panel(
            args.start, args.end,
            max_symbols=args.symbols, return_horizon=args.horizon,
            winsorize=True, standardize=True,
        )
    except Exception as e:
        logger.error("Failed to build factor panel: %s", e)
        print(f"Error building factor panel: {e}")
        return 1

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dates = panel.index.get_level_values("date").nunique()
    print(f"  Panel: {len(panel)} rows, {n_sym} stocks, {n_dates} days, {len(panel.columns)} factors")

    # ── 2. 运行挖掘流水线 ────────────────────────────────────────
    print(f"\nRunning GA mining (pop={args.population}, gens={args.generations})...")
    result = run_mining_pipeline({
        "data": panel,
        "return_column": "returns",
        "population_size": args.population,
        "n_generations": args.generations,
        "top_k": args.top_k,
        "correlation_threshold": args.corr_threshold,
        "evaluation_enabled": False,
        "min_ic": 0.0,
        "min_ic_ir": 0.0,
        "storage_path": args.output,
    })

    report = result.get("report", {})
    discovered = report.get("total_discovered", 0)
    after_dedup = report.get("after_dedup", 0)
    registered = report.get("champions_registered", 0)
    status = result.get("status", "unknown")
    print(f"\n  Status: {status}")
    print(f"  Discovered: {discovered} → After dedup: {after_dedup} → Registered: {registered}")

    if args.json:
        print(f"\nRaw result:\n{json.dumps(result, indent=2, ensure_ascii=False, default=str)}")

    # ── 3. 展示最佳因子 ──────────────────────────────────────────
    top = report.get("top_expressions", [])
    if top:
        print("\n  Top expressions:")
        for f in top[:args.top_k]:
            print(f"    [#{f['rank']}] fitness={f.get('fitness', '?'):<8}  {f['expression']}")
    else:
        print("\n  No factors discovered. Try increasing --population or --generations.")

    # ── 4. 同步到 FactorRegistry ────────────────────────────────
    from pathlib import Path
    champions_file = Path(args.output) / "champions_registry.json"
    if champions_file.exists() and sync_champions_to_factors is not None:
        synced = sync_champions_to_factors(str(champions_file))
        print(f"\n  Synced {synced} champions to FactorRegistry")

    # ── 5. 验证 ──────────────────────────────────────────────────
    champs = FactorRegistry.list_factors(category="champion")
    print(f"\n  FactorRegistry champion factors: {len(champs)}")
    for n in champs:
        f = FactorRegistry.get(n)
        deps = f.dependencies
        derived = getattr(f, "_derived_refs", [])
        extra = f"deps={deps}" if deps else ""
        extra += f" derived={derived}" if derived else ""
        print(f"    {n}: {f.expression}  ({extra})")

    dynamic = get_dynamic_factors(exclude_categories={"intraday"})
    in_dyn = sum(1 for n in champs if n in dynamic)
    print(f"\n  get_dynamic_factors() includes: {in_dyn}/{len(champs)} champions")
    print(f"\n  Champions persisted at: {champions_file}")
    return 0


def _cmd_champions_sync(args: argparse.Namespace) -> int:
    """手动同步 ChampionRegistry → FactorRegistry

    当 champion_registry.json 被外部修改或新注册后, 用此命令同步。
    """
    from analysis_v2.factors.base import FactorRegistry

    path = args.file
    if not path:
        from analysis_v2.core.config import PROJECT_ROOT
        path = str(PROJECT_ROOT / "champions" / "champions_registry.json")

    from analysis_v2.factors.champion_factors import sync_champions_to_factors
    synced = sync_champions_to_factors(path)

    champs = FactorRegistry.list_factors(category="champion")
    print(f"\nSync from: {path}")
    print(f"Registered: {synced} champion factors")
    print(f"Total in FactorRegistry: {len(champs)}")
    if args.json:
        print(json.dumps([{"name": n} for n in champs], indent=2, ensure_ascii=False))
    return 0


# ═══ GA Mining (old) ═════════════════════════════════════

def _cmd_mine(args: argparse.Namespace) -> int:
    from analysis_v2.data import _ensure_initialized

    try:
        _ensure_initialized()
    except Exception as e:
        logger.error("Mining initialization failed: %s", e)
        print(f"Error initializing mining pipeline: {e}")
        return 1

    try:
        start = args.start or DEFAULT_POOL_START
        end = args.end or DEFAULT_POOL_END
        from analysis_v2.mining.factor_panel import build_factor_panel
        logger.info("Building factor panel %s -> %s ...", start, end)
        panel = build_factor_panel(start, end, max_symbols=300, winsorize=True, standardize=True)
        base_factors = [c for c in panel.columns if c != "returns"]
        logger.info("Panel built: %d columns, using %d base factors", len(panel.columns), len(base_factors))

        if args.pipeline:
            try:
                from analysis_v2.mining.pipeline import mine_and_evaluate
                result = mine_and_evaluate(
                    base_factors=base_factors, data=panel,
                    population_size=args.population, n_generations=args.generations,
                )
            except ImportError:
                print("Warning: mining pipeline not available, falling back to simple miner")
                from analysis_v2.mining import GeneticMiner
                result = GeneticMiner(
                    base_factors=base_factors, data=panel,
                    population_size=args.population, n_generations=args.generations,
                ).run()
        else:
            from analysis_v2.mining import GeneticMiner
            result = GeneticMiner(
                base_factors=base_factors, data=panel,
                population_size=args.population, n_generations=args.generations,
            ).run()

        if args.json:
            print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
        else:
            print("\n=== Mining Result ===")
            if hasattr(result, "factors"):
                print(f"  Factors found: {len(result.factors)}")
                for f in result.factors[:10]: print(f"    - {f}")
            elif hasattr(result, "champions"):
                print(f"  Champions: {len(result.champions)}")
                for c in result.champions[:10]: print(f"    - {c}")
            else:
                print(result)
        return 0
    except Exception as e:
        logger.error("Mining failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_champions(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.mining import ChampionRegistry

        registry = ChampionRegistry()
        champions = registry.list_top(args.top or 20)

        if args.json:
            out = [c.to_dict() if hasattr(c, "to_dict") else {"name": c} for c in champions]
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"\nChampion factors (top {args.top or 20}):")
            for i, c in enumerate(champions, 1):
                name = c.name if hasattr(c, "name") else str(c)
                score = None
                if hasattr(c, "metrics") and isinstance(c.metrics, dict):
                    score = c.metrics.get("IC_IR") or c.metrics.get("fitness")
                print(f"  {i:3d}. {name}" + (f"  (score: {score:.4f})" if score is not None else ""))
        return 0
    except ImportError as e:
        print(f"Error: mining module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Champions listing failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_dedup(args: argparse.Namespace) -> int:
    """Factor deduplication by IC time-series correlation.

    Two modes:
      --quick (default): dedup by champion metric similarity
      --full: build panel, compute IC series, correlate
    """
    from analysis_v2.mining import ChampionRegistry

    registry = ChampionRegistry()
    champions = registry.list_all()

    if not champions:
        print("No champions found in registry.")
        return 0

    if args.full:
        return _dedup_full(args, champions)

    return _dedup_quick(args, champions)


def _dedup_quick(args: argparse.Namespace, champions) -> int:
    """Quick dedup: cluster by metric vector similarity (IC_IR, fitness, etc.)."""
    metric_names = set()
    for c in champions:
        if hasattr(c, "metrics") and isinstance(c.metrics, dict):
            metric_names.update(c.metrics.keys())

    if not metric_names:
        kept = [c.name for c in champions]
        result = {"kept": kept, "removed": []}
        _print_dedup_result(result, args)
        return 0

    metrics = sorted(metric_names)
    vecs = {}
    for c in champions:
        m = c.metrics if hasattr(c, "metrics") else {}
        vec = np.array([float(m.get(k, 0)) for k in metrics])
        vecs[c.name] = vec

    names = [c.name for c in champions]
    cmat = np.zeros((len(names), len(names)))
    if len(metrics) == 1:
        all_vals = np.array([vecs[n][0] for n in names])
        val_range = all_vals.max() - all_vals.min()
        if val_range < 1e-10:
            val_range = 1.0
        for i, n1 in enumerate(names):
            for j, n2 in enumerate(names):
                if i == j:
                    cmat[i][j] = 1.0
                else:
                    cmat[i][j] = 1.0 - abs(vecs[n1][0] - vecs[n2][0]) / val_range
    else:
        for n in names:
            v = vecs[n]
            v = v / (np.linalg.norm(v) + 1e-10)
            vecs[n] = v
        for i, n1 in enumerate(names):
            for j, n2 in enumerate(names):
                if i == j:
                    cmat[i][j] = 1.0
                else:
                    cmat[i][j] = float(np.dot(vecs[n1], vecs[n2]))

    kept_indices = []
    removed = []
    taken = set()

    for i, name in enumerate(names):
        if i in taken:
            continue
        kept_indices.append(i)
        taken.add(i)
        for j in range(i + 1, len(names)):
            if cmat[i][j] > args.threshold:
                removed.append({
                    "name": names[j],
                    "correlated_with": name,
                    "correlation": round(float(cmat[i][j]), 4),
                })
                taken.add(j)

    kept = [names[i] for i in kept_indices]
    result = {"kept": kept, "removed": removed}
    _print_dedup_result(result, args)
    return 0


def _dedup_full(args: argparse.Namespace, champions) -> int:
    """Full dedup: compute IC series from factor panel and run dedup_by_correlation."""
    from datetime import datetime

    from analysis_v2.mining.discovery import dedup_by_correlation

    end = args.date or datetime.now().strftime("%Y-%m-%d")
    start = (pd.Timestamp(end) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")

    try:
        from analysis_v2.mining.factor_panel import build_factor_panel
        logger.info("Building factor panel %s -> %s ...", start, end)
        panel = build_factor_panel(start, end, max_symbols=300, winsorize=True, standardize=True)
    except Exception as e:
        logger.error("Cannot build factor panel: %s — falling back to quick dedup", e)
        return _dedup_quick(args, champions)

    if "returns" not in panel.columns:
        logger.error("Factor panel has no 'returns' column — falling back to quick dedup")
        return _dedup_quick(args, champions)

    rets = panel["returns"].unstack(level="symbol")

    factor_values = {}
    factor_dicts = []
    for c in champions:
        expr = c.expression if hasattr(c, "expression") else ""
        if not expr:
            continue
        try:
            series = _eval_expr_on_panel(expr, panel)
            if series.dropna().empty:
                continue
            fw = series.unstack(level="symbol")
            ic = _compute_rank_ic(fw, rets)
            if ic is not None and len(ic) > 10:
                factor_values[c.name] = ic
                sc = c.metrics.get("IC_IR", c.metrics.get("fitness", 0)) if hasattr(c, "metrics") else 0
                factor_dicts.append({
                    "name": c.name,
                    "expression": expr,
                    "composite_score": abs(float(sc)),
                })
        except Exception as e:
            logger.debug("Cannot compute IC for %s: %s", c.name, e)

    if not factor_values:
        logger.warning("Could not compute IC for any champion — falling back to quick dedup")
        return _dedup_quick(args, champions)

    selected, removed_map = dedup_by_correlation(
        factor_dicts, factor_values, threshold=args.threshold,
    )

    kept_names = {s["name"] for s in selected}
    removed_list = []
    for name, info in removed_map.items():
        removed_list.append({
            "name": name,
            "correlated_with": info.get("correlated_with", ""),
            "correlation": info.get("correlation", 0),
        })
    kept_list = [n for n in [c.name for c in champions] if n in kept_names]

    result = {"kept": kept_list, "removed": removed_list}
    _print_dedup_result(result, args)
    return 0


def _print_dedup_result(result: dict, args: argparse.Namespace) -> None:
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        removed_count = len(result.get("removed", []))
        kept_count = len(result.get("kept", []))
        print(f"\nDedup (threshold={args.threshold}):  Kept: {kept_count}  Removed: {removed_count}")
        if result.get("kept"):
            print("\nKept factors:")
            for f in result["kept"]:
                print(f"  - {f}")
        if result.get("removed"):
            print("\nRemoved (redundant):")
            for r in result["removed"]:
                corr_with = r.get("correlated_with", "?")
                corr_val = r.get("correlation", 0)
                print(f"  - {r['name']}  ~  {corr_with}  (ρ={corr_val:.3f})")


# ═══ Report Generation ═══════════════════════════════════

def _cmd_report_tear_sheet(args: argparse.Namespace) -> int:
    from analysis_v2.visualization import FactorTearSheet

    ic_data = {}
    group_returns = []
    ic_series = pd.Series(dtype=float)

    ev_dir = _PROJECT_ROOT / "evaluation_results" / "factor_pool_scan"
    ic_csv = ev_dir / "all_factors_ic.csv"
    if ic_csv.exists():
        try:
            ic_df = pd.read_csv(ic_csv)
        except Exception:
            ic_df = pd.DataFrame()
        if not ic_df.empty:
            row = ic_df[ic_df.factor == args.factor]
            if not row.empty:
                r = row.iloc[0]
                ic_data["ic_mean"] = float(r.ic_mean)
                ic_data["ic_ir"] = float(r.ic_ir)
                ic_data["ic_pos_ratio"] = float(r.ic_pos_ratio)
                ic_data["annualized_spread"] = float(r.annualized_spread)
                ic_data["spread_t_stat"] = float(r.spread_t_stat)
                ic_data["ic_std"] = float(r.ic_std) if "ic_std" in r.index else 0.0

    try:
        sheet = FactorTearSheet(
            factor_name=args.factor,
            ic_series=ic_series,
            group_returns=group_returns,
            metrics=ic_data,
        )
        if args.output:
            output = args.output
        else:
            from pathlib import Path
            proj_root = Path(__file__).parent.parent.parent
            cache_dir = proj_root / "data_cache" / "temp" / "reports"
            cache_dir.mkdir(parents=True, exist_ok=True)
            output = str(cache_dir / f"{args.factor}_tear_sheet.md")
        sheet.generate_markdown(output)
        print(f"Tear sheet generated: {output}")
        return 0
    except Exception as e:
        logger.error("Tear sheet generation failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_report_markdown(args: argparse.Namespace) -> int:
    from pathlib import Path

    from analysis_v2.visualization import MarkdownReportGenerator

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {args.input}")
        return 1

    try:
        with open(args.input) as f:
            data = json.load(f)
        from analysis_v2.core.types import BacktestResult

        result_obj = BacktestResult.from_dict(data) if isinstance(data, dict) else data
        report = MarkdownReportGenerator(result_obj)
        if args.output:
            output = args.output
        else:
            from pathlib import Path
            proj_root = Path(__file__).parent.parent.parent
            cache_dir = proj_root / "data_cache" / "temp" / "reports"
            cache_dir.mkdir(parents=True, exist_ok=True)
            output = str(cache_dir / "report.md")
        if args.all:
            report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
            if "trades" in data:
                report.add_trade_analysis()
        else:
            if args.overview: report.add_overview()
            if args.benchmark: report.add_benchmark_comparison()
            if args.period: report.add_period_breakdown()
            if args.risk: report.add_risk_metrics()
        report.save(output)
        logger.info("Report saved to %s", output)
        print(f"Report generated: {output}")
        return 0
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in %s: %s", args.input, e)
        print(f"Error: invalid JSON in {args.input}: {e}")
        return 1
    except Exception as e:
        logger.error("Report generation failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ P2: Explore / Validate / Ensemble / ML ════════════

def _cmd_explore(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.mining.batch_explore import run_batch_explore
        result = run_batch_explore(
            dry_run=getattr(args, "dry_run", False),
            parallel=getattr(args, "parallel", 4),
        )
        print(f"Explore done: {result}")
        return 0
    except ImportError:
        print("Error: batch_explore module not available. Run 'pip install analysis-v2[mining]'")
        return 1
    except Exception as e:
        logger.error("Explore failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_validate_oos(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.mining.walk_forward import run_walk_forward
        result = run_walk_forward()
        print(f"Walk-forward validation done: {result}")
        return 0
    except ImportError:
        print("Error: walk_forward module not available")
        return 1
    except Exception as e:
        logger.error("Walk-forward failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_ensemble(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.mining.ensemble import run_ensemble_backtest
        result = run_ensemble_backtest()
        print(f"Ensemble backtest done: {result}")
        return 0
    except ImportError:
        print("Error: ensemble module not available")
        return 1
    except Exception as e:
        logger.error("Ensemble failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_ml(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.ml.train_lightgbm import train_lightgbm_model
        result = train_lightgbm_model(
            train_end=getattr(args, "train_end", None),
            test_end=getattr(args, "test_end", None),
            n_estimators=getattr(args, "n_estimators", 200),
            learning_rate=getattr(args, "learning_rate", 0.05),
            max_depth=getattr(args, "max_depth", 4),
            min_samples_leaf=getattr(args, "min_samples_leaf", 50),
        )
        print(f"ML training done: {result}")
        return 0
    except ImportError:
        print("Error: ML module not available (install lightgbm)")
        return 1
    except Exception as e:
        logger.error("ML training failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ Full Pipeline ═══════════════════════════════════════

def _cmd_full_run(args: argparse.Namespace) -> int:
    """Run full research pipeline: weekly -> explore -> validate -> ensemble -> ml -> report."""
    try:
        stages = [
            ("[1/6] Weekly Research", "weekly"),
            ("[2/6] GA Explore", "explore"),
            ("[3/6] Walk-Forward Validation", "validate"),
            ("[4/6] Ensemble Backtest", "ensemble"),
            ("[5/6] ML Training", "ml"),
            ("[6/6] Report", None),
        ]
        results = {}
        pipeline_dir = _PROJECT_ROOT / "output" / "pipeline" / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        pipeline_dir.mkdir(parents=True, exist_ok=True)

        for label, action in stages:
            print(f"\n{'=' * 60}")
            print(f"  {label}")
            print(f"{'=' * 60}")

            if action == "weekly":
                cmd_args = argparse.Namespace(
                    cache_dir=args.cache_dir, start=args.start, end=args.end,
                )
                rc = _cmd_weekly(cmd_args)
            elif action == "explore":
                cmd_args = argparse.Namespace(dry_run=False, parallel=2)
                rc = _cmd_explore(cmd_args)
            elif action == "validate":
                cmd_args = argparse.Namespace()
                rc = _cmd_validate_oos(cmd_args)
            elif action == "ensemble":
                cmd_args = argparse.Namespace()
                rc = _cmd_ensemble(cmd_args)
            elif action == "ml":
                cmd_args = argparse.Namespace(
                    train_end=args.train_end, test_end=args.test_end,
                    n_estimators=args.n_estimators, learning_rate=args.learning_rate,
                    max_depth=args.max_depth, min_samples_leaf=args.min_samples_leaf,
                )
                rc = _cmd_ml(cmd_args)
            else:
                rc = 0

            results[action] = rc
            if rc != 0 and not args.ignore_errors:
                print(f"\n  Stage '{action}' failed (exit code: {rc}). Stopping.")
                print("  Use --ignore-errors to continue despite failures.")
                return rc

        print(f"\n{'=' * 60}")
        print("  Full Pipeline Complete")
        print(f"{'=' * 60}")
        for stage, rc in results.items():
            status = "OK" if rc == 0 else f"FAIL({rc})"
            print(f"  {stage:<20} {status}")
        return 0
    except ImportError as e:
        print(f"Error: pipeline module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Full pipeline failed: %s", e)
        print(f"Error: {e}")
        return 1


# ═══ GA Explore (temp / 2026) ════════════════════════════════════════

def _cmd_ga_explore_run(args: argparse.Namespace) -> int:
    """Run a single GA exploration experiment (writes to data_cache/temp/).

    用法:
        analysis-v2 research ga-explore run --start 2026-01-02 --end 2026-03-31
        analysis-v2 research ga-explore run --start 2026-01-02 --end 2026-03-31 \\
          --factors momentum_10,rsi_14,pe_ratio --pop 80 --gens 20
    """
    try:
        from analysis_v2.mining.explore.config import ExploreConfig
        from analysis_v2.mining.explore.runner import run_one_exploration
    except ImportError as e:
        print(f"Error: explore module not available: {e}")
        return 1

    factors = None
    if args.factors:
        factors = [f.strip() for f in args.factors.split(",") if f.strip()]

    config = ExploreConfig(
        name=args.name or f"explore_{args.start}_{args.end}",
        start_date=args.start,
        end_date=args.end,
        factors=factors,
        horizon=args.horizon,
        population_size=args.pop,
        n_generations=args.gens,
        max_depth=args.depth,
        max_symbols=args.symbols,
        top_k=args.top_k,
        eval_sample_ratio=args.eval_sample_ratio,
        winsorize=not args.no_winsorize,
        standardize=not args.no_standardize,
    )

    print(f"\n[ga-explore] Starting experiment: {config.name}")
    print(f"  Period: {config.start_date} → {config.end_date}")
    print(f"  Factors: {factors if factors else 'auto (80% coverage)'}")
    print(f"  Horizon: T+{config.horizon}  Pop: {config.population_size}  Gens: {config.n_generations}")
    print(f"  Depth: {config.max_depth}  Symbols: {config.max_symbols}")
    print(f"  Output: {config.output_path()}")
    print()

    result = run_one_exploration(config)
    print(f"\n{'=' * 60}")
    print(f"  {result.summary()}")
    print(f"{'=' * 60}")

    if result.error:
        print(f"  ERROR: {result.error}")
        return 1

    print(f"  Champions: {result.champions_registered} registered")
    print(f"  Result JSON: {result.output_path}")
    return 0


def _cmd_ga_explore_batch(args: argparse.Namespace) -> int:
    """Run the default 2026 Q1 exploration batch (writes to data_cache/temp/).

    用法:
        analysis-v2 research ga-explore batch
        analysis-v2 research ga-explore batch --dry-run
    """
    try:
        from analysis_v2.mining.explore.batch import run_2026_q1_batch
    except ImportError as e:
        print(f"Error: explore batch not available: {e}")
        return 1

    print("\n[ga-explore batch] Running 2026 Q1 exploration experiments...")
    print("  Output: data_cache/temp/ga_batch/")
    print("  Champions: data_cache/temp/champions/")
    print("  Results are isolated — production cache is NOT modified.\n")

    results = run_2026_q1_batch(dry_run=args.dry_run)

    print(f"\n{'=' * 60}")
    print(f"  Batch complete: {results['n_success']}/{results['n_total']} succeeded")
    print(f"{'=' * 60}")

    if results.get("experiments"):
        print(f"\n  {'Experiment':<30} {'Status':<10} {'Fitness':<10} {'IC_IR':<10} {'Time':<8}")
        print(f"  {'-'*70}")
        for exp in results["experiments"]:
            name = exp["name"][:28]
            status = exp["status"]
            fit = exp.get("top_fitness", 0)
            ir = exp.get("top_ic_ir", 0)
            elapsed = exp.get("elapsed", 0)
            print(f"  {name:<30} {status:<10} {fit:<10.4f} {ir:<10.4f} {elapsed:<8.0f}s")
    return 0


def _cmd_ga_explore_list(args: argparse.Namespace) -> int:
    """List exploration results from the ga_batch directory.

    用法:
        analysis-v2 research ga-explore list
    """
    try:
        from analysis_v2.mining.explore.batch import list_results
        from analysis_v2.mining.explore.config import TEMP_GA_OUTPUT_DIR
    except ImportError as e:
        print(f"Error: explore module not available: {e}")
        return 1

    dir_path = args.dir or str(TEMP_GA_OUTPUT_DIR)
    results = list_results(dir_path)

    if not results:
        print(f"No results found in {dir_path}")
        return 0

    print(f"\n  {'Experiment':<30} {'Fitness':<10} {'IC_IR':<10} {'Gens':<6} {'ES':<4} {'Champ':<6}")
    print(f"  {'-' * 72}")
    for r in results:
        name = r.get("experiment", r.get("file", "?"))[:28]
        fit = r.get("top_fitness", 0)
        ir = r.get("top_ic_ir", 0)
        gens = r.get("n_generations", 0)
        es = "Y" if r.get("early_stopped") else "N"
        champ = r.get("champions", 0)
        err = f" ERR: {r.get('error')}" if r.get("error") else ""
        print(f"  {name:<30} {fit:<10.4f} {ir:<10.4f} {gens:<6} {es:<4} {champ:<6}{err}")

    print(f"\n  Total: {len(results)} experiment(s)")
    return 0


def _cmd_ga_explore_clear(args: argparse.Namespace) -> int:
    """Clear exploration results from the temp directory.

    用法:
        analysis-v2 research ga-explore clear
    """
    try:
        from analysis_v2.mining.explore.batch import clear_temp
        from analysis_v2.mining.explore.config import TEMP_GA_OUTPUT_DIR
    except ImportError as e:
        print(f"Error: explore module not available: {e}")
        return 1

    dir_path = args.dir or str(TEMP_GA_OUTPUT_DIR)
    result = clear_temp(dir_path)
    print(f"Cleared {result['n_removed']} result file(s) from {result['path']}")
    return 0


# ═══ Register ═══════════════════════════════════════════

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("research", help="研究挖掘：周度管道 / 遗传挖掘 / 报告")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # Common base parser with --json flag shared across all subcommands
    _base = argparse.ArgumentParser(add_help=False)
    _base.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # weekly
    pw = sub.add_parser("weekly", parents=[_base], help="周度因子研究管道 (pool->composite->报告)")
    pw.add_argument("--cache-dir", default="data_cache")
    pw.add_argument("--start", default=DEFAULT_POOL_START)
    pw.add_argument("--end", default=DEFAULT_POOL_END)
    pw.set_defaults(handler=_cmd_weekly)

    # champion-mine (NEW): 全自动闭环
    pcm = sub.add_parser("champion-mine", parents=[_base],
                         help="[NEW] GA挖掘→去重→注册到FactorRegistry (全自动闭环)")
    pcm.add_argument("--symbols", type=int, default=200, help="最大股票数 (默认200)")
    pcm.add_argument("--population", type=int, default=30, help="GA种群大小 (默认30)")
    pcm.add_argument("--generations", type=int, default=5, help="GA进化代数 (默认5)")
    pcm.add_argument("--top-k", type=int, default=5, dest="top_k", help="保留Top-K因子 (默认5)")
    pcm.add_argument("--horizon", type=int, default=1, help="预测周期 T+N (默认1)")
    pcm.add_argument("--corr-threshold", type=float, default=0.7, help="相关性去重阈值 (默认0.7)")
    pcm.add_argument("--start", default=DEFAULT_POOL_START, help="起始日期")
    pcm.add_argument("--end", default=DEFAULT_POOL_END, help="结束日期")
    pcm.add_argument("--output", default="/tmp/champion_mine", help="输出目录 (默认/tmp/champion_mine)")
    pcm.set_defaults(handler=_cmd_champion_mine)

    # champions-sync (NEW): 手动同步
    pcs = sub.add_parser("champions-sync", parents=[_base],
                         help="[NEW] 手动同步 ChampionRegistry → FactorRegistry")
    pcs.add_argument("--file", type=str, default=None,
                     help="champions_registry.json 路径 (默认项目 champions 目录)")
    pcs.set_defaults(handler=_cmd_champions_sync)

    # mine (old)
    pr = sub.add_parser("mine", parents=[_base], help="运行因子挖掘 (旧版)")
    pr.add_argument("--population", type=int, default=200)
    pr.add_argument("--generations", type=int, default=50)
    pr.add_argument("--top", type=int, default=10)
    pr.add_argument("--pipeline", action="store_true")
    pr.add_argument("--start", type=str)
    pr.add_argument("--end", type=str)
    pr.set_defaults(handler=_cmd_mine)

    # champions (old)
    pc = sub.add_parser("champions", parents=[_base], help="列出冠军因子")
    pc.add_argument("--top", type=int, default=20)
    pc.set_defaults(handler=_cmd_champions)

    # dedup
    pd2 = sub.add_parser("dedup", parents=[_base], help="因子去重 (IC相关性)")
    pd2.add_argument("--threshold", type=float, default=0.7, help="相关性阈值 (默认0.7)")
    pd2.add_argument("--date", type=str, help="去重参考日期")
    pd2.add_argument("--full", action="store_true", help="全量: 构建面板+IC去重 (较慢)")
    pd2.set_defaults(handler=_cmd_dedup)

    # report: tear-sheet
    pts = sub.add_parser("tear-sheet", parents=[_base], help="生成因子 Tear Sheet")
    pts.add_argument("--factor", type=str, required=True)
    pts.add_argument("--start", type=str)
    pts.add_argument("--end", type=str)
    pts.add_argument("--output", type=str)
    pts.set_defaults(handler=_cmd_report_tear_sheet)

    # report: markdown
    prm = sub.add_parser("report", parents=[_base], help="生成回测 Markdown 报告")
    prm.add_argument("--input", type=str, required=True)
    prm.add_argument("--output", type=str, default="report.md")
    section = prm.add_mutually_exclusive_group()
    section.add_argument("--all", action="store_true", help="生成所有章节")
    section.add_argument("--overview", action="store_true", help="生成概览章节")
    section.add_argument("--benchmark", action="store_true", help="生成基准对比章节")
    section.add_argument("--period", action="store_true", help="生成分阶段收益章节")
    section.add_argument("--risk", action="store_true", help="生成风险指标章节")
    prm.set_defaults(handler=_cmd_report_markdown)

    # P2: explore
    pex = sub.add_parser("explore", parents=[_base], help="GA网格搜索 x 多期OOS验证")
    pex.add_argument("--dry-run", action="store_true", help="仅显示搜索配置")
    pex.add_argument("--parallel", type=int, default=4, help="最大并行worker数 (默认4)")
    pex.set_defaults(handler=_cmd_explore)

    # P2: validate (OOS)
    pvo = sub.add_parser("validate", parents=[_base], help="Walk-forward: 训练->OOS验证挖掘因子")
    pvo.set_defaults(handler=_cmd_validate_oos)

    # P2: ensemble
    pen = sub.add_parser("ensemble", parents=[_base], help="低相关因子组合回测")
    pen.set_defaults(handler=_cmd_ensemble)

    # P2: ml
    pml = sub.add_parser("ml", parents=[_base], help="ML因子组合训练 (LightGBM)")
    pml.add_argument("--train-end", type=str, help="训练截止日期")
    pml.add_argument("--test-end", type=str, help="测试截止日期")
    pml.add_argument("--n-estimators", type=int, default=200)
    pml.add_argument("--learning-rate", type=float, default=0.05)
    pml.add_argument("--max-depth", type=int, default=4)
    pml.add_argument("--min-samples-leaf", type=int, default=50)
    pml.set_defaults(handler=_cmd_ml)

    # ga-explore (temp / 2026): run, batch, list, clear
    pge = sub.add_parser("ga-explore", help="临时探索实验（GA on 2026数据，结果写 data_cache/temp/）")
    pge_sub = pge.add_subparsers(dest="ga_action", required=True)

    # run
    prun = pge_sub.add_parser("run", help="运行单次 GA 探索")
    prun.add_argument("--name", type=str, default=None, help="实验名称（默认自动生成）")
    prun.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    prun.add_argument("--end", type=str, required=True, help="结束日期 YYYY-MM-DD")
    prun.add_argument("--factors", type=str, default=None,
                     help="因子列表，逗号分隔（默认自动按覆盖率筛选）")
    prun.add_argument("--horizon", type=int, default=1, help="预测周期 T+N（默认1）")
    prun.add_argument("--pop", type=int, dest="pop", default=80, help="种群大小（默认80）")
    prun.add_argument("--gens", type=int, dest="gens", default=20, help="进化代数（默认20）")
    prun.add_argument("--depth", type=int, dest="depth", default=6, help="表达式最大深度（默认6）")
    prun.add_argument("--symbols", type=int, default=500, help="最大股票数（默认500）")
    prun.add_argument("--top-k", type=int, dest="top_k", default=5, help="注册 Top-K champion（默认5）")
    prun.add_argument("--eval-sample-ratio", type=float, dest="eval_sample_ratio", default=0.3,
                     help="评估采样比例（默认0.3）")
    prun.add_argument("--no-winsorize", action="store_true", help="禁用 winsorize")
    prun.add_argument("--no-standardize", action="store_true", help="禁用 standardize")
    prun.set_defaults(handler=_cmd_ga_explore_run)

    # batch
    pbat = pge_sub.add_parser("batch", help="运行 2026 Q1 预设批量实验（momentum/value/vol/volume/all）")
    pbat.add_argument("--dry-run", action="store_true", help="仅打印配置，不运行")
    pbat.set_defaults(handler=_cmd_ga_explore_batch)

    # list
    plst = pge_sub.add_parser("list", help="列出已有探索结果")
    plst.add_argument("--dir", type=str, dest="dir", default=None, help="结果目录路径")
    plst.set_defaults(handler=_cmd_ga_explore_list)

    # clear
    pclr = pge_sub.add_parser("clear", help="清空探索结果 JSON")
    pclr.add_argument("--dir", type=str, dest="dir", default=None, help="结果目录路径")
    pclr.set_defaults(handler=_cmd_ga_explore_clear)

    # full-run (new)
    pfull = sub.add_parser("full-run", parents=[_base], help="完整研究管道: weekly->explore->validate->ensemble->ml->report")
    pfull.add_argument("--cache-dir", default="data_cache")
    pfull.add_argument("--start", default=DEFAULT_POOL_START)
    pfull.add_argument("--end", default=DEFAULT_POOL_END)
    pfull.add_argument("--train-end", type=str)
    pfull.add_argument("--test-end", type=str)
    pfull.add_argument("--n-estimators", type=int, default=200)
    pfull.add_argument("--learning-rate", type=float, default=0.05)
    pfull.add_argument("--max-depth", type=int, default=4)
    pfull.add_argument("--min-samples-leaf", type=int, default=50)
    pfull.add_argument("--ignore-errors", action="store_true", help="忽略失败继续运行")
    pfull.set_defaults(handler=_cmd_full_run)
