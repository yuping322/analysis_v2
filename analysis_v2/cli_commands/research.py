"""Research domain — mining, ML, weekly pipeline, reporting."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import cli_output
from analysis_v2.core.config import (
    DEFAULT_POOL_END,
    DEFAULT_POOL_START,
    TEMP_BACKTEST_CHAMPIONS_DIR,
)
from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.factors.expression.safe_eval import eval_on_panel
from analysis_v2.mining.discovery import compute_rank_ic

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _norm_symbols(raw: str | None) -> str | None:
    """Normalize comma-separated symbol string at CLI entry point."""
    if not raw:
        return raw
    from analysis_v2.core.field_mapping import normalize_symbol

    return ",".join(normalize_symbol(s.strip()) for s in raw.split(",") if s.strip())


# ═══ Weekly Pipeline (P0) ════════════════════════════════


def _run_weekly_impl(
    cache_dir: str = "data_cache",
    start: str | None = None,
    end: str | None = None,
) -> int:
    """Run weekly factor research pipeline (extracted for --background support)."""
    try:
        from analysis_v2.mining.weekly_pipeline import run_weekly_pipeline

        result = run_weekly_pipeline(cache_dir=cache_dir, start=start, end=end)
        print(f"Weekly pipeline done: {result}")
        return 0
    except ImportError as e:
        print(f"Error: weekly_pipeline module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Weekly pipeline failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_weekly(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "cache_dir": args.cache_dir,
            "start": args.start,
            "end": args.end,
        }
        task_id = submit_callable(
            name="weekly",
            fn=_run_weekly_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_weekly_impl(cache_dir=args.cache_dir, start=args.start, end=args.end)


# ═══ Champion Mining: 全自动闭环 ═════════════════════════


def _run_champion_mine_impl(
    symbols: int = 200,
    population: int = 30,
    generations: int = 5,
    top_k: int = 5,
    horizon: int = 1,
    corr_threshold: float = 0.7,
    start: str | None = None,
    end: str | None = None,
    output: str = "/tmp/champion_mine",
    json_output: bool = False,
) -> int:
    """Run GA mining pipeline (extracted for --background support)."""
    try:
        from analysis_v2.factors.base import FactorRegistry
        from analysis_v2.mining.factor_panel import build_factor_panel
        from analysis_v2.mining.orchestrator import run_mining_pipeline

        try:
            from analysis_v2.factors.champion_factors import sync_champions_to_factors
        except ImportError:
            logger.warning(
                "champion_factors module not available — skipping FactorRegistry sync"
            )
            sync_champions_to_factors = None
        from analysis_v2.factors.base import get_dynamic_factors
    except ImportError as e:
        print(f"Error: champion-mining module not available: {e}")
        print("  Install with: pip install analysis-v2[mining]")
        return 1

    print(f"\nBuilding factor panel {start} ~ {end} ({symbols} symbols)...")
    try:
        panel = build_factor_panel(
            start,
            end,
            max_symbols=symbols,
            return_horizon=horizon,
            winsorize=True,
            standardize=True,
        )
    except Exception as e:
        logger.error("Failed to build factor panel: %s", e)
        print(f"Error building factor panel: {e}")
        return 1

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dates = panel.index.get_level_values("date").nunique()
    print(
        f"  Panel: {len(panel)} rows, {n_sym} stocks, {n_dates} days, {len(panel.columns)} factors"
    )

    print(f"\nRunning GA mining (pop={population}, gens={generations})...")
    result = run_mining_pipeline(
        {
            "data": panel,
            "return_column": "returns",
            "population_size": population,
            "n_generations": generations,
            "top_k": top_k,
            "correlation_threshold": corr_threshold,
            "evaluation_enabled": False,
            "min_ic": 0.0,
            "min_ic_ir": 0.0,
            "storage_path": output,
        }
    )

    report = result.get("report", {})
    discovered = report.get("total_discovered", 0)
    after_dedup = report.get("after_dedup", 0)
    registered = report.get("champions_registered", 0)
    status = result.get("status", "unknown")
    print(f"\n  Status: {status}")
    print(
        f"  Discovered: {discovered} → After dedup: {after_dedup} → Registered: {registered}"
    )

    if json_output:
        print(
            f"\nRaw result:\n{json.dumps(result, indent=2, ensure_ascii=False, default=str)}"
        )

    top = report.get("top_expressions", [])
    if top:
        print("\n  Top expressions:")
        for f in top[:top_k]:
            print(
                f"    [#{f['rank']}] fitness={f.get('fitness', '?'):<8}  {f['expression']}"
            )
    else:
        print(
            "\n  No factors discovered. Try increasing --population or --generations."
        )

    champions_file = Path(output) / "champions_registry.json"
    if champions_file.exists() and sync_champions_to_factors is not None:
        synced = sync_champions_to_factors(str(champions_file))
        print(f"\n  Synced {synced} champions to FactorRegistry")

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


def _cmd_champion_mine(args: argparse.Namespace) -> int:
    """GA 挖掘 → 去重 → 注册到 FactorRegistry (全自动闭环)"""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        _sym = _norm_symbols(args.symbols)
        kwargs = {
            "symbols": _sym,
            "population": args.population,
            "generations": args.generations,
            "top_k": args.top_k,
            "horizon": args.horizon,
            "corr_threshold": args.corr_threshold,
            "start": args.start,
            "end": args.end,
            "output": args.output,
            "json_output": args.json,
        }
        task_id = submit_callable(
            name="champion-mine",
            fn=_run_champion_mine_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_champion_mine_impl(
        symbols=_norm_symbols(args.symbols),
        population=args.population,
        generations=args.generations,
        top_k=args.top_k,
        horizon=args.horizon,
        corr_threshold=args.corr_threshold,
        start=args.start,
        end=args.end,
        output=args.output,
        json_output=args.json,
    )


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


def _run_mine_impl(
    population: int = 200,
    generations: int = 50,
    top: int = 10,
    pipeline: bool = False,
    start: str | None = None,
    end: str | None = None,
    json_output: bool = False,
) -> int:
    """Run GA mining (extracted for --background support)."""
    from analysis_v2.data import _ensure_initialized

    try:
        _ensure_initialized()
    except Exception as e:
        logger.error("Mining initialization failed: %s", e)
        print(f"Error initializing mining pipeline: {e}")
        return 1

    try:
        start_dt = start or DEFAULT_POOL_START
        end_dt = end or DEFAULT_POOL_END
        from analysis_v2.mining.factor_panel import build_factor_panel

        logger.info("Building factor panel %s -> %s ...", start_dt, end_dt)
        panel = build_factor_panel(
            start_dt, end_dt, max_symbols=300, winsorize=True, standardize=True
        )
        base_factors = [c for c in panel.columns if c != "returns"]
        logger.info(
            "Panel built: %d columns, using %d base factors",
            len(panel.columns),
            len(base_factors),
        )

        if pipeline:
            try:
                from analysis_v2.mining.pipeline import mine_and_evaluate

                result = mine_and_evaluate(
                    base_factors=base_factors,
                    data=panel,
                    population_size=population,
                    n_generations=generations,
                )
            except ImportError:
                print(
                    "Warning: mining pipeline not available, falling back to simple miner"
                )
                from analysis_v2.mining import GeneticMiner

                result = GeneticMiner(
                    base_factors=base_factors,
                    data=panel,
                    population_size=population,
                    n_generations=generations,
                ).run()
        else:
            from analysis_v2.mining import GeneticMiner

            result = GeneticMiner(
                base_factors=base_factors,
                data=panel,
                population_size=population,
                n_generations=generations,
            ).run()

        if json_output:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result, indent=2
                )
            )
        else:
            print("\n=== Mining Result ===")
            if hasattr(result, "factors"):
                print(f"  Factors found: {len(result.factors)}")
                for f in result.factors[:10]:
                    print(f"    - {f}")
            elif hasattr(result, "champions"):
                print(f"  Champions: {len(result.champions)}")
                for c in result.champions[:10]:
                    print(f"    - {c}")
            else:
                print(result)
        return 0
    except Exception as e:
        logger.error("Mining failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_champions(args: argparse.Namespace) -> int:
    """List champion factors or run backtest on them.

    Usage:
        analysis-v2 research champions [--top N]
        analysis-v2 research champions --backtest [--start DATE] [--end DATE] [--output DIR]
    """
    try:
        from analysis_v2.mining import ChampionRegistry

        registry = ChampionRegistry()
        champions = registry.list_top(args.top or 20)

        if not champions:
            print("No champion factors found in registry. Run 'champion-mine' first.")
            return 0

        # Backtest mode
        if getattr(args, "backtest", False):
            if getattr(args, "background", False):
                from .pipeline import submit_callable

                kwargs = {
                    "top": args.top,
                    "start": args.start,
                    "end": args.end,
                    "output": args.output,
                    "n_quantiles": args.n_quantiles,
                    "commission": args.commission,
                    "capital": args.capital,
                    "direction": args.direction,
                    "workers": args.workers,
                }
                task_id = submit_callable(
                    name="champions-backtest",
                    fn=_run_champions_backtest_impl,
                    kwargs=kwargs,
                    timeout=getattr(args, "timeout", 7200),
                )
                print(f"Task submitted: {task_id}")
                return 0
            return _cmd_champions_backtest(args, champions, registry)

        # List mode (default)
        if args.json:
            out = [
                c.to_dict() if hasattr(c, "to_dict") else {"name": c} for c in champions
            ]
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            cli_output.header(f"Champion Factors (Top {args.top or 20})")
            rows = []
            for i, c in enumerate(champions, 1):
                name = c.name if hasattr(c, "name") else str(c)
                expr = getattr(c, "expression", "") if hasattr(c, "expression") else ""
                score = None
                if hasattr(c, "metrics") and isinstance(c.metrics, dict):
                    score = c.metrics.get("IC_IR") or c.metrics.get("fitness")
                rows.append(
                    {
                        "Rank": i,
                        "Name": name,
                        "Score": f"{score:.4f}" if score is not None else "",
                        "Expression": expr[:55] + ("..." if len(expr) > 55 else ""),
                    }
                )
            if rows:
                cli_output.print_table(pd.DataFrame(rows))
        return 0
    except ImportError as e:
        print(f"Error: mining module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Champions listing failed: %s", e)
        print(f"Error: {e}")
        return 1


def _run_champions_backtest_impl(**kwargs) -> int:
    """Run champion backtest from kwargs (for --background support)."""
    try:
        from analysis_v2.mining import ChampionRegistry

        registry = ChampionRegistry()
        champions = registry.list_top(kwargs.get("top", 20))
        if not champions:
            print("No champion factors found in registry.")
            return 0
    except ImportError as e:
        print(f"Error: mining module not available: {e}")
        return 1

    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_champions_backtest(ns, champions, registry)


def _cmd_champions_backtest(args: argparse.Namespace, champions: list, registry) -> int:
    """Run backtest on champion factors.

    Reuses the backtest logic from backtest_champions.py, but loads factors from
    ChampionRegistry instead of hardcoded CHAMPIONS list.
    """
    try:
        # Import backtest components
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from analysis_v2.backtesting.data_prep import (
            align_data,
            prepare_close,
            prepare_factor_wide,
        )
        from analysis_v2.backtesting.metrics import calculate_period_breakdown
        from analysis_v2.backtesting.risk_benchmark import (
            calculate_benchmark_comparison,
        )

        start_date = getattr(args, "start", None) or "2026-01-05"
        end_date = getattr(args, "end", None) or "2026-05-08"
        output = getattr(args, "output", None)
        if output:
            output_dir = Path(output)
            output_dir.mkdir(parents=True, exist_ok=True)
        elif has_run_context():
            output_dir = get_run_context().output_dir(TEMP_BACKTEST_CHAMPIONS_DIR)
        else:
            output_dir = Path("data_cache/temp/backtest_champions")
            output_dir.mkdir(parents=True, exist_ok=True)
        n_quantiles = getattr(args, "n_quantiles", 5)
        commission = getattr(args, "commission", 0.0003)
        initial_capital = getattr(args, "capital", 1_000_000)
        direction = getattr(args, "direction", "long")
        n_workers = getattr(args, "workers", 4)

        # Load factor panels from cache
        factor_root = Path("data_cache/factors")
        panels = _load_factor_panels(factor_root, start_date, end_date)
        if not panels:
            print(
                f"Error: No factor data found in {factor_root} for range {start_date} ~ {end_date}"
            )
            print("  Tip: Run 'factor compute backfill' first to generate factor data")
            return 1

        dates = sorted(panels.keys())
        cli_output.header("Champion Factors Backtest")
        print(f"  Range: {start_date} ~ {end_date} ({len(dates)} trading days)")
        print(f"  Champions: {len(champions)}")
        print(f"  Workers: {n_workers}")
        print(f"  Output: {output_dir}")
        print()

        # Prepare champion data
        champ_tasks = []
        for champ in champions:
            name = champ.name if hasattr(champ, "name") else str(champ)
            expr = (
                getattr(champ, "expression", "") if hasattr(champ, "expression") else ""
            )
            metrics = getattr(champ, "metrics", {}) if hasattr(champ, "metrics") else {}
            training_ic_ir = metrics.get("IC_IR") if isinstance(metrics, dict) else None

            if not expr:
                continue
            champ_tasks.append((name, expr, training_ic_ir))

        # Concurrent backtest
        def _backtest_one(args_tuple):
            name, expr, training_ic_ir = args_tuple
            try:
                result = _run_champion_backtest(
                    expr=expr,
                    panels=panels,
                    dates=dates,
                    direction=direction,
                    n_quantiles=n_quantiles,
                    initial_capital=initial_capital,
                    commission=commission,
                )
                return name, expr, training_ic_ir, result, None
            except Exception as e:
                return name, expr, training_ic_ir, None, e

        results = {}
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_backtest_one, t): t[0] for t in champ_tasks}
            for i, future in enumerate(as_completed(futures)):
                name, expr, training_ic_ir, result, error = future.result()
                if error:
                    logger.error("Backtest %s failed: %s", name, error)
                    results[name] = {
                        "name": name,
                        "expression": expr,
                        "error": str(error),
                    }
                    print(f"  [{i + 1}/{len(champ_tasks)}] [ERR] {name}: {error}")
                else:
                    results[name] = {
                        "name": name,
                        "expression": expr,
                        "direction": direction,
                        "training_ic_ir": training_ic_ir,
                        "total_return": result.get("total_return"),
                        "annual_return": result.get("annual_return"),
                        "sharpe_ratio": result.get("sharpe_ratio"),
                        "max_drawdown": result.get("max_drawdown"),
                        "win_rate": result.get("win_rate"),
                        "information_ratio": result.get("information_ratio"),
                        "alpha_annual": result.get("alpha_annual"),
                        "n_trading_days": result.get("n_days"),
                        "valid_days": result.get("valid_days"),
                        "monthly_returns": result.get("monthly_returns"),
                        "nav_curve": result.get("nav_curve"),
                        "nav_dates": result.get("nav_dates"),
                    }
                    flag = "OK" if result.get("total_return", 0) > 0 else "NG"
                    total_ret = result.get("total_return")
                    annual_ret = result.get("annual_return")
                    sharpe = result.get("sharpe_ratio")
                    max_dd = result.get("max_drawdown")
                    ir = result.get("information_ratio")
                    print(f"  [{flag}] {name}")
                    print(f"       expr: {expr[:60]}{'...' if len(expr) > 60 else ''}")
                    print(
                        f"       Total={total_ret if total_ret is not None else '?'}%  "
                        f"Ann={annual_ret if annual_ret is not None else '?'}%  "
                        f"Sharpe={sharpe if sharpe is not None else '?'}  "
                        f"MaxDD={max_dd if max_dd is not None else '?'}%  "
                        f"IR={ir if ir is not None else '?'}"
                    )
                try:
                    future.result()
                except Exception as e:
                    logger.exception("Backtest %s failed: %s", name, e)
                    results[name] = {
                        "name": name,
                        "expression": expr,
                        "error": str(e),
                    }
                    print(f"  [ERR] {name}: {e}")

        # Save results
        out_file = output_dir / "backtest_results.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2, default=str)

        # Summary table
        cli_output.header("Summary", char="-")
        rows = []
        for name, r in sorted(
            results.items(),
            key=lambda x: x[1].get("total_return") or -999,
            reverse=True,
        ):
            rows.append(
                {
                    "Expression": r.get("expression", name)[:40],
                    "Total Return": r.get("total_return", "?"),
                    "Ann%": r.get("annual_return", "?"),
                    "Sharpe": r.get("sharpe_ratio", "?"),
                    "MaxDD": r.get("max_drawdown", "?"),
                    "IC_IR": r.get("training_ic_ir", "?"),
                }
            )
        if rows:
            cli_output.print_table(pd.DataFrame(rows))

        print(f"\n  Results saved to: {out_file}")
        return 0
    except ImportError as e:
        print(f"Error: missing dependency for backtest: {e}")
        return 1
    except Exception as e:
        logger.error("Champion backtest failed: %s", e)
        print(f"Error: {e}")
        return 1


def _load_factor_panels(
    factor_root: Path, start: str, end: str
) -> dict[str, pd.DataFrame]:
    """Load factor panels from data_cache/factors/{year}/{date}/factors.parquet"""
    panels = {}
    for year_dir in sorted(factor_root.iterdir()):
        if not year_dir.name.startswith("20") or not year_dir.is_dir():
            continue
        for dt_dir in sorted(year_dir.iterdir()):
            if not dt_dir.is_dir():
                continue
            if not (start <= dt_dir.name <= end):
                continue
            parquet_file = dt_dir / "factors.parquet"
            if parquet_file.exists():
                try:
                    df = pd.read_parquet(parquet_file)
                    df = df.set_index("symbol")
                    panels[dt_dir.name] = df
                except Exception:
                    pass
    return panels


def _load_close_from_market_data(dates: list[str]) -> pd.DataFrame:
    """Load close prices from market_data/stock_daily for given dates.

    Returns DataFrame with date as index and symbol as columns.
    """
    stock_daily = _PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"

    if not stock_daily.exists():
        logger.warning("Market data not found at %s", stock_daily)
        return pd.DataFrame()

    close_series = {}
    for dt in dates:
        parquet_file = stock_daily / f"date={dt}" / "data.parquet"
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                if "close" in df.columns:
                    s = df.set_index("symbol")["close"]
                    s = s[~s.index.duplicated(keep="last")]
                    close_series[dt] = s.astype(float)
            except Exception:
                pass

    if not close_series:
        return pd.DataFrame()

    close_df = pd.DataFrame(close_series).T.sort_index()
    close_df.index = pd.to_datetime(close_df.index)
    return close_df.astype(float)


def _run_champion_backtest(
    expr: str,
    panels: dict[str, pd.DataFrame],
    dates: list[str],
    direction: str = "long",
    n_quantiles: int = 5,
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
) -> dict:
    """Vectorized backtest for champion factor expression.

    Reuses the core logic from backtest_champions.py:
    - Daily cross-sectional rank → quantile signal
    - Equal-weight portfolio return
    - Transaction cost adjustment
    """
    # Column name mapping for price data
    _PRICE_COLS = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "amount": "amount",
        "turnover_rate": "average_turnover_20d",
    }

    # Transform functions for expression evaluation
    def _zscore(s: pd.Series) -> pd.Series:
        m, std = s.mean(), s.std()
        return (s - m) / (std + 1e-12)

    def _rank(s: pd.Series) -> pd.Series:
        return s.rank(pct=True)

    def _sqrt(s: pd.Series) -> pd.Series:
        return np.sqrt(s.clip(lower=0))

    def _log(s: pd.Series) -> pd.Series:
        return np.log(np.abs(s) + 1e-12)

    def _ema(s: pd.Series, w: int) -> pd.Series:
        return s.ewm(span=w, adjust=False).mean()

    def _std(s: pd.Series, w: int) -> pd.Series:
        return s.rolling(w, min_periods=1).std()

    from analysis_v2.factors.expression.evaluator import is_safe

    def _eval_expr(expression: str, panel: pd.DataFrame) -> pd.Series:
        """Evaluate expression on a single-day panel."""
        # Replace price col aliases
        e = expression
        for alias, real in _PRICE_COLS.items():
            if alias in e and real in panel.columns:
                e = e.replace(alias, real)

        local = {
            col: panel[col]
            for col in panel.columns
            if panel[col].dtype in [np.float64, np.float32, np.int64, np.int32]
        }
        local.update(
            {
                "zscore": _zscore,
                "rank": _rank,
                "sqrt": _sqrt,
                "log": _log,
                "ema": _ema,
                "std": _std,
                "abs": abs,
                "exp": np.exp,
            }
        )
        try:
            if not is_safe(e):
                raise ValueError(f"Disallowed AST node in: {e}")
            r = eval(e, {"__builtins__": {}}, local)
            if isinstance(r, pd.DataFrame):
                r = r.iloc[:, 0]
            return (
                r.astype(float)
                if hasattr(r, "astype")
                else pd.Series(float(r), index=panel.index)
            )
        except Exception:
            return pd.Series(np.nan, index=panel.index)

    def _make_signal(factor_df: pd.DataFrame) -> pd.DataFrame:
        """Generate long signal: top quantile = 1, others = 0."""
        rank_df = factor_df.rank(axis=0, pct=True)
        if direction == "short":
            return (rank_df <= (1 / n_quantiles)).astype(float)
        return (rank_df >= (1 - 1 / n_quantiles)).astype(float)

    # Step 3: Load close prices from market data (not from factor data)
    close_df = _load_close_from_market_data(dates)

    # Step 1: Compute daily factor values
    factor_dfs = {}
    for dt in dates:
        panel = panels.get(dt)
        if panel is None:
            continue
        fv = _eval_expr(expr, panel)
        if fv.notna().sum() > 10:
            fv = fv[~fv.index.duplicated(keep="last")]
            factor_dfs[dt] = fv

    if len(factor_dfs) < 5:
        return {
            "error": f"Insufficient data ({len(factor_dfs)} days)",
            "total_return": 0,
        }

    factor_df = pd.DataFrame(factor_dfs).T.sort_index()
    factor_df.index = pd.to_datetime(factor_df.index)
    factor_df = factor_df.astype(float)

    # Step 2: Generate signal
    signal = _make_signal(factor_df)

    # Step 3: Load close prices from market data (not from factor data)
    close_df = _load_close_from_market_data(dates)
    if close_df.empty:
        return {"error": "No market data found for close prices", "total_return": 0}

    # Step 4: Align
    common = signal.index.intersection(close_df.index)
    signal = signal.loc[common]
    close_df = close_df.loc[common]

    # Step 5: Returns
    ret = close_df.pct_change(fill_method=None).fillna(0).replace([np.inf, -np.inf], 0)

    # Step 6: Portfolio return (equal-weight top quantile)
    long_sig = signal.clip(upper=1)
    n_stocks = long_sig.sum(axis=1).clip(lower=1)
    portfolio_ret = (ret * long_sig).sum(axis=1) / n_stocks

    # Step 7: Transaction cost
    changed = (long_sig.shift(1).fillna(0) != long_sig).sum(axis=1)
    tc_cost = (changed > 0).astype(float) * commission
    portfolio_ret_net = portfolio_ret - tc_cost

    # Step 8: Metrics
    nav = (1 + portfolio_ret_net).cumprod() * initial_capital
    nav = nav.fillna(initial_capital)

    total_return = (nav.iloc[-1] / initial_capital - 1) if len(nav) > 1 else 0
    n_days = len(nav)
    annual_return = (1 + total_return) ** (252 / max(n_days, 1)) - 1
    peak = nav.cummax()
    max_drawdown = ((nav - peak) / peak).min()

    daily_ret = portfolio_ret_net.dropna()
    sharpe = (
        daily_ret.mean() / daily_ret.std() * np.sqrt(252)
        if daily_ret.std() > 1e-10
        else 0
    )
    win_rate = (daily_ret > 0).mean()

    # Step 9: Monthly returns
    monthly = portfolio_ret_net.groupby(pd.Grouper(freq="ME")).sum()

    # Step 10: Benchmark comparison (optional - skip if no benchmark data)
    ir, alpha_annual = None, None
    bm_ret = _load_benchmark_ret(common[0], common[-1])
    if bm_ret is not None:
        common_bm = bm_ret.index.intersection(daily_ret.index)
        if len(common_bm) > 10:
            excess = daily_ret.loc[common_bm] - bm_ret.loc[common_bm]
            ir = (
                excess.mean() / excess.std() * np.sqrt(252)
                if excess.std() > 1e-10
                else 0
            )
            alpha_annual = excess.mean() * 252

    return {
        "total_return": round(total_return * 100, 2),
        "annual_return": round(annual_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_drawdown * 100, 2),
        "win_rate": round(win_rate * 100, 1),
        "information_ratio": round(ir, 3) if ir is not None else None,
        "alpha_annual": round(alpha_annual * 100, 2)
        if alpha_annual is not None
        else None,
        "nav_curve": [round(v, 4) for v in nav.tolist()],
        "nav_dates": [str(d.date()) for d in nav.index],
        "n_days": n_days,
        "valid_days": len(factor_dfs),
        "monthly_returns": {
            str(k.date()): round(v * 100, 2) for k, v in monthly.items()
        },
    }


def _load_benchmark_ret(
    start: str | pd.Timestamp, end: str | pd.Timestamp, symbol: str = "000300.SH"
) -> pd.Series | None:
    """Load benchmark (CSI 300) daily returns."""
    # Convert timestamps to strings if needed
    start_str = str(start.date()) if hasattr(start, "date") else str(start)
    end_str = str(end.date()) if hasattr(end, "date") else str(end)
    base = Path("data_cache/market_data/daily/index_daily")
    frames = []
    for p in sorted(base.glob("date=*/data.parquet")):
        dt = p.parent.name.replace("date=", "")
        if not (start_str <= dt <= end_str):
            continue
        try:
            df = pd.read_parquet(p, columns=["index_code", "date", "close"])
            m = df[df["index_code"] == symbol]
            if m.empty:
                m = df[
                    df["index_code"].isin([symbol, symbol.split(".", maxsplit=1)[0]])
                ]
            if not m.empty:
                frames.append(m[["date", "close"]].rename(columns={"date": "dt"}))
        except Exception:
            pass
    if not frames:
        return None
    out = (
        pd.concat(frames)
        .drop_duplicates("dt")
        .sort_values("dt")
        .set_index("dt")["close"]
    )
    out.index = pd.to_datetime(out.index)
    return out.pct_change(fill_method=None).fillna(0)


def _dedup_specified_factors(args: argparse.Namespace) -> dict:
    """Load specified factors from cache, compute IC series, dedup by correlation.

    Operates on user-provided factor names from --factors, independently of
    the ChampionRegistry.  Loads factor panels via DataLoader, computes
    daily rank IC for each factor, then runs dedup_by_correlation.
    """
    from datetime import datetime

    from analysis_v2.evaluation.cli.discovery import FactorDiscovery
    from analysis_v2.evaluation.cli.loader import DataLoader
    from analysis_v2.evaluation.panel_utils import build_returns_panel
    from analysis_v2.mining.discovery import compute_rank_ic, dedup_by_correlation

    factor_names = [f.strip() for f in args.factors.split(",")]
    threshold = args.threshold

    end = args.date or datetime.now().strftime("%Y-%m-%d")
    start = (pd.Timestamp(end) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    fdir = str(PROJECT_ROOT / "data_cache" / "factors")
    mdir = str(PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily")

    discovery = FactorDiscovery(fdir)
    valid_names = discovery.filter_by_name(factor_names)

    if not valid_names:
        logger.warning("No factors found in cache: %s", factor_names)
        return {"kept": [], "removed": [], "error": "No factors found in cache"}

    missing = set(factor_names) - set(valid_names)
    if missing:
        logger.warning("Factors not found in cache: %s", sorted(missing))

    loader = DataLoader(factor_dir=fdir, market_dir=mdir)
    factor_panels = loader.load_factor_panels(
        valid_names, start_date=start, end_date=end
    )
    if not factor_panels:
        return {"kept": [], "removed": [], "error": "Could not load factor panels"}

    close_panel = loader.load_close_panel(start_date=start, end_date=end)
    returns_dict = build_returns_panel(close_panel, periods=[1])
    returns_panel = returns_dict.get(1)
    if returns_panel is None or returns_panel.empty:
        return {"kept": [], "removed": [], "error": "Could not compute returns panel"}

    factor_values = {}
    factor_meta = []
    for name in valid_names:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        try:
            ic = compute_rank_ic(panel, returns_panel)
            if ic is not None and len(ic) > 10:
                factor_values[name] = ic
                ic_mean = float(ic.mean())
                factor_meta.append(
                    {
                        "name": name,
                        "expression": name,
                        "composite_score": abs(ic_mean),
                    }
                )
        except Exception as e:
            logger.debug("Cannot compute IC for %s: %s", name, e)
            continue

    if not factor_meta:
        return {
            "kept": [],
            "removed": [],
            "error": "Could not compute IC for any factor",
        }

    factor_meta.sort(key=lambda x: x["composite_score"], reverse=True)

    selected, removed_map = dedup_by_correlation(
        factor_meta, factor_values, threshold=threshold
    )

    kept_names = {s["name"] for s in selected}
    removed_list = [
        {
            "name": name,
            "correlated_with": info.get("correlated_with", ""),
            "correlation": info.get("correlation", 0),
        }
        for name, info in removed_map.items()
    ]
    kept_list = [n for n in valid_names if n in kept_names]

    return {"kept": kept_list, "removed": removed_list}


def _cmd_dedup(args: argparse.Namespace) -> int:
    """Factor deduplication by IC time-series correlation.

    Three modes:
      --factors: dedup specified factors by IC correlation
      --quick (default): dedup by champion metric similarity
      --full: build panel, compute IC series, correlate
    """
    factors = getattr(args, "factors", None)
    if factors:
        result = _dedup_specified_factors(args)
        _print_dedup_result(result, args)
        return 0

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
                removed.append(
                    {
                        "name": names[j],
                        "correlated_with": name,
                        "correlation": round(float(cmat[i][j]), 4),
                    }
                )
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
        panel = build_factor_panel(
            start, end, max_symbols=300, winsorize=True, standardize=True
        )
    except Exception as e:
        logger.error("Cannot build factor panel: %s — falling back to quick dedup", e)
        return _dedup_quick(args, champions)

    if "returns" not in panel.columns:
        logger.error(
            "Factor panel has no 'returns' column — falling back to quick dedup"
        )
        return _dedup_quick(args, champions)

    rets = panel["returns"].unstack(level="symbol")

    factor_values = {}
    factor_dicts = []
    for c in champions:
        expr = c.expression if hasattr(c, "expression") else ""
        if not expr:
            continue
        try:
            series = eval_on_panel(expr, panel)
            if series.dropna().empty:
                continue
            fw = series.unstack(level="symbol")
            ic = compute_rank_ic(fw, rets)
            if ic is not None and len(ic) > 10:
                factor_values[c.name] = ic
                sc = (
                    c.metrics.get("IC_IR", c.metrics.get("fitness", 0))
                    if hasattr(c, "metrics")
                    else 0
                )
                factor_dicts.append(
                    {
                        "name": c.name,
                        "expression": expr,
                        "composite_score": abs(float(sc)),
                    }
                )
        except Exception as e:
            logger.debug("Cannot compute IC for %s: %s", c.name, e)

    if not factor_values:
        logger.warning(
            "Could not compute IC for any champion — falling back to quick dedup"
        )
        return _dedup_quick(args, champions)

    selected, removed_map = dedup_by_correlation(
        factor_dicts,
        factor_values,
        threshold=args.threshold,
    )

    kept_names = {s["name"] for s in selected}
    removed_list = []
    for name, info in removed_map.items():
        removed_list.append(
            {
                "name": name,
                "correlated_with": info.get("correlated_with", ""),
                "correlation": info.get("correlation", 0),
            }
        )
    kept_list = [n for n in [c.name for c in champions] if n in kept_names]

    result = {"kept": kept_list, "removed": removed_list}
    _print_dedup_result(result, args)
    return 0


def _print_dedup_result(result: dict, args: argparse.Namespace) -> None:
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        removed_count = len(result.get("removed", []))
        kept_count = len(result.get("kept", []))
        cli_output.header(f"Factor Deduplication (threshold={args.threshold})")
        print(
            f"  Kept: {kept_count}  |  Removed: {removed_count}  |  Total: {kept_count + removed_count}"
        )
        print()
        if result.get("kept"):
            rows = []
            for f in result["kept"]:
                rows.append({"Name": f})
            cli_output.print_table(pd.DataFrame(rows), title="Kept Factors")
        if result.get("removed"):
            rows = []
            for r in result["removed"]:
                rows.append(
                    {
                        "Name": r["name"],
                        "Correlated With": r.get("correlated_with", "?"),
                        "Correlation": f"{r.get('correlation', 0):.3f}",
                    }
                )
            cli_output.print_table(pd.DataFrame(rows), title="Removed (redundant)")


# ═══ Mine Eval ═════════════════════════════════════════


def _cmd_mine_eval(args: argparse.Namespace) -> int:
    """Evaluate factor expressions: IC analysis + optional backtest."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "factor_file": args.factor_file,
            "start": args.start,
            "end": args.end,
            "output": args.output,
            "max_factors": getattr(args, "max_factors", 20),
            "syms": getattr(args, "syms", 300),
            "backtest": getattr(args, "backtest", False),
            "quantiles": getattr(args, "quantiles", 5),
            "direction": getattr(args, "direction", "long"),
            "size": getattr(args, "size", 1.0),
            "capital": getattr(args, "capital", 1_000_000),
            "commission": getattr(args, "commission", 0.0003),
            "json": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name="mine-eval",
            fn=_run_mine_eval_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_mine_eval_internal(args)


def _run_mine_eval_impl(**kwargs) -> int:
    """Run mine eval from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_mine_eval_internal(ns)


def _cmd_mine_eval_internal(args: argparse.Namespace) -> int:
    """Evaluate factor expressions from a file: IC analysis + optional backtest.

    用法:
        analysis-v2 research mine eval --factor-file FILE --start DATE --end DATE
        analysis-v2 research mine eval --factor-file FILE --start DATE --end DATE --backtest

    因子表达式文件格式（每行一个表达式）:
        momentum_10 / pe_ratio
        rank(close_20d / close_60d) - rank(volume)
    """
    import ast
    import re
    import sys
    from pathlib import Path

    from analysis_v2.backtesting.engine import single_factor_backtest
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    # ── 1. 读取因子表达式 ─────────────────────────────────────────
    factor_file = Path(args.factor_file)
    if not factor_file.exists():
        print(f"Error: factor file not found: {factor_file}")
        return 1

    expressions = []
    for line in factor_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 去掉行号前缀: "1. (a - b)" → "(a - b)"
        line = re.sub(r"^\d+\.\s*", "", line)
        # 去掉末尾 IC 注释: "(a - b) (IC=0.03, IR=0.43)" → "(a - b)"
        line = re.sub(r"\s*\(IC=[^)]*\)\s*$", "", line)
        expressions.append(line)

    if not expressions:
        print("Error: no valid expressions found in file")
        return 1

    max_factors = getattr(args, "max_factors", 20)
    if len(expressions) > max_factors:
        print(f"Limiting to {max_factors} expressions (use --max-factors to increase)")
        expressions = expressions[:max_factors]

    cli_output.header(f"Mine Eval: {factor_file.name}")
    print(f"  Period: {args.start} → {args.end}  |  Factors: {len(expressions)}")
    print(f"  Output: {args.output}")
    print(f"  Backtest: {args.backtest}")
    print()

    # ── 2. 构建因子面板 ───────────────────────────────────────────
    print("  Building factor panel...", end=" ", flush=True)

    import duckdb
    import numpy as np

    extra_end = pd.Timestamp(args.end) + pd.Timedelta(days=60)
    yr_dirs = sorted(MARKET_DATA.iterdir())
    filtered = [
        d
        for d in yr_dirs
        if d.is_dir()
        and args.start <= d.name.replace("date=", "") <= extra_end.strftime("%Y-%m-%d")
    ]
    paths = [str(p) for d in filtered for p in d.iterdir() if p.suffix == ".parquet"]

    if not paths:
        print(f"Error: No market data found in {MARKET_DATA}")
        return 1

    try:
        conn = duckdb.connect()
        pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)

        # Step 1: Sample symbols first (so we load OHLCV only for selected symbols)
        sym_df = conn.execute(
            f"SELECT DISTINCT symbol FROM read_parquet([{pl}], union_by_name=true) "
            f"WHERE date >= '{args.start}' AND date <= '{args.end}'"
        ).fetchdf()
        all_symbols = sorted(sym_df["symbol"].tolist())

        syms_limit = getattr(args, "syms", 300)
        if len(all_symbols) <= syms_limit:
            selected_symbols = all_symbols
        else:
            rng = np.random.default_rng(42)
            selected_symbols = sorted(
                rng.choice(all_symbols, syms_limit, replace=False)
            )

        sym_list = ", ".join(f"'{s}'" for s in selected_symbols)

        # Step 2: Load full OHLCV only for selected symbols
        raw_df = conn.execute(
            f"SELECT symbol, date, open, high, low, close, volume, amount "
            f"FROM read_parquet([{pl}], union_by_name=true) "
            f"WHERE date >= '{args.start}' AND date <= '{args.end}' "
            f"AND symbol IN ({sym_list}) "
            f"ORDER BY symbol, date"
        ).fetchdf()
        conn.close()
    except Exception as e:
        print(f"Error: failed to load market data: {e}")
        return 1

    raw_df["date"] = pd.to_datetime(raw_df["date"])
    panel = raw_df.set_index(["date", "symbol"]).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dt = panel.index.get_level_values("date").nunique()
    print(f"Panel: {panel.shape}, {n_sym} syms, {n_dt} dates")

    # 限制股票数 is now done at load time above.

    # ── 3. 安全表达式计算 ─────────────────────────────────────────
    _ALLOWED = {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.USub,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Subscript,
        ast.Attribute,
    }

    def safe_eval(expr, panel):
        try:
            tree = ast.parse(expr, mode="eval")
        except Exception:
            return None
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED:
                return None
            if isinstance(node, ast.Call) and not isinstance(
                node.func, (ast.Name, ast.Attribute)
            ):
                return None
        from analysis_v2.core.transform import SAFE_EXPR_FUNCS

        safe = {c: panel[c] for c in panel.columns}
        safe.update(SAFE_EXPR_FUNCS)
        try:
            r = eval(expr, {"__builtins__": {}}, safe)
            if isinstance(r, pd.Series):
                return r.replace([np.inf, -np.inf], np.nan)
            return pd.Series(r, index=panel.index)
        except Exception:
            return None

    def cross_sectional_ic(factor_s, ret_s):
        from analysis_v2.core.ic_core import cross_sectional_ic as _core_ic

        f_panel = factor_s.unstack("symbol")
        r_panel = ret_s.unstack("symbol")
        ic_series = _core_ic(f_panel, r_panel, method="rank", min_stocks=20)
        if ic_series.empty:
            return 0.0, 0.0, 0.0, pd.Series(dtype=float)
        arr = ic_series.values
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return 0.0, 0.0, 0.0, ic_series
        return (
            float(valid.mean()),
            float(valid.mean() / (valid.std() + 1e-12)),
            float((arr > 0).mean()),
            ic_series,
        )

    # 计算 forward returns
    try:
        close_raw = panel[["close"]].unstack(level="symbol").sort_index()
        fwd = close_raw.shift(-1) / close_raw - 1
        panel["fwd_ret"] = fwd.stack().reindex(panel.index)
        panel["fwd_ret"] = panel["fwd_ret"].replace([np.inf, -np.inf], np.nan)
    except Exception as e:
        print(f"Forward returns warning: {e}")
        panel["fwd_ret"] = np.nan

    # ── 4. IC 分析 + 评估 ─────────────────────────────────────────
    cli_output.subheader("IC Analysis")
    print(
        f"  {'#':<3} {'Factor':<30} {'IC_mean':>8} {'IC_IR':>7} {'IC+%':>6} {'Status':<8}"
    )
    print(f"  {'─' * 65}")

    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(
            do_backtest=False,
            report_dir=str(args.output),
            enabled_gates=["quality_gate"],
        )
    )
    eval_results = []
    ic_results = []

    for i, expr in enumerate(expressions, 1):
        sys.stdout.write(f"  [{i}/{len(expressions)}] {expr[:35]}... ")
        sys.stdout.flush()

        factor_s = safe_eval(expr, panel)
        if factor_s is None or factor_s.dropna().empty:
            print("SKIP (eval failed)")
            ic_results.append({"expression": expr, "status": "skip"})
            continue

        ic_mean, ic_ir, ic_pos, ic_series = cross_sectional_ic(
            factor_s, panel["fwd_ret"]
        )
        print(f"IC={ic_mean:+.4f} IR={ic_ir:+.3f} {ic_pos:.0%}")

        factor_name = f"expr_{i}"
        ic_results.append(
            {
                "expression": expr,
                "ic_mean": round(ic_mean, 6),
                "ic_ir": round(ic_ir, 4),
                "ic_pos_ratio": round(ic_pos, 4),
                "ic_series": (
                    {str(k): v for k, v in ic_series.items()}
                    if len(ic_series) <= 500
                    else {}
                ),
                "status": "ok",
            }
        )

        # 使用 Evaluator 进行完整评估
        try:
            close_wide = panel[["close"]].unstack(level="symbol")
            close_wide = close_wide["close"].sort_index()
            factor_wide = factor_s.unstack(level="symbol")
            factor_wide.index = pd.DatetimeIndex(factor_wide.index)
            close_wide = close_wide.reindex(factor_wide.index).sort_index()

            cert = evaluator.evaluate(
                FactorSpec(name=factor_name, panel=factor_wide),
                close_data=close_wide,
            )
            eval_results.append(
                {
                    "factor_name": factor_name,
                    "expression": expr,
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "score": cert.score if cert.score else None,
                    "grade": cert.grade if cert.grade else None,
                    "quality_gate": (
                        cert.quality_gate_result.to_dict()
                        if cert.quality_gate_result
                        and hasattr(cert.quality_gate_result, "to_dict")
                        else None
                    ),
                }
            )
        except Exception as e:
            logger.warning("Evaluator failed for %s: %s", expr[:30], e)
            eval_results.append(
                {
                    "factor_name": factor_name,
                    "expression": expr,
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "error": str(e),
                }
            )

    print(f"{'─' * 65}\n")

    # ── 5. 可选：回测 ─────────────────────────────────────────────
    backtest_results = []
    if args.backtest:
        cli_output.subheader("Backtest Results")
        print(
            f"  {'#':<3} {'Factor':<26} {'Ret':>6} {'Ann':>6} {'Sharpe':>6} {'MDD':>7} {'Status':<8}"
        )
        print(f"  {'─' * 65}")

        close_wide = panel[["close"]].unstack(level="symbol")
        close_wide = close_wide["close"].sort_index()

        for i, expr in enumerate(expressions, 1):
            factor_name = f"expr_{i}"
            sys.stdout.write(f"  [{i}/{len(expressions)}] {expr[:35]}... ")
            sys.stdout.flush()

            factor_s = safe_eval(expr, panel)
            if factor_s is None or factor_s.dropna().empty:
                print("SKIP")
                backtest_results.append({"expression": expr, "status": "skip"})
                continue

            factor_wide = factor_s.unstack(level="symbol")
            factor_wide.index = pd.DatetimeIndex(factor_wide.index)
            close_aligned = close_wide.reindex(factor_wide.index).sort_index()

            if close_aligned.empty or factor_wide.empty:
                print("SKIP (empty)")
                backtest_results.append({"expression": expr, "status": "skip"})
                continue

            try:
                res = single_factor_backtest(
                    ohlcv=close_aligned,
                    factor=factor_wide,
                    factor_name=factor_name,
                    initial_capital=args.capital,
                    commission=args.commission,
                    n_quantiles=args.quantiles,
                    direction=args.direction,
                    size=args.size,
                    strict_validation=False,
                )
                backtest_results.append(
                    {
                        "factor_name": factor_name,
                        "expression": expr,
                        "total_return": res.total_return,
                        "annual_return": res.annual_return,
                        "sharpe_ratio": res.sharpe_ratio,
                        "max_drawdown": res.max_drawdown,
                        "win_rate": res.win_rate,
                        "trades": res.trades,
                        "alpha": res.alpha,
                        "status": "ok",
                    }
                )
                print(
                    f"Ret={res.total_return:>6.2%}  Ann={res.annual_return:>6.2%}  "
                    f"Sharpe={res.sharpe_ratio:>5.2f}  MDD={res.max_drawdown:>6.2%}"
                )
            except Exception as e:
                print(f"ERROR: {e}")
                backtest_results.append(
                    {"expression": expr, "status": "error", "error": str(e)}
                )

        print(f"{'─' * 65}\n")

    # ── 6. 输出汇总 ────────────────────────────────────────────────
    from analysis_v2.core.config import TEMP_MINE_EVAL_DIR

    output_dir = Path(args.output)
    if args.output == "data_cache/temp/mine_eval" and has_run_context():
        output_dir = get_run_context().output_dir(TEMP_MINE_EVAL_DIR)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    # 保存 IC 结果
    ic_out = output_dir / "ic_results.json"
    with open(ic_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "factor_file": str(factor_file),
                "n_factors": len(expressions),
                "results": ic_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    # 保存评估结果
    eval_out = output_dir / "evaluation_results.json"
    with open(eval_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "results": eval_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    # 保存回测结果（如果有）
    bt_out = output_dir / "backtest_results.json"
    with open(bt_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "n_quantiles": args.quantiles,
                "direction": args.direction,
                "results": backtest_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    cli_output.subheader("Summary")
    print(
        f"  {'#':<3} {'Expression':<35} {'IC_mean':>8} {'IC_IR':>7} {'Score':>7} {'Grade':<5}"
    )
    print(f"  {'─' * 65}")
    for i, r in enumerate(ic_results, 1):
        score = next(
            (
                e.get("score", "")
                for e in eval_results
                if e.get("expression") == r["expression"]
            ),
            "",
        )
        grade = next(
            (
                e.get("grade", "")
                for e in eval_results
                if e.get("expression") == r["expression"]
            ),
            "",
        )
        ic_mean = r.get("ic_mean", 0)
        ic_ir = r.get("ic_ir", 0)
        status = r.get("status", "ok")
        expr_str = r["expression"][:33]
        score_str = (
            f"{score:.1f}" if isinstance(score, (int, float)) else str(score or "")
        )
        print(
            f"  {i:<3} {expr_str:<35} {ic_mean:>+8.4f} {ic_ir:>+7.4f} {score_str:>7} {grade or ''!s:<5}  {status}"
        )

    if args.backtest:
        print(f"\n{'─' * 65}")
        print("  Backtest Results:")
        print(
            f"  {'#':<3} {'Expression':<35} {'Ret':>6} {'Ann':>6} {'Sharpe':>6} {'MDD':>7}"
        )
        print("  " + "-" * 67)
        for i, r in enumerate(backtest_results, 1):
            if r.get("status") != "ok":
                continue
            expr_str = r["expression"][:33]
            print(
                f"  {i:<3} {expr_str:<35} "
                f"{r.get('total_return', 0):>+6.2%} "
                f"{r.get('annual_return', 0):>+6.2%} "
                f"{r.get('sharpe_ratio', 0):>+6.2f} "
                f"{r.get('max_drawdown', 0):>+7.2%}"
            )

    print("\n  Results saved to:")
    print(f"    - {ic_out}")
    print(f"    - {eval_out}")
    if backtest_results:
        print(f"    - {bt_out}")

    if args.json:
        print("\n--- JSON Output ---")
        print(
            json.dumps(
                {
                    "ic_results": ic_results,
                    "evaluation_results": eval_results,
                    "backtest_results": backtest_results,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )

    return 0


# ═══ Report Generation ═══════════════════════════════════


def _compute_ic_on_the_fly(
    factor_name: str,
    start: str | None,
    end: str | None,
) -> tuple[dict, pd.Series, list[float]]:
    """Compute IC metrics on-the-fly from cached factor data and market data.

    Used as fallback when the factor is not found in the pre-computed IC CSV.
    Returns (metrics dict, IC series, group_returns list).
    """
    import glob
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr

    ic_data: dict[str, float] = {}
    ic_series = pd.Series(dtype=float)
    group_returns: list[float] = []

    # 1. Load factor values from cache (walk all category parquet files)
    cache_dir = _PROJECT_ROOT / "data_cache" / "factors"
    factor_files = sorted(
        glob.glob(str(cache_dir / "*/**/factors_*.parquet"), recursive=True)
    )

    factor_wide = None
    for f_path in factor_files:
        try:
            table = pq.read_table(
                f_path, columns=["symbol", "date", factor_name]
            )
            if table.num_rows == 0:
                continue
            pdf = table.to_pandas()
            if pdf.empty or pdf[factor_name].isna().all():
                continue
            pdf["date"] = pd.to_datetime(pdf["date"])
            if start:
                pdf = pdf[pdf["date"] >= start]
            if end:
                pdf = pdf[pdf["date"] <= end]
            if pdf.empty:
                continue
            wide = pdf.pivot_table(
                index="date", columns="symbol", values=factor_name
            )
            if factor_wide is None:
                factor_wide = wide
            else:
                factor_wide = pd.concat([factor_wide, wide])
        except Exception:
            continue

    if factor_wide is None or factor_wide.empty:
        return ic_data, ic_series, group_returns

    factor_wide = factor_wide.sort_index()

    # 2. Load close prices from market data (Hive-partitioned parquet)
    market_dir = (
        _PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
    )
    if not market_dir.exists():
        return ic_data, ic_series, group_returns

    symbols = list(factor_wide.columns)
    start_full = (factor_wide.index[0] - pd.Timedelta(days=10)).strftime(
        "%Y-%m-%d"
    )
    end_full = (factor_wide.index[-1] + pd.Timedelta(days=10)).strftime(
        "%Y-%m-%d"
    )

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.types as pat
    dataset_m = ds.dataset(str(market_dir), format="parquet", partitioning="hive")
    tbl = dataset_m.to_table(
        columns=["symbol", "date", "close"],
        filter=(
            (ds.field("date") >= start_full)
            & (ds.field("date") <= end_full)
            & ds.field("symbol").isin(symbols)
        ),
    )
    # Unify date column type (fix pyarrow crash: dictionary<values=string> vs string)
    date_idx = tbl.schema.get_field_index("date")
    if date_idx >= 0 and not pat.is_string(tbl.schema.field("date").type):
        date_col = pc.cast(tbl.column("date"), pa.string())
        tbl = tbl.set_column(date_idx, "date", date_col)
    table_m = tbl
    price_df = table_m.to_pandas()
    if price_df.empty:
        return ic_data, ic_series, group_returns
    price_df["date"] = pd.to_datetime(price_df["date"])
    close_wide = price_df.pivot_table(
        index="date", columns="symbol", values="close"
    )

    # 3. Forward returns (5-day)
    fwd_ret = close_wide.pct_change(5).shift(-5)
    common_dates = factor_wide.index.intersection(fwd_ret.index[:-5])
    common_syms = factor_wide.columns.intersection(fwd_ret.columns)

    f = factor_wide.loc[common_dates, common_syms]
    r = fwd_ret.loc[common_dates, common_syms]

    # 4. Daily rank IC
    ic_vals = []
    for d in common_dates:
        fv = f.loc[d]
        rv = r.loc[d]
        valid = fv.notna() & rv.notna()
        if valid.sum() > 10:
            ic, _ = spearmanr(fv[valid], rv[valid])
            ic_vals.append({"date": d, "ic": ic})

    if not ic_vals:
        return ic_data, ic_series, group_returns

    ic_df = pd.DataFrame(ic_vals).set_index("date")
    ic_series = ic_df["ic"]

    ic_data["ic_mean"] = float(ic_df["ic"].mean())
    ic_data["ic_std"] = float(ic_df["ic"].std())
    ic_data["ic_ir"] = float(ic_df["ic"].mean() / ic_df["ic"].std()) if ic_df["ic"].std() > 0 else 0.0
    ic_data["ic_pos_ratio"] = float((ic_df["ic"] > 0).mean())

    # 5. Group returns (decile)
    grp_list = []
    for d in common_dates:
        fv = f.loc[d]
        rv = r.loc[d]
        valid = fv.notna() & rv.notna()
        if valid.sum() > 10:
            fv_v, rv_v = fv[valid], rv[valid]
            try:
                q = pd.qcut(fv_v.rank(method="first"), 10, labels=False, duplicates="drop")
                for g in range(10):
                    grp = rv_v[q == g]
                    if len(grp) > 0:
                        grp_list.append({"date": d, "group": g, "ret": grp.mean()})
            except Exception:
                continue

    if grp_list:
        gr_df = pd.DataFrame(grp_list)
        spread_values = {}
        for date_val, grp_grp in gr_df.groupby("date"):
            if len(grp_grp) > 1:
                max_g = grp_grp["group"].max()
                min_g = grp_grp["group"].min()
                if max_g != min_g:
                    spread_values[date_val] = (
                        grp_grp[grp_grp["group"] == max_g]["ret"].values[0]
                        - grp_grp[grp_grp["group"] == min_g]["ret"].values[0]
                    )
        if spread_values:
            spread_s = pd.Series(spread_values)
            ic_data["annualized_spread"] = float(spread_s.mean() * 252)
            ic_data["spread_t_stat"] = float(spread_s.mean() / spread_s.std()) if spread_s.std() > 0 else 0.0
        group_returns = [float(gr_df[gr_df.group == g]["ret"].mean()) for g in range(10)]
        group_returns = [0 if pd.isna(x) else x for x in group_returns]

    return ic_data, ic_series, group_returns


def _cmd_report_tear_sheet(args: argparse.Namespace) -> int:
    from analysis_v2.visualization import FactorTearSheet

    ic_data = {}
    group_returns = []
    ic_series = pd.Series(dtype=float)
    found_in_cache = False

    ev_dir = _PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "factor_pool_scan"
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
                found_in_cache = True


    # If not found in cache, compute on the fly
    if not found_in_cache:
        print(f"[Tear Sheet] Factor '{args.factor}' not found in cache, computing on-the-fly...")
        ic_data, ic_series, group_returns = _compute_ic_on_the_fly(
            args.factor, args.start, args.end,
        )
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
            if args.overview:
                report.add_overview()
            if args.benchmark:
                report.add_benchmark_comparison()
            if args.period:
                report.add_period_breakdown()
            if args.risk:
                report.add_risk_metrics()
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


def _run_explore_impl(
    dry_run: bool = False,
    parallel: int = 4,
) -> int:
    """Run batch explore (extracted for --background support)."""
    try:
        from analysis_v2.mining.explore.batch import run_batch
        from analysis_v2.mining.explore.config import DEFAULT_EXPERIMENTS_2026

        run_batch(DEFAULT_EXPERIMENTS_2026, dry_run=dry_run)
        print("Explore done.")
        return 0
    except ImportError:
        print("Error: explore module not available.")
        return 1
    except Exception as e:
        logger.error("Explore failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_explore(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "dry_run": getattr(args, "dry_run", False),
            "parallel": getattr(args, "parallel", 4),
        }
        task_id = submit_callable(
            name="explore",
            fn=_run_explore_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_explore_impl(
        dry_run=getattr(args, "dry_run", False),
        parallel=getattr(args, "parallel", 4),
    )


def _run_validate_oos_impl() -> int:
    """Run walk-forward validation (extracted for --background support)."""
    try:
        from analysis_v2.mining.walk_forward import run_walk_forward

        result = run_walk_forward()
        print(f"Walk-forward validation done: {result}")
        return 0
    except ImportError as e:
        print(f"Error: walk_forward module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Walk-forward failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_validate_oos(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="validate-oos",
            fn=_run_validate_oos_impl,
            kwargs={},
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_validate_oos_impl()


def _run_ensemble_impl() -> int:
    """Run ensemble backtest (extracted for --background support)."""
    try:
        from analysis_v2.mining.ensemble import run_ensemble_backtest

        result = run_ensemble_backtest()
        print(f"Ensemble backtest done: {result}")
        return 0
    except ImportError as e:
        print(f"Error: ensemble module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Ensemble failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_ensemble(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="ensemble",
            fn=_run_ensemble_impl,
            kwargs={},
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_ensemble_impl()


def _run_ml_impl(
    train_end: str | None = None,
    test_end: str | None = None,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    min_samples_leaf: int = 50,
    backtest: bool = False,
) -> int:
    """Run ML training (extracted for --background support)."""
    try:
        from pathlib import Path

        import pandas as pd

        from analysis_v2.backtesting.runner import BacktestRunner
        from analysis_v2.backtesting.types import BacktestConfig
        from analysis_v2.core import FactorCache
        from analysis_v2.ml.platform.ml.train_lightgbm import OUT_DIR, train_lightgbm_model

        result = train_lightgbm_model(
            train_end=train_end,
            test_end=test_end,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
        )
        print(f"ML training done: IC_mean={result.get('ml', {}).get('ic_mean', 'N/A')}")

        if backtest:
            pred_path = Path(OUT_DIR) / "ml_pred_panel.parquet"
            if not pred_path.exists():
                print(f"Error: prediction panel not found at {pred_path}")
                return 1
            pred_panel = pd.read_parquet(pred_path)
            print(f"\n[9] Running backtest on ML predictions ({len(pred_panel)} dates)...")

            cache = FactorCache()
            ohlcv = cache.load_market_panel(
                str(pred_panel.index.min())[:10],
                str(pred_panel.index.max())[:10],
            )
            close = ohlcv.get("close", ohlcv.get("adjclose", ohlcv.get("open")))
            common_syms = pred_panel.columns.intersection(close.columns)
            if len(common_syms) < 10:
                print(f"Warning: only {len(common_syms)} common symbols, backtest may be unreliable")
            runner = BacktestRunner()
            bt_result = runner.run(
                ohlcv=close,
                factor=pred_panel[common_syms],
                config=BacktestConfig(),
                n_quantiles=5,
            )
            print(f"    Backtest Sharpe: {bt_result.sharpe_ratio:.3f}")
            print(f"    Backtest Annual Return: {bt_result.annual_return:.2%}")
            print(f"    Backtest Max Drawdown: {bt_result.max_drawdown:.2%}")

        return 0
    except ImportError as e:
        print(f"Error: ML module not available: {e}")
        return 1
    except Exception as e:
        logger.error("ML training failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_ml(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "train_end": getattr(args, "train_end", None),
            "test_end": getattr(args, "test_end", None),
            "n_estimators": getattr(args, "n_estimators", 200),
            "learning_rate": getattr(args, "learning_rate", 0.05),
            "max_depth": getattr(args, "max_depth", 4),
            "min_samples_leaf": getattr(args, "min_samples_leaf", 50),
            "backtest": getattr(args, "backtest", False),
        }
        task_id = submit_callable(
            name="ml",
            fn=_run_ml_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_ml_impl(
        train_end=getattr(args, "train_end", None),
        test_end=getattr(args, "test_end", None),
        n_estimators=getattr(args, "n_estimators", 200),
        learning_rate=getattr(args, "learning_rate", 0.05),
        max_depth=getattr(args, "max_depth", 4),
        min_samples_leaf=getattr(args, "min_samples_leaf", 50),
        backtest=getattr(args, "backtest", False),
    )


# ═══ Full Pipeline ═══════════════════════════════════════


def _run_full_run_impl(
    cache_dir: str = "data_cache",
    start: str | None = None,
    end: str | None = None,
    train_end: str | None = None,
    test_end: str | None = None,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    min_samples_leaf: int = 50,
    ignore_errors: bool = False,
) -> int:
    """Run full research pipeline (extracted for --background support)."""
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
        import pandas as pd

        pipeline_dir = (
            _PROJECT_ROOT
            / "output"
            / "pipeline"
            / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        )
        pipeline_dir.mkdir(parents=True, exist_ok=True)

        for label, action in stages:
            print(f"\n{'=' * 60}")
            print(f"  {label}")
            print(f"{'=' * 60}")

            if action == "weekly":
                rc = _run_weekly_impl(cache_dir=cache_dir, start=start, end=end)
            elif action == "explore":
                rc = _run_explore_impl(dry_run=False, parallel=2)
            elif action == "validate":
                rc = _run_validate_oos_impl()
            elif action == "ensemble":
                rc = _run_ensemble_impl()
            elif action == "ml":
                rc = _run_ml_impl(
                    train_end=train_end,
                    test_end=test_end,
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                )
            else:
                rc = 0

            results[action] = rc
            if rc != 0 and not ignore_errors:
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


def _cmd_full_run(args: argparse.Namespace) -> int:
    """Run full research pipeline: weekly -> explore -> validate -> ensemble -> ml -> report."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "cache_dir": args.cache_dir,
            "start": args.start,
            "end": args.end,
            "train_end": args.train_end,
            "test_end": args.test_end,
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "ignore_errors": args.ignore_errors,
        }
        task_id = submit_callable(
            name="full-run",
            fn=_run_full_run_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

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
        pipeline_dir = (
            _PROJECT_ROOT
            / "output"
            / "pipeline"
            / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        )
        pipeline_dir.mkdir(parents=True, exist_ok=True)

        for label, action in stages:
            print(f"\n{'=' * 60}")
            print(f"  {label}")
            print(f"{'=' * 60}")

            if action == "weekly":
                cmd_args = argparse.Namespace(
                    cache_dir=args.cache_dir,
                    start=args.start,
                    end=args.end,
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
                    train_end=args.train_end,
                    test_end=args.test_end,
                    n_estimators=args.n_estimators,
                    learning_rate=args.learning_rate,
                    max_depth=args.max_depth,
                    min_samples_leaf=args.min_samples_leaf,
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


def _run_ga_explore_run_impl(
    name: str | None = None,
    start: str | None = None,
    end: str | None = None,
    factors: str | None = None,
    horizon: int = 1,
    pop: int = 80,
    gens: int = 20,
    depth: int = 6,
    symbols: int = 500,
    top_k: int = 5,
    eval_sample_ratio: float = 0.3,
    no_winsorize: bool = False,
    no_standardize: bool = False,
    ml_factors: bool = False,
    factor_coverage: float = 0.5,
) -> int:
    """Run single GA exploration (extracted for --background support)."""
    try:
        from analysis_v2.mining.explore.config import ExploreConfig
        from analysis_v2.mining.explore.runner import run_one_exploration
    except ImportError as e:
        print(f"Error: explore module not available: {e}")
        return 1

    factors_list = None
    if factors:
        factors_list = [f.strip() for f in factors.split(",") if f.strip()]

    config = ExploreConfig(
        name=name or f"explore_{start}_{end}",
        start_date=start,
        end_date=end,
        factors=factors_list,
        ml_factors=ml_factors,
        factor_coverage=factor_coverage,
        horizon=horizon,
        population_size=pop,
        n_generations=gens,
        max_depth=depth,
        max_symbols=symbols,
        top_k=top_k,
        eval_sample_ratio=eval_sample_ratio,
        winsorize=not no_winsorize,
        standardize=not no_standardize,
    )

    print(f"\n[ga-explore] Starting experiment: {config.name}")
    print(f"  Period: {config.start_date} -> {config.end_date}")
    print(
        f"  Data source: {'ML weekly factors' if config.ml_factors else 'Production Parquet'}"
    )
    print(
        f"  Horizon: T+{config.horizon}  Pop: {config.population_size}  Gens: {config.n_generations}"
    )
    print(f"  Depth: {config.max_depth}  Symbols: {config.max_symbols}")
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


def _cmd_ga_explore_run(args: argparse.Namespace) -> int:
    _sym = _norm_symbols(args.symbols)
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "name": args.name,
            "start": args.start,
            "end": args.end,
            "factors": args.factors,
            "horizon": args.horizon,
            "pop": args.pop,
            "gens": args.gens,
            "depth": args.depth,
            "symbols": _sym,
            "top_k": args.top_k,
            "eval_sample_ratio": args.eval_sample_ratio,
            "no_winsorize": args.no_winsorize,
            "no_standardize": args.no_standardize,
            "ml_factors": args.ml_factors,
            "factor_coverage": args.factor_coverage,
        }
        task_id = submit_callable(
            name=f"ga-explore:{args.name or 'auto'}",
            fn=_run_ga_explore_run_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_ga_explore_run_impl(
        name=args.name,
        start=args.start,
        end=args.end,
        factors=args.factors,
        horizon=args.horizon,
        pop=args.pop,
        gens=args.gens,
        depth=args.depth,
        symbols=_sym,
        top_k=args.top_k,
        eval_sample_ratio=args.eval_sample_ratio,
        no_winsorize=args.no_winsorize,
        no_standardize=args.no_standardize,
        ml_factors=args.ml_factors,
        factor_coverage=args.factor_coverage,
    )


def _run_ga_explore_batch_impl(dry_run: bool = False) -> int:
    """Run default 2026 Q1 batch (extracted for --background support)."""
    try:
        from analysis_v2.mining.explore.batch import run_2026_q1_batch
    except ImportError as e:
        print(f"Error: explore batch not available: {e}")
        return 1

    print("\n[ga-explore batch] Running 2026 Q1 exploration experiments...")
    results = run_2026_q1_batch(dry_run=dry_run)

    print(f"\n{'=' * 60}")
    print(f"  Batch complete: {results['n_success']}/{results['n_total']} succeeded")
    print(f"{'=' * 60}")

    if results.get("experiments"):
        print(
            f"\n  {'Experiment':<30} {'Status':<10} {'Fitness':<10} {'IC_IR':<10} {'Time':<8}"
        )
        print(f"  {'-' * 70}")
        for exp in results["experiments"]:
            print(
                f"  {exp['name'][:28]:<30} {exp['status']:<10} {exp.get('top_fitness', 0):<10.4f} {exp.get('top_ic_ir', 0):<10.4f} {exp.get('elapsed', 0):<8.0f}s"
            )
    return 0


def _cmd_ga_explore_batch(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="ga-explore-batch",
            fn=_run_ga_explore_batch_impl,
            kwargs={"dry_run": args.dry_run},
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_ga_explore_batch_impl(dry_run=args.dry_run)


def _run_ga_explore_seeds_impl(
    names: str | None = None,
    list_only: bool = False,
    dry_run: bool = False,
    pop: int = 150,
    gens: int = 35,
    depth: int = 6,
    symbols: int = 900,
    horizon: int = 1,
    top_k: int = 5,
    eval_sample_ratio: float = 1.0,
    no_winsorize: bool = False,
    no_standardize: bool = False,
) -> int:
    """Run seed-based GA explorations (extracted for --background support)."""
    try:
        from analysis_v2.mining.explore.batch import run_batch
        from analysis_v2.mining.explore.seeds import ALL_SEEDS, list_seeds
    except ImportError as e:
        print(f"Error: explore seeds module not available: {e}")
        return 1

    if list_only:
        print("\n[ga-explore seeds] Available seeds:\n")
        list_seeds()
        return 0

    seed_names = None
    if names:
        seed_names = [n.strip() for n in names.split(",") if n.strip()]

    print("\n[ga-explore seeds] Running seed experiments...")
    print(f"  Seeds: {'ALL (%d)' % len(ALL_SEEDS) if not seed_names else seed_names}")
    print(f"  Pop: {pop}  Gens: {gens}  Symbols: {symbols}")

    from analysis_v2.mining.explore.config import ExploreConfig

    def _make_seed_config(seed):
        return ExploreConfig(
            name=seed.name,
            description=seed.description,
            start_date=seed.start_date,
            end_date=seed.end_date,
            factors=seed.factors,
            ml_factors=seed.ml_factors,
            factor_coverage=seed.factor_coverage,
            horizon=horizon,
            population_size=pop,
            n_generations=gens,
            max_depth=depth,
            max_symbols=symbols,
            top_k=top_k,
            eval_sample_ratio=eval_sample_ratio,
            winsorize=not no_winsorize,
            standardize=not no_standardize,
        )

    if seed_names:
        from analysis_v2.mining.explore.seeds import get_seed

        configs = []
        for name in seed_names:
            seed = get_seed(name)
            if seed:
                configs.append(_make_seed_config(seed))
            else:
                print(f"  WARNING: Unknown seed '{name}', skipping")
    else:
        configs = [_make_seed_config(s) for s in ALL_SEEDS]

    if not configs:
        print("  ERROR: No valid seeds to run!")
        return 1

    results = run_batch(configs, dry_run=dry_run)

    print(f"\n{'=' * 60}")
    print(f"  Seeds complete: {results['n_success']}/{results['n_total']} succeeded")
    print(f"{'=' * 60}")
    if results.get("experiments"):
        print(
            f"\n  {'Seed':<25} {'Status':<10} {'Fitness':<10} {'IC_IR':<10} {'Time':<8}"
        )
        print(f"  {'-' * 65}")
        for exp in results["experiments"]:
            print(
                f"  {exp['name'][:23]:<25} {exp['status']:<10} {exp.get('top_fitness', 0):<10.4f} {exp.get('top_ic_ir', 0):<10.4f} {exp.get('elapsed', 0):<8.0f}s"
            )
    return 0


def _cmd_ga_explore_seeds(args: argparse.Namespace) -> int:
    _sym = _norm_symbols(args.symbols)
    if getattr(args, "background", False) and not args.list:
        from .pipeline import submit_callable

        kwargs = {
            "names": args.names,
            "list_only": False,
            "dry_run": args.dry_run,
            "pop": args.pop,
            "gens": args.gens,
            "depth": args.depth,
            "symbols": _sym,
            "horizon": args.horizon,
            "top_k": args.top_k,
            "eval_sample_ratio": args.eval_sample_ratio,
            "no_winsorize": args.no_winsorize,
            "no_standardize": args.no_standardize,
        }
        task_id = submit_callable(
            name="ga-explore-seeds",
            fn=_run_ga_explore_seeds_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_ga_explore_seeds_impl(
        names=args.names,
        list_only=args.list,
        dry_run=args.dry_run,
        pop=args.pop,
        gens=args.gens,
        depth=args.depth,
        symbols=_sym,
        horizon=args.horizon,
        top_k=args.top_k,
        eval_sample_ratio=args.eval_sample_ratio,
        no_winsorize=args.no_winsorize,
        no_standardize=args.no_standardize,
    )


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

    print(
        f"\n  {'Experiment':<30} {'Fitness':<10} {'IC_IR':<10} {'Gens':<6} {'ES':<4} {'Champ':<6}"
    )
    print(f"  {'-' * 72}")
    for r in results:
        name = r.get("experiment", r.get("file", "?"))[:28]
        fit = r.get("top_fitness", 0)
        ir = r.get("top_ic_ir", 0)
        gens = r.get("n_generations", 0)
        es = "Y" if r.get("early_stopped") else "N"
        champ = r.get("champions", 0)
        err = f" ERR: {r.get('error')}" if r.get("error") else ""
        print(
            f"  {name:<30} {fit:<10.4f} {ir:<10.4f} {gens:<6} {es:<4} {champ:<6}{err}"
        )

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


def _cmd_ga_explore_backtest(args: argparse.Namespace) -> int:
    """IC + Spread evaluation for GA champion factors."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "champions_dir": args.champions_dir,
            "start": args.start,
            "end": args.end,
            "syms": args.syms,
            "top_k": args.top_k,
        }
        task_id = submit_callable(
            name="ga-backtest",
            fn=_run_ga_explore_backtest_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_ga_explore_backtest_internal(args)


def _run_ga_explore_backtest_impl(**kwargs) -> int:
    """Run GA backtest from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_ga_explore_backtest_internal(ns)


def _cmd_ga_explore_backtest_internal(args: argparse.Namespace) -> int:
    """IC + Spread evaluation for GA champion factors.

    用法:
        analysis-v2 research ga-explore backtest [--champions-dir DIR]
            [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--syms N] [--top-k N]
    """
    import ast
    import json
    import sys

    import duckdb
    import numpy as np
    import pandas as pd

    from analysis_v2.mining.explore.config import TEMP_CHAMPIONS_DIR

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    # Resolve champions dir
    champions_base = TEMP_CHAMPIONS_DIR
    if args.champions_dir:
        champions_dir = Path(args.champions_dir)
    else:
        dirs = sorted(
            champions_base.glob("champions_*"), key=lambda x: x.name, reverse=True
        )
        champions_dir = dirs[0] if dirs else None
    if not champions_dir or not champions_dir.exists():
        print(f"Error: champions dir not found: {champions_dir}")
        return 1
    reg = champions_dir / "champions_registry.json"
    if not reg.exists():
        print(f"Error: registry not found: {reg}")
        return 1
    champions = json.loads(reg.read_text(encoding="utf-8")).get("champions", [])
    champions = sorted(champions, key=lambda c: c.get("generation", 0), reverse=True)[
        : args.top_k
    ]
    if not champions:
        print("No champions found!")
        return 1

    print(f"\n{'=' * 65}")
    print(f"  Champions from: {champions_dir.name}")
    print(f"  Backtest: {args.start} → {args.end}  (top {args.syms} symbols)")
    print(f"{'=' * 65}")
    for c in champions:
        print(f"  [{c['generation']:2d}] {c['expression']}")
    print()

    # Build factor panel
    print("  Building panel...", end=" ", flush=True)
    factor_dfs, col_cov = [], {}
    for yr in range(int(args.start[:4]), int(args.end[:4]) + 1):
        yr_dir = FACTOR_CACHE / str(yr)
        if not yr_dir.exists():
            continue
        for ddir in sorted(yr_dir.iterdir()):
            if not ddir.is_dir():
                continue
            d = ddir.name
            if d < args.start or d > args.end:
                continue
            pf = ddir / "factors.parquet"
            if not pf.exists():
                continue
            try:
                df = pd.read_parquet(pf)
                if not df.empty:
                    factor_dfs.append(df)
                    for c in set(df.columns):
                        col_cov[c] = col_cov.get(c, 0) + 1
            except Exception:
                continue
    if not factor_dfs:
        print("Error: No factor data")
        return 1
    n_dates = len(factor_dfs)
    thresh = max(0.8 * n_dates, 2)
    sel = {c for c, cnt in col_cov.items() if cnt >= thresh} - {"date", "symbol"}
    frames = [
        df[["date", "symbol"] + [c for c in sorted(sel) if c in df.columns]].copy()
        for df in factor_dfs
        if len([c for c in sel if c in df.columns]) > 0
    ]
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]

    # OHLCV
    try:
        extra = (pd.Timestamp(args.end) + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        yr_dirs = sorted(MARKET_DATA.iterdir())
        filtered = [
            d
            for d in yr_dirs
            if d.is_dir() and args.start <= d.name.replace("date=", "") <= extra
        ]
        paths = [
            str(p) for d in filtered for p in d.iterdir() if p.suffix == ".parquet"
        ]
        if paths:
            conn = duckdb.connect()
            pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)
            ohlcv_df = conn.execute(
                f"SELECT symbol, date, close FROM read_parquet([{pl}], union_by_name=true) "
                f"WHERE date >= '{args.start}' AND date <= '{args.end}' ORDER BY symbol, date"
            ).fetchdf()
            conn.close()
            ohlcv_df["date"] = pd.to_datetime(ohlcv_df["date"])
            ohlcv = ohlcv_df.set_index(["date", "symbol"]).sort_index()
            ohlcv = ohlcv[~ohlcv.index.duplicated(keep="last")]
            panel = panel.join(ohlcv[["close"]], how="left")
    except Exception as e:
        print(f"OHLCV failed: {e}")

    # Limit symbols
    if args.syms < panel.index.get_level_values("symbol").nunique():
        if "market_cap" in panel.columns:
            mc = (
                panel["market_cap"]
                .groupby(level="symbol")
                .median()
                .sort_values(ascending=False)
            )
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(mc.head(args.syms).index)
                )
            ]
        else:
            syms = panel.index.get_level_values("symbol").unique()
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(
                        np.random.choice(syms, min(args.syms, len(syms)), replace=False)
                    )
                )
            ]

    # Forward returns
    try:
        close_raw = panel[["close"]].unstack(level="symbol").sort_index()
        fwd = close_raw.shift(-1) / close_raw - 1
        panel["fwd_ret"] = fwd.stack().reindex(panel.index)
        panel["fwd_ret"] = panel["fwd_ret"].replace([np.inf, -np.inf], np.nan)
    except Exception as e:
        print(f"Forward returns failed: {e}")
        panel["fwd_ret"] = np.nan

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dt = panel.index.get_level_values("date").nunique()
    fcols = [
        c for c in panel.columns if c not in {"date", "symbol", "close", "fwd_ret"}
    ]
    print(f"Panel: {panel.shape}, {n_sym} syms, {n_dt} dates, {len(fcols)} factors")

    # Safe AST evaluator
    _ALLOWED = {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.USub,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Subscript,
        ast.Attribute,
    }

    def safe_eval(expr, panel):
        try:
            tree = ast.parse(expr, mode="eval")
        except Exception:
            return None
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED:
                return None
            if isinstance(node, ast.Call) and not isinstance(
                node.func, (ast.Name, ast.Attribute)
            ):
                return None
        from analysis_v2.core.transform import SAFE_EXPR_FUNCS

        safe = {c: panel[c] for c in panel.columns}
        safe.update(SAFE_EXPR_FUNCS)
        try:
            r = eval(expr, {"__builtins__": {}}, safe)
            if isinstance(r, pd.Series):
                return r.replace([np.inf, -np.inf], np.nan)
            return pd.Series(r, index=panel.index)
        except Exception:
            return None

    def cross_sectional_ic(factor_s, ret_s):
        from analysis_v2.core.ic_core import cross_sectional_ic as _core_ic

        f_panel = factor_s.unstack("symbol")
        r_panel = ret_s.unstack("symbol")
        ic_series = _core_ic(f_panel, r_panel, method="rank", min_stocks=20)
        if ic_series.empty:
            return 0.0, 0.0, 0.0
        arr = ic_series.values
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return 0.0, 0.0, 0.0, ic_series
        return (
            float(valid.mean()),
            float(valid.mean() / (valid.std() + 1e-12)),
            float((arr > 0).mean()),
        )

    def quantile_returns(factor_s, ret_s, n_q=5):
        aligned = pd.DataFrame({"factor": factor_s, "ret": ret_s}).dropna()
        if aligned.empty:
            return 0.0, 0.0, 0.0
        top_rets, bot_rets = [], []
        for dt, grp in aligned.groupby(level="date"):
            if len(grp) < n_q * 5:
                continue
            try:
                grp = grp.sort_values("factor")
                q_size = len(grp) // n_q
                bot = grp.iloc[:q_size]["ret"].mean()
                top = grp.iloc[-q_size:]["ret"].mean()
                if not pd.isna(bot):
                    bot_rets.append(bot)
                if not pd.isna(top):
                    top_rets.append(top)
            except Exception:
                continue
        if not top_rets:
            return 0.0, 0.0, 0.0
        annualize = 252 / max(len(top_rets), 60)
        top_ret, bot_ret = np.mean(top_rets), np.mean(bot_rets)
        spread = top_ret - bot_ret
        arr = np.array(top_rets) - np.array(bot_rets)
        sh = (
            float(arr.mean() / (arr.std() + 1e-12)) * np.sqrt(annualize)
            if len(arr) > 1
            else 0.0
        )
        return float(spread), float(top_ret), sh

    # Run evaluation
    print(f"\n{'─' * 65}")
    print(
        f"  {'#':<3} {'Factor':<30} {'IC_mean':>8} {'IC_IR':>7} {'IC+%':>6} {'Spread':>8} {'TopRet':>8} {'Sharpe':>7}"
    )
    print(f"{'─' * 65}")

    results = []
    for i, champ in enumerate(champions, 1):
        expr = champ["expression"]
        name = champ["name"]
        sys.stdout.write(f"  [{i}/{len(champions)}] {expr[:35]}... ")
        sys.stdout.flush()
        factor_s = safe_eval(expr, panel)
        if factor_s is None or factor_s.dropna().empty:
            print("SKIP")
            results.append({**champ, "status": "skip"})
            continue
        ic_mean, ic_ir, ic_pos = cross_sectional_ic(factor_s, panel["fwd_ret"])
        spread, top_ret, sharpe = quantile_returns(factor_s, panel["fwd_ret"])
        print(
            f"IC={ic_mean:+.4f} IR={ic_ir:+.3f} {ic_pos:.0%}  Spread={spread:+.4f} Top={top_ret:+.4f} Sharpe={sharpe:+.2f}"
        )
        results.append(
            {
                **champ,
                "ic_mean": ic_mean,
                "ic_ir": ic_ir,
                "ic_pos": ic_pos,
                "spread": spread,
                "top_ret": top_ret,
                "sharpe": sharpe,
                "status": "ok",
            }
        )

    print(f"{'─' * 65}\n")

    valid = [r for r in results if r.get("status") == "ok"]
    if valid:
        best = max(valid, key=lambda r: r["ic_ir"])
        print(f"  Best IC_IR: {best['expression']}")
        print(
            f"     IC={best['ic_mean']:+.4f}  IC_IR={best['ic_ir']:+.3f}  IC%+{best['ic_pos']:.0%}"
        )
        print(f"     Spread={best['spread']:+.4f}  Sharpe={best['sharpe']:+.2f}")
        best2 = max(valid, key=lambda r: r["spread"])
        print(f"\n  Best Spread: {best2['expression']}")
        print(
            f"     Spread={best2['spread']:+.4f}  TopRet={best2['top_ret']:+.4f}  Sharpe={best2['sharpe']:+.2f}"
        )

    out_dir = (
        TEMP_CHAMPIONS_DIR.parent / "backtest" / "ga_champions" / champions_dir.name
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ic_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "champions_dir": str(champions_dir),
                "start": args.start,
                "end": args.end,
                "n_syms": args.syms,
                "results": [
                    {k: v for k, v in r.items() if k != "status"} for r in results
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"\n  Saved → {out_path}")
    return 0


def _cmd_ga_explore_vectorbt(args: argparse.Namespace) -> int:
    """Full vectorbt backtest on GA champion factors."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "champions_dir": args.champions_dir,
            "start": args.start,
            "end": args.end,
            "syms": args.syms,
            "top_k": args.top_k,
            "quantiles": args.quantiles,
            "size": args.size,
            "capital": args.capital,
            "direction": args.direction,
        }
        task_id = submit_callable(
            name="ga-vectorbt",
            fn=_run_ga_explore_vectorbt_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_ga_explore_vectorbt_internal(args)


def _run_ga_explore_vectorbt_impl(**kwargs) -> int:
    """Run GA vectorbt from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_ga_explore_vectorbt_internal(ns)


def _cmd_ga_explore_vectorbt_internal(args: argparse.Namespace) -> int:
    """Full vectorbt backtest on GA champion factors.

    用法:
        analysis-v2 research ga-explore vectorbt [--champions-dir DIR]
            [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--syms N] [--top-k N]
            [--quantiles N] [--capital FLOAT] [--direction long|short|long_short]
    """
    import ast
    import json
    import sys

    import duckdb
    import numpy as np
    import pandas as pd

    # Import directly from engine to avoid __init__.py which pulls statsmodels
    from analysis_v2.backtesting.engine import single_factor_backtest
    from analysis_v2.mining.explore.config import TEMP_CHAMPIONS_DIR

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    # Resolve champions dir
    champions_base = TEMP_CHAMPIONS_DIR
    if args.champions_dir:
        champions_dir = Path(args.champions_dir)
    else:
        dirs = sorted(
            champions_base.glob("champions_*"), key=lambda x: x.name, reverse=True
        )
        champions_dir = dirs[0] if dirs else None
    if not champions_dir or not champions_dir.exists():
        print(f"Error: champions dir not found: {champions_dir}")
        return 1
    reg = champions_dir / "champions_registry.json"
    if not reg.exists():
        print(f"Error: registry not found: {reg}")
        return 1
    champions = json.loads(reg.read_text(encoding="utf-8")).get("champions", [])
    champions = sorted(champions, key=lambda c: c.get("generation", 0), reverse=True)[
        : args.top_k
    ]
    if not champions:
        print("No champions found!")
        return 1

    print(f"\n{'=' * 65}")
    print(f"  Champions from: {champions_dir.name}")
    print(f"  Backtest: {args.start} → {args.end}  (top {args.syms} symbols)")
    print(f"{'=' * 65}")
    for c in champions:
        print(f"  [{c['generation']:2d}] {c['expression']}")
    print()

    # Build panel
    print("  Building factor panel...", end=" ", flush=True)
    factor_dfs, col_cov = [], {}
    for yr in range(int(args.start[:4]), int(args.end[:4]) + 1):
        yr_dir = FACTOR_CACHE / str(yr)
        if not yr_dir.exists():
            continue
        for ddir in sorted(yr_dir.iterdir()):
            if not ddir.is_dir():
                continue
            d = ddir.name
            if d < args.start or d > args.end:
                continue
            pf = ddir / "factors.parquet"
            if not pf.exists():
                continue
            try:
                df = pd.read_parquet(pf)
                if not df.empty:
                    factor_dfs.append(df)
                    for c in set(df.columns):
                        col_cov[c] = col_cov.get(c, 0) + 1
            except Exception:
                continue
    if not factor_dfs:
        print("Error: No factor data")
        return 1
    n_dates = len(factor_dfs)
    thresh = max(0.8 * n_dates, 2)
    sel = {c for c, cnt in col_cov.items() if cnt >= thresh} - {"date", "symbol"}
    frames = [
        df[["date", "symbol"] + [c for c in sorted(sel) if c in df.columns]].copy()
        for df in factor_dfs
        if len([c for c in sel if c in df.columns]) > 0
    ]
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]

    # OHLCV via duckdb
    try:
        extra_end = pd.Timestamp(args.end) + pd.Timedelta(days=60)
        yr_dirs = sorted(MARKET_DATA.iterdir())
        filtered = [
            d
            for d in yr_dirs
            if d.is_dir()
            and args.start
            <= d.name.replace("date=", "")
            <= extra_end.strftime("%Y-%m-%d")
        ]
        paths = []
        for d in filtered:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))
        if paths:
            conn = duckdb.connect()
            pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)
            ohlcv_df = conn.execute(
                f"SELECT symbol, date, close, volume, high, low, open, amount "
                f"FROM read_parquet([{pl}], union_by_name=true) "
                f"WHERE date >= '{args.start}' AND date <= '{args.end}' "
                f"ORDER BY symbol, date"
            ).fetchdf()
            conn.close()
            ohlcv_df["date"] = pd.to_datetime(ohlcv_df["date"])
            ohlcv_df = ohlcv_df.set_index(["date", "symbol"]).sort_index()
            ohlcv_df = ohlcv_df[~ohlcv_df.index.duplicated(keep="last")]
            panel = panel.join(ohlcv_df, how="left", rsuffix="_raw")
    except Exception as e:
        print(f"OHLCV failed: {e}")
    panel = panel[~panel.index.duplicated(keep="last")]

    # Limit symbols
    if args.syms < panel.index.get_level_values("symbol").nunique():
        if "market_cap" in panel.columns:
            mc = (
                panel["market_cap"]
                .groupby(level="symbol")
                .median()
                .sort_values(ascending=False)
            )
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(mc.head(args.syms).index)
                )
            ]
        else:
            syms = panel.index.get_level_values("symbol").unique()
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(
                        np.random.choice(syms, min(args.syms, len(syms)), replace=False)
                    )
                )
            ]

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dt = panel.index.get_level_values("date").nunique()
    fcols = [c for c in panel.columns if c not in {"date", "symbol"}]
    print(f"Panel: {panel.shape}, {n_sym} syms, {n_dt} dates, {len(fcols)} factor cols")

    # Build OHLCV wide
    ohlcv = {}
    for col in ["close", "volume", "high", "low", "open", "amount"]:
        if col in panel.columns:
            ohlcv[col] = panel[col].unstack(level="symbol")
    close_wide = ohlcv.get("close", pd.DataFrame())
    print(f"  OHLCV (close): {close_wide.shape}")

    # Safe AST evaluator
    _ALLOWED = {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.USub,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Subscript,
        ast.Attribute,
    }

    def safe_eval(expr, panel):
        try:
            tree = ast.parse(expr, mode="eval")
        except Exception:
            return None
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED:
                return None
            if isinstance(node, ast.Call) and not isinstance(
                node.func, (ast.Name, ast.Attribute)
            ):
                return None
        from analysis_v2.core.transform import SAFE_EXPR_FUNCS

        safe = {c: panel[c] for c in panel.columns}
        safe.update(SAFE_EXPR_FUNCS)
        try:
            r = eval(expr, {"__builtins__": {}}, safe)
            if isinstance(r, pd.Series):
                return r.replace([np.inf, -np.inf], np.nan)
            return pd.Series(r, index=panel.index)
        except Exception:
            return None

    # Run vectorbt backtest
    print(f"\n{'─' * 65}")
    print(
        f"  {'#':<3} {'Factor':<26} {'Ret':>6} {'Ann':>6} {'Sharpe':>6} {'Win':>6} {'MDD':>7} {'Calmar':>6} {'Trd':>4} {'Alpha':>7}"
    )
    print(f"{'─' * 82}")

    results = []
    for i, champ in enumerate(champions, 1):
        expr = champ["expression"]
        name = champ["name"]
        sys.stdout.write(f"  [{i}/{len(champions)}] {expr[:35]}... ")
        sys.stdout.flush()
        factor_s = safe_eval(expr, panel)
        if factor_s is None or factor_s.dropna().empty:
            print("SKIP")
            results.append({**champ, "status": "skip"})
            continue
        factor_wide = factor_s.unstack(level="symbol")
        factor_wide.index = pd.DatetimeIndex(factor_wide.index)
        try:
            res = single_factor_backtest(
                ohlcv=close_wide,
                factor=factor_wide,
                factor_name=name,
                initial_capital=args.capital,
                commission=0.0003,
                n_quantiles=args.quantiles,
                direction=args.direction,
                size=args.size,
                strict_validation=False,
            )
            results.append(
                {
                    **champ,
                    "status": "ok",
                    # Core
                    "total_return": res.total_return,
                    "annual_return": res.annual_return,
                    "sharpe_ratio": res.sharpe_ratio,
                    "max_drawdown": res.max_drawdown,
                    "win_rate": getattr(res, "win_rate", 0),
                    "n_trades": res.trades,
                    "volatility": getattr(res, "volatility", 0),
                    "calmar_ratio": getattr(res, "calmar_ratio", 0),
                    # Benchmark
                    "alpha": res.alpha,
                    "beta": res.beta,
                    "information_ratio": getattr(res, "information_ratio", 0),
                    "tracking_error": getattr(res, "tracking_error", 0),
                    "up_capture": getattr(res, "up_capture", 0),
                    "down_capture": getattr(res, "down_capture", 0),
                    "treynor_ratio": getattr(res, "treynor_ratio", 0),
                    "relative_drawdown": getattr(res, "relative_drawdown", 0),
                    # Period
                    "monthly_win_rate": getattr(res.period, "monthly_win_rate", 0),
                    "best_month": getattr(res.period, "best_month", ("", 0.0)),
                    "worst_month": getattr(res.period, "worst_month", ("", 0.0)),
                    # Stats
                    "sharpe_ci_lower": getattr(res.stats, "sharpe_ci_lower", 0),
                    "sharpe_ci_upper": getattr(res.stats, "sharpe_ci_upper", 0),
                    "return_p_value": getattr(res.stats, "return_p_value", 0),
                }
            )
            print(
                f"Ret={res.total_return:>6.2%}  Ann={res.annual_return:>6.2%}  "
                f"Sharpe={res.sharpe_ratio:>5.2f}  Win={getattr(res, 'win_rate', 0):>5.2%}  "
                f"MDD={res.max_drawdown:>6.2%}  Calmar={getattr(res, 'calmar_ratio', 0):>5.2f}  "
                f"Trades={res.trades:>5d}  "
                f"Alpha={res.alpha:>+.4f}"
                + (
                    f"  p={getattr(res.stats, 'return_p_value', 0):.3f}"
                    if getattr(res.stats, "return_p_value", 0) > 0
                    and getattr(res.stats, "return_p_value", 0) < 1
                    else ""
                )
            )
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({**champ, "status": "error", "error": str(e)})

    print(f"{'─' * 65}\n")

    valid = [r for r in results if r.get("status") == "ok"]
    if valid:
        best = max(valid, key=lambda r: r["sharpe_ratio"])
        print(f"  Best Sharpe: {best['expression']}")
        print(
            f"     Return={best['total_return']:.2%}  Sharpe={best['sharpe_ratio']:.3f}  MaxDD={best['max_drawdown']:.2%}"
        )

    out_dir = (
        TEMP_CHAMPIONS_DIR.parent / "backtest" / "ga_champions" / champions_dir.name
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vectorbt_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "champions_dir": str(champions_dir),
                "start": args.start,
                "end": args.end,
                "n_syms": args.syms,
                "quantiles": args.quantiles,
                "direction": args.direction,
                "results": [
                    {k: v for k, v in r.items() if k != "status"} for r in results
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"\n  Saved → {out_path}")
    return 0


# ═══ Register ═══════════════════════════════════════════


def _cmd_strategy_a(args: argparse.Namespace) -> int:
    """Strategy A — S8_GrowthDefense: 增长+防御复合因子 — 每日选股/回测/评估

    2因子复合 (Rank-normalized):
      - yoy_eps_q (60%)              — 同比盈利增长
      - defense_profitability (40%)  — 防御质量

    Note: Previously S2_GrowthFlow / S12_StrategyA; unified as S8_GrowthDefense.
    """
    import logging
    import time
    import warnings
    from pathlib import Path as _Path

    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )
    from analysis_v2.evaluation.reporting.eight_dimensions import (
        add_eight_dim_composites,
    )
    from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
        KNOWN_BAD_DATES,
        _load_cached_factors,
        add_blocktrade_factors,
        add_defense_composite,
        add_defense_quality,
        add_dividend_factors,
        add_dragontiger_factors,
        add_fund_flow_factors,
        add_growth_composite,
        add_limitup_factors,
        add_liquidity_factors,
        add_macro_factors,
        add_sector_industry_factors,
        add_sector_rotation_factors,
        add_sentiment_composite,
        add_vpin_factors,
        build_dividend_ttm_panel,
        drop_bad_dates,
        make_factors,
    )
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data

    warnings.filterwarnings("ignore")
    logger = logging.getLogger(__name__)
    market_dir = "data_cache/market_data/daily"

    action = args.action or "picks"
    start_date = args.start or "2026-01-01"
    end_date = args.end or "2026-06-30"
    # For picks, use latest available date
    pick_date = args.date or end_date

    # Warmup for rolling computations
    warmup_start = "2025-09-01"

    print(f"[Strategy A] action={action} period={start_date}~{end_date}")

    # Step 1: Load raw data
    print("  Loading market data...", end=" ", flush=True)
    t0 = time.time()
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
        "data_cache", warmup_start, end_date
    )
    c, o, h, l, v, a_amt, rets, pe, mc = drop_bad_dates(
        KNOWN_BAD_DATES, c, o, h, l, v, a_amt, rets, pe, mc
    )
    print(f"{c.shape}, {time.time() - t0:.0f}s")

    # Step 2: Load valuation data
    base = _Path(market_dir) / "stock_valuation"
    vdirs = sorted(
        [
            d
            for d in base.glob("date=*")
            if warmup_start <= d.name.split("=")[1] <= end_date
        ]
    )
    val_dfs = []
    for vd in vdirs:
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fp = vd / fn
            if fp.exists():
                try:
                    df = pd.read_parquet(fp)
                    df["date"] = vd.name.split("=")[1]
                    val_dfs.append(df)
                    break
                except Exception:
                    continue
    val_all = pd.concat(val_dfs, ignore_index=True)
    val_all["symbol"] = val_all["symbol"].str.lower()

    def _vp(col):
        return (
            val_all.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            .sort_index()
            .astype(float)
            .pipe(lambda x: x.set_index(pd.to_datetime(x.index)))
        )

    pb = _vp("pb_ratio").reindex(index=rets.index, columns=rets.columns)
    ps = _vp("ps_ratio").reindex(index=rets.index, columns=rets.columns)
    pcf = _vp("pcf_ratio").reindex(index=rets.index, columns=rets.columns)
    dv_ratio = _vp("dv_ratio").reindex(index=rets.index, columns=rets.columns)
    dv_ttm = _vp("dv_ttm").reindex(index=rets.index, columns=rets.columns)
    turnover_ratio = _vp("turnover_ratio").reindex(
        index=rets.index, columns=rets.columns
    )

    # Dividend TTM reconstruction
    new_dv = build_dividend_ttm_panel(
        "data_cache", close=c, start_date=warmup_start, end_date=end_date
    )
    if new_dv is not None and not new_dv.empty:
        dv_ttm = new_dv.reindex(index=rets.index, columns=rets.columns)
        dv_ratio = dv_ttm
    for _var, _name in [
        (pb, "pb"),
        (ps, "ps"),
        (pcf, "pcf"),
        (dv_ratio, "dv_ratio"),
        (dv_ttm, "dv_ttm"),
        (turnover_ratio, "turnover_ratio"),
    ]:
        if isinstance(_var, pd.DataFrame) and not _var.empty:
            _var = _var.reindex(index=rets.index, columns=rets.columns).ffill()
            if _name == "pb":
                pb = _var
            elif _name == "ps":
                ps = _var
            elif _name == "pcf":
                pcf = _var
            elif _name == "dv_ratio":
                dv_ratio = _var
            elif _name == "dv_ttm":
                dv_ttm = _var
            elif _name == "turnover_ratio":
                turnover_ratio = _var

    # Step 3: Build factor panels
    print("  Building factor panels...", end=" ", flush=True)
    panels = make_factors(c, o, h, l, v, a_amt, pe, mc)
    panels = _load_cached_factors("data_cache", c, panels, warmup_start, end_date)
    panels = add_defense_quality(
        panels,
        c,
        o,
        h,
        l,
        v,
        a_amt,
        pe,
        mc,
        pb,
        ps,
        pcf,
        dv_ratio,
        dv_ttm,
        turnover_ratio,
        None,
        concurrent_rets,
    )
    panels = add_dividend_factors(panels, dv_ttm, dv_ratio, concurrent_rets)
    panels = add_defense_composite(panels)
    panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, concurrent_rets)
    panels = add_sentiment_composite(
        panels, c, o, h, l, v, a_amt, concurrent_rets, turnover_ratio, mc
    )
    panels = add_blocktrade_factors(panels, "data_cache", warmup_start, end_date, c, v)
    panels = add_dragontiger_factors(panels, "data_cache", warmup_start, end_date, c)
    panels = add_limitup_factors(
        panels, "data_cache", warmup_start, end_date, c, concurrent_rets
    )
    panels = add_liquidity_factors(
        panels, c, v, a_amt, concurrent_rets, turnover_ratio, None
    )
    panels = add_macro_factors(
        panels, "data_cache", warmup_start, end_date, concurrent_rets
    )
    panels = add_sector_rotation_factors(
        panels, "data_cache", warmup_start, end_date, concurrent_rets
    )
    panels = add_sector_industry_factors(
        panels, "data_cache", c, concurrent_rets, start_date
    )
    panels = add_fund_flow_factors(
        panels, "data_cache", warmup_start, end_date, concurrent_rets, v, c
    )
    panels = add_growth_composite(panels)
    panels = add_eight_dim_composites(panels)
    print(f"{len(panels)} panels, {time.time() - t0:.0f}s")

    # S8_GrowthDefense: yoy_eps_q (60%) + defense_profitability (40%)
    # Unified with scripts/strategy_a/{daily_picks,backtest,comprehensive_verify}.py
    # which use this as the default + recommended strategy (see 真实数据结论.md).
    # Previously this was S2_GrowthFlow; renamed to match the rest of the codebase.
    weight_map = {
        "yoy_eps_q": 0.60,
        "defense_profitability": 0.40,
    }
    missing = [n for n in weight_map if n not in panels]
    if missing:
        print(f"  ERROR: Missing factors: {missing}")
        return 1

    # Build composite score
    existing = {n: panels[n] for n in weight_map}
    ref = next(iter(existing.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weight_map.items():
        fp = existing[name]
        rk = fp.rank(axis=1, pct=True)
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w

    c_eval = c.loc[start_date:end_date]

    if action == "picks":
        # Find latest available date in composite
        pick_dates = [d for d in comp.index if d <= pd.Timestamp(pick_date)]
        if not pick_dates:
            print(f"  No data available for {pick_date}")
            return 1
        latest_date = pick_dates[-1]
        scores = comp.loc[latest_date].dropna().sort_values(ascending=False)
        top_k = min(args.top_k or 30, len(scores))
        picks = scores.head(top_k)

        print(f"\n{'=' * 70}")
        print(f"  Strategy A — Top {top_k} Picks ({latest_date.date()})")
        print(f"{'=' * 70}")
        print(f"  {'Rank':<6} {'Symbol':<12} {'Score':>8}")
        print(f"  {'-' * 26}")
        for i, (sym, score) in enumerate(picks.items(), 1):
            print(f"  {i:<6} {sym:<12} {score:>8.4f}")

        if args.json:
            import json

            buy_list = [
                {"rank": i + 1, "symbol": sym, "score": round(score, 4)}
                for i, (sym, score) in enumerate(picks.items())
            ]
            print(
                json.dumps(
                    {"date": str(latest_date.date()), "picks": buy_list}, indent=2
                )
            )

    elif action == "backtest":
        print(f"\n  Running backtest {start_date}~{end_date}...")
        cfg = FactorStrategyConfig(
            top_k=args.top_k or 30,
            rebalance=args.rebalance or "weekly",
            direction=args.direction or "long",
        )
        # CSI300 benchmark
        idx_dir = _Path(market_dir) / "index_daily"
        idx_dirs = sorted(
            [d for d in idx_dir.glob("date=*") if d.name.split("=")[1] >= "2020-01-01"]
        )
        idx_dfs = []
        for id_ in idx_dirs:
            try:
                df = pd.read_parquet(id_ / "data.parquet")
                df["date"] = id_.name.split("=")[1]
                idx_dfs.append(df)
            except Exception:
                continue
        benchmark = None
        if idx_dfs:
            idx_all = pd.concat(idx_dfs, ignore_index=True)
            csi = idx_all[idx_all["index_code"] == "000300.SH"].copy()
            if len(csi) > 0:
                csi = csi.drop_duplicates("date").set_index("date").sort_index()
                csi.index = pd.to_datetime(csi.index)
                csi_r = csi["close"].pct_change(fill_method=None).fillna(0)
                benchmark = csi_r.loc[start_date:end_date]

        result = run_factor_strategy_backtest(
            c_eval, comp.loc[start_date:end_date], config=cfg, benchmark=benchmark
        )
        r = result.result

        print(f"\n{'=' * 70}")
        print("  Strategy A Backtest Results")
        print(f"{'=' * 70}")
        print(f"  Total Return:  {r.total_return * 100:>+8.2f}%")
        print(f"  Ann Return:    {r.annual_return * 100:>+8.2f}%")
        print(f"  Volatility:    {r.volatility * 100:>8.2f}%")
        print(f"  Sharpe:        {r.sharpe_ratio:>8.2f}")
        print(f"  Max DD:        {r.max_drawdown * 100:>8.2f}%")
        print(f"  Calmar:        {r.calmar_ratio:>8.2f}")
        print(f"  Win Rate:      {r.win_rate * 100:>8.1f}%")
        if r.information_ratio is not None:
            print(f"  Info Ratio:    {r.information_ratio:>8.2f} (vs CSI300)")
        print(f"  Avg Names:     {result.diagnostics.get('avg_names', 'N/A'):>8}")
        print(f"  Cost bps/day:  {result.diagnostics.get('cost_bps_per_day', 0):>8.1f}")

    elif action == "evaluate":
        print(f"\n  Evaluating factor IC {start_date}~{end_date}...")
        from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval

        rets_eval = rets.loc[start_date:end_date]
        panels_eval = {
            k: v.loc[start_date:end_date]
            for k, v in panels.items()
            if isinstance(v, pd.DataFrame) and len(v.loc[start_date:end_date]) > 20
        }
        result = fast_ic_eval(panels_eval, rets_eval, min_dates=15, min_stocks=30)

        # Filter to strategy factors
        factor_names = list(weight_map.keys()) + [
            "dim_size",
            "dim_lowvol",
            "dim_momentum",
            "dim_sector",
        ]
        sub = result[result["factor"].isin(factor_names)].sort_values(
            "ic_ir", ascending=False
        )
        print(f"\n  {'Factor':<30} {'IC':>8} {'IR':>8} {'PosRate':>8}")
        print(f"  {'-' * 54}")
        for _, r in sub.iterrows():
            print(
                f"  {r['factor']:<30} {r['ic_mean']:>8.4f} {r['ic_ir']:>8.3f} {r['ic_pos_ratio']:>8.2%}"
            )

        if args.json:
            import json

            print(
                json.dumps(
                    sub[["factor", "ic_mean", "ic_ir", "ic_pos_ratio"]].to_dict(
                        orient="records"
                    ),
                    indent=2,
                )
            )

    return 0


# ═══ html-report: 交互式 HTML 因子报告 ═══════════════════


def _load_factor_price_from_files(
    factor_file: str,
    price_file: str | None,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """从外部文件加载因子数据和价格数据。

    文件格式支持 CSV 和 Parquet，兼容宽表（date x symbol）和长表（date + symbol + value/close）。
    价格文件可选。

    Returns:
        (factor_wide, close_wide, factor_name) 三元组
    """

    def _read_file(path: str) -> pd.DataFrame:
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        return pd.read_csv(path)

    def _pivot_long(
        df: pd.DataFrame, index_col: str, col_col: str, val_col: str
    ) -> pd.DataFrame:
        return df.pivot_table(
            index=index_col, columns=col_col, values=val_col, aggfunc="first"
        ).sort_index()

    # Load factor file
    raw = _read_file(factor_file)
    raw.columns = [c.lower() for c in raw.columns]

    # Detect format: wide or long
    if "date" in raw.columns and "symbol" in raw.columns:
        val_cols = [c for c in raw.columns if c not in ("date", "symbol")]
        if len(val_cols) == 0:
            raise ValueError(
                "Factor file must have at least one value column besides date/symbol"
            )
        val_col = val_cols[0]
        factor_name = val_col
        raw["date"] = pd.to_datetime(raw["date"])
        if start_date:
            raw = raw[raw["date"] >= start_date]
        if end_date:
            raw = raw[raw["date"] <= end_date]
        factor_wide = _pivot_long(raw, "date", "symbol", val_col)
    else:
        factor_wide = raw.set_index(raw.columns[0])
        factor_wide.index = pd.to_datetime(factor_wide.index)
        factor_name = Path(factor_file).stem
        if start_date:
            factor_wide = factor_wide.loc[factor_wide.index >= start_date]
        if end_date:
            factor_wide = factor_wide.loc[factor_wide.index <= end_date]
        factor_wide.columns = [c.lower() for c in factor_wide.columns]

    # Load price file (optional)
    close_wide = None
    if price_file:
        pr = _read_file(price_file)
        pr.columns = [c.lower() for c in pr.columns]
        if "date" in pr.columns and "symbol" in pr.columns:
            val_cols = [c for c in pr.columns if c not in ("date", "symbol")]
            close_col = "close" if "close" in val_cols else val_cols[0]
            pr["date"] = pd.to_datetime(pr["date"])
            if start_date:
                pr = pr[pr["date"] >= start_date]
            if end_date:
                pr = pr[pr["date"] <= end_date]
            close_wide = _pivot_long(pr, "date", "symbol", close_col)
        else:
            close_wide = pr.set_index(pr.columns[0])
            close_wide.index = pd.to_datetime(close_wide.index)
            if start_date:
                close_wide = close_wide.loc[close_wide.index >= start_date]
            if end_date:
                close_wide = close_wide.loc[close_wide.index <= end_date]
            close_wide.columns = [c.lower() for c in close_wide.columns]

    factor_wide.columns = sorted(factor_wide.columns)
    if close_wide is not None:
        close_wide.columns = sorted(close_wide.columns)
    return factor_wide, close_wide, factor_name


def _cmd_html_report(args: argparse.Namespace) -> int:
    """生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式。

    文件模式: --factor-file my_factor.csv [--price-file close.csv]
    缓存模式: --factor log_return_1 [--start 2020-01-01 --end 2025-01-01 --syms 300]
    """
    import duckdb

    from analysis_v2.evaluation.reporting.factor_report import FactorReport

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    factor_name = args.factor
    start_date = args.start
    end_date = args.end
    syms_limit = getattr(args, "syms", 300)
    with_backtest = not getattr(args, "no_backtest", False)

    # ── Path A: Load factor from external file ──
    if args.factor_file:
        print(f"Loading factor from file: {args.factor_file}")
        try:
            factor_wide, close_wide, factor_name = _load_factor_price_from_files(
                args.factor_file,
                args.price_file,
                start_date,
                end_date,
            )
        except Exception as e:
            print(f"Error loading factor file: {e}")
            return 1
        # Auto-disable backtest when no price data is available
        if close_wide is None and with_backtest:
            print("  [No price data — backtest disabled]")
            with_backtest = False
        print(
            f"  Factor panel: {factor_wide.shape[0]} dates x {factor_wide.shape[1]} symbols"
        )
        if close_wide is not None:
            print(
                f"  Price panel: {close_wide.shape[0]} dates x {close_wide.shape[1]} symbols"
            )
            common_dates = factor_wide.index.intersection(close_wide.index)
            common_syms = factor_wide.columns.intersection(close_wide.columns)
            factor_wide = factor_wide.loc[common_dates, common_syms]
            close_wide = close_wide.loc[common_dates, common_syms]
            print(f"  Aligned: {len(common_dates)} dates, {len(common_syms)} symbols")
        print("Running evaluation...")
        report = FactorReport(
            factor_data=factor_wide,
            price_data=close_wide,
            factor_name=factor_name,
        )
        try:
            result = report.run(
                run_backtest=with_backtest, skip_validation=close_wide is None
            )
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return 1
        # Print summary
        if result.score:
            print(
                f"  Score: {result.score.total_score:.1f}  Grade: {result.score.grade}"
            )
        if result.quality_gate and result.quality_gate.ic_analysis:
            ic = result.quality_gate.ic_analysis
            print(
                f"  IC: mu={ic.ic_mean:.4f}  IR={ic.ic_ir:.3f}  Pos%={ic.ic_positive_ratio:.1%}"
            )
        if result.backtest:
            bt = result.backtest
            print(
                f"  Sharpe: {bt.sharpe_ratio:.2f}  Return: {bt.total_return:.2%}  MDD: {bt.max_drawdown:.1%}"
            )
        # Generate HTML
        output = getattr(args, "output", None)
        if not output:
            output = str(
                PROJECT_ROOT
                / "data_cache"
                / "temp"
                / "reports"
                / f"{factor_name}_report.html"
            )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        report.to_html(output)
        print(f"HTML report saved: {output}")
        return 0

    # ── Path B: Load factor from cache ──
    if not factor_name:
        print("Error: Must provide --factor (cache mode) or --factor-file (file mode)")
        return 1

    print(f"Looking for factor '{factor_name}' in cache...")
    yr_dirs = sorted(
        d
        for d in FACTOR_CACHE.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 4
    )
    if not yr_dirs:
        print("Error: No factor cache found")
        return 1

    # Scan all daily parquet files to find a column matching factor_name
    from collections import OrderedDict

    found = OrderedDict()
    max_yr_dirs = min(len(yr_dirs), 20)  # Limit to last 20 years
    for ydir in yr_dirs[-max_yr_dirs:]:
        date_dirs = sorted(dd for dd in ydir.iterdir() if dd.is_dir())
        for ddir in date_dirs[-120:]:  # Last ~4 months per year
            # Search across all factors_*.parquet files (not just data.parquet)
            for f in sorted(ddir.iterdir()):
                if f.suffix != ".parquet":
                    continue
                try:
                    cols = duckdb.sql(
                        f"SELECT column_name FROM (DESCRIBE '{f}') WHERE column_name = '{factor_name}'"
                    ).fetchall()
                    if len(cols) > 0:
                        df_day = pd.read_parquet(f, columns=["symbol", factor_name])
                        day_str = ddir.name
                        found[day_str] = df_day.set_index("symbol")[factor_name]
                        break  # Found for this date, move to next date
                except Exception:
                    continue

    if not found:
        print(f"Error: factor '{factor_name}' not found in cache")
        return 1

    print(f"  Found {len(found)} dates with factor '{factor_name}'")
    # Deduplicate symbols within each date (parquet may have mixed .SZ/.sz entries)
    found_dedup = {k: v[~v.index.duplicated(keep='last')] for k, v in found.items()}
    factor_wide = pd.DataFrame(found_dedup).T
    factor_wide.index = pd.to_datetime(factor_wide.index)
    factor_wide = factor_wide.sort_index()

    # Normalize symbol case to lowercase for alignment with market data
    # (cache factors may use uppercase .SZ while market data uses lowercase .sz)
    factor_wide.columns = [str(c).lower() for c in factor_wide.columns]

    # Deduplicate columns: different date-partitioned parquets may store the
    # same symbol in different cases (e.g. "000537.SZ" vs "000537.sz"), which
    # creates duplicate labels after the .lower() normalization above.
    factor_wide = factor_wide.T.groupby(level=0).first().T

    # Filter date range
    if start_date:
        factor_wide = factor_wide.loc[factor_wide.index >= start_date]
    if end_date:
        factor_wide = factor_wide.loc[factor_wide.index <= end_date]
    print(
        f"  Factor panel: {factor_wide.shape[0]} dates x {factor_wide.shape[1]} symbols"
    )

    # Guard: empty after date filtering
    if factor_wide.shape[0] == 0:
        available_dates = sorted(found.keys())
        if available_dates:
            msg = (
                f"Factor '{factor_name}' has no data between {start_date} and {end_date}. "
                f"Available dates: {available_dates[0]} to {available_dates[-1]} "
                f"({len(available_dates)} dates total)."
            )
        else:
            msg = f"Factor '{factor_name}' has no data in cache."
        print(f"Error: {msg}")
        return 1

    # Subsample symbols
    if factor_wide.shape[1] > syms_limit:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=syms_limit, replace=False)
        factor_wide = factor_wide[keep]

    # Load price data from cache
    print("  Loading price data...")
    close_wide = None
    try:
        date_range = pd.date_range(factor_wide.index[0], factor_wide.index[-1], freq="B")
        date_strs = [d.strftime("%Y-%m-%d") for d in date_range]
        close_df = _load_close_from_market_data(date_strs)
        # Normalize symbol case to lowercase to match factor_wide columns
        # (market data .parquet may have mixed case: .sz vs .SZ)
        if not close_df.empty:
            close_df.columns = [str(c).lower() for c in close_df.columns]
            close_df = close_df.T.groupby(level=0).first().T  # dedup after lowercase
        if not close_df.empty:
            common_syms = factor_wide.columns.intersection(close_df.columns)
            close_wide = close_df[common_syms]
            print(f"  Price panel: {close_wide.shape[0]} dates x {close_wide.shape[1]} symbols")
            # Align
            common_dates = factor_wide.index.intersection(close_wide.index)
            common_syms = factor_wide.columns.intersection(close_wide.columns)
            factor_wide = factor_wide.loc[common_dates, common_syms]
            close_wide = close_wide.loc[common_dates, common_syms]
            print(f"  Aligned: {len(common_dates)} dates, {len(common_syms)} symbols")
        else:
            print("  Price data not available for the date range")
            close_wide = None
    except Exception as e:
        print(f"  Warning: price data unavailable ({e}), backtest will be disabled")
        with_backtest = False

    # Auto-disable backtest when no price data
    if close_wide is None and with_backtest:
        print("  [No price data — backtest disabled]")
        with_backtest = False

    print("Running evaluation...")
    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor_name,
    )
    try:
        result = report.run(
            run_backtest=with_backtest, skip_validation=close_wide is None
        )
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return 1

    # Print summary
    if result.score:
        print(f"  Score: {result.score.total_score:.1f}  Grade: {result.score.grade}")
    if result.quality_gate and result.quality_gate.ic_analysis:
        ic = result.quality_gate.ic_analysis
        print(
            f"  IC: mu={ic.ic_mean:.4f}  IR={ic.ic_ir:.3f}  Pos%={ic.ic_positive_ratio:.1%}"
        )
    if result.backtest:
        bt = result.backtest
        print(
            f"  Sharpe: {bt.sharpe_ratio:.2f}  Return: {bt.total_return:.2%}  MDD: {bt.max_drawdown:.1%}"
        )

    # Generate HTML
    output = getattr(args, "output", None)
    if not output:
        output = str(
            PROJECT_ROOT
            / "data_cache"
            / "temp"
            / "reports"
            / f"{factor_name}_report.html"
        )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    report.to_html(output)
    print(f"HTML report saved: {output}")
    return 0


# ═══ Factor Pipeline (生成 → 评测 → 合成 一条链) ════════════════


def _cmd_factor_pipeline(args: argparse.Namespace) -> int:
    """Run the full factor gauntlet: IC screen → yearly split → WFO →
    long-short backtest → redundancy → portfolio comparison."""
    from analysis_v2.api import factor_pipeline

    thresholds = None
    if getattr(args, "thresholds", None):
        thresholds = json.loads(args.thresholds)

    baseline = None if args.no_baseline else args.baseline
    result = factor_pipeline(
        factor=args.factor,
        start=args.start,
        end=args.end,
        formula=getattr(args, "formula", None),
        baseline=baseline,
        thresholds=thresholds,
        save_report=not args.no_save,
    )

    if args.json:
        printable = {k: v for k, v in result.items() if k != "markdown"}
        print(json.dumps(printable, ensure_ascii=False, indent=2, default=str))
    else:
        print(result["markdown"])
        if result.get("report_path"):
            print(f"\n报告已保存: {result['report_path']}")
    return 0
