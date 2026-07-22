"""Research domain — ML training, weekly pipeline, dedup, reporting."""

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
)
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.factors.expression import evaluate_panel_expression as eval_on_panel
from analysis_v2.evaluation.statistics import compute_rank_ic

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
        from analysis_v2.evaluation.reporting.weekly_pipeline import run_weekly_pipeline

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


# ═══ Champion Sync (ingest external champion JSON, e.g. from qsearch) ═══


def _cmd_champions_sync(args: argparse.Namespace) -> int:
    """手动同步 ChampionRegistry → FactorRegistry

    当 champion_registry.json 被外部修改或新注册后, 用此命令同步。
    """
    from analysis_v2.factors import FactorRegistry

    path = args.file
    if not path:
        from analysis_v2.core.config import CHAMPIONS_REGISTRY_PATH

        path = str(CHAMPIONS_REGISTRY_PATH)

    from analysis_v2.factors import sync_champions_to_factors

    synced = sync_champions_to_factors(path)

    champs = FactorRegistry.list_factors(category="champion")
    print(f"\nSync from: {path}")
    print(f"Registered: {synced} champion factors")
    print(f"Total in FactorRegistry: {len(champs)}")
    if args.json:
        print(json.dumps([{"name": n} for n in champs], indent=2, ensure_ascii=False))
    return 0


def _load_close_from_market_data(dates: list[str]) -> pd.DataFrame:
    """Load close prices via FactorCache for given dates.

    Returns DataFrame with date as index and symbol as columns.
    """
    if not dates:
        return pd.DataFrame()
    start, end = min(dates), max(dates)
    try:
        ohlcv = FactorCache().load_market_panel(start, end, columns=["close"])
        close_df = ohlcv.get("close")
        if close_df is None or close_df.empty:
            return pd.DataFrame()
        date_idx = pd.to_datetime(dates)
        close_df = close_df[close_df.index.isin(date_idx)]
        close_df.columns = [str(c).lower() for c in close_df.columns]
        return close_df.astype(float)
    except Exception as e:
        logger.warning("FactorCache market panel load failed: %s", e)
        return pd.DataFrame()


def _dedup_specified_factors(args: argparse.Namespace) -> dict:
    """Load specified factors from cache, compute IC series, dedup by correlation.

    Operates on user-provided factor names from --factors. Loads factor
    panels via DataLoader, computes daily rank IC for each factor, then
    runs dedup_by_correlation.
    """
    from datetime import datetime

    from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery
    from analysis_v2.evaluation.pipeline.loader import DataLoader
    from analysis_v2.core.panel import build_returns_panel
    from analysis_v2.evaluation.statistics import dedup_by_correlation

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

    Requires --factors: dedup specified factors by IC correlation.
    """
    factors = getattr(args, "factors", None)
    if not factors:
        print("Error: --factors is required (comma-separated factor names).")
        return 1

    result = _dedup_specified_factors(args)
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
    # 走 FactorCache.get（替代手写 glob + read_parquet 遍历因子文件）
    try:
        available = FactorCache().availability([factor_name], start, end)
        if not available.get(factor_name, False):
            return ic_data, ic_series, group_returns
        factor_wide = FactorCache().get(factor_name, start, end)
        if factor_wide is None or factor_wide.empty:
            factor_wide = None
    except Exception:
        factor_wide = None

    if factor_wide is None or factor_wide.empty:
        return ic_data, ic_series, group_returns

    factor_wide = factor_wide.sort_index()

    # 2. Load close prices from market data (Hive-partitioned parquet)
    market_dir = _PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
    if not market_dir.exists():
        return ic_data, ic_series, group_returns

    symbols = list(factor_wide.columns)
    start_full = (factor_wide.index[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end_full = (factor_wide.index[-1] + pd.Timedelta(days=10)).strftime("%Y-%m-%d")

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
    close_wide = price_df.pivot_table(index="date", columns="symbol", values="close")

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
    ic_data["ic_ir"] = (
        float(ic_df["ic"].mean() / ic_df["ic"].std()) if ic_df["ic"].std() > 0 else 0.0
    )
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
                q = pd.qcut(
                    fv_v.rank(method="first"), 10, labels=False, duplicates="drop"
                )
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
            ic_data["spread_t_stat"] = (
                float(spread_s.mean() / spread_s.std()) if spread_s.std() > 0 else 0.0
            )
        group_returns = [
            float(gr_df[gr_df.group == g]["ret"].mean()) for g in range(10)
        ]
        group_returns = [0 if pd.isna(x) else x for x in group_returns]

    return ic_data, ic_series, group_returns


def _cmd_report_tear_sheet(args: argparse.Namespace) -> int:
    from analysis_v2.visualization import FactorTearSheet

    ic_data = {}
    group_returns = []
    ic_series = pd.Series(dtype=float)
    found_in_cache = False

    ev_dir = TEMP_FACTOR_POOL_SCAN_DIR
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
        print(
            f"[Tear Sheet] Factor '{args.factor}' not found in cache, computing on-the-fly..."
        )
        ic_data, ic_series, group_returns = _compute_ic_on_the_fly(
            args.factor,
            args.start,
            args.end,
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
            cache_dir = TEMP_REPORTS_DIR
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
            cache_dir = TEMP_REPORTS_DIR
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
        from analysis_v2.ml.platform.ml.train_lightgbm import (
            OUT_DIR,
            train_lightgbm_model,
        )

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
            # allowlisted: 单文件产物读取（ML 训练刚写出的 pred_panel）
            pred_panel = pd.read_parquet(pred_path)
            print(
                f"\n[9] Running backtest on ML predictions ({len(pred_panel)} dates)..."
            )

            cache = FactorCache()
            ohlcv = cache.load_market_panel(
                str(pred_panel.index.min())[:10],
                str(pred_panel.index.max())[:10],
            )
            close = ohlcv.get("close", ohlcv.get("adjclose", ohlcv.get("open")))
            common_syms = pred_panel.columns.intersection(close.columns)
            if len(common_syms) < 10:
                print(
                    f"Warning: only {len(common_syms)} common symbols, backtest may be unreliable"
                )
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
                    # allowlisted: 估值快照直读（meta 分区无 FactorCache.list；按日期抓取数据）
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
                # allowlisted: 指数行情读取（FactorCache 未覆盖指数，CSI300 基准专用）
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
            # allowlisted: CLI 用户传入的因子文件读取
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
                / f"{factor_name.lower()}_report.html"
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
    # 走 FactorCache.get（替代手写扫描 factors_*.parquet 文件）
    try:
        panel = FactorCache().get(factor_name, start_date, end_date)
        if panel is not None and not panel.empty:
            for dt, row in panel.iterrows():
                day_str = (
                    dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)
                )
                found[day_str] = row.dropna()
    except Exception:
        pass

    if not found:
        print(f"Error: factor '{factor_name}' not found in cache")
        return 1

    print(f"  Found {len(found)} dates with factor '{factor_name}'")
    # Deduplicate symbols within each date (parquet may have mixed .SZ/.sz entries)
    found_dedup = {k: v[~v.index.duplicated(keep="last")] for k, v in found.items()}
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
        date_range = pd.date_range(
            factor_wide.index[0], factor_wide.index[-1], freq="B"
        )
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
            print(
                f"  Price panel: {close_wide.shape[0]} dates x {close_wide.shape[1]} symbols"
            )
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
            / f"{factor_name.lower()}_report.html"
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
