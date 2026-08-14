"""Backtest domain — backtesting, portfolio optimization, risk analysis, strategy management."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from analysis_v2.core.cli_utils import _print_table
from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.core.run_context import get_run_context, has_run_context

logger = logging.getLogger(__name__)

# ── Symbol loading helpers ────────────────────────────────────────────────────


# Index codes: 000xxx.SH (CSI series) or 399xxx.SZ (SZSE indices)
_INDEX_CODE_RE = re.compile(r"^(000\d{3}\.SH|399\d{3}\.SZ)$")


def _ohlcv_is_unusable(ohlcv, syms, start_dt: str, end_dt: str) -> bool:
    """价格面板为空时打印可操作的报错，返回 True 让调用方退出。

    2026-08-14 加。此前五个回测模式都是"拿不到价格也照跑"，产出
    `trades: 0`、全部指标 0.00%、退出码 0 的 summary.json——跟"跑完了，
    收益恰好为零"完全无法区分，是本仓库反复出现的静默成功。

    实测根因：`get_factors` 之前 `get_stock_daily` 返回 261 行，之后返回
    0 行。`SessionDataSource` 的日线缓存里存着一张 0 行空表，而
    `get_stock_daily` 命中空表就直接返回、不重新加载
    （`session_cache.py` 的 `if cached.empty: return cached` 分支——
    未命中会 `_reload_daily_for_symbol` 自愈，命中空表反而不会）。
    因子仍算得出来是因为它走另一条读取路径，于是形成"因子有值、价格全空"，
    回测无量可交易。缓存本身的修复是独立议题，这里先保证不静默。
    """
    if ohlcv is not None and not ohlcv.empty:
        return False
    print(
        f"Error: {len(syms)} 个标的一个都没取到收盘价（{start_dt} ~ {end_dt}），"
        "无法回测。\n"
        "  这不是「收益为零」，是根本没有价格数据。常见原因：\n"
        "  1) 本地没有这批标的在该区间的 stock_daily —— 先跑 "
        "`analysis-v2 data sync --tables stock_daily --symbols ... "
        "--start ... --end ...`\n"
        "  2) SessionDataSource 日线缓存里存了空表（已知问题，见 "
        "docs/reference/data_sync_runbook.md §10）"
    )
    return True


def _get_pool_names() -> frozenset[str]:
    """Lazily load known stock pool names (cached after first call)."""
    try:
        from analysis_v2.core.symbols import get_known_pools

        return frozenset(get_known_pools())
    except ImportError:
        return frozenset()


def _load_symbols_from_source(
    source: str | None,
    project_root: Path,
    date: str | None = None,
) -> list[str] | None:
    """Resolve a --pool / --symbols argument into a list of stock symbols.

    Resolution order:
      1. ``source is None``               → ``all_symbols.txt`` (default universe)
      2. ``source matches index pattern`` → ``get_index_components(index_code, date)``
         (matches: ``000xxx.SH`` or ``399xxx.SZ``)
      3. ``source is an existing file``   → one symbol per line, stripped
      4. ``source is a comma-list``       → split by comma
      5. Otherwise                       → treat as bare single stock symbol

    Returns None only when no symbols could be resolved at all.
    """
    from analysis_v2.core.field_mapping import normalize_symbol

    symbols: list[str] | None = None
    reason = ""

    # None → default all_symbols.txt
    if source is None:
        path = project_root / "analysis_v2" / "core" / "all_symbols.txt"
        if not path.exists():
            path = project_root / "core" / "all_symbols.txt"
        if path.exists():
            symbols = [
                normalize_symbol(line.strip())
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"all_symbols.txt ({len(symbols)} symbols)"
        else:
            print(f"Warning: all_symbols.txt not found at {path}")
            return None

    # Named pool (e.g. HS300, ZZ500, A, small_25) — resolved dynamically
    elif source.upper() in _get_pool_names():
        from analysis_v2.core.stock_pools import get_stock_pool

        symbols = [
            normalize_symbol(s) for s in get_stock_pool(source.upper(), date=date)
        ]
        reason = f"stock pool {source.upper()} ({len(symbols)} symbols)"

    # Index code (e.g. 000300.SH, 000905.SH) — try to fetch constituents
    elif _INDEX_CODE_RE.match(source):
        try:
            from analysis_v2.core.data_context import DataSourceContext

            raw = DataSourceContext.get_data_source().get_index_components(source, date or "")  # type: ignore[name-defined]
            if raw:
                symbols = [normalize_symbol(sym) for sym in raw]
                reason = f"index {source} constituents ({len(symbols)} symbols)"
            else:
                symbols = [normalize_symbol(source)]
                reason = f"single symbol ({source})"
        except (ImportError, LookupError, OSError) as exc:
            print(f"Warning: get_index_components('{source}') failed: {exc}")
            symbols = [normalize_symbol(source)]
            reason = f"single symbol ({source})"

    # Comma-separated list
    elif "," in source:
        symbols = [normalize_symbol(s.strip()) for s in source.split(",") if s.strip()]
        reason = f"--symbols comma-list ({len(symbols)} symbols)"

    # File path
    else:
        p = Path(source)
        if p.exists() and p.is_file():
            symbols = [
                normalize_symbol(line.strip())
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            reason = f"{p} ({len(symbols)} symbols)"
        else:
            # Bare single stock symbol
            symbols = [normalize_symbol(source)]
            reason = f"single symbol ({source})"

    if symbols:
        print(f"Universe: {reason}")
    return symbols


# ═══ Backtest ═══════════════════════════════════════════════


def _run_backtest_single_impl(
    factor: str,
    symbols: str | None = None,
    pool: str | None = None,
    start: str | None = None,
    end: str | None = None,
    benchmark: str = "000300.SH",
    n_quantiles: int = 5,
    direction: str = "long",
    commission: float = 0.0003,
    capital: float = 1_000_000,
    output_dir: str | None = None,
    json_output: bool = False,
) -> int:
    """Run single-factor backtest (extracted for --background support)."""
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.core.data_context import DataSourceContext
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    proj_root = Path(__file__).parent.parent.parent
    run_id = f"bt_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    if output_dir:
        out_dir = Path(output_dir)
        if not out_dir.is_absolute():
            out_dir = proj_root / out_dir
        out_dir = out_dir / run_id
    elif has_run_context():
        ctx = get_run_context()
        out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id
    else:
        out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # File logging already set up by cli.py via RunContext; re-call only
    # if running standalone (no RunContext) — harmless idempotent call.
    if not has_run_context():
        setup_logging(level="INFO")

    logger.info(
        "backtest run start | factor=%s symbols=%s pool=%s start=%s end=%s "
        "benchmark=%s n_quantiles=%d direction=%s commission=%.4f capital=%.0f",
        factor,
        symbols,
        pool,
        start,
        end,
        benchmark,
        n_quantiles,
        direction,
        commission,
        capital,
    )
    logger.info("output dir: %s", out_dir)

    # ── Validate required args ──
    if not factor:
        logger.error("--factor is required for backtest run")
        print("Error: --factor required (factor name, e.g. volatility_20)")
        return 2

    try:
        api = FactorAPI()

        end_dt = end or datetime.now().strftime("%Y-%m-%d")
        if not symbols and not pool:
            syms = _load_symbols_from_source(None, proj_root)
        elif symbols and not pool:
            syms = _load_symbols_from_source(symbols, proj_root)
        else:
            syms = _load_symbols_from_source(pool, proj_root, date=end_dt)

        if not syms:
            logger.warning("No symbols resolved from source")
            print("Error: no symbols in universe (check --pool / --symbols)")
            return 1

        logger.info("symbols resolved: %d symbols", len(syms))

        today = datetime.now()
        start_dt = start or (today - timedelta(days=90)).strftime("%Y-%m-%d")
        end_dt = end or today.strftime("%Y-%m-%d")
        t0 = time.time()
        factor_data = api.get_factors(
            securities=syms, factors=[factor], start_date=start_dt, end_date=end_dt
        ).data[factor]
        logger.info(
            "factor data loaded | shape=%s date_range=[%s, %s] elapsed=%.1fs",
            factor_data.shape,
            str(factor_data.index[0])[:10] if len(factor_data) > 0 else "N/A",
            str(factor_data.index[-1])[:10] if len(factor_data) > 0 else "N/A",
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms:
            df = DataSourceContext.get_data_source().get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        if _ohlcv_is_unusable(ohlcv, syms, start_dt, end_dt):
            return 1
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        bench = None
        if benchmark and benchmark.lower() != "none":
            t0 = time.time()
            bm = DataSourceContext.get_data_source().get_index_daily(benchmark, start_dt, end_dt)
            if bm is not None and not bm.empty and "close" in bm.columns:
                bench = bm["close"].pct_change().dropna()
                logger.info(
                    "benchmark loaded | %s len=%d elapsed=%.1fs",
                    benchmark,
                    len(bench),
                    time.time() - t0,
                )

        t0 = time.time()
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor_data,
            factor_name=factor,
            initial_capital=capital,
            commission=commission,
            n_quantiles=n_quantiles,
            direction=direction,
            benchmark=bench,
        )
        logger.info(
            "backtest completed | return=%.4f sharpe=%.4f dd=%.4f elapsed=%.1fs",
            result.total_return,
            result.sharpe_ratio,
            result.max_drawdown,
            time.time() - t0,
        )

        t0 = time.time()
        equity = pd.Series(result.equity_curve)
        rets = (
            equity.pct_change().dropna() if len(equity) > 1 else pd.Series(dtype=float)
        )

        # Layer 2: drawdown / volatility / ulcer
        from analysis_v2.backtesting.risk_drawdown import (
            calculate_ulcer_index,
            compute_max_drawdown,
        )
        from analysis_v2.backtesting.risk_volatility import (
            calculate_downside_deviation,
        )

        if len(equity) > 1:
            dd_result = compute_max_drawdown(equity)
            result.drawdown_start_date = str(dd_result.start_date)
            result.drawdown_end_date = str(dd_result.end_date)
            result.recovery_days = dd_result.recovery_days
            result.ulcer_index = calculate_ulcer_index(equity)
            result.downside_deviation = calculate_downside_deviation(rets)

        # ── output 目录结构 ──────────────────────────────
        out_dir = Path(out_dir)
        data_dir = out_dir / "data"
        analysis_dir = out_dir / "analysis"
        data_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        result.backtest_id = run_id

        # 1. 完整结果
        result.save(str(out_dir / "result.json"))
        (out_dir / "config.json").write_text(
            json.dumps(result.run_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 2. 数据文件
        if len(equity) > 1:
            equity.to_frame("equity").to_csv(str(data_dir / "equity_curve.csv"))
            rets.to_frame("return").to_csv(str(data_dir / "daily_returns.csv"))

        if result.daily_returns:
            pd.Series(result.daily_returns).to_frame("daily_return").to_csv(
                str(data_dir / "daily_pnl.csv"), index=False
            )

        if result.equity_dates and len(equity) > 1:
            pd.DataFrame({"date": result.equity_dates, "equity": equity.values}).to_csv(
                str(data_dir / "equity_with_dates.csv"), index=False
            )

        monthly = result.period.monthly_returns
        if monthly:
            pd.Series(monthly).to_frame("return").to_csv(
                str(data_dir / "monthly_returns.csv")
            )

        ta = result.trade.trade_analysis
        if ta and ta.get("round_trips"):
            pd.DataFrame(ta["round_trips"]).to_csv(
                str(data_dir / "trades.csv"), index=False
            )

        # 3. 分析文件
        sizing_lines: list[str] = []
        trade = result.trade.trade_analysis
        payoff = trade.get("payoff_ratio", 0.0) if trade else 0.0
        if result.win_rate > 0 and payoff > 0:
            from analysis_v2.backtesting import kelly_criterion

            kelly = kelly_criterion(win_rate=result.win_rate, win_loss_ratio=payoff)
            half = kelly_criterion(
                win_rate=result.win_rate, win_loss_ratio=payoff, fraction=0.5
            )
            quarter = kelly_criterion(
                win_rate=result.win_rate, win_loss_ratio=payoff, fraction=0.25
            )
            sizing_lines.extend(
                [
                    f"win_rate: {result.win_rate:.4f}",
                    f"payoff_ratio: {payoff:.4f}",
                    f"kelly_full: {kelly:.4f}",
                    f"kelly_half: {half:.4f}",
                    f"kelly_quarter: {quarter:.4f}",
                ]
            )
        if len(rets) > 20:
            vol = float(rets.std())
            target_pos = 0.15 / vol if vol > 0 else 0
            sizing_lines.append(f"target_vol_position(15%): {target_pos:.4f}")
            sizing_lines.append(f"daily_volatility: {vol:.6f}")
        if sizing_lines:
            (analysis_dir / "risk_sizing.txt").write_text(
                "\n".join(sizing_lines), encoding="utf-8"
            )

        if len(result.equity_curve) > 1:
            from analysis_v2.backtesting import calculate_concentration

            conc = calculate_concentration({"portfolio": 1.0})
            conc["total_return"] = result.total_return
            conc["annual_return"] = result.annual_return
            conc["sharpe_ratio"] = result.sharpe_ratio
            conc["max_drawdown"] = result.max_drawdown
            conc["volatility"] = result.volatility
            conc["win_rate"] = result.win_rate
            conc["calmar_ratio"] = result.calmar_ratio
            conc["trades"] = result.trades
            conc["ulcer_index"] = result.ulcer_index
            (analysis_dir / "summary.csv").write_text(
                "\n".join(f"{k},{v}" for k, v in conc.items()), encoding="utf-8"
            )

        if result.benchmark_returns:
            bm = pd.Series(result.benchmark_returns)
            bm.to_frame("benchmark_return").to_csv(
                str(data_dir / "benchmark_returns.csv")
            )

        # 4. summary.json — 核心指标快照
        summary = {
            "task_id": run_id,
            "factor": factor,
            "total_return": result.total_return,
            "annual_return": result.annual_return,
            "sharpe_ratio": result.sharpe_ratio,
            "max_drawdown": result.max_drawdown,
            "volatility": result.volatility,
            "win_rate": result.win_rate,
            "calmar_ratio": result.calmar_ratio,
            "trades": result.trades,
            "ulcer_index": result.ulcer_index,
            "downside_deviation": result.downside_deviation,
            "alpha": result.alpha,
            "beta": result.beta,
            "information_ratio": result.information_ratio,
            "tracking_error": result.tracking_error,
            "kelly_full": kelly if result.win_rate > 0 and payoff > 0 else 0,
            "kelly_half": half if result.win_rate > 0 and payoff > 0 else 0,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 5. Markdown 报告
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        report = MarkdownReportGenerator(result)
        report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
        if result.trade.trade_analysis:
            report.add_trade_analysis()
        report.save(str(out_dir / "report.md"))
        logger.info("results saved to %s/ | elapsed=%.1fs", out_dir, time.time() - t0)

        # 6. 图表生成
        from analysis_v2.backtesting.chart_utils import generate_single_charts

        chart_paths = generate_single_charts(result, factor, out_dir)
        if chart_paths:
            report.add_charts_section(
                [str(p.relative_to(out_dir)) for p in chart_paths]
            )
            report.save(str(out_dir / "report.md"))

        if has_run_context():
            get_run_context().write_manifest(
                TEMP_BACKTEST_DIR,
                exit_code=0,
                elapsed=time.time() - t_start,
                extras={
                    "args": {
                        "factor": factor,
                        "symbols": symbols,
                        "pool": pool,
                        "start": start,
                        "end": end,
                        "n_quantiles": n_quantiles,
                        "direction": direction,
                        "benchmark": benchmark,
                    },
                    "strategy": factor,
                    "n_symbols": len(symbols) if symbols else 0,
                },
            )

        logger.info("total elapsed: %.1fs", time.time() - t_start)
        if json_output:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            lines = [
                f"\n=== {factor} ===",
                f"  Return: {result.total_return:.2%}  Sharpe: {result.sharpe_ratio:.3f}  "
                f"DD: {result.max_drawdown:.2%}",
            ]
            if result.ulcer_index:
                lines.append(
                    f"  Drawdown: {result.max_drawdown:.2%} | "
                    f"Start: {result.drawdown_start_date} | "
                    f"End: {result.drawdown_end_date}"
                    f" | Recovery: {result.recovery_days}d"
                )
                lines.append(f"  Ulcer Index: {result.ulcer_index:.4f}")
            lines.append(
                f"  Volatility: {result.volatility:.2%}  "
                f"Downside: {result.downside_deviation:.2%}"
            )
            if result.benchmark_returns:
                lines.append(
                    f"  Alpha: {result.alpha:.4f}  Beta: {result.beta:.3f}  IR:"
                    f" {result.information_ratio:.3f}  TE: {result.tracking_error:.2%}"
                )
            lines.append(f"  Output: {out_dir}/")
            print("\n".join(lines))
        if not json_output:
            print(f"\n[{run_id}] 结果已保存到 {out_dir}/")
            print("  summary.json      核心指标")
            print("  result.json       完整结果")
            print("  report.md         详细报告（含图）")
            print("  data/             时序数据 (equity/returns/trades)")
            print("  analysis/         分析结果 (sizing/summary)")
            print(f"  charts/           图表 ({len(chart_paths)}张)")
        return 0
    except Exception as e:
        logger.error("Backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_single(args: argparse.Namespace) -> int:
    from analysis_v2.core.field_mapping import normalize_symbol

    _bench = (
        normalize_symbol(args.benchmark)
        if args.benchmark and args.benchmark.lower() != "none"
        else args.benchmark
    )
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "factor": args.factor,
            "symbols": args.symbols,
            "pool": args.pool,
            "start": args.start,
            "end": args.end,
            "benchmark": _bench,
            "n_quantiles": args.n_quantiles,
            "direction": args.direction,
            "commission": args.commission,
            "capital": args.capital,
            "output_dir": args.output_dir,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"backtest:{args.factor}",
            fn=_run_backtest_single_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_single_impl(
        factor=args.factor,
        symbols=args.symbols,
        pool=args.pool,
        start=args.start,
        end=args.end,
        benchmark=_bench,
        n_quantiles=args.n_quantiles,
        direction=args.direction,
        commission=args.commission,
        capital=args.capital,
        output_dir=args.output_dir,
        json_output=getattr(args, "json", False),
    )


def _run_backtest_batch_impl(
    factors: str,
    symbols: str | None = None,
    pool: str | None = None,
    start: str | None = None,
    end: str | None = None,
    n_quantiles: int = 5,
    direction: str = "long",
    benchmark: str = "000300.SH",
    output_dir: str | None = None,
    json_output: bool = False,
) -> int:
    """Run batch backtest (extracted for --background support).

    Each factor is saved individually under ``{out_dir}/{factor}/result.json``.
    Comparison charts for all factors are saved under ``{out_dir}/charts/``.
    """
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.core.data_context import DataSourceContext
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    proj_root = Path(__file__).parent.parent.parent
    factors_list = [f.strip() for f in factors.split(",")]

    run_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    if output_dir:
        out_dir = Path(output_dir)
        if not out_dir.is_absolute():
            out_dir = proj_root / out_dir
        out_dir = out_dir / run_id
    elif has_run_context():
        ctx = get_run_context()
        out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id
    else:
        out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "batch backtest start | factors=%s n_factors=%d symbols=%s pool=%s start=%s end=%s out=%s",
        factors,
        len(factors_list),
        symbols,
        pool,
        start,
        end,
        out_dir,
    )

    today = datetime.now()
    end_dt = end or today.strftime("%Y-%m-%d")
    if not symbols and not pool:
        syms = _load_symbols_from_source(None, proj_root)
    elif symbols and not pool:
        syms = _load_symbols_from_source(symbols, proj_root)
    else:
        syms = _load_symbols_from_source(pool, proj_root, date=end_dt)

    if not syms:
        logger.warning("No symbols resolved from source")
        print("Error: no symbols in universe (check --pool / --symbols)")
        return 1

    logger.info("symbols resolved: %d symbols", len(syms))

    start_dt = start or (today - timedelta(days=90)).strftime("%Y-%m-%d")
    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=syms, factors=factors_list, start_date=start_dt, end_date=end_dt
        )
        logger.info(
            "factors loaded | loaded=%d/%d elapsed=%.1fs",
            len(result.data),
            len(factors_list),
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms:
            df = DataSourceContext.get_data_source().get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        if _ohlcv_is_unusable(ohlcv, syms, start_dt, end_dt):
            return 1
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        results = {}
        for f in factors_list:
            if f in result.data:
                t0 = time.time()
                r = single_factor_backtest(
                    ohlcv=ohlcv,
                    factor=result.data[f],
                    factor_name=f,
                    n_quantiles=n_quantiles,
                    direction=direction,
                    bootstrap_samples=100,
                )
                results[f] = r
                logger.info(
                    "factor %s | return=%.4f sharpe=%.4f dd=%.4f elapsed=%.1fs",
                    f,
                    r.total_return,
                    r.sharpe_ratio,
                    r.max_drawdown,
                    time.time() - t0,
                )

        logger.info(
            "batch completed | %d factors total=%.1fs",
            len(results),
            time.time() - t_start,
        )

        # ── 保存结果 ──
        for name, r in results.items():
            factor_dir = out_dir / name
            factor_dir.mkdir(parents=True, exist_ok=True)
            r.save(str(factor_dir / "result.json"))

        # 核心指标汇总
        summary = {}
        for name, r in results.items():
            summary[name] = {
                "total_return": r.total_return,
                "annual_return": r.annual_return,
                "sharpe_ratio": r.sharpe_ratio,
                "max_drawdown": r.max_drawdown,
                "volatility": r.volatility,
                "win_rate": r.win_rate,
                "calmar_ratio": r.calmar_ratio,
                "trades": r.trades,
            }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # ── 比较图表 ──
        from analysis_v2.backtesting.chart_utils import generate_comparison_charts

        chart_paths = generate_comparison_charts(results, out_dir)

        # ── Markdown 汇总报告 ──

        report_lines = [f"# Batch Backtest Report\n\n**Batch ID:** {run_id}\n"]
        for name, r in results.items():
            report_lines.append(f"## {name}\n")
            report_lines.append(
                f"| Metric | Value |\n|--------|-------|\n"
                f"| Total Return | {r.total_return:.2%} |\n"
                f"| Annual Return | {r.annual_return:.2%} |\n"
                f"| Sharpe Ratio | {r.sharpe_ratio:.3f} |\n"
                f"| Max Drawdown | {r.max_drawdown:.2%} |\n"
                f"| Win Rate | {r.win_rate:.2%} |\n"
                f"| Volatility | {r.volatility:.2%} |\n"
                f"| Calmar Ratio | {r.calmar_ratio:.3f} |\n"
                f"| Trades | {r.trades} |\n"
            )
        if chart_paths:
            report_lines.append("## Charts\n")
            for p in chart_paths:
                rel = str(p.relative_to(out_dir))
                name = p.stem.replace("_", " ").title()
                report_lines.append(f"![{name}]({rel})\n")
        from analysis_v2.core.md2html import write_md_and_html

        write_md_and_html(out_dir / "report.md", "\n".join(report_lines))

        logger.info("batch results saved to %s/", out_dir)
        if has_run_context():
            get_run_context().write_manifest(
                TEMP_BACKTEST_DIR,
                exit_code=0,
                elapsed=time.time() - t_start,
                extras={
                    "args": {
                        "factors": factors,
                        "symbols": symbols,
                        "pool": pool,
                        "start": start,
                        "end": end,
                        "n_quantiles": n_quantiles,
                        "direction": direction,
                        "benchmark": benchmark,
                    },
                    "strategy": factors,
                    "n_symbols": len([s for s in (symbols.split(",") if symbols else []) if s.strip()]),
                },
            )
        if json_output:
            print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        else:
            print(f"\nBatch results saved to {out_dir}/")
            print(f"  Factors: {', '.join(results.keys())}")
            print("  summary.json     汇总指标")
            print("  report.md        汇总报告（含图）")
            print(f"  charts/          对比图 ({len(chart_paths)}张)")
            for name, r in results.items():
                print(
                    f"    {name}: Return={r.total_return:.2%}  Sharpe={r.sharpe_ratio:.3f}  DD={r.max_drawdown:.2%}"
                )
        return 0
    except Exception as e:
        logger.error("Batch backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_batch(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "factors": args.factors,
            "symbols": args.symbols,
            "pool": args.pool,
            "start": args.start,
            "end": args.end,
            "n_quantiles": args.n_quantiles,
            "direction": args.direction,
            "benchmark": args.benchmark,
            "output_dir": args.output_dir,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"backtest-batch:{args.factors[:30]}",
            fn=_run_backtest_batch_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_batch_impl(
        factors=args.factors,
        symbols=args.symbols,
        pool=args.pool,
        start=args.start,
        end=args.end,
        n_quantiles=args.n_quantiles,
        direction=args.direction,
        benchmark=args.benchmark,
        output_dir=args.output_dir,
        json_output=getattr(args, "json", False),
    )


def _run_backtest_compare_impl(**kwargs) -> int:
    """Run backtest compare from kwargs (for --background support).

    Results + comparison charts are saved under ``TEMP_BACKTEST_DIR`` or
    ``kwargs["output_dir"]``.
    """
    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.core.data_context import DataSourceContext
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    pool = kwargs.get("pool")
    proj_root = Path(__file__).parent.parent.parent
    if kwargs.get("symbols"):
        symbols = [s.strip() for s in kwargs["symbols"].split(",")]
    elif pool:
        end_dt = kwargs.get("end") or datetime.now().strftime("%Y-%m-%d")
        symbols = _load_symbols_from_source(pool, proj_root, date=end_dt)
    else:
        end_dt = kwargs.get("end") or datetime.now().strftime("%Y-%m-%d")
        symbols = _load_symbols_from_source(None, proj_root, date=end_dt)
    # Validate required args
    factor1 = kwargs.get("factor1")
    factor2 = kwargs.get("factor2")
    if not factor1 or not factor2:
        print("Error: --factor1 and --factor2 are required for compare mode")
        return 1
    
    factor_names = [factor1, factor2]
    run_id = f"compare_{factor_names[0]}_vs_{factor_names[1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    # 输出目录
    output_dir = kwargs.get("output_dir")
    if output_dir:
        out_dir = Path(output_dir)
        if not out_dir.is_absolute():
            out_dir = proj_root / out_dir
        out_dir = out_dir / run_id
    elif has_run_context():
        ctx = get_run_context()
        out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id
    else:
        out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "compare backtest start | factor1=%s factor2=%s symbols=%s start=%s end=%s out=%s",
        kwargs.get("factor1"),
        kwargs.get("factor2"),
        kwargs.get("symbols"),
        kwargs.get("start"),
        kwargs.get("end"),
        out_dir,
    )

    import pandas as pd

    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols,
            factors=factor_names,
            start_date=kwargs.get("start"),
            end_date=kwargs.get("end"),
        )
        logger.info(
            "factors loaded | loaded=%d/%d elapsed=%.1fs",
            len(result.data),
            len(factor_names),
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in symbols or []:
            df = DataSourceContext.get_data_source().get_stock_daily(
                sym, start_date=kwargs.get("start"), end_date=kwargs.get("end")
            )
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        if _ohlcv_is_unusable(ohlcv, symbols or [], kwargs.get("start") or "", end_dt):
            return 1
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        factors_dict = {
            name: result.data[name] for name in factor_names if name in result.data
        }
        strategies = {
            name: {"factor_names": [name], "direction": "long"} for name in factors_dict
        }
        t0 = time.time()
        results = compare_strategies(
            ohlcv=ohlcv,
            factors=factors_dict,
            strategies=strategies,
            bootstrap_samples=100,
        )
        df = strategies_to_dataframe(results)
        logger.info(
            "compare completed | strategies=%d elapsed=%.1fs total=%.1fs",
            len(results),
            time.time() - t0,
            time.time() - t_start,
        )

        # 保存结果
        for name, r in results.items():
            factor_dir = out_dir / name
            factor_dir.mkdir(parents=True, exist_ok=True)
            r.save(str(factor_dir / "result.json"))
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    n: {
                        "total_return": r.total_return,
                        "annual_return": r.annual_return,
                        "sharpe_ratio": r.sharpe_ratio,
                        "max_drawdown": r.max_drawdown,
                        "win_rate": r.win_rate,
                    }
                    for n, r in results.items()
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # 比较图表
        from analysis_v2.backtesting.chart_utils import generate_comparison_charts

        chart_paths = generate_comparison_charts(results, out_dir)

        # Markdown 报告
        report_lines = ["# Compare Backtest Report\n"]
        report_lines.append(
            f"**Compare:** {factor_names[0]} vs {factor_names[1]}  \n"
            f"**Run ID:** {run_id}\n"
        )
        report_lines.append("\n## Metrics\n\n")
        report_lines.append(
            df.to_markdown(index=False)
            if hasattr(df, "to_markdown")
            else df.to_string()
        )
        report_lines.append("\n")
        if chart_paths:
            report_lines.append("\n## Charts\n")
            for p in chart_paths:
                rel = str(p.relative_to(out_dir))
                name = p.stem.replace("_", " ").title()
                report_lines.append(f"![{name}]({rel})\n")
        from analysis_v2.core.md2html import write_md_and_html

        write_md_and_html(out_dir / "report.md", "\n".join(report_lines))

        logger.info("compare results saved to %s/", out_dir)
        if has_run_context():
            get_run_context().write_manifest(
                TEMP_BACKTEST_DIR,
                exit_code=0,
                elapsed=time.time() - t_start,
                extras={
                    "args": {
                        "factor1": kwargs.get("factor1"),
                        "factor2": kwargs.get("factor2"),
                        "symbols": kwargs.get("symbols"),
                        "pool": kwargs.get("pool"),
                        "start": kwargs.get("start"),
                        "end": kwargs.get("end"),
                    },
                    "strategy": f"{factor_names[0]} vs {factor_names[1]}",
                    "n_symbols": len(symbols) if symbols else 0,
                },
            )
        if kwargs.get("json", False):
            print(df.to_json(orient="records", indent=2))
        else:
            print(f"\nCompare results saved to {out_dir}/")
            print(f"  Factors: {factor_names[0]} vs {factor_names[1]}")
            _print_table(df)
            print(f"  charts/          对比图 ({len(chart_paths)}张)")
        return 0
    except Exception as e:
        logger.error("Compare backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_compare(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "factor1": args.factor1,
            "factor2": args.factor2,
            "symbols": args.symbols,
            "pool": args.pool,
            "start": args.start,
            "end": args.end,
            "output_dir": args.output_dir,
            "json": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name="backtest:compare",
            fn=_run_backtest_compare_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    from analysis_v2.backtesting import compare_strategies, strategies_to_dataframe
    from analysis_v2.core.field_mapping import normalize_symbol
    from analysis_v2.core.data_context import DataSourceContext
    from analysis_v2.factors import FactorAPI

    today = datetime.now()
    end_dt = args.end or today.strftime("%Y-%m-%d")
    proj_root = Path(__file__).parent.parent.parent
    if args.symbols:
        symbols = [normalize_symbol(s.strip()) for s in args.symbols.split(",")]
    elif args.pool:
        symbols = _load_symbols_from_source(args.pool, proj_root, date=end_dt)
    else:
        symbols = _load_symbols_from_source(None, proj_root, date=end_dt)
    # Validate required args
    if not args.factor1 or not args.factor2:
        print("Error: --factor1 and --factor2 are required for compare mode")
        return 1
    factor_names = [args.factor1, args.factor2]
    start = args.start or (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end = args.end or today.strftime("%Y-%m-%d")
    run_id = f"compare_{factor_names[0]}_vs_{factor_names[1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir = (
            proj_root / out_dir if not out_dir.is_absolute() else out_dir
        ) / run_id
    elif has_run_context():
        ctx = get_run_context()
        out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id
    else:
        out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=symbols, factors=factor_names, start_date=start, end_date=end
        )
        close_dfs = []
        for sym in symbols or []:
            df = DataSourceContext.get_data_source().get_stock_daily(sym, start_date=start, end_date=end)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        if _ohlcv_is_unusable(ohlcv, symbols or [], start, end):
            return 1
        factors_dict = {
            name: result.data[name] for name in factor_names if name in result.data
        }
        strategies = {
            name: {"factor_names": [name], "direction": "long"} for name in factors_dict
        }
        results = compare_strategies(
            ohlcv=ohlcv,
            factors=factors_dict,
            strategies=strategies,
            bootstrap_samples=100,
        )
        df = strategies_to_dataframe(results)
        logger.info(
            "compare completed | %d strategies elapsed=%.1fs",
            len(results),
            time.time() - t0,
        )

        # 保存结果 + 图表
        for name, r in results.items():
            factor_dir = out_dir / name
            factor_dir.mkdir(parents=True, exist_ok=True)
            r.save(str(factor_dir / "result.json"))
        (out_dir / "summary.json").write_text(
            json.dumps(
                {
                    n: {
                        "total_return": r.total_return,
                        "annual_return": r.annual_return,
                        "sharpe_ratio": r.sharpe_ratio,
                        "max_drawdown": r.max_drawdown,
                        "win_rate": r.win_rate,
                    }
                    for n, r in results.items()
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        from analysis_v2.backtesting.chart_utils import generate_comparison_charts

        chart_paths = generate_comparison_charts(results, out_dir)

        report_lines = ["# Compare Backtest Report\n"]
        report_lines.append(
            f"**Compare:** {factor_names[0]} vs {factor_names[1]}  \n"
            f"**Run ID:** {run_id}\n"
        )
        report_lines.append("\n## Metrics\n\n")
        report_lines.append(
            df.to_markdown(index=False)
            if hasattr(df, "to_markdown")
            else df.to_string()
        )
        report_lines.append("\n")
        if chart_paths:
            report_lines.append("\n## Charts\n")
            for p in chart_paths:
                rel = str(p.relative_to(out_dir))
                name = p.stem.replace("_", " ").title()
                report_lines.append(f"![{name}]({rel})\n")
        from analysis_v2.core.md2html import write_md_and_html

        write_md_and_html(out_dir / "report.md", "\n".join(report_lines))

        logger.info("compare results saved to %s/", out_dir)
        if has_run_context():
            ctx = get_run_context()
            ctx.write_manifest(
                TEMP_BACKTEST_DIR,
                exit_code=0,
                elapsed=time.time() - ctx.started_at,
                extras={
                    "args": {
                        "factor1": args.factor1,
                        "factor2": args.factor2,
                        "symbols": args.symbols,
                        "pool": args.pool,
                        "start": args.start,
                        "end": args.end,
                    },
                    "strategy": f"{factor_names[0]} vs {factor_names[1]}",
                    "n_symbols": len(symbols) if symbols else 0,
                },
            )
        if args.json:
            print(df.to_json(orient="records", indent=2))
        else:
            print(f"\nCompare results saved to {out_dir}/")
            print(f"  Factors: {factor_names[0]} vs {factor_names[1]}")
            _print_table(df)
            print(f"  charts/          对比图 ({len(chart_paths)}张)")
        return 0
    except Exception as e:
        logger.error("Compare backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _run_backtest_walk_forward_impl(
    factor: str,
    symbols: str | None = None,
    start: str | None = None,
    end: str | None = None,
    train: int = 24,
    test: int = 6,
    json_output: bool = False,
) -> int:
    """Run walk-forward backtest (extracted for --background support)."""
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.backtesting.walk_forward import (
        WalkForwardConfig,
        walk_forward_backtest,
    )
    from analysis_v2.core.data_context import DataSourceContext
    from analysis_v2.factors import FactorAPI

    t_start = time.time()
    syms = [s.strip() for s in symbols.split(",")] if symbols else None
    today = datetime.now()
    start_dt = start or (today - timedelta(days=90)).strftime("%Y-%m-%d")
    end_dt = end or today.strftime("%Y-%m-%d")

    proj_root = Path(__file__).parent.parent.parent
    run_id = (
        f"wf_{factor}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    log_dir = proj_root / "logs" / "backtest" / run_id
    setup_logging(log_dir=str(log_dir), level="INFO")

    logger.info(
        "walk-forward backtest start | factor=%s symbols=%s start=%s end=%s train=%d test=%d",
        factor,
        symbols,
        start,
        end,
        train,
        test,
    )

    try:
        t0 = time.time()
        api = FactorAPI()
        result = api.get_factors(
            securities=syms, factors=[factor], start_date=start_dt, end_date=end_dt
        )
        factor_data = result.data[factor]
        logger.info(
            "factor data loaded | shape=%s elapsed=%.1fs",
            factor_data.shape,
            time.time() - t0,
        )

        t0 = time.time()
        close_dfs = []
        for sym in syms or []:
            df = DataSourceContext.get_data_source().get_stock_daily(sym, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty and "close" in df.columns:
                close_dfs.append(df[["close"]].rename(columns={"close": sym}))
        ohlcv = (
            pd.concat(close_dfs, axis=1).dropna(how="all")
            if close_dfs
            else pd.DataFrame()
        )
        if _ohlcv_is_unusable(ohlcv, syms, start_dt, end_dt):
            return 1
        logger.info(
            "ohlcv loaded | symbols_with_data=%d shape=%s elapsed=%.1fs",
            len(close_dfs),
            ohlcv.shape,
            time.time() - t0,
        )

        total_months = train + test
        if total_months <= 0:
            print("Error: --train + --test must be > 0")
            return 1
        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=train / total_months,
            min_train_days=train * 21,
            min_test_days=test * 21,
            expanding=True,
        )
        t0 = time.time()
        wf_result = walk_forward_backtest(
            ohlcv,
            factor_data,
            config,
            single_factor_backtest,
            factor_name=factor,
            n_quantiles=5,
            direction="long",
        )
        logger.info(
            "walk-forward completed | oos_sharpe=%.4f oos_return=%.4f stability=%.4f elapsed=%.1fs total=%.1fs",
            wf_result.avg_oos_sharpe,
            wf_result.avg_oos_return,
            wf_result.stability_score,
            time.time() - t0,
            time.time() - t_start,
        )

        if json_output:
            print(json.dumps(wf_result.__dict__, indent=2, default=str))
        else:
            print(
                f"\nWalk-Forward: {factor}  OOS Sharpe: {wf_result.avg_oos_sharpe:.3f}  OOS Return: {wf_result.avg_oos_return:.2%}  Stability: {wf_result.stability_score:.3f}"
            )
        return 0
    except Exception as e:
        logger.error("Walk-forward failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_backtest_walk_forward(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        kwargs = {
            "factor": args.factor,
            "symbols": args.symbols,
            "start": args.start,
            "end": args.end,
            "train": args.train,
            "test": args.test,
            "json_output": getattr(args, "json", False),
        }
        task_id = submit_callable(
            name=f"walk-forward:{args.factor}",
            fn=_run_backtest_walk_forward_impl,
            kwargs=kwargs,
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0

    return _run_backtest_walk_forward_impl(
        factor=args.factor,
        symbols=args.symbols,
        start=args.start,
        end=args.end,
        train=args.train,
        test=args.test,
        json_output=getattr(args, "json", False),
    )


# ═══ Portfolio ══════════════════════════════════════════════


def _cmd_optimize(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.backtesting import (
            OptimizationConstraints,
            mean_variance_optimization,
            risk_parity_optimization,
        )

        if not args.returns:
            print("Error: --returns required (path to returns CSV, not factor name)")
            print("  Hint: Did you mean 'backtest' instead of 'backtest optimize'?")
            print("    backtest --factor <name> --symbols <syms> --output-dir <dir>")
            return 2
        try:
            returns = pd.read_csv(args.returns)
        except FileNotFoundError:
            print(f"Error: returns file not found: {args.returns}")
            return 1

        try:
            constraints = (
                OptimizationConstraints()
                if not args.constraints
                else OptimizationConstraints.from_dict(json.loads(args.constraints))
            )
        except json.JSONDecodeError as e:
            print(f"Error parsing constraints JSON: {e}")
            return 1

        method = args.method
        if method == "mean_variance":
            result = mean_variance_optimization(
                returns=returns, constraints=constraints
            )
        elif method == "risk_parity":
            result = risk_parity_optimization(returns=returns, constraints=constraints)
        elif method == "black_litterman":
            print(
                "Error: black_litterman requires --views and --view-confidences (via JSON or config)"
            )
            return 1
        else:
            result = mean_variance_optimization(
                returns=returns, constraints=constraints
            )
        if args.json:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result, indent=2
                )
            )
        elif hasattr(result, "weights"):
            _print_table(
                pd.DataFrame(
                    [{"asset": k, "weight": v} for k, v in result.weights.items()]
                )
            )
        else:
            print(result)
        return 0
    except ImportError as e:
        print(f"Error: backtesting module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Optimization failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.backtesting import (
            calculate_concentration,
            calculate_diversification_metrics,
            calculate_factor_exposure,
            calculate_industry_exposure,
        )

        try:
            holdings = pd.read_csv(args.holdings)
        except FileNotFoundError:
            print(f"Error: holdings file not found: {args.holdings}")
            return 1
        if args.industry:
            result = calculate_industry_exposure(holdings)
        elif args.factor:
            result = calculate_factor_exposure(holdings)
        elif args.concentration:
            result = calculate_concentration(holdings)
        else:
            result = calculate_diversification_metrics(holdings)
        if args.json:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result, indent=2
                )
            )
        else:
            print("\n=== Analysis ===")
            _print_table(result) if isinstance(result, pd.DataFrame) else print(result)
        return 0
    except ImportError as e:
        print(f"Error: backtesting module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Analysis failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_strategy(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.strategies import strategy_registry
        from analysis_v2.strategies.strategy_a import StrategyA_Base, STRATEGY_A_CONFIGS

        if args.list:
            strategies = strategy_registry.list()
            if args.json:
                print(
                    json.dumps(
                        [
                            s.to_dict() if hasattr(s, "to_dict") else {"name": s}
                            for s in strategies
                        ],
                        indent=2,
                    )
                )
            else:
                print(f"\nStrategies ({len(strategies)}):")
                for s in strategies:
                    desc = getattr(s, "description", "")
                    tags = getattr(s, "tags", [])
                    tag_str = f" [{', '.join(tags)}]" if tags else ""
                    print(f"  - {s.name}{tag_str}: {desc}" if desc else f"  - {s.name}{tag_str}")
            return 0

        strategy_name = getattr(args, "strategy_name", None)
        if not strategy_name:
            print("Error: --strategy-name required (use --list to see available)")
            return 1

        strategy = strategy_registry.get(strategy_name)

        # Check if this is a Strategy A family strategy — load factor panels if so
        if isinstance(strategy, StrategyA_Base) or strategy_name in STRATEGY_A_CONFIGS:
            # Load factors from cache
            proj_root = Path(__file__).resolve().parent.parent.parent
            FACTOR_DIR = proj_root / "scripts" / "strategy_a" / "factors_cache"
            if not FACTOR_DIR.exists():
                print(f"Error: factor cache not found at {FACTOR_DIR}")
                print("Run the pipeline first to generate factor cache.")
                return 1
            close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
            factors = {}
            for fname in ["yoy_eps_q", "defense_profitability", "dim_quality", "liquidity_amihud", "flow_net_mom_20"]:
                fp = FACTOR_DIR / f"{fname}.parquet"
                if fp.exists():
                    factors[fname] = pd.read_parquet(fp).sort_index()
            if not factors:
                print("Error: no factor data found in cache")
                return 1
            config = {
                "symbols": [],
                "start": args.start,
                "end": args.end,
                "factor_panels": factors,
                "close": close,
            }
        else:
            symbols = (
                [s.strip() for s in args.symbols.split(",")] if args.symbols else None
            )
            config = {"symbols": symbols, "start": args.start, "end": args.end}

        strategy.on_init(config)
        result = strategy.run()
        if args.json:
            print(
                json.dumps(
                    result.to_dict() if hasattr(result, "to_dict") else result,
                    indent=2,
                )
            )
        elif hasattr(result, "metrics"):
            for k, v in result.metrics.items():
                print(f"  {k}: {v}")
        else:
            print(result)
        return 0
    except ImportError as e:
        print(f"Error: strategy module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Strategy failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_regime_timing(args: argparse.Namespace) -> int:
    """Run the premium-rate regime timing backtest on CSI 500.

    This standalone entry point directly calls run_regime_backtest()
    without importing the strategy registry or _ensure_initialized,
    avoiding the DuckDB TProtocolException.

    Strategy overview
    -----------------
    Uses pre-computed premium+regime data to time the CSI 500 position:
    - **High regime** → 100% invested
    - **Mid regime** → 50% invested
    - **Low regime** → 0% invested (cash)

    Costs (commission 3bp + stamp tax 10bp on sell) are applied on regime
    transitions.

    Data source
    -----------
    The premium+regime parquet must exist at the default cache path
    (data_cache/market_data/daily/premium/premium_regime.parquet)
    or be provided via --cache-path.
    """
    # Import regime_timing directly via importlib to bypass
    # backtesting/__init__.py, which triggers DuckDB initialization
    # with a corrupted temp file (TProtocolException: Invalid data).
    import importlib.util

    _regime_mod_path = (
        Path(__file__).resolve().parent.parent / "backtesting" / "regime_timing.py"
    )
    _spec = importlib.util.spec_from_file_location(
        "analysis_v2.backtesting.regime_timing",
        str(_regime_mod_path),
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    run_regime_backtest = _mod.run_regime_backtest

    proj_root = Path(__file__).resolve().parent.parent.parent
    run_id = (
        f"regime_timing_{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    t_start = time.time()

    # Output directory
    if getattr(args, "output_dir", None):
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = proj_root / out_dir
        out_dir = out_dir / run_id
    elif has_run_context():
        ctx = get_run_context()
        out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id
    else:
        out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if not has_run_context():
        setup_logging(level="INFO")

    logger.info(
        "regime timing backtest start | start=%s end=%s",
        args.start,
        args.end,
    )
    logger.info("output dir: %s", out_dir)

    try:
        kwargs = {}
        if cache_path := getattr(args, "cache_path", None):
            kwargs["cache_path"] = cache_path
        kwargs["start_date"] = getattr(args, "start", None)
        kwargs["end_date"] = getattr(args, "end", None)
        result = run_regime_backtest(**kwargs)

        if result is None:
            msg = (
                "Premium regime data not available. "
                "Run experiment_final.py first to generate cached data."
            )
            logger.warning(msg)
            print(f"Error: {msg}")
            return 1

        elapsed = time.time() - t_start
        metrics = result.metrics

        # Write artifacts
        result.save(str(out_dir / "result.json"))

        # summary.json
        summary = {
            "task_id": run_id,
            "type": "regime_timing",
            "total_return_pct": metrics["total_return_pct"],
            "annual_return_pct": metrics["annual_return_pct"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "max_drawdown_pct": metrics["max_drawdown_pct"],
            "volatility_pct": metrics["volatility_pct"],
            "win_rate_pct": metrics["win_rate_pct"],
            "n_trading_days": metrics["n_trading_days"],
            "total_cost_bps": metrics["total_cost_bps"],
            "benchmark_total_return_pct": metrics["benchmark_total_return_pct"],
            "benchmark_annual_return_pct": metrics["benchmark_annual_return_pct"],
            "benchmark_volatility_pct": metrics["benchmark_volatility_pct"],
            "benchmark_sharpe": metrics["benchmark_sharpe"],
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # report.md
        _write_regime_timing_report(out_dir, run_id, metrics)

        # manifest.json
        try:
            import subprocess

            git_sha = (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=proj_root,
                    stderr=subprocess.DEVNULL,
                )
                .decode()
                .strip()
            )
        except Exception:
            git_sha = "unknown"
        manifest = {
            "run_id": run_id,
            "command": "backtest run --mode regime-timing",
            "args": {
                "start": args.start,
                "end": args.end,
            },
            "exit_code": 0,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "git_sha": git_sha,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info(
            "regime timing complete | Ret=%.1f%% Sharpe=%.2f DD=%.1f%% "
            "elapsed=%.1fs output=%s",
            metrics["total_return_pct"],
            metrics["sharpe_ratio"],
            metrics["max_drawdown_pct"],
            elapsed,
            out_dir,
        )

        if getattr(args, "json", False):
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print("\n=== Regime Timing Backtest ===")
            print(
                f"  Return: {metrics['total_return_pct']:.2f}%  "
                f"Sharpe: {metrics['sharpe_ratio']:.2f}  "
                f"DD: {metrics['max_drawdown_pct']:.2f}%"
            )
            print(
                f"  Volatility: {metrics['volatility_pct']:.2f}%  "
                f"BH Sharpe: {metrics['benchmark_sharpe']:.2f}"
            )
            print(f"  Total Cost: {metrics['total_cost_bps']:.0f} bps")
            print(f"  Regime dist: {metrics.get('regime_distribution', {})}")
            print(f"  Output: {out_dir}/")
            print(f"\n[{run_id}] 结果已保存到 {out_dir}/")

        return 0

    except Exception as e:
        logger.error("Regime timing backtest failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _write_regime_timing_report(
    out_dir: Path,
    run_id: str,
    metrics: dict[str, float | dict],
) -> None:
    """Write the regime timing report.md."""
    regime_dist = metrics.get("regime_distribution", {})
    regime_perf = metrics.get("regime_performance", {})

    lines = [
        "# Regime Timing Backtest Report",
        "",
        f"**Run ID**: {run_id}",
        f"**生成**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        "",
        "| Metric | Strategy | Buy & Hold |",
        "|---|---|---|",
        f"| Total Return | {metrics['total_return_pct']:.2f}% | {metrics['benchmark_total_return_pct']:.2f}% |",
        f"| Annual Return | {metrics['annual_return_pct']:.2f}% | {metrics['benchmark_annual_return_pct']:.2f}% |",
        f"| Volatility | {metrics['volatility_pct']:.2f}% | {metrics['benchmark_volatility_pct']:.2f}% |",
        f"| Sharpe | {metrics['sharpe_ratio']:.2f} | {metrics['benchmark_sharpe']:.2f} |",
        f"| Max Drawdown | {metrics['max_drawdown_pct']:.2f}% | — |",
        f"| Calmar | {metrics['calmar_ratio']:.2f} | — |",
        f"| Win Rate | {metrics['win_rate_pct']:.1f}% | — |",
        f"| Total Cost | {metrics['total_cost_bps']:.0f} bps | — |",
        f"| Trading Days | {metrics['n_trading_days']} | {metrics['n_trading_days']} |",
        "",
        "## Regime Distribution",
        "",
    ]
    for r in sorted(regime_dist.keys()):
        cnt = regime_dist[r]
        pct = 100.0 * cnt / max(metrics.get("n_trading_days", 1), 1)
        lines.append(f"- **{r}**: {cnt}d ({pct:.0f}%)")

    lines.extend(
        [
            "",
            "### Regime Performance Breakdown",
            "",
            "| Regime | Days | Market Mean (bps) | Strategy Mean (bps) | Strategy Win Rate |",
            "|---|---|---|---|---|",
        ]
    )
    for r in sorted(regime_perf.keys()):
        p = regime_perf[r]
        lines.append(
            f"| {r} | {p['n_days']} | {p['market_mean_bps']:.1f} | "
            f"{p['strategy_mean_bps']:.1f} | {p['win_rate']:.0%} |"
        )

    lines.extend(
        [
            "",
            "## Configuration",
            "",
            "- **Position map**: High → 100%, Mid → 50%, Low → 0% (cash)",
            "- **Commission**: 3bp",
            "- **Stamp tax**: 10bp (on sell)",
            "- **Instrument**: CSI 500 (000905.SH)",
            "",
        ]
    )

    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", "\n".join(lines))


# ═══ Unified run dispatch ═══════════════════════════════════════


def _cmd_run(args: argparse.Namespace) -> int:
    # --list is for strategy mode listing; handle it before mode
    # dispatch so it doesn't fall through to _cmd_backtest_single
    # with --mode=single default.
    if getattr(args, "list", False):
        args.mode = "strategy"
        return _cmd_strategy(args)

    mode = args.mode
    if mode == "single":
        return _cmd_backtest_single(args)
    if mode == "batch":
        return _cmd_backtest_batch(args)
    if mode == "compare":
        return _cmd_backtest_compare(args)
    if mode == "walkforward":
        return _cmd_backtest_walk_forward(args)
    if mode == "strategy":
        return _cmd_strategy(args)
    if mode == "regime-timing":
        return _cmd_regime_timing(args)
    return 1


def _cmd_risk_size(args: argparse.Namespace) -> int:
    from analysis_v2.backtesting import kelly_criterion

    if args.win_rate is None or args.avg_win is None or args.avg_loss is None:
        print("Error: --win-rate, --avg-win, --avg-loss required")
        return 1
    result = kelly_criterion(
        win_rate=args.win_rate, win_loss_ratio=args.avg_win / args.avg_loss
    )
    if args.json:
        print(json.dumps({"kelly_fraction": result}, indent=2))
    else:
        print(f"  Kelly Fraction: {result:.4f}")
    return 0


def _cmd_backtest_extension(args: argparse.Namespace) -> int:
    """Small compatibility handlers for the backtest extension commands."""
    action = args.extension_action
    if action == "sizing":
        return _cmd_risk_size(args)
    if action == "impact":
        from analysis_v2.backtesting import estimate_market_impact

        if args.daily_volume is None or args.order_value is None:
            print("Error: --daily-volume and --order-value are required")
            return 1
        result = estimate_market_impact(
            trade_value=args.order_value,
            adv=args.daily_volume,
            annualized_volatility=args.volatility,
        )
        print(json.dumps(result, default=str, ensure_ascii=False))
        return 0
    if action == "evolution":
        print("Use analysis_v2.backtesting.structure_evolution for HHI time series.")
        return 0
    print("Use analysis_v2.backtesting.sparse_analysis for sparse-signal analysis.")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("backtest", help="回测/组合/风控")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p.add_argument("--verbose", action="store_true", help="详细日志")
    sub = p.add_subparsers(dest="action", required=True)

    # ── run (merged Layer 1: single | batch | compare | walkforward | strategy) ──
    pr = sub.add_parser("run", help="回测运行（单因子/批量/对比/步进/策略）")
    pr.add_argument(
        "--mode",
        choices=[
            "single",
            "batch",
            "compare",
            "walkforward",
            "strategy",
            "regime-timing",
        ],
        default="single",
    )

    # Common args
    pr.add_argument(
        "--symbols", type=str, help="逗号分隔的股票代码，如 000001.SZ,600519.SH"
    )
    pr.add_argument(
        "--pool",
        type=str,
        help=(
            "股票池来源（省略则默认 all_symbols.txt）：\n"
            "  命名池: HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/small/small_25\n"
            "  指数代码如 000300.SH → 自动获取成分股\n"
            "  文件路径 → 从文件加载（一行一个代码）"
        ),
    )
    pr.add_argument("--start", type=str)
    pr.add_argument("--end", type=str)
    pr.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pr.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )

    # Mode: single
    pr.add_argument("--factor", type=str)
    pr.add_argument("--benchmark", type=str, default="000300.SH")
    pr.add_argument("--n-quantiles", type=int, default=5)
    pr.add_argument(
        "--direction", type=str, default="long", choices=["long", "short", "both"]
    )
    pr.add_argument("--commission", type=float, default=0.0003)
    pr.add_argument("--capital", type=float, default=1_000_000)
    pr.add_argument("--output-dir", type=str, default=None)

    # Mode: batch
    pr.add_argument("--factors", type=str)

    # Mode: compare
    pr.add_argument("--factor1", type=str)
    pr.add_argument("--factor2", type=str)

    # Mode: walkforward
    pr.add_argument("--train", type=int, default=24)
    pr.add_argument("--test", type=int, default=6)

    # Mode: strategy
    pr.add_argument("--list", action="store_true")
    pr.add_argument("--strategy-name", type=str)

    # Mode: regime-timing
    pr.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to premium+regime parquet file",
    )

    pr.set_defaults(handler=_cmd_run)

    # ── optimize (Layer 3, keep) ──
    po = sub.add_parser("optimize", help="组合优化")
    po.add_argument(
        "--method",
        default="mean_variance",
        choices=["mean_variance", "risk_parity", "black_litterman"],
    )
    po.add_argument("--returns", type=str)
    po.add_argument("--constraints", type=str)
    po.set_defaults(handler=_cmd_optimize)

    # ── analyze (Layer 3, keep) ──
    pa = sub.add_parser("analyze", help="组合分析")
    pa.add_argument("--holdings", type=str, required=True)
    pa.add_argument("--industry", action="store_true")
    pa.add_argument("--factor", action="store_true")
    pa.add_argument("--concentration", action="store_true")
    pa.add_argument("--diversification", action="store_true")
    pa.set_defaults(handler=_cmd_analyze)

    # ── risk size (standalone, Layer 2 removed — integrated into run output) ──
    prisk = sub.add_parser("risk", help="风控分析（仅剩凯利公式仓位计算）")
    prisk.add_argument("type", choices=["size"])
    prisk.add_argument("--win-rate", type=float)
    prisk.add_argument("--avg-win", type=float)
    prisk.add_argument("--avg-loss", type=float)
    prisk.set_defaults(handler=_cmd_risk_size)

    # ── extension aliases ───────────────────────────────────────
    for name, help_text in {
        "sizing": "仓位 sizing（Kelly）",
        "evolution": "组合结构演化",
        "impact": "市场冲击估计",
        "sparse": "稀疏信号分析",
    }.items():
        pe = sub.add_parser(name, help=help_text)
        pe.set_defaults(handler=_cmd_backtest_extension, extension_action=name)
        pe.add_argument("--input", type=str)
        pe.add_argument("--output", type=str)
        pe.add_argument("--method", choices=["kelly"], default="kelly")
        pe.add_argument("--win-rate", type=float)
        pe.add_argument("--avg-win", type=float)
        pe.add_argument("--avg-loss", type=float)
        pe.add_argument("--daily-volume", type=float)
        pe.add_argument("--order-value", type=float)
        pe.add_argument("--volatility", type=float, default=0.02)

    # ── report (moved from research) ──────────────────────────────
    from .research import _cmd_report_markdown, _cmd_strategy_a

    prm = sub.add_parser("report", help="生成回测 Markdown 报告")
    prm.add_argument("--input", type=str, required=True)
    prm.add_argument("--output", type=str, default="report.md")
    section = prm.add_mutually_exclusive_group()
    section.add_argument("--all", action="store_true", help="生成所有章节")
    section.add_argument("--overview", action="store_true", help="生成概览章节")
    section.add_argument("--benchmark", action="store_true", help="生成基准对比章节")
    section.add_argument("--period", action="store_true", help="生成分阶段收益章节")
    section.add_argument("--risk", action="store_true", help="生成风险指标章节")
    prm.set_defaults(handler=_cmd_report_markdown)

    # ── strategy-a (moved from research) ─────────────────────────
    psa = sub.add_parser(
        "strategy-a", help="Strategy A: 质量多因子组合 — 每日选股/回测",
    )
    psa.add_argument("--action", choices=["picks", "backtest", "evaluate"], default="picks")
    psa.add_argument("--date", type=str, default=None, help="选股日期")
    psa.add_argument("--start", type=str, default="2026-01-01")
    psa.add_argument("--end", type=str, default="2026-06-30")
    psa.add_argument("--top-k", type=int, default=30, help="选股数量")
    psa.add_argument("--rebalance", choices=["daily", "weekly", "monthly"], default="weekly")
    psa.add_argument("--direction", choices=["long", "short", "long_short"], default="long")
    psa.set_defaults(handler=_cmd_strategy_a)
