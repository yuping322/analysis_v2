"""FactorCache CLI commands — load/query cached factors from the command line.

Usage:
    analysis-v2 factor get <name> [--start ..] [--end ..] [--out csv|parquet|json]
    analysis-v2 factor get-many <names> [--start ..] [--end ..]
    analysis-v2 factor with-returns <name> [--horizon 5]
    analysis-v2 factor panels [--start ..] [--end ..]
    analysis-v2 factor availability [--names n1,n2] [--start ..] [--end ..]
    analysis-v2 factor list-cached [--start ..] [--end ..]
    analysis-v2 factor rank [--sort ic|ir] [--limit 50]
    analysis-v2 factor monitor
"""

from __future__ import annotations


import pandas as pd


def register_cache(subparsers) -> None:
    """Register all cache-related subcommands under the factor domain."""

    # ── get ──
    pg = subparsers.add_parser("get", help="获取单个因子面板")
    pg.add_argument("name", type=str, help="因子名")
    pg.add_argument("--start", type=str, default=None, help="起始日期")
    pg.add_argument("--end", type=str, default=None, help="结束日期")
    pg.add_argument("--out", type=str, default="table",
                    choices=["table", "csv", "parquet", "json"],
                    help="输出格式（默认 table）")
    pg.add_argument("--output", type=str, default="", help="输出文件路径")
    pg.set_defaults(handler=_cmd_get)

    # ── get-many ──
    pgm = subparsers.add_parser("get-many", help="获取多个因子面板")
    pgm.add_argument("names", type=str, help="逗号分隔的因子名")
    pgm.add_argument("--start", type=str, default=None, help="起始日期")
    pgm.add_argument("--end", type=str, default=None, help="结束日期")
    pgm.add_argument("--out", type=str, default="table",
                     choices=["table", "csv", "parquet", "json"])
    pgm.set_defaults(handler=_cmd_get_many)

    # ── with-returns ──
    pwr = subparsers.add_parser("with-returns",
                                help="获取因子面板 + 对齐的日收益率")
    pwr.add_argument("names", type=str, help="逗号分隔的因子名")
    pwr.add_argument("--start", type=str, default=None, help="起始日期")
    pwr.add_argument("--end", type=str, default=None, help="结束日期")
    pwr.add_argument("--horizon", type=int, default=5,
                     help="远期收益周期（默认 5）")
    pwr.set_defaults(handler=_cmd_with_returns)

    # ── panels (market data) ──
    pp = subparsers.add_parser("panels", help="加载 OHLCV 行情面板")
    pp.add_argument("--start", type=str, default=None, help="起始日期")
    pp.add_argument("--end", type=str, default=None, help="结束日期")
    pp.set_defaults(handler=_cmd_panels)

    # ── availability ──
    pa = subparsers.add_parser("availability", help="因子可用性扫描")
    pa.add_argument("--names", type=str, default=None,
                    help="逗号分隔的因子名（默认扫描全部）")
    pa.add_argument("--start", type=str, default=None, help="起始日期")
    pa.add_argument("--end", type=str, default=None, help="结束日期")
    pa.set_defaults(handler=_cmd_availability)

    # ── list-cached ──
    plc = subparsers.add_parser("list-cached",
                                help="列出有缓存数据的因子（区别于 list 列注册因子）")
    plc.add_argument("--start", type=str, default=None, help="起始日期")
    plc.add_argument("--end", type=str, default=None, help="结束日期")
    plc.set_defaults(handler=_cmd_list_cached)

    # ── rank ──
    pr = subparsers.add_parser("rank", help="因子 IC/IR 排行榜")
    pr.add_argument("--sort", type=str, default="ic",
                    choices=["ic", "ir", "sharpe"],
                    help="排序依据（默认 ic）")
    pr.add_argument("--limit", type=int, default=50, help="返回因子数（默认 50）")
    pr.add_argument("--start", type=str, default=None, help="起始日期")
    pr.add_argument("--end", type=str, default=None, help="结束日期")
    pr.set_defaults(handler=_cmd_rank)

    # ── monitor ──
    pm = subparsers.add_parser("monitor", help="检查缓存因子数据完整性")
    pm.add_argument("--start", type=str, default=None, help="起始日期")
    pm.add_argument("--end", type=str, default=None, help="结束日期")
    pm.set_defaults(handler=_cmd_monitor)


def _get_cache(start: str | None, end: str | None):
    """Lazy-create FactorCache with default date range."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    s = start or "2026-01-01"
    e = end or "2026-07-01"
    return cache, s, e


def _unknown_factor_error(name: str) -> str | None:
    """名字压根没注册过 → 返回可打印的报错；名字是对的 → None。

    这两种情况原本共用一句 `No data for '<name>' in <s> → <e>` 且都 return 0：
    **打错因子名和"这个因子在该区间没缓存"完全无法区分**。前者是用户错误，
    后者是数据状态，处置方式和退出码都不该一样。
    """
    from analysis_v2.factors import FactorRegistry  # noqa: PLC0415

    try:
        FactorRegistry.get(name)
    except ValueError:
        pass  # 确实不认识，往下走报错分支
    else:
        return None
    # 用 get() 而不是 `name in list_factors()`：前者认别名、也会触发 lazy loader
    known = FactorRegistry.list_factors()
    near = [k for k in known if name.lower() in k.lower() or k.lower() in name.lower()]
    hint = f"；是不是想要：{', '.join(sorted(near)[:5])}" if near else ""
    return (
        f"未知因子 '{name}'（{len(known)} 个已注册因子里没有这个名字）{hint}\n"
        f"用 `analysis-v2 factor list` 看全部注册因子，"
        f"`analysis-v2 factor list-cached` 看哪些有缓存数据。"
    )


def _cmd_get(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    err = _unknown_factor_error(args.name)
    if err:
        print(err)
        return 1
    panel = cache.get(args.name, s, e)
    if panel.empty:
        print(f"No data for '{args.name}' in {s} → {e}")
        print(
            f"（'{args.name}' 是已注册因子，只是这个区间没有缓存数据——"
            f"用 `analysis-v2 factor list-cached --start {s} --end {e}` "
            f"看该区间有哪些因子，或先跑 `analysis-v2 factor pool` 算出来）"
        )
        return 0
    if args.out == "table":
        print(f"{args.name}: {panel.shape[0]} days × {panel.shape[1]} symbols")
        print(panel.head(10).to_string())
    elif args.out == "json":
        print(panel.head(20).to_json(orient="index", date_format="iso"))
    elif args.out == "csv" and args.output:
        _write_panel(panel, args.output, "csv")
    elif args.out == "parquet" and args.output:
        _write_panel(panel, args.output, "parquet")
    return 0


def _cmd_get_many(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    names = [n.strip() for n in args.names.split(",")]
    errs = [msg for n in names if (msg := _unknown_factor_error(n))]
    if errs:
        print("\n".join(errs))
        return 1
    panels = cache.get_many(names, s, e)
    if not panels:
        print(f"No data for any factor in {s} → {e}")
        return 0
    for name, panel in panels.items():
        print(f"{name}: {panel.shape[0]} days × {panel.shape[1]} symbols")
    return 0


def _cmd_with_returns(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    names = [n.strip() for n in args.names.split(",")]
    errs = [msg for n in names if (msg := _unknown_factor_error(n))]
    if errs:
        print("\n".join(errs))
        return 1
    factors, returns = cache.with_returns(names, s, e)
    if not factors:
        print(f"No factor data in {s} → {e}")
        return 0
    print(f"Factors ({len(factors)}):")
    for name, panel in factors.items():
        print(f"  {name}: {panel.shape[0]} days × {panel.shape[1]} symbols")
    print(f"Returns panel: {returns.shape[0]} days × {returns.shape[1]} symbols")
    return 0


def _cmd_panels(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    ohlcv = cache.load_market_panel(s, e)
    for col, panel in ohlcv.items():
        print(f"{col}: {panel.shape[0]} days × {panel.shape[1]} symbols")
    return 0


def _cmd_availability(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    names = [n.strip() for n in args.names.split(",")] if args.names else None
    avail = cache.availability(names, s, e)
    if isinstance(avail, dict):
        for factor, dates in avail.items():
            available = sum(1 for v in dates.values() if v)
            total = len(dates)
            print(f"  {factor}: {available}/{total} days")
    return 0


def _cmd_list_cached(args) -> int:
    cache, s, e = _get_cache(args.start, args.end)
    available = cache.list_available(s, e)
    if available:
        print(f"Cached factors ({len(available)}):")
        for n in sorted(available):
            print(f"  {n}")
    else:
        print("No cached factors found")
    return 0


def _cmd_rank(args) -> int:
    from analysis_v2.evaluation.statistics import FactorEval

    cache, s, e = _get_cache(args.start, args.end)
    available = cache.list_available(s, e)
    if not available:
        print("No cached factors, cannot rank")
        return 1

    ohlcv = cache.load_market_panel(s, e)
    returns = ohlcv["close"].pct_change(5).shift(-5)
    results = []
    for name in sorted(available)[:200]:
        try:
            panel = cache.get(name, s, e)
            if panel.empty or panel.shape[0] < 20:
                continue
            ic = FactorEval.ic(panel, returns)
            if ic.empty:
                continue
            ic_mean = ic.mean()
            ic_ir = ic_mean / ic.std() if ic.std() > 1e-10 else 0
            results.append({"factor": name, "ic": ic_mean, "ir": ic_ir})
        except Exception:
            continue

    sort_by = "ic" if args.sort == "ic" else "ir"
    results.sort(key=lambda x: abs(x[sort_by]), reverse=True)

    print(f"\n{'Factor':<35} {'IC':>8} {'IR':>8}")
    print(f"{'':-<35} {'':-<8} {'':-<8}")
    for r in results[:args.limit]:
        print(f"{r['factor']:<35} {r['ic']:>8.4f} {r['ir']:>8.4f}")
    print(f"\n({len(results)} factors evaluated, showing top {min(args.limit, len(results))})")
    return 0


def _cmd_monitor(args) -> int:
    from pathlib import Path

    from analysis_v2.core.config import FACTOR_CACHE_DIR

    cache_dir = Path(FACTOR_CACHE_DIR)
    if not cache_dir.exists():
        print(f"Factor cache dir not found: {cache_dir}")
        return 1

    cache, s, e = _get_cache(args.start, args.end)
    available = cache.list_available(s, e)

    issues = []
    for name in available:
        panel = cache.get(name, s, e)
        if panel.empty:
            issues.append(f"  {name}: empty panel")
            continue
        nan_ratio = panel.isna().sum().sum() / (panel.shape[0] * panel.shape[1])
        if nan_ratio > 0.9:
            issues.append(f"  {name}: {nan_ratio:.0%} NaN")

    if issues:
        print(f"Issues ({len(issues)}):")
        for i in issues:
            print(i)
    else:
        print(f"All {len(available)} cached factors look healthy")
    return 0


def _write_panel(panel: pd.DataFrame, path: str, fmt: str) -> None:
    if fmt == "csv":
        panel.to_csv(path)
    elif fmt == "parquet":
        panel.to_parquet(path)
    print(f"Written to {path}")
