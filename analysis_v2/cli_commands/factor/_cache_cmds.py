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

# `factor monitor` 的判定阈值。取值依据见 _cmd_monitor 里的注释：坏缓存实测
# 覆盖率 0.2%、诚实 NaN 99.8%、冻结比 88%~100%，正常批算应当远离这些数字。
_MIN_SYMBOL_COVERAGE = 0.5
_MAX_NAN_RATIO = 0.9
_MAX_FROZEN_RATIO = 0.5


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


def partial_cache_hint() -> str | None:
    """缓存里只有 `_partial_*` 时的提示语；没有就返回 None。

    小样本批算（行数 < 阈值）会被 small-universe guard 重定向成
    `_partial_factors_*.parquet`，**不覆盖全市场正式文件**——这是刻意保护
    （见 docs/reference/data_sync_runbook.md §9.3）。但 `FactorCache` 的
    `list_available()`/`get()` 只认正式的 `factors_*.parquet`，于是刚算完的
    因子在它们眼里等于不存在，报出来是"空面板 / 没数据"，很容易被误判成
    上游缺数据（`eval diagnose` 就会建议"跑 data sync backfill"，方向全错）。
    """
    from pathlib import Path  # noqa: PLC0415

    from analysis_v2.core.config import FACTOR_CACHE_DIR  # noqa: PLC0415

    root = Path(FACTOR_CACHE_DIR)
    if not root.exists():
        return None
    n = sum(1 for _ in root.rglob("_partial_factors_*.parquet"))
    if not n:
        return None
    return (
        f"注意：因子缓存里有 {n} 个 `_partial_*.parquet`，但没有对应的正式文件。"
        f"小样本批算会被 small-universe guard 重定向到这里以免覆盖全市场文件"
        f"（见 docs/reference/data_sync_runbook.md §9.3），而 FactorCache 只认"
        f"正式的 `factors_*.parquet`——所以这里报的「没数据」可能是这个原因，"
        f"不一定是上游缺数。"
    )


def panel_health_issues(name: str, panel: pd.DataFrame, n_universe: int) -> list[str]:
    """一个因子面板的健康问题清单（空 = 健康）。

    `n_universe` 是**缓存文件里的 symbol 总数**，不是面板自己的列数——这是
    整个检查的关键。见 `_cmd_monitor` 里的说明。
    """
    if panel.empty:
        return [f"  {name}: empty panel"]

    if n_universe:
        coverage = panel.shape[1] / n_universe
        if coverage < _MIN_SYMBOL_COVERAGE:
            return [
                f"  {name}: 只覆盖 {panel.shape[1]}/{n_universe} 只 "
                f"({coverage:.1%})——缓存里其余 symbol 全是 NaN"
            ]

    denom = panel.shape[0] * (n_universe or panel.shape[1])
    nan_ratio = 1 - panel.notna().sum().sum() / denom
    if nan_ratio > _MAX_NAN_RATIO:
        return [f"  {name}: {nan_ratio:.0%} NaN（按全 universe 算）"]

    # 值在日期间不动 = 算错了或者写进去的是陈旧快照。坏缓存里 ema_* 系列的
    # 冻结比是 100%，纯 NaN 比例检查一条都发现不了。
    if panel.shape[0] > 1:
        unchanged = float((panel.diff().iloc[1:].abs().sum(axis=1) == 0).mean())
        if unchanged > _MAX_FROZEN_RATIO:
            return [
                f"  {name}: {unchanged:.0%} 的相邻交易日取值完全不变——"
                f"疑似陈旧缓存或计算未真正执行"
            ]
    return []


def _cmd_monitor(args) -> int:
    from pathlib import Path

    from analysis_v2.core.config import FACTOR_CACHE_DIR

    cache_dir = Path(FACTOR_CACHE_DIR)
    if not cache_dir.exists():
        print(f"Factor cache dir not found: {cache_dir}")
        return 1

    cache, s, e = _get_cache(args.start, args.end)
    available = cache.list_available(s, e)

    # 分母必须是缓存文件里的 symbol universe，不能是透视面板自己的列数。
    # 2026-08-14 实测：整个 factors/ 缓存每个因子只有 4/1992 只有值、且取值
    # 在 120 个日期里基本冻结，而这里原来报的是 "All 25 cached factors look
    # healthy"——因为 `cache.get()` 返回的面板早就把全 NaN 的 symbol 丢掉了，
    # `panel.isna()` 算出来是 0%。分母错了，检查就成了摆设。
    universe = cache.symbol_universe(s, e)
    n_universe = len(universe)

    # 一个因子都没检查过 ≠ 健康。原来这里会打印
    # `All 0 cached factors look healthy` 然后 return 0——空集上的全称命题恒真，
    # 跟"检查过了，都没问题"在输出和退出码上完全一样。
    #
    # 2026-08-14 实测触发路径：小样本批算（31 只 < 1000 行阈值）被
    # small-universe guard 重定向成 `_partial_*.parquet`，而 `list_available`
    # 只认正式的 `factors_*.parquet`，于是明明刚算出 243 个交易日 × 66 个因子，
    # monitor 说 "All 0 ... healthy"。
    if not available:
        print(
            f"{s} ~ {e} 区间内没有任何正式因子缓存可检查——**没有检查通过，是无可检查**。"
        )
        hint = partial_cache_hint()
        print(hint or "先跑 `analysis-v2 factor factor-batch` 生成因子缓存。")
        return 1

    issues = []
    for name in available:
        issues.extend(panel_health_issues(name, cache.get(name, s, e), n_universe))

    if issues:
        print(f"Issues ({len(issues)}/{len(available)}), universe={n_universe}:")
        for i in issues:
            print(i)
        return 1
    print(f"All {len(available)} cached factors look healthy (universe={n_universe})")
    return 0


def _write_panel(panel: pd.DataFrame, path: str, fmt: str) -> None:
    if fmt == "csv":
        panel.to_csv(path)
    elif fmt == "parquet":
        panel.to_parquet(path)
    print(f"Written to {path}")
