"""market index-analysis subcommand — `analysis-v2 market index-analysis`.

多周期收益/年化波动/最大回撤/估值概览（沪深300/中证500/中证1000 等）。

直接读 data_cache/market_data/daily/index_daily/ + index_daily_basic/，
FactorCache 不覆盖指数数据。
"""

from __future__ import annotations

import json
import logging
import sys
import unicodedata
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.cli_commands._console import out
from analysis_v2.core.config import MARKET_DATA_DIR

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)

# Friendly name → tushare index_code
INDEX_MAP: dict[str, str] = {
    "CSI300": "000300.SH",
    "CSI500": "000905.SH",
    "CSI1000": "000852.SH",
    "SSE50": "000016.SH",
    "SSE180": "000010.SH",
    "GEM": "399006.SZ",
    "SSE": "000001.SH",
    "SZSE": "399001.SZ",
    "CHINABONDS": "000012.SH",
}


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "index-analysis",
        help="指数概览：多周期收益/年化波动/最大回撤/PE/PB/换手率",
        description=(
            "读取本地 index_daily / index_daily_basic Parquet，"
            "输出各指数收益、波动、回撤、估值概览。"
        ),
    )
    p.add_argument(
        "--indices",
        type=str,
        default="CSI300,CSI500,CSI1000",
        help=(
            "逗号分隔的指数 friendly name（默认 CSI300,CSI500,CSI1000）。"
            f"支持: {', '.join(INDEX_MAP.keys())}  或直接传 index_code"
        ),
    )
    p.add_argument(
        "--periods",
        type=str,
        default="5,21,63",
        help="收益回看窗口（交易日，默认 5,21,63）",
    )
    p.add_argument(
        "--start",
        type=str,
        default=None,
        help="起始日期 YYYY-MM-DD（默认全部历史）",
    )
    p.add_argument(
        "--end",
        type=str,
        default=None,
        help="截止日期 YYYY-MM-DD（默认最新）",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="分析 INDEX_MAP 中全部指数",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 到 stdout",
    )
    p.set_defaults(handler=_cmd_index_analysis)


# ═══════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════
def _resolve_indices(arg: str, all_flag: bool) -> list[str]:  # noqa: FBT001
    if all_flag:
        return list(INDEX_MAP.values())
    codes: list[str] = []
    for tok in (s.strip() for s in arg.split(",")):
        if not tok:
            continue
        codes.append(INDEX_MAP.get(tok, tok))
    return codes


def _load_index_ohlcv(
    codes: list[str], start: str | None, end: str | None
) -> dict[str, pd.DataFrame]:
    """Load close series per index_code from index_daily parquet.

    Returns dict[index_code] -> pandas.DataFrame(date, close).
    """
    glob_path = str(MARKET_DATA_DIR / "daily" / "index_daily" / "*" / "*.parquet")
    placeholders = ",".join("?" for _ in codes)
    sql = (
        f"SELECT index_code, date, close FROM read_parquet('{glob_path}') "  # noqa: S608
        f"WHERE index_code IN ({placeholders})"
    )
    params: list[str] = list(codes)
    if start:
        sql += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if end:
        sql += " AND date <= CAST(? AS DATE)"
        params.append(end)
    try:
        # allowlisted: 指数行情读取（FactorCache 未覆盖指数，按 index_code 过滤）
        con = duckdb.connect()
        df = con.execute(sql, params).fetchdf()
        con.close()
    except Exception as e:  # pragma: no cover - fallback path
        logger.warning("duckdb read failed (%s), falling back to pd", e)
        # allowlisted: 指数行情读取 fallback（FactorCache 未覆盖指数）
        df = pd.read_parquet(glob_path)
        if codes:
            df = df[df["index_code"].isin(codes)]
        if start:
            df = df[df["date"] >= pd.to_datetime(start).date()]
        if end:
            df = df[df["date"] <= pd.to_datetime(end).date()]

    out_map: dict[str, pd.DataFrame] = {}
    if df is None or df.empty:
        return out_map
    for code, sub_df in df.sort_values("date").groupby("index_code"):
        clean_df = sub_df.dropna(subset=["close"])
        if not clean_df.empty:
            out_map[str(code)] = clean_df[["date", "close"]].reset_index(drop=True)
    return out_map


def _load_index_basic(
    codes: list[str], start: str | None, end: str | None
) -> dict[str, pd.DataFrame]:
    """Load latest valuation snapshot per index_code from index_daily_basic."""
    glob_path = str(MARKET_DATA_DIR / "daily" / "index_daily_basic" / "*" / "*.parquet")
    placeholders = ",".join("?" for _ in codes)
    sql = (
        f"SELECT index_code, date, pe, pb, total_mv, float_mv, turnover_rate "  # noqa: S608
        f"FROM read_parquet('{glob_path}') WHERE index_code IN ({placeholders})"
    )
    params: list[str] = list(codes)
    if start:
        sql += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if end:
        sql += " AND date <= CAST(? AS DATE)"
        params.append(end)
    try:
        # allowlisted: 指数估值读取（FactorCache 未覆盖指数 basic 表）
        con = duckdb.connect()
        df = con.execute(sql, params).fetchdf()
        con.close()
    except Exception as e:  # pragma: no cover - fallback path
        logger.warning("duckdb read basic failed (%s), falling back", e)
        # allowlisted: 指数估值读取 fallback
        df = pd.read_parquet(glob_path)
        if codes:
            df = df[df["index_code"].isin(codes)]
        if start:
            df = df[df["date"] >= pd.to_datetime(start).date()]
        if end:
            df = df[df["date"] <= pd.to_datetime(end).date()]

    out_map: dict[str, pd.DataFrame] = {}
    if df is None or df.empty:
        return out_map
    for code, sub_df in df.sort_values("date").groupby("index_code"):
        clean_df = sub_df.dropna(
            subset=["pe", "pb", "total_mv", "turnover_rate"], how="all"
        )
        if not clean_df.empty:
            out_map[str(code)] = clean_df.reset_index(drop=True)
    return out_map


# ═══════════════════════════════════════════════════════════════════════════
# 指标计算
# ═══════════════════════════════════════════════════════════════════════════
def _compute_metrics(
    ohlcv: pd.DataFrame, basic: pd.DataFrame | None, periods: list[int]
) -> dict:
    """Compute multi-period return, annualized vol, max drawdown, latest valuation."""
    df = ohlcv.sort_values("date").reset_index(drop=True).copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    if df.empty:
        return {}

    last_close = float(df["close"].iloc[-1])
    last_date = str(df["date"].iloc[-1])

    # multi-period returns (relative to last close, look back N trading days)
    rets: dict[str, float | None] = {}
    for p in periods:
        if len(df) > p:
            prev = float(df["close"].iloc[-1 - p])
            rets[f"ret_{p}d"] = (
                None if prev == 0 or np.isnan(prev) else (last_close / prev - 1.0)
            )
        else:
            rets[f"ret_{p}d"] = None

    # daily returns
    daily_ret = df["close"].pct_change().dropna()
    ann_vol = float(daily_ret.std() * np.sqrt(252)) if len(daily_ret) > 1 else None

    # max drawdown
    cummax = df["close"].cummax()
    dd = df["close"] / cummax - 1.0
    max_dd = float(dd.min()) if not dd.empty else None
    max_dd_end = str(df["date"].iloc[int(dd.idxmin())]) if max_dd is not None else None

    # valuation snapshot (latest valid row)
    val: dict[str, float | None] = {
        "pe": None,
        "pb": None,
        "total_mv": None,
        "turnover_rate": None,
    }
    if basic is not None and not basic.empty:
        latest = basic.dropna(
            subset=["pe", "pb", "total_mv", "turnover_rate"], how="all"
        )
        if not latest.empty:
            row = latest.iloc[-1]
            for k in val:
                v = row.get(k)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    val[k] = float(v) if pd.notna(v) else None

    val_out: dict[str, float] = {}
    for k, v in val.items():
        if v is None:
            continue
        val_out[f"val_{k}"] = round(v, 4) if k in ("pe", "pb", "turnover_rate") else v

    return {
        "last_date": last_date,
        "last_close": round(last_close, 4),
        **rets,
        "ann_vol": round(ann_vol, 4) if ann_vol is not None else None,
        "max_drawdown": round(max_dd, 4) if max_dd is not None else None,
        "max_drawdown_end": max_dd_end,
        **val_out,
    }


def _name_for(code: str) -> str:
    """Return friendly name or the code itself."""
    for k, v in INDEX_MAP.items():
        if v == code:
            return f"{k} ({code})"
    return code


# ═══════════════════════════════════════════════════════════════════════════
# 表格输出
# ═══════════════════════════════════════════════════════════════════════════
def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.2f}%"


def _fmt_num(x: float | None, digits: int = 4) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def _print_report(
    per_code: dict[str, dict], periods: list[int], all_dates: list[str]
) -> None:
    out("")
    out("=" * 72)
    out("  指数概览 (Index Analysis)")
    out("=" * 72)
    if all_dates:
        out(f"  数据范围: {all_dates[0]} → {all_dates[-1]}")
    out("")

    # ── returns table ───────────────────────────────────────────
    out("── 多周期收益 ──")
    header = ["指数", "最新价"] + [f"{p}d" for p in periods]
    rows: list[list[str]] = []
    for code, m in per_code.items():
        rows.append(
            [
                _name_for(code),
                _fmt_num(m.get("last_close"), 2),
                *[_fmt_pct(m.get(f"ret_{p}d")) for p in periods],
            ]
        )
    _print_aligned(header, rows)
    out("")

    # ── risk table ──────────────────────────────────────────────
    out("── 风险/回撤 ──")
    header = ["指数", "年化波动", "最大回撤", "回撤截止"]
    rows = []
    for code, m in per_code.items():
        rows.append(
            [
                _name_for(code),
                _fmt_pct(m.get("ann_vol")),
                _fmt_pct(m.get("max_drawdown")),
                m.get("max_drawdown_end") or "—",
            ]
        )
    _print_aligned(header, rows)
    out("")

    # ── valuation table ─────────────────────────────────────────
    has_val = any(
        m.get("val_pe") is not None or m.get("val_pb") is not None
        for m in per_code.values()
    )
    if has_val:
        out("── 估值 (index_daily_basic 最新有效值) ──")
        header = ["指数", "PE", "PB", "总市值", "换手率"]
        rows = []
        for code, m in per_code.items():
            tmv = m.get("val_total_mv")
            tmv_str = f"{tmv / 1e12:.2f}万亿" if tmv is not None else "—"
            rows.append(
                [
                    _name_for(code),
                    _fmt_num(m.get("val_pe"), 2),
                    _fmt_num(m.get("val_pb"), 2),
                    tmv_str,
                    _fmt_pct(m.get("val_turnover_rate")),
                ]
            )
        _print_aligned(header, rows)
        out("")

    out("=" * 72)
    out("")


def _print_aligned(header: list[str], rows: list[list[str]]) -> None:
    """Simple monospace-aligned table (handles CJK width crudely)."""

    def w(s: str) -> int:
        return sum(
            2 if unicodedata.east_asian_width(ch) in ("F", "W", "A") else 1
            for ch in str(s)
        )

    def pad(s: str, width: int) -> str:
        return str(s) + " " * max(0, width - w(s))

    cols = len(header)
    widths = [w(str(c)) for c in header]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], w(str(cell)))

    out("  ".join(pad(str(header[i]), widths[i]) for i in range(cols)))
    out("  ".join("-" * widths[i] for i in range(cols)))
    for r in rows:
        out("  ".join(pad(str(r[i]), widths[i]) for i in range(cols)))


# ═══════════════════════════════════════════════════════════════════════════
# Handler
# ═══════════════════════════════════════════════════════════════════════════
def _cmd_index_analysis(args: argparse.Namespace) -> int:
    codes = _resolve_indices(args.indices, args.all)
    if not codes:
        print("Error: no indices specified", file=sys.stderr)
        return 1

    periods = [int(p) for p in args.periods.split(",") if p.strip().isdigit()]
    if not periods:
        periods = [5, 21, 63]

    ohlcv_map = _load_index_ohlcv(codes, args.start, args.end)
    basic_map = _load_index_basic(codes, args.start, args.end)

    if not ohlcv_map:
        print(
            f"Error: no index_daily data for {codes} "
            f"(start={args.start}, end={args.end})",
            file=sys.stderr,
        )
        return 1

    per_code: dict[str, dict] = {}
    all_dates: list[str] = []
    for code in codes:
        if code not in ohlcv_map:
            logger.warning("missing OHLCV for %s", code)
            continue
        per_code[code] = _compute_metrics(ohlcv_map[code], basic_map.get(code), periods)
        sub_ohlcv = ohlcv_map[code]
        try:
            ds = [str(d) for d in sub_ohlcv["date"].tolist()]
            if ds:
                all_dates.extend(ds)
        except Exception:  # pragma: no cover
            logger.debug("date extraction failed for %s", code, exc_info=True)

    all_dates = sorted(set(all_dates))

    if args.json:
        payload = {
            "indices": [
                {"index_code": c, "friendly": _name_for(c), **m}
                for c, m in per_code.items()
            ],
            "periods": periods,
            "data_range": {
                "start": all_dates[0] if all_dates else None,
                "end": all_dates[-1] if all_dates else None,
            },
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return 0

    _print_report(per_code, periods, all_dates)
    return 0
