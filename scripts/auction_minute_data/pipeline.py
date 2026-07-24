"""集合竞价前向采集与数据源能力审计。

本目录故意不修改 analysis_v2 核心数据路由：该管道需要记录 source、captured_at
和 lineage，先以研究脚本形态验证口径，再决定是否提升为正式数据表。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd
import requests

from analysis_v2.core.config import ALL_SYMBOLS_FILE, MARKET_DATA_DIR
from analysis_v2.data.akshare_adapter import get_market_spot_em
from analysis_v2.data.baostock_adapter import BaoStockDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data.router import AutoDataSource
from analysis_v2.data.tushare_adapter import TushareDataSource

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
AUCTION_DIR = MARKET_DATA_DIR / "auction_snapshot"
PROBE_SYMBOLS = ("000001.SZ", "600000.SH", "300750.SZ", "688981.SH", "830799.BJ")
LOG = logging.getLogger(__name__)
_EM_URL = "https://82.push2.eastmoney.com/api/qt/clist/get"
_EM_PARAMS = {
    "pz": "100", "po": "1", "np": "1", "ut": "bd1d9ddb04089700cf9c27f6f7426281",
    "fltt": "2", "invt": "2", "fid": "f12",
    "fs": "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048",
    "fields": "f2,f3,f4,f5,f6,f12,f13,f14,f17,f18",
}


def fetch_eastmoney_fast(*, date: str, workers: int = 8, timeout: float = 5.0) -> pd.DataFrame:
    """并发拉取东方财富全 A 快照，绕开 AKShare 的串行分页超时。"""
    del date  # endpoint is real-time; date is retained for the provider contract

    def fetch_page(page: int) -> list[dict[str, Any]]:
        params = {**_EM_PARAMS, "pn": str(page)}
        response = requests.get(_EM_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json().get("data") or {}
        return payload.get("diff") or []

    first = fetch_page(1)
    first_response_total = len(first)
    # Re-read metadata only when page one has rows; the endpoint caps pz at 100.
    metadata = requests.get(_EM_URL, params={**_EM_PARAMS, "pn": "1"}, timeout=timeout)
    metadata.raise_for_status()
    total = int((metadata.json().get("data") or {}).get("total") or first_response_total)
    pages = range(2, (total + 99) // 100 + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        page_rows = list(executor.map(fetch_page, pages))
    rows = first + [row for page in page_rows for row in page]
    columns = ["price", "pct_change", "change", "volume", "amount", "symbol_code", "market",
               "name", "open_price", "prev_close"]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame()
    frame = frame.rename(columns={f"f{field}": column for field, column in zip(
        (2, 3, 4, 5, 6, 12, 13, 14, 17, 18), columns, strict=True
    )})
    frame["symbol"] = frame["symbol_code"].astype(str).str.zfill(6)
    code = frame["symbol"]
    frame["symbol"] = code + ".SZ"
    frame.loc[code.str.startswith(("6", "68")), "symbol"] = code + ".SH"
    frame.loc[code.str.startswith(("4", "8", "92")), "symbol"] = code + ".BJ"
    return frame.drop(columns=["symbol_code", "market"], errors="ignore")


def normalize_snapshot(frame: pd.DataFrame, *, trade_date: str,
                       captured_at: str, source: str) -> pd.DataFrame:
    """将全市场快照列归一化为稳定的研究字段。"""
    if frame is None or frame.empty:
        return pd.DataFrame()
    aliases = {
        "代码": "symbol", "股票代码": "symbol", "ts_code": "symbol",
        "名称": "name", "股票名称": "name", "最新价": "price",
        "现价": "price", "close": "price", "trade": "price",
        "成交量": "volume", "成交额": "amount", "vol": "volume",
        "pct_chg": "pct_change", "change_pct": "pct_change", "涨跌幅": "pct_change", "涨跌": "change",
        "涨停价": "limit_up",
        "跌停价": "limit_down", "open": "open_price", "开盘": "open_price",
    }
    df = frame.rename(columns={k: v for k, v in aliases.items() if k in frame})
    if "symbol" not in df:
        return pd.DataFrame()
    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    for col in ("price", "volume", "amount", "pct_change", "change", "limit_up", "limit_down", "open_price"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trade_date"] = trade_date
    df["captured_at"] = captured_at
    df["source"] = source
    df["lineage"] = "forward_capture"
    if "is_limit_up" not in df:
        df["is_limit_up"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    if "is_limit_down" not in df:
        df["is_limit_down"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    if "limit_up" in df and "price" in df:
        df["is_limit_up"] = (df["price"] - df["limit_up"]).abs() <= 1e-6
    if "limit_down" in df and "price" in df:
        df["is_limit_down"] = (df["price"] - df["limit_down"]).abs() <= 1e-6
    return df.drop_duplicates(subset=["symbol"], keep="last")


def write_partition(frame: pd.DataFrame, trade_date: str, capture_label: str) -> Path:
    """写入单日分区；不删除既有分区或数据。"""
    target = AUCTION_DIR / f"trade_date={trade_date}"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{capture_label}.parquet"
    frame.to_parquet(path, index=False)
    return path


def summarize_probe(result: dict[str, Any]) -> dict[str, Any]:
    """把逐标的探测结果压缩成 D0 可读的覆盖率摘要。"""
    summary: dict[str, Any] = {}
    for source, details in result.get("sources", {}).items():
        source_summary: dict[str, Any] = {"available": details.get("available", False)}
        for kind in ("auction", "minute_5min"):
            observations = details.get(kind, {})
            ok = sum(item.get("status") == "ok" for item in observations.values())
            total = len(observations)
            source_summary[kind] = {"ok": ok, "total": total,
                                    "coverage": round(ok / total, 3) if total else 0.0}
        summary[source] = source_summary
    return summary


def collect_snapshot(  # noqa: PLR0913
    trade_date: str, *, capture_label: str,
    source: AutoDataSource | None = None,
    fetch: Callable[..., pd.DataFrame] | None = None,
    max_attempts: int = 2,
    retry_delay_seconds: float = 5.0,
    source_name: str = "market_spot",
) -> dict[str, Any]:
    """采集一次全市场快照并返回可审计摘要。"""
    captured_at = datetime.now(SH_TZ).isoformat()
    fetcher = fetch or (source or AutoDataSource()).get_market_spot
    raw: pd.DataFrame | None = None
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            raw = fetcher(date=trade_date)
            if raw is not None and not raw.empty:
                break
            LOG.warning("auction snapshot returned no data: date=%s label=%s attempt=%d/%d",
                        trade_date, capture_label, attempt, max_attempts)
        except Exception as exc:
            last_error = exc
            LOG.exception("auction snapshot failed: date=%s label=%s attempt=%d/%d",
                          trade_date, capture_label, attempt, max_attempts)
        if attempt < max_attempts:
            time.sleep(retry_delay_seconds)
    frame = normalize_snapshot(raw, trade_date=trade_date,
                               captured_at=captured_at, source=source_name)
    if frame.empty:
        status = "error" if last_error is not None else "no_data"
        result: dict[str, Any] = {"trade_date": trade_date, "capture_label": capture_label,
                                  "captured_at": captured_at, "rows": 0, "status": status}
        if last_error is not None:
            result["error_type"] = type(last_error).__name__
            result["error"] = str(last_error)
        return result
    frame["capture_label"] = capture_label
    path = write_partition(frame, trade_date, capture_label)
    expected = _expected_symbol_count()
    return {"trade_date": trade_date, "capture_label": capture_label,
            "captured_at": captured_at, "rows": len(frame),
            "expected_symbols": expected,
            "coverage": round(len(frame) / expected, 4) if expected else None,
            "path": str(path), "status": "ok"}


def _expected_symbol_count() -> int | None:
    """读取仓库股票清单作为覆盖率分母；缺失时明确返回 None。"""
    if not ALL_SYMBOLS_FILE.exists():
        return None
    symbols = {
        line.strip().upper().split(".", maxsplit=1)[0]
        for line in ALL_SYMBOLS_FILE.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    return len(symbols)


def audit_sources() -> dict[str, Any]:
    """输出 D0 静态能力盘点，不调用外部网络。"""
    candidates = {
        "baostock_5min": {"auction": "unknown", "minute": "adapter_available", "history": "unknown"},
        "tushare": {"auction": "stk_auction_if_token_and_points", "minute": "stk_mins_if_token_and_points", "history": "provider_contract_required"},
        "akshare": {"auction": "unsupported_in_adapter", "minute": "recent_or_em_history", "history": "provider_contract_required"},
        "realtime_snapshot": {"auction": "forward_only", "minute": "forward_only", "history": "none"},
    }
    return {"generated_at": datetime.now(SH_TZ).isoformat(), "candidates": candidates,
            "decision": "forward_go; historical_go_no_go_pending_live_probe"}


def _probe_one(fetcher: Callable[..., pd.DataFrame], **kwargs: Any) -> dict[str, Any]:
    """运行单个源探测并把异常转成报告数据。"""
    started = datetime.now(SH_TZ)
    try:
        frame = fetcher(**kwargs)
        return {"status": "ok" if frame is not None and not frame.empty else "no_data",
                "rows": 0 if frame is None else len(frame),
                "elapsed_seconds": round((datetime.now(SH_TZ) - started).total_seconds(), 2)}
    except Exception as exc:  # probe must report source failure, not abort all sources
        return {"status": "error", "error_type": type(exc).__name__,
                "error": str(exc), "elapsed_seconds": round(
                    (datetime.now(SH_TZ) - started).total_seconds(), 2)}


def probe_sources(trade_date: str, *, symbols: tuple[str, ...] = PROBE_SYMBOLS) -> dict[str, Any]:
    """对已实现的源做小样本 live probe；不写 data_cache。"""
    results: dict[str, Any] = {"generated_at": datetime.now(SH_TZ).isoformat(),
                               "trade_date": trade_date, "symbols": list(symbols),
                               "sources": {}}
    source_specs: list[tuple[str, Any]] = [
        ("eastmoney", EastMoneyDataSource()),
        ("baostock", BaoStockDataSource()),
        ("tushare", TushareDataSource()),
    ]
    for name, provider in source_specs:
        source_result: dict[str, Any] = {"available": bool(provider.is_available())}
        if source_result["available"]:
            source_result["auction"] = {
                symbol: _probe_one(provider.get_call_auction, symbol=symbol, date=trade_date)
                for symbol in symbols
            }
            source_result["minute_5min"] = {
                symbol: _probe_one(provider.get_stock_minute, symbol=symbol,
                                   date=trade_date, freq="5min")
                for symbol in symbols
            }
        results["sources"][name] = source_result
    results["decision"] = "forward_go; use probe results to set historical depth and coverage"
    results["summary"] = summarize_probe(results)
    return results


def probe_minute_history(
    provider: Any, *, requested_dates: tuple[str, ...],
    symbols: tuple[str, ...] = PROBE_SYMBOLS,
) -> dict[str, Any]:
    """检查分钟接口实际返回的日期范围，不把请求参数当作历史深度。"""
    result: dict[str, Any] = {"generated_at": datetime.now(SH_TZ).isoformat(),
                              "requested_dates": list(requested_dates), "symbols": list(symbols),
                              "observations": {}}
    for symbol in symbols:
        observations = []
        for requested_date in requested_dates:
            outcome = _probe_one(provider.get_stock_minute, symbol=symbol,
                                 date=requested_date, freq="5min")
            observations.append({"requested_date": requested_date, **outcome})
            if outcome["status"] == "ok":
                frame = provider.get_stock_minute(symbol=symbol, date=requested_date, freq="5min")
                if frame is not None and not frame.empty:
                    index = pd.to_datetime(frame.index, errors="coerce").dropna()
                    observations[-1]["actual_min"] = index.min().isoformat()
                    observations[-1]["actual_max"] = index.max().isoformat()
                    observations[-1]["requested_date_rows"] = int(
                        (index.date == pd.Timestamp(requested_date).date()).sum()
                    )
        result["observations"][symbol] = observations
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="集合竞价/分钟数据管道工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="输出 D0 源能力盘点")
    probe = sub.add_parser("probe", help="小样本实测数据源，不写缓存")
    probe.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    history = sub.add_parser("history-probe", help="探测分钟接口实际历史日期范围，不写缓存")
    history.add_argument("--source", choices=("eastmoney", "tushare"), default="eastmoney")
    history.add_argument("--dates", nargs="+", default=("2024-01-02", "2025-01-02", "2026-07-23"))
    collect = sub.add_parser("collect", help="采集一次全市场快照")
    collect.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    collect.add_argument("--label", choices=("auction_0925", "open_0930"), required=True)
    collect.add_argument("--provider", choices=("router", "eastmoney_fast", "eastmoney_em"), default="eastmoney_fast")
    collect.add_argument("--retry-delay", type=float, default=5.0, help="失败重试间隔秒数")
    args = parser.parse_args()
    if args.command == "audit":
        result = audit_sources()
    elif args.command == "probe":
        result = probe_sources(args.date)
    elif args.command == "history-probe":
        provider = EastMoneyDataSource() if args.source == "eastmoney" else TushareDataSource()
        result = probe_minute_history(provider, requested_dates=tuple(args.dates))
    else:
        fetch = (
            fetch_eastmoney_fast if args.provider == "eastmoney_fast"
            else get_market_spot_em if args.provider == "eastmoney_em" else None
        )
        result = collect_snapshot(args.date, capture_label=args.label,
                                  fetch=fetch,
                                  source_name=args.provider,
                                  retry_delay_seconds=args.retry_delay)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "ok") in ("ok", "no_data") else 1


if __name__ == "__main__":
    raise SystemExit(main())
