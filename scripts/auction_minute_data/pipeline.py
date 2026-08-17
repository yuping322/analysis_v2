"""集合竞价前向采集与数据源能力审计。

本目录故意不修改 analysis_v2 核心数据路由：该管道需要记录 source、captured_at
和 lineage，先以研究脚本形态验证口径，再决定是否提升为正式数据表。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import requests

from analysis_v2.core.config import ALL_SYMBOLS_FILE, MARKET_DATA_DIR
from analysis_v2.data.context import DataSourceContext

# 2026-08-11：akshare_adapter.get_market_spot_em / eastmoney_adapter.
# EastMoneyDataSource / tushare_adapter.TushareDataSource 随这三个文件
# 按用户指示直接删除，不迁移——本文件里三者只用于诊断性的 probe/
# history-probe 子命令和 --provider eastmoney_em 选项，不在每日实际采集
# 的主链路（collect --provider tencent/eastmoney_fast，走下面独立的
# fetch_tencent_batch/fetch_eastmoney_fast，不依赖这三个 adapter）上。
# 见下方 probe_sources/main() 的对应改动。

if TYPE_CHECKING:
    from collections.abc import Callable

SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
AUCTION_DIR = MARKET_DATA_DIR / "auction_snapshot"
PROBE_SYMBOLS = ("000001.SZ", "600000.SH", "300750.SZ", "688981.SH", "830799.BJ")
LOG = logging.getLogger(__name__)
_EM_URL = "https://82.push2.eastmoney.com/api/qt/clist/get"
_EM_PARAMS = {
    "pz": "100",
    "po": "1",
    "np": "1",
    "ut": "bd1d9ddb04089700cf9c27f6f7426281",
    "fltt": "2",
    "invt": "2",
    "fid": "f12",
    "fs": "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048",
    "fields": "f2,f3,f4,f5,f6,f12,f13,f14,f17,f18",
}
_TENCENT_URL = "https://qt.gtimg.cn/q="
_TENCENT_HEADERS = {"Referer": "https://gu.qq.com/"}


def _quote_symbols() -> list[str]:
    """读取全 A 清单并转换为腾讯行情前缀。"""
    if not ALL_SYMBOLS_FILE.exists():
        return []
    prefixes = {"SH": "sh", "SZ": "sz", "BJ": "bj"}
    symbols = set()
    for line in ALL_SYMBOLS_FILE.read_text().splitlines():
        value = line.strip().upper()
        if not value or value.startswith("#") or "." not in value:
            continue
        code, exchange = value.split(".", maxsplit=1)
        if exchange in prefixes:
            symbols.add(prefixes[exchange] + code)
    return sorted(symbols)


def fetch_tencent_batch(
    *,
    date: str,
    batch_size: int = 500,
    workers: int = 12,
    timeout: float = 8.0,
) -> pd.DataFrame:
    """通过腾讯批量报价接口并发拉取沪深京全市场快照。"""
    del date  # endpoint is real-time; date is retained for the provider contract
    symbols = _quote_symbols()
    batches = [symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)]

    def fetch_batch(batch: list[str]) -> list[dict[str, Any]]:
        response = requests.get(
            _TENCENT_URL + ",".join(batch), timeout=timeout, headers=_TENCENT_HEADERS
        )
        response.raise_for_status()
        text = response.content.decode("gbk", errors="replace")
        rows = []
        for match in re.finditer(r'v_(?:sh|sz|bj)\d+="([^"]*)";', text):
            fields = match.group(1).split("~")
            if len(fields) <= 48 or not fields[2]:
                continue
            code = fields[2].zfill(6)
            exchange = (
                "SH"
                if code.startswith(("6", "68"))
                else ("BJ" if code.startswith(("4", "8", "92")) else "SZ")
            )
            rows.append(
                {
                    "symbol": f"{code}.{exchange}",
                    "name": fields[1],
                    "price": fields[3],
                    "prev_close": fields[4],
                    "open_price": fields[5],
                    "volume": pd.to_numeric(fields[36], errors="coerce") * 100,
                    "amount": pd.to_numeric(fields[57], errors="coerce") * 10_000
                    if len(fields) > 57
                    else pd.NA,
                    "quote_time": fields[30],
                    "change": fields[31],
                    "pct_change": fields[32],
                    "high": fields[33],
                    "low": fields[34],
                    "limit_up": fields[47],
                    "limit_down": fields[48],
                }
            )
        return rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        batch_rows = list(executor.map(fetch_batch, batches))
    return pd.DataFrame([row for rows in batch_rows for row in rows])


def fetch_eastmoney_fast(
    *, date: str, workers: int = 8, timeout: float = 5.0
) -> pd.DataFrame:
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
    total = int(
        (metadata.json().get("data") or {}).get("total") or first_response_total
    )
    pages = range(2, (total + 99) // 100 + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        page_rows = list(executor.map(fetch_page, pages))
    rows = first + [row for page in page_rows for row in page]
    columns = [
        "price",
        "pct_change",
        "change",
        "volume",
        "amount",
        "symbol_code",
        "market",
        "name",
        "open_price",
        "prev_close",
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame()
    frame = frame.rename(
        columns={
            f"f{field}": column
            for field, column in zip(
                (2, 3, 4, 5, 6, 12, 13, 14, 17, 18), columns, strict=True
            )
        }
    )
    frame["symbol"] = frame["symbol_code"].astype(str).str.zfill(6)
    code = frame["symbol"]
    frame["symbol"] = code + ".SZ"
    frame.loc[code.str.startswith(("6", "68")), "symbol"] = code + ".SH"
    frame.loc[code.str.startswith(("4", "8", "92")), "symbol"] = code + ".BJ"
    return frame.drop(columns=["symbol_code", "market"], errors="ignore")


def normalize_snapshot(
    frame: pd.DataFrame, *, trade_date: str, captured_at: str, source: str
) -> pd.DataFrame:
    """将全市场快照列归一化为稳定的研究字段。"""
    if frame is None or frame.empty:
        return pd.DataFrame()
    aliases = {
        "代码": "symbol",
        "股票代码": "symbol",
        "ts_code": "symbol",
        "名称": "name",
        "股票名称": "name",
        "最新价": "price",
        "现价": "price",
        "close": "price",
        "trade": "price",
        "成交量": "volume",
        "成交额": "amount",
        "vol": "volume",
        "pct_chg": "pct_change",
        "change_pct": "pct_change",
        "涨跌幅": "pct_change",
        "涨跌": "change",
        "涨停价": "limit_up",
        "跌停价": "limit_down",
        "open": "open_price",
        "开盘": "open_price",
        "quote_time": "source_quote_time",
    }
    df = frame.rename(columns={k: v for k, v in aliases.items() if k in frame})
    if "symbol" not in df:
        return pd.DataFrame()
    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    for col in (
        "price",
        "prev_close",
        "open_price",
        "high",
        "low",
        "volume",
        "amount",
        "pct_change",
        "change",
        "limit_up",
        "limit_down",
    ):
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
            source_summary[kind] = {
                "ok": ok,
                "total": total,
                "coverage": round(ok / total, 3) if total else 0.0,
            }
        summary[source] = source_summary
    return summary


def collect_snapshot(
    trade_date: str,
    *,
    capture_label: str,
    source: object | None = None,
    fetch: Callable[..., pd.DataFrame] | None = None,
    max_attempts: int = 2,
    retry_delay_seconds: float = 5.0,
    source_name: str = "market_spot",
) -> dict[str, Any]:
    """采集一次全市场快照并返回可审计摘要。"""
    captured_at = datetime.now(SH_TZ).isoformat()
    fetcher = fetch or (source or DataSourceContext.get_data_source()).get_market_spot
    raw: pd.DataFrame | None = None
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            raw = fetcher(date=trade_date)
            if raw is not None and not raw.empty:
                break
            LOG.warning(
                "auction snapshot returned no data: date=%s label=%s attempt=%d/%d",
                trade_date,
                capture_label,
                attempt,
                max_attempts,
            )
        except Exception as exc:
            last_error = exc
            LOG.exception(
                "auction snapshot failed: date=%s label=%s attempt=%d/%d",
                trade_date,
                capture_label,
                attempt,
                max_attempts,
            )
        if attempt < max_attempts:
            time.sleep(retry_delay_seconds)
    frame = normalize_snapshot(
        raw, trade_date=trade_date, captured_at=captured_at, source=source_name
    )
    if frame.empty:
        status = "error" if last_error is not None else "no_data"
        result: dict[str, Any] = {
            "trade_date": trade_date,
            "capture_label": capture_label,
            "captured_at": captured_at,
            "rows": 0,
            "status": status,
        }
        if last_error is not None:
            result["error_type"] = type(last_error).__name__
            result["error"] = str(last_error)
        return result
    frame["capture_label"] = capture_label
    path = write_partition(frame, trade_date, capture_label)
    expected = _expected_symbol_count()
    return {
        "trade_date": trade_date,
        "capture_label": capture_label,
        "captured_at": captured_at,
        "rows": len(frame),
        "expected_symbols": expected,
        "coverage": round(len(frame) / expected, 4) if expected else None,
        "path": str(path),
        "status": "ok",
    }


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
        "baostock_5min": {
            "auction": "unknown",
            "minute": "adapter_available",
            "history": "unknown",
        },
        "tushare": {
            "auction": "stk_auction_if_token_and_points",
            "minute": "stk_mins_if_token_and_points",
            "history": "provider_contract_required",
        },
        "akshare": {
            "auction": "unsupported_in_adapter",
            "minute": "recent_or_em_history",
            "history": "provider_contract_required",
        },
        "realtime_snapshot": {
            "auction": "forward_only",
            "minute": "forward_only",
            "history": "none",
        },
    }
    return {
        "generated_at": datetime.now(SH_TZ).isoformat(),
        "candidates": candidates,
        "decision": "forward_go; historical_go_no_go_pending_live_probe",
    }


def preflight() -> dict[str, Any]:
    """开盘前 30 分钟可调用：tencent reachability + 写盘目标可用性。"""
    checks: dict[str, Any] = {"generated_at": datetime.now(SH_TZ).isoformat()}
    quote_count = len(_quote_symbols())
    checks["all_symbols"] = {
        "path": str(ALL_SYMBOLS_FILE),
        "quote_symbols": quote_count,
        "ok": bool(ALL_SYMBOLS_FILE.exists()) and quote_count > 0,
    }
    target = AUCTION_DIR
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".preflight_probe.tmp"
        probe.write_text("ok")
        probe.unlink()
        writable = True
    except OSError as exc:
        writable = False
        checks["write_error"] = str(exc)
    checks["auction_snapshot_dir"] = {
        "path": str(target),
        "writable": writable,
        "ok": writable,
    }
    tencent_started = time.time()
    try:
        sample = requests.get(
            _TENCENT_URL + "sh600000,sz000001,bj920001",
            timeout=5.0,
            headers=_TENCENT_HEADERS,
        )
        sample.raise_for_status()
        body = sample.content.decode("gbk", errors="replace")
        rows = re.findall(r'v_(?:sh|sz|bj)\d+="[^"]*";', body)
        tencent_ok = len(rows) >= 3 and "v_sh600000" in body
    except Exception as exc:  # preflight must report network issues, not abort
        tencent_ok = False
        checks["tencent_error"] = type(exc).__name__ + ": " + str(exc)
        rows = []
    checks["tencent"] = {
        "url": _TENCENT_URL,
        "referer": _TENCENT_HEADERS["Referer"],
        "rows_returned": len(rows),
        "elapsed_seconds": round(time.time() - tencent_started, 2),
        "ok": tencent_ok,
    }
    checks["ready"] = all(
        checks[key]["ok"] for key in ("all_symbols", "auction_snapshot_dir", "tencent")
    )
    return checks


# 期望每日采集的两个标签；缺任一即视为 partial
EXPECTED_LABELS = ("auction_0925", "open_0930")


def _expected_trading_days(start: str, end: str) -> list[str]:
    """周一~周五视为交易日；不剔除节假日，简单近似。"""
    span = pd.date_range(start=start, end=end, freq="B")
    return [d.strftime("%Y-%m-%d") for d in span]


def daily_check(
    *,
    start: str | None = None,
    end: str | None = None,
    expected_coverage: float = 0.95,
    root: Path | None = None,
) -> dict[str, Any]:
    """扫描 auction_snapshot 分区，输出缺日/部分采集的清单。"""
    root = root or AUCTION_DIR
    if not root.exists():
        return {
            "generated_at": datetime.now(SH_TZ).isoformat(),
            "status": "no_data",
            "range": {"start": None, "end": None, "expected_trading_days": 0},
            "expected_coverage": expected_coverage,
            "captured_full_ratio": 0.0,
            "captured_full": [],
            "captured_partial": [],
            "missing": [],
            "out_of_range_dates": [],
        }
    partitions: dict[str, list[str]] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not child.name.startswith("trade_date="):
            continue
        date_str = child.name.replace("trade_date=", "")
        labels = sorted(p.stem for p in child.glob("*.parquet"))
        partitions[date_str] = labels
    all_dates = sorted(partitions)
    if start is None:
        start = all_dates[0] if all_dates else "1900-01-01"
    if end is None:
        end = all_dates[-1] if all_dates else "2999-12-31"
    expected = _expected_trading_days(start, end)
    full, partial, missing = [], [], []
    for date_str in expected:
        labels = partitions.get(date_str, [])
        present = [label for label in EXPECTED_LABELS if label in labels]
        if len(present) == len(EXPECTED_LABELS):
            full.append(date_str)
        elif present:
            partial.append(
                {
                    "date": date_str,
                    "present": present,
                    "missing": [lbl for lbl in EXPECTED_LABELS if lbl not in present],
                }
            )
        else:
            missing.append(date_str)
    captured_full_ratio = len(full) / len(expected) if expected else 0.0
    return {
        "generated_at": datetime.now(SH_TZ).isoformat(),
        "range": {"start": start, "end": end, "expected_trading_days": len(expected)},
        "status": "ok"
        if captured_full_ratio >= expected_coverage
        else "below_threshold",
        "expected_coverage": expected_coverage,
        "captured_full_ratio": round(captured_full_ratio, 4),
        "captured_full": full,
        "captured_partial": partial,
        "missing": missing,
        "out_of_range_dates": [d for d in all_dates if d < start or d > end],
    }


def _write_daily_check_run(summary: dict[str, Any], output: Path) -> None:
    """把 daily_check 摘要写入 result.json / report.md / manifest.json。"""
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    lines = [
        "# 竞价采集覆盖率日报",
        "",
        f"- 区间: {summary.get('range', {}).get('start', '?')} ~ "
        f"{summary.get('range', {}).get('end', '?')}",
        f"- 期望交易日: {summary.get('range', {}).get('expected_trading_days', 0)}",
        f"- 完整覆盖: {len(summary.get('captured_full', []))} 天",
        f"- 部分采集: {len(summary.get('captured_partial', []))} 天",
        f"- 完全缺日: {len(summary.get('missing', []))} 天",
        f"- 实际完整率: {summary.get('captured_full_ratio', 0):.2%}",
        f"- 状态: {summary.get('status', '?')}",
    ]
    if summary.get("missing"):
        lines.extend(
            ["", "## 完全缺日（按方案不补写）"]
            + [f"- {d}" for d in summary["missing"][:30]]
        )
        if len(summary["missing"]) > 30:
            lines.append(f"- ... 还有 {len(summary['missing']) - 30} 天")
    if summary.get("captured_full"):
        lines.extend(
            ["", "## 完整覆盖（captured_full 头 30 天）"]
            + [f"- {d}" for d in summary["captured_full"][:30]]
        )
        if len(summary["captured_full"]) > 30:
            lines.append(f"- ... 还有 {len(summary['captured_full']) - 30} 天")
    if summary.get("captured_partial"):
        lines.extend(
            ["", "## 部分采集（建议查 launchd 日志）"]
            + [
                f"- {d['date']}: 缺 {','.join(d['missing'])}"
                for d in summary["captured_partial"][:30]
            ]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    manifest = {
        "created_at": datetime.now(SH_TZ).isoformat(),
        "command": "daily-check",
        "status": summary.get("status", "?"),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )


def _probe_one(fetcher: Callable[..., pd.DataFrame], **kwargs: Any) -> dict[str, Any]:
    """运行单个源探测并把异常转成报告数据。"""
    started = datetime.now(SH_TZ)
    try:
        frame = fetcher(**kwargs)
        return {
            "status": "ok" if frame is not None and not frame.empty else "no_data",
            "rows": 0 if frame is None else len(frame),
            "elapsed_seconds": round(
                (datetime.now(SH_TZ) - started).total_seconds(), 2
            ),
        }
    except Exception as exc:  # probe must report source failure, not abort all sources
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": round(
                (datetime.now(SH_TZ) - started).total_seconds(), 2
            ),
        }


def probe_sources(
    trade_date: str, *, symbols: tuple[str, ...] = PROBE_SYMBOLS
) -> dict[str, Any]:
    """对已实现的源做小样本 live probe；不写 data_cache。"""
    results: dict[str, Any] = {
        "generated_at": datetime.now(SH_TZ).isoformat(),
        "trade_date": trade_date,
        "symbols": list(symbols),
        "sources": {},
    }
    # 2026-08-12：baostock 也随旧栈 adapter 全部退役删除，这里已经没有
    # 任何可 probe 的源（eastmoney/tushare 早于 2026-08-10 删除，见模块头
    # 注释）。probe 子命令因此退化为空结果——每日实际采集主链路走
    # collect --provider tencent/eastmoney_fast 的独立 fetcher，不受影响。
    source_specs: list[tuple[str, Any]] = []
    for name, provider in source_specs:
        source_result: dict[str, Any] = {"available": bool(provider.is_available())}
        if source_result["available"]:
            source_result["auction"] = {
                symbol: _probe_one(
                    provider.get_call_auction, symbol=symbol, date=trade_date
                )
                for symbol in symbols
            }
            source_result["minute_5min"] = {
                symbol: _probe_one(
                    provider.get_stock_minute,
                    symbol=symbol,
                    date=trade_date,
                    freq="5min",
                )
                for symbol in symbols
            }
        results["sources"][name] = source_result
    results["decision"] = (
        "forward_go; use probe results to set historical depth and coverage"
    )
    results["summary"] = summarize_probe(results)
    return results


def probe_minute_history(
    provider: Any,
    *,
    requested_dates: tuple[str, ...],
    symbols: tuple[str, ...] = PROBE_SYMBOLS,
) -> dict[str, Any]:
    """检查分钟接口实际返回的日期范围，不把请求参数当作历史深度。"""
    result: dict[str, Any] = {
        "generated_at": datetime.now(SH_TZ).isoformat(),
        "requested_dates": list(requested_dates),
        "symbols": list(symbols),
        "observations": {},
    }
    for symbol in symbols:
        observations = []
        for requested_date in requested_dates:
            outcome = _probe_one(
                provider.get_stock_minute,
                symbol=symbol,
                date=requested_date,
                freq="5min",
            )
            observations.append({"requested_date": requested_date, **outcome})
            if outcome["status"] == "ok":
                frame = provider.get_stock_minute(
                    symbol=symbol, date=requested_date, freq="5min"
                )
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
    sub.add_parser("preflight", help="开盘前 live readiness check (tencent + 写盘目标)")
    daily_check_cmd = sub.add_parser(
        "daily-check", help="扫描已采集分区，输出缺日/部分采集清单"
    )
    daily_check_cmd.add_argument(
        "--start", help="起始日期 YYYY-MM-DD（默认 = 最早分区）"
    )
    daily_check_cmd.add_argument("--end", help="结束日期 YYYY-MM-DD（默认 = 最晚分区）")
    daily_check_cmd.add_argument(
        "--expected-coverage", type=float, default=0.95, help="达标覆盖率（默认 0.95）"
    )
    daily_check_cmd.add_argument(
        "--output",
        type=Path,
        help="落盘目录（同时写 result.json / report.md / manifest.json）",
    )
    probe = sub.add_parser("probe", help="小样本实测数据源，不写缓存")
    probe.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    # 2026-08-11：history-probe 子命令的两个 --source 选项
    # （eastmoney/tushare）都靠已删除的 adapter 构造 provider，且没有
    # 替代实现，子命令本身按用户指示直接删除，不迁移。
    collect = sub.add_parser("collect", help="采集一次全市场快照")
    collect.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    collect.add_argument(
        "--label", choices=("auction_0925", "open_0930"), required=True
    )
    collect.add_argument(
        "--provider",
        choices=("router", "tencent", "eastmoney_fast"),
        default="tencent",
    )
    collect.add_argument(
        "--retry-delay", type=float, default=5.0, help="失败重试间隔秒数"
    )
    args = parser.parse_args()
    if args.command == "audit":
        result = audit_sources()
    elif args.command == "preflight":
        result = preflight()
    elif args.command == "daily-check":
        result = daily_check(
            start=args.start, end=args.end, expected_coverage=args.expected_coverage
        )
        if args.output:
            _write_daily_check_run(result, args.output)
    elif args.command == "probe":
        result = probe_sources(args.date)
    else:
        fetch = (
            fetch_tencent_batch
            if args.provider == "tencent"
            else fetch_eastmoney_fast
            if args.provider == "eastmoney_fast"
            else None
        )
        result = collect_snapshot(
            args.date,
            capture_label=args.label,
            fetch=fetch,
            source_name=args.provider,
            retry_delay_seconds=args.retry_delay,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "ok") in ("ok", "no_data") else 1


if __name__ == "__main__":
    raise SystemExit(main())
