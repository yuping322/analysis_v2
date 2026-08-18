"""港股 ETF 历史数据回填

数据源: 从 akshare(eastmoney) 切换到 tushare fund_daily
原因: eastmoney 有反爬限制，连续请求 2-3 次后必断开连接
tushare: token 在 .env 的 ANALYSIS_TUSHARE_TOKEN，~200 calls/min 限制

用法:
    uv run python3 scripts/data/etf_backfill_hk.py
    uv run python3 scripts/data/etf_backfill_hk.py --limit 10  # 试跑
    uv run python3 scripts/data/etf_backfill_hk.py --start 2020-01-01 --end 2026-07-17
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
import tushare as ts

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(REPO))
from dotenv import load_dotenv

load_dotenv(REPO / ".env")

# ── Tushare init ──────────────────────────────────────────────────────────
TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
if not TOKEN:
    msg = "ANALYSIS_TUSHARE_TOKEN not set in .env"
    raise SystemExit(msg)
_pro = ts.pro_api(TOKEN)

# ── Paths ─────────────────────────────────────────────────────────────────
ET_HIST_DIR = REPO / "data_cache/market_data/daily/etf_hist"
ETF_LIST_DIR = REPO / "data_cache/market_data/meta/etf_list"
PROGRESS_FILE = REPO / "data_cache/temp/research/etf_backfill_hk_progress.json"
LOG_FILE = REPO / "data_cache/temp/research/etf_backfill_hk.log"
RESULT_FILE = REPO / "data_cache/temp/research/etf_backfill_hk_result.json"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def load_hk_etf_codes() -> list[tuple[str, str]]:
    """从最新 etf_list 快照加载港股 ETF 代码+名称。"""
    snap_dir = max(ETF_LIST_DIR.glob("fetch_date=*/"), key=lambda p: p.name)
    df = pd.read_parquet(snap_dir / "data.parquet")
    if df.empty:
        msg = "etf_list empty — run 'analysis-v2 data sync funds' first"
        raise SystemExit(msg)
    col = "etf_code" if "etf_code" in df.columns else "ts_code"
    if col == "ts_code":
        df = df.rename(columns={"ts_code": "etf_code"})

    pattern = "港|恒生|H股|互联|海外互联|QDII"
    hk = df[df["name"].astype(str).str.contains(pattern, na=False)][
        ["etf_code", "name"]
    ]
    hk = hk[hk["name"].astype(str).str.contains("ETF|基金|通", na=False)]
    hk = hk.reset_index(drop=True)
    return list(zip(hk["etf_code"].tolist(), hk["name"].tolist(), strict=False))


def fetch_one(code: str, start: str, end: str) -> pd.DataFrame:
    """用 tushare fund_daily 拉取单只 ETF 历史日线。"""
    df = _pro.fund_daily(
        ts_code=code,
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
    )
    if df is None or df.empty:
        return pd.DataFrame()

    # 列映射
    df = df.rename(
        columns={
            "trade_date": "date",
            "vol": "volume",
        }
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["etf_code"] = code
    df["_source"] = "tushare_backfill"

    keep = [
        "etf_code",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_source",
    ]
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[keep + [c for c in df.columns if c not in keep]].sort_values("date")


def fetch_with_retry(code: str, start: str, end: str, max_retries: int = 3):
    """带指数退避的 fetch 包装。"""
    backoff = [2, 5, 10]
    for attempt in range(max_retries):
        try:
            df = fetch_one(code, start, end)
            if df.empty:
                return ("empty", None)
            return ("ok", df)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:120]}"
            if attempt < max_retries - 1:
                wait = backoff[attempt] + random.random()
                log(f"  retry {attempt + 1}/{max_retries} after {wait:.1f}s: {err}")
                time.sleep(wait)
            else:
                return ("fail", err)
    return ("fail", "unknown")


def upsert_partition(buffer_df: pd.DataFrame) -> int:
    """将 buffer 中的行按 date 分区 upsert 到 etf_hist 目录。

    已有 partition 时按 (date, etf_code) 去重追加。
    注意：date 列不存储在 parquet 文件中（它编码在分区目录路径中），
    所以去重比较时从目录名获取日期。
    """
    if buffer_df.empty:
        return 0
    buffer_df = buffer_df.copy()
    buffer_df["date_str"] = buffer_df["date"].dt.strftime("%Y-%m-%d")
    write_cols = [
        "etf_code",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_source",
    ]
    n_total = 0
    for d, g in buffer_df.groupby("date_str"):
        path = ET_HIST_DIR / f"date={d}" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        g_clean = g[write_cols].copy()
        # Only convert columns that actually exist (tushare may omit some)
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            if col in g_clean.columns:
                g_clean[col] = g_clean[col].astype("float64")
        if path.exists():
            old = pd.read_parquet(path)
            old_keys = set(old["etf_code"].tolist())
            new_rows = g_clean[~g_clean["etf_code"].isin(old_keys)]
            merged = pd.concat([old, new_rows], ignore_index=True)
        merged.to_parquet(path, index=False)
        n_total += len(g_clean)
    return n_total


def save_progress(done: set[str]) -> None:
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_FILE.write_text(
        json.dumps(
            {"done": sorted(done), "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="港股 ETF 历史数据回填 (tushare fund_daily)"
    )
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-07-17")
    p.add_argument("--limit", type=int, default=0, help="限制处理数量，用于试跑")
    p.add_argument(
        "--flush-every", type=int, default=10, help="每 N 只 ETF flush 一次到磁盘"
    )
    args = p.parse_args()

    pairs = load_hk_etf_codes()
    log(f"港股 ETF 名单: {len(pairs)} 只")
    if args.limit > 0:
        pairs = pairs[: args.limit]
        log(f"--limit 限制: {len(pairs)} 只（原 {len(load_hk_etf_codes())} 只）")

    done = set()
    if PROGRESS_FILE.exists():
        done = set(json.loads(PROGRESS_FILE.read_text()).get("done", []))
        log(f"续跑: 已完成 {len(done)} 只")
    todo = [(c, n) for c, n in pairs if c not in done]
    log(f"待执行: {len(todo)} 只")
    if not todo:
        log("全部已完成，无需处理")
        return

    cnt_ok = 0
    cnt_empty = 0
    cnt_fail = 0
    fails: list[tuple[str, str]] = []
    rows_total = 0
    buffer_dfs: list[pd.DataFrame] = []
    t0 = time.time()

    for i, (code, name) in enumerate(todo, 1):
        # Tushare rate limit: ~200 calls/min → 每只 0.5~1s 间隔即可
        time.sleep(0.6 + random.random() * 0.6)
        status, payload = fetch_with_retry(code, args.start, args.end)

        if status == "ok":
            cnt_ok += 1
            rows_total += len(payload)
            buffer_dfs.append(payload)
            done.add(code)
            log(f"[{i}/{len(todo)}] {code} {name[:24]:<24} ok={len(payload)}")
        elif status == "empty":
            cnt_empty += 1
            done.add(code)
            log(f"[{i}/{len(todo)}] {code} {name[:24]:<24} empty")
        else:
            cnt_fail += 1
            fails.append((code, payload))
            done.add(code)
            log(f"[{i}/{len(todo)}] {code} {name[:24]:<24} FAIL: {payload}")

        if (cnt_ok + cnt_empty + cnt_fail) % args.flush_every == 0:
            if buffer_dfs:
                written = upsert_partition(pd.concat(buffer_dfs, ignore_index=True))
                log(f"--- flushed {len(buffer_dfs)} ETFs / {written} rows ---")
                buffer_dfs = []
            save_progress(done)

    if buffer_dfs:
        written = upsert_partition(pd.concat(buffer_dfs, ignore_index=True))
        log(f"--- final flush {len(buffer_dfs)} ETFs / {written} rows ---")
    save_progress(done)

    elapsed = round((time.time() - t0) / 60, 2)
    result = {
        "total": len(pairs),
        "todo": len(todo),
        "completed": len(done),
        "ok": cnt_ok,
        "empty": cnt_empty,
        "fail": cnt_fail,
        "rows_total": rows_total,
        "elapsed_min": elapsed,
        "fails_first10": fails[:10],
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    RESULT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    log(f"最终: {json.dumps(result, ensure_ascii=False)}")
    log(f"耗时: {elapsed} 分钟")


if __name__ == "__main__":
    main()
