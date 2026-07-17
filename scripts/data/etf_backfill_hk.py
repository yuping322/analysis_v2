from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(REPO))
from dotenv import load_dotenv
load_dotenv(REPO / ".env")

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


def load_hk_etf_codes():
    snap_dir = max(ETF_LIST_DIR.glob("fetch_date=*/"), key=lambda p: p.name)
    df = pd.read_parquet(snap_dir / "data.parquet")
    if df.empty:
        raise SystemExit("etf_list empty")
    if "etf_code" not in df.columns:
        df = df.rename(columns={"ts_code": "etf_code"})
    pattern = "港|恒生|H股|互联|海外互联|QDII"
    hk = df[df["name"].astype(str).str.contains(pattern, na=False)][["etf_code", "name"]]
    hk = hk[hk["name"].astype(str).str.contains("ETF|基金|通", na=False)]
    hk = hk.reset_index(drop=True)
    return list(zip(hk["etf_code"].tolist(), hk["name"].tolist()))


def fetch_one(code: str, start: str, end: str) -> pd.DataFrame:
    sym = code.split(".")[0] if "." in code else code
    df = ak.fund_etf_hist_em(
        symbol=sym, period="daily",
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
    )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns={
        "日期": "date", "开盘": "open", "最高": "high", "最低": "low",
        "收盘": "close", "成交量": "volume", "成交额": "amount",
    })
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["etf_code"] = code
    df["_source"] = "akshare_backfill"
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["etf_code", "date", "open", "high", "low", "close", "volume", "amount", "_source"]].sort_values("date")


def fetch_with_retry(code: str, start: str, end: str):
    backoff = [2, 5, 10]
    for attempt in range(3):
        try:
            df = fetch_one(code, start, end)
            if df.empty:
                return ("empty", None)
            return ("ok", df)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
            if attempt < 2:
                wait = backoff[attempt] + random.random()
                time.sleep(wait)
            else:
                return ("fail", err)
    return ("fail", "unknown")


def upsert_partition(buffer_df: pd.DataFrame) -> int:
    if buffer_df.empty:
        return 0
    n = 0
    buffer_df = buffer_df.copy()
    buffer_df["date_str"] = buffer_df["date"].dt.strftime("%Y-%m-%d")
    cols = ["etf_code", "date", "open", "high", "low", "close", "volume", "amount", "_source"]
    for d, g in buffer_df.groupby("date_str"):
        path = ET_HIST_DIR / f"date={d}" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        g_clean = g[cols]
        if path.exists():
            old = pd.read_parquet(path)[cols]
            old_keys = set(zip(old["date"].astype(str), old["etf_code"]))
            new_rows = g_clean[~g_clean.apply(lambda r: (str(r["date"]), r["etf_code"]) in old_keys, axis=1)]
            merged = pd.concat([old, new_rows], ignore_index=True)
        else:
            merged = g_clean
        merged.to_parquet(path, index=False)
        n += len(g_clean)
    return n


def save_progress(done):
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_FILE.write_text(json.dumps({
        "done": sorted(done),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-07-15")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--flush-every", type=int, default=10)
    args = p.parse_args()

    pairs = load_hk_etf_codes()
    log(f"港股 ETF 名单: {len(pairs)} 只")
    if args.limit > 0:
        pairs = pairs[:args.limit]
        log(f"--limit 限制: {len(pairs)} 只")

    done = set()
    if PROGRESS_FILE.exists():
        done = set(json.loads(PROGRESS_FILE.read_text()).get("done", []))
        log(f"续跑: 已完成 {len(done)} 只")
    todo = [(c, n) for c, n in pairs if c not in done]
    log(f"待执行: {len(todo)} 只")
    if not todo:
        return

    cnt_ok = 0
    cnt_empty = 0
    cnt_fail = 0
    fails = []
    rows_total = 0
    buffer_dfs = []
    t0 = time.time()

    for i, (code, name) in enumerate(todo, 1):
        time.sleep(0.6 + random.random() * 0.6)  # jitter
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

    result = {
        "total": len(pairs),
        "todo": len(todo),
        "completed": len(done),
        "ok": cnt_ok,
        "empty": cnt_empty,
        "fail": cnt_fail,
        "rows_total": rows_total,
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "fails_first10": fails[:10],
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    RESULT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    log(f"最终: {json.dumps(result, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
