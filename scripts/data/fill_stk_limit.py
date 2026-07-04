#!/usr/bin/env python3
"""补全 stk_limit_price 数据：遍历所有交易日下载"""
from analysis_v2.core.config import TUSHARE_TOKEN
import sys, time
from datetime import datetime
from pathlib import Path
root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))

import pandas as pd
import tushare as ts

DATA_DIR = root / "data_cache" / "market_data" / "daily"
TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

ts.set_token(TOKEN)
pro = ts.pro_api(timeout=30)

def fmt_date(d):
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"

def norm_sym(s):
    if not isinstance(s, str): return ""
    s = s.upper().strip()
    if s in ("", "NAN", "<NA>"): return ""
    for p, ex in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(p) and len(s) > 2 and s[2:].isdigit():
            return s[2:] + ex
    if len(s) >= 6 and s.isdigit():
        code = s[:6]
        if code.startswith(("6","5")): return code + ".SH"
        if code.startswith(("0","3","2")): return code + ".SZ"
        if code.startswith(("8","4","9")): return code + ".BJ"
    return s

print("=== Fill stk_limit_price ===")
start, end = "20180101", "20260703"
cal = pro.trade_cal(start_date=start, end_date=end)
days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
print(f"Trading days: {len(days)}")

out_dir = DATA_DIR / "stk_limit_price"
out_dir.mkdir(parents=True, exist_ok=True)

existing = {p.name.replace("date=", "") for p in out_dir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}
print(f"Existing: {len(existing)}")

missing = [d for d in days if fmt_date(d) not in existing]
print(f"Missing: {len(missing)}")

if not missing:
    print("All dates covered!")
    sys.exit(0)

count = 0
for i, d in enumerate(missing):
    date_key = fmt_date(d)
    try:
        df = pro.stk_limit(trade_date=d)
        if df is not None and not df.empty:
            df = df.rename(columns={"ts_code": "symbol", "trade_date": "date",
                                     "up_limit": "limit_up_price", "down_limit": "limit_down_price"})
            df["date"] = date_key
            df["symbol"] = df["symbol"].astype(str).map(norm_sym)
            df = df[df["symbol"] != ""]
            pdir = out_dir / f"date={date_key}"
            pdir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(pdir / "data.parquet", index=False)
            count += len(df)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(missing)} done, {count} rows", end="   \r")
    except Exception as e:
        print(f"\n  Error {d}: {e}")
    time.sleep(0.3)

print(f"\nDone: {count} rows across {len(missing)} dates")
