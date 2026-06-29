"""Real data runner — pulls recent real A-share data, runs all 25 P2 plugins,
writes per-plugin last-3-day outputs to disk, and logs data issues.

Data source: Tushare Pro (token in .env).
"""
from __future__ import annotations
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)  # scripts/ -> PROJECT_ROOT

import os
os.environ.setdefault("ANALYSIS_TRUST_ENV", "false")

import sys
import json
import time
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts

logging.basicConfig(level=logging.WARNING, format="%(message)s")
warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
from analysis_v2.core.config import TEMP_PLUGINS_RUN_DIR  # noqa: E402

OUT = TEMP_PLUGINS_RUN_DIR / "real_run"
OUT.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUT / "data_issues.log"
LOG = open(LOG_PATH, "w", buffering=1)


def log(msg: str):
    print(msg)
    LOG.write(msg + "\n")


# ─── 0) Tushare 客户端 + 配置 ──────────────────────────────
TS_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
if not TS_TOKEN:
    sys.exit("ANALYSIS_TUSHARE_TOKEN not set in environment")
ts.set_token(TS_TOKEN)
PRO = ts.pro_api()

END_DATE = "20260626"  # 最新可访问交易日（tushare T+1）
HISTORY_DAYS = 250
UNIVERSE_SIZE = 100

log(f"=== Run start: {datetime.now().isoformat()} ===")
log(f"  end_date = {END_DATE}")
log(f"  history  = {HISTORY_DAYS} trading days")
log(f"  universe = top {UNIVERSE_SIZE} by amount on {END_DATE}\n")


# ─── 1) 交易日历 ──────────────────────────────────────────
log("[calendar] loading recent trade dates ...")
cal = PRO.trade_cal(exchange="SSE", start_date="20240101", end_date=END_DATE,
                    is_open="1", fields="cal_date")
cal["cal_date"] = pd.to_datetime(cal["cal_date"])
trade_dates = sorted(cal["cal_date"].tolist())
START_DATE = trade_dates[-HISTORY_DAYS] if len(trade_dates) >= HISTORY_DAYS else trade_dates[0]
log(f"  ✓ {len(trade_dates)} open days; start={START_DATE.date()}, end={trade_dates[-1].date()}")
LAST_3 = trade_dates[-3:]
log(f"  last 3 dates: {[d.date().isoformat() for d in LAST_3]}\n")


# ─── 2) Universe ─────────────────────────────────────────────
log("[universe] top 100 most active stocks by amount (industry-stratified analysis after) ...")
spot = PRO.daily(trade_date=END_DATE,
                 fields="ts_code,trade_date,close,vol,amount")
spot = spot.dropna(subset=["amount"])
universe = spot.nlargest(UNIVERSE_SIZE, "amount")["ts_code"].tolist()
log(f"  ✓ {len(universe)} symbols")
log(f"  top 5: {universe[:5]}\n")


# ─── 3) Daily OHLCV（daily 支持 ts_code 列表 + 日期范围）────
log(f"[fetch] daily OHLCV from {START_DATE.date()} to {END_DATE} (batch, all len(universe))")
t0 = time.time()
codes_str = ",".join(universe)
# tushare PRO.daily 单次硬限制 6000 行 (limit 参数被忽略) -> 必须分页
# 100 股 × 250 天 ≈ 25000 行, 至少 5 页
all_daily = []
offset = 0
PAGE = 6000
while True:
    chunk = PRO.daily(ts_code=codes_str,
                      start_date=START_DATE.strftime("%Y%m%d"),
                      end_date=END_DATE,
                      offset=offset,
                      limit=PAGE)
    if chunk is None or chunk.empty:
        break
    all_daily.append(chunk)
    if len(chunk) < PAGE:
        break
    offset += PAGE
if all_daily:
    all_daily = pd.concat(all_daily, ignore_index=True)
    # 分页时 tushare 返回可能有重叠行, 必须去重
    before = len(all_daily)
    all_daily = all_daily.drop_duplicates(subset=["trade_date", "ts_code"])
    if before != len(all_daily):
        log(f"  [dedup] {before} -> {len(all_daily)} rows ({before-len(all_daily)} dupes)")
else:
    all_daily = pd.DataFrame()
log(f"  ✓ {len(all_daily)} rows in {time.time() - t0:.1f}s ({len(all_daily)//PAGE + 1} pages)")

daily_long = all_daily.rename(columns={
    "trade_date": "date", "ts_code": "symbol", "vol": "volume"
})[["date", "symbol", "open", "high", "low", "close", "volume", "amount"]]
daily_long["date"] = pd.to_datetime(daily_long["date"])
log(f"  daily: {daily_long.shape}, "
    f"symbols={daily_long['symbol'].nunique()}, dates={daily_long['date'].nunique()}")


# ─── 4) daily_basic（per-stock loop，tushare 不支持 ts_code 列表）──
log("\n[fetch] daily_basic (turnover, pe, pb, mv) — per-stock loop")
t0 = time.time()
all_basic = []
ok_basic, err_basic = 0, 0
fields_basic = "ts_code,trade_date,turnover_rate,pe_ttm,pb,total_mv,circ_mv"
for code in universe:
    try:
        df = PRO.daily_basic(ts_code=code,
                             start_date=START_DATE.strftime("%Y%m%d"),
                             end_date=END_DATE,
                             fields=fields_basic)
        if df is not None and len(df) > 0:
            all_basic.append(df)
            ok_basic += 1
        else:
            err_basic += 1
    except Exception as e:  # noqa: BLE001
        log(f"  [WARN ] {code}: {type(e).__name__}: {e}")
        err_basic += 1

if all_basic:
    basic_df = pd.concat(all_basic, ignore_index=True)
    log(f"  ✓ {len(basic_df)} basic rows, {ok_basic}/{len(universe)} stocks OK "
        f"({err_basic} empty), elapsed {time.time() - t0:.1f}s")
    basic_long = basic_df.rename(columns={
        "trade_date": "date", "ts_code": "symbol"
    })[["date", "symbol", "turnover_rate", "pe_ttm", "pb", "total_mv", "circ_mv"]]
    basic_long["date"] = pd.to_datetime(basic_long["date"])
    daily_long = daily_long.merge(basic_long, on=["date", "symbol"], how="left")
    log(f"  merged: turnover_rate null ratio = "
        f"{daily_long['turnover_rate'].isna().mean():.1%}, "
        f"pe_ttm null={daily_long['pe_ttm'].isna().mean():.1%}, "
        f"pb null={daily_long['pb'].isna().mean():.1%}")



# ─── 4.5) fina_indicator (per-stock loop, tushare 不支持 ts_code 列表) ─
log("\n[fetch] fina_indicator (ROE / 毛利率 / 净利率) — per-stock loop")
t0 = time.time()
all_fina = []
ok_fina, err_fina = 0, 0
fields_fina = ("ts_code,end_date,roe_yearly,roe,"
               "grossprofit_margin,netprofit_margin,saleexp_to_gr")
for code in universe:
    try:
        df = PRO.fina_indicator(
            ts_code=code,
            start_date=START_DATE.strftime("%Y%m%d"),
            end_date=END_DATE,
            fields=fields_fina,
        )
        if df is not None and len(df) > 0:
            all_fina.append(df)
            ok_fina += 1
        else:
            err_fina += 1
    except Exception as e:  # noqa: BLE001
        log(f"  [WARN ] {code}: {type(e).__name__}: {e}")
        err_fina += 1

if all_fina:
    fina_df = pd.concat(all_fina, ignore_index=True)
    fina_df["end_date"] = pd.to_datetime(fina_df["end_date"])
    log(f"  ✓ {len(fina_df)} fina rows, {ok_fina}/{len(universe)} stocks OK "
        f"({err_fina} empty), elapsed {time.time() - t0:.1f}s")

    # Broadcast quarterly -> daily via merge_asof per symbol
    pieces = []
    ok_bcast, no_bcast = 0, 0
    daily_sorted = daily_long.sort_values(["symbol", "date"]).reset_index(drop=True)
    for code in universe:
        d = daily_sorted[daily_sorted["symbol"] == code]
        f = fina_df[fina_df["ts_code"] == code][
            ["end_date", "roe_yearly", "grossprofit_margin",
             "netprofit_margin", "saleexp_to_gr"]
        ].sort_values("end_date")
        if f.empty:
            no_bcast += 1
            continue
        merged = pd.merge_asof(
            d, f,
            left_on="date", right_on="end_date",
            direction="backward",
        )
        merged = merged.drop(columns=["end_date"])
        pieces.append(merged)
        ok_bcast += 1
    if pieces:
        daily_long = pd.concat(pieces, ignore_index=True)
        # plugin 02_quality_combo 需要的字段名: roe_yearly / grossprofit_margin
        # tushare 实际字段名恰好对齐，无需 rename
        log(f"  broadcast: {ok_bcast}/{len(universe)} stocks, "
            f"roe_yearly null={daily_long['roe_yearly'].isna().mean():.1%}, "
            f"grossprofit_margin null={daily_long['grossprofit_margin'].isna().mean():.1%}")
else:
    log(f"  [WARN ] no fina data; ex_quality_combo 将返回 None")


# ─── 5) industry（stock_basic 含 industry 字段）─────────────
log("\n[fetch] industry via stock_basic (one batch call)...")
t0 = time.time()
try:
    sb = PRO.stock_basic(ts_code=codes_str,
                         fields="ts_code,name,industry,list_date")
    industry_map = dict(zip(sb["ts_code"], sb["industry"].fillna("UNKNOWN")))
    log(f"  ✓ mapped {len(industry_map)} stocks; sample: " +
        ", ".join(f"{k}={v}" for k, v in list(industry_map.items())[:3]))
    daily_long["industry_code"] = daily_long["symbol"].map(industry_map).fillna("UNKNOWN")
    n_ind = daily_long["industry_code"].nunique()
    top5 = daily_long["industry_code"].value_counts().head(5).to_dict()
    log(f"  industry_code unique: {n_ind}; top 5: {top5}")
except Exception as e:  # noqa: BLE001
    log(f"  [ERR ] industry: {e}")
    daily_long["industry_code"] = "UNKNOWN"
log(f"  elapsed: {time.time() - t0:.1f}s\n")


# ─── 6) 构造面板 ──────────────────────────────────────────────
log("[panel] building PanelContextView ...")
log(f"  final cols: {list(daily_long.columns)}")
log(f"  shape: {daily_long.shape}")
log(f"  date range: {daily_long['date'].min().date()} → {daily_long['date'].max().date()}")

from analysis_v2.mining.controllib import panel as make_panel
pv = make_panel(daily=daily_long)
log(f"  panel dates:  {len(pv.dates)}")
log(f"  panel symbols: {len(pv.symbols)}")
log(f"  has(close)={pv.has('close')}  has(volume)={pv.has('volume')}  "
    f"has(turnover_rate)={pv.has('turnover_rate')}  "
    f"has(industry_code)={pv.has('industry_code')}\n")


# ─── 7) 跑 plugin ──────────────────────────────────────────
log("[plugins] auto-discover ...")
from analysis_v2.mining.plugin import (
    auto_discover, run_plugin, reset_plugins, list_plugins, get_plugin_entry,
)
reset_plugins()
PLUGINS_DIR = PROJ / "analysis_v2" / "plugins"
auto_discover(str(PLUGINS_DIR))
log(f"  total registered: {len(list_plugins())}")

# 仅 P2，跳过 08 LLM 桥接（设计如此）
SKIP_NAMES = {"llm_event_score_bridge", "llm_summary_code_bridge"}


def is_p2(name):
    e = get_plugin_entry(name)
    d = e.direction or ""
    import re
    return bool(re.match(r"^\d{2}_", d))


plugin_names = sorted(n for n in list_plugins() if is_p2(n) and n not in SKIP_NAMES)
log(f"  P2 plugins to run: {len(plugin_names)} (skipping {sorted(SKIP_NAMES)})")
log("")

FAST_PARAMS = {
    "train_window": 80, "lookback": 80, "prior_window": 80, "view_window": 15,
    "n_gen": 2, "n_episodes": 5, "n_particles": 8, "n_iter": 3,
    "market_window": 50, "max_lead": 2, "horizon": 5,
}

summary = []
for name in plugin_names:
    entry = get_plugin_entry(name)
    # 只传 plugin 声明过的默认参数（避免 unexpected keyword）
    allowed = set(entry.params.keys()) if entry.params else set()
    safe_kwargs = {k: v for k, v in FAST_PARAMS.items() if k in allowed}
    t0 = time.time()
    try:
        f = run_plugin(name, pv, **safe_kwargs)
    except Exception as e:  # noqa: BLE001
        log(f"  {name:32s} EXC  {type(e).__name__}: {e}")
        summary.append({"name": name, "status": "exception",
                        "error": f"{type(e).__name__}: {e}",
                        "elapsed_s": round(time.time() - t0, 2)})
        continue

    elapsed = round(time.time() - t0, 2)
    if f is None:
        log(f"  {name:32s} NONE ({elapsed}s — data requirements not met)")
        summary.append({"name": name, "status": "no_output", "elapsed_s": elapsed})
        continue

    if not isinstance(f, pd.DataFrame) or f.empty:
        log(f"  {name:32s} BAD  (not DataFrame / empty)")
        summary.append({"name": name, "status": "bad_output", "elapsed_s": elapsed})
        continue

    f_idx = pd.DatetimeIndex(f.index)
    last3_present = [d for d in LAST_3 if d in f_idx]
    if not last3_present:
        last3 = f.tail(3)
        warn = " (date mismatch)"
    else:
        last3 = f.loc[last3_present]
        warn = ""

    out_csv = OUT / f"{name}__last3.csv"
    last3.to_csv(out_csv, encoding="utf-8")

    vals = last3.values
    finite = vals[np.isfinite(vals)]
    nan_pct = float(np.isnan(vals).mean())
    std = float(finite.std()) if finite.size > 0 else 0.0
    log(f"  {name:32s} OK   ({elapsed}s) shape={tuple(last3.shape)} "
        f"nan={nan_pct:.1%} std={std:.4f}{warn} → {out_csv.name}")
    summary.append({
        "name": name,
        "status": "ok",
        "last3_shape": list(last3.shape),
        "nan_pct": nan_pct,
        "std": std,
        "elapsed_s": elapsed,
        "csv": str(out_csv),  # 绝对路径 (data_cache 在 PROJECT_ROOT 同级)
    })


# ─── 8) 总结 ──────────────────────────────────────────────
log("\n=== Summary ===")
by_status = {}
for s in summary:
    by_status.setdefault(s["status"], []).append(s["name"])
for k, v in by_status.items():
    log(f"  {k:12s}: {len(v)}  →  {v}")

ok = by_status.get("ok", [])
log(f"\n  total OK: {len(ok)} / {len(summary)}")

with open(OUT / "summary.json", "w", encoding="utf-8") as fp:
    json.dump({
        "end_date": END_DATE,
        "history_days": HISTORY_DAYS,
        "universe_size": len(universe),
        "panel_dates": len(pv.dates),
        "panel_symbols": len(pv.symbols),
        "last_3": [d.date().isoformat() for d in LAST_3],
        "results": summary,
    }, fp, ensure_ascii=False, indent=2, default=str)

log(f"\nResults: {OUT}")
LOG.close()
