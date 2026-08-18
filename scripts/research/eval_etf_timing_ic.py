"""ETF 择时因子 IC 评估脚本 — Batch S.

跑 D1 + D2 + D4 共 10 个因子，对 27 ETF 池做 IC 评估。
用法：
    uv run python3 scripts/research/eval_etf_timing_ic.py
    uv run python3 scripts/research/eval_etf_timing_ic.py --start 2020-01-01 --end 2026-06-30

输出：
    data_cache/temp/evaluation/etf_timing_ic_<timestamp>/
      - ic_summary.csv             每因子 IC 统计
      - ic_per_factor.csv          长格式 IC 序列
      - report.md                   Markdown 报告
      - result.json                 结构化指标 (Claude Code 下一步决策)
      - manifest.json               命令/参数/退出码/时间戳
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ── 触发因子注册 ──
import analysis_v2.factors.etf_timing  # noqa: F401
from analysis_v2.evaluation.statistics.facade import FactorEval
from analysis_v2.factors.etf_timing.money_flow.margin_change import (
    compute_margin_balance_change,
)
from analysis_v2.factors.etf_timing.money_flow.north_money import (
    compute_north_money_signal,
)
from analysis_v2.factors.etf_timing.trend.adx import compute_adx
from analysis_v2.factors.etf_timing.trend.donchian_breakout import (
    compute_donchian_breakout,
)
from analysis_v2.factors.etf_timing.trend.ma_alignment import compute_ma_alignment
from analysis_v2.factors.etf_timing.trend.macd_cross import compute_macd_cross_signal
from analysis_v2.factors.etf_timing.trend.trend_r2 import compute_trend_r2_score
from analysis_v2.factors.etf_timing.volatility.realized_vol import (
    compute_realized_vol_percentile,
)
from analysis_v2.factors.etf_timing.volatility.rsrs_zscore import compute_rsrs_zscore
from analysis_v2.factors.etf_timing.volatility.vol_target import (
    compute_vol_target_weight,
)


def _broadcast_to_close(close: pd.DataFrame, sig: pd.Series) -> pd.DataFrame:
    """把 date-indexed 信号广播到 close 面板 (同列同值)。"""
    if sig is None or sig.empty:
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    sig = sig.reindex(close.index).ffill().fillna(0.0)
    return pd.DataFrame(
        np.tile(sig.values.reshape(-1, 1), (1, len(close.columns))),
        index=close.index,
        columns=close.columns,
    )


ETF_POOL_27 = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
    "512880.SH",
    "512800.SH",
    "512200.SH",
    "512690.SH",
    "159928.SZ",
    "512010.SH",
    "512170.SH",
    "512760.SH",
    "512480.SH",
    "515700.SH",
    "515030.SH",
    "515050.SH",
    "159980.SZ",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "513050.SH",
    "513180.SH",
    "511010.SH",
    "511220.SH",
    "511880.SH",
]

ETF_TIMING_FACTORS = [
    "etf_ma_alignment",
    "etf_macd_cross",
    "etf_adx_trend",
    "etf_donchian_breakout",
    "etf_price_r2",
    "etf_realized_vol_pctile",
    "etf_vol_target_pos",
    "etf_rsrs_z",
    "etf_north_inflow_10d",
    "etf_margin_chg_5d",
    # 占位因子（无数据，应跳过）
    "etf_net_redemption",
]


def _create_run_dir(domain: str = "evaluation", prefix: str = "etf_timing_ic") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = os.urandom(3).hex()
    run_id = f"{prefix}_{ts}_{short}"
    p = Path("data_cache/temp") / domain / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _compute_factor_panel(
    factor_name: str,
    symbols: list[str],
    start_date: str,
    end_date: str,
    ohlcv: dict[str, pd.DataFrame],
    data_source,
) -> pd.DataFrame:
    """直接调因子纯函数算面板，避免依赖 data_source 在线网络。"""
    close = ohlcv.get("close")
    high = ohlcv.get("high")
    low = ohlcv.get("low")
    if close is None or close.empty:
        return pd.DataFrame()
    if factor_name == "etf_ma_alignment":
        out = compute_ma_alignment(close)
    elif factor_name == "etf_macd_cross":
        out = compute_macd_cross_signal(close)
    elif factor_name == "etf_adx_trend":
        if high is None or low is None:
            return pd.DataFrame()
        out = compute_adx(high, low, close)
    elif factor_name == "etf_donchian_breakout":
        out = compute_donchian_breakout(close)
    elif factor_name == "etf_price_r2":
        out = compute_trend_r2_score(close)
    elif factor_name == "etf_realized_vol_pctile":
        out = compute_realized_vol_percentile(close)
    elif factor_name == "etf_vol_target_pos":
        out = compute_vol_target_weight(close)
    elif factor_name == "etf_rsrs_z":
        if high is None or low is None:
            return pd.DataFrame()
        # rsrs 期望 Series 输入; 逐 column 调用
        rsrs_parts = []
        for col in close.columns:
            try:
                z = compute_rsrs_zscore(high[col], low[col], close[col])
                rsrs_parts.append(z.rename(col))
            except Exception:
                continue
        out = pd.concat(rsrs_parts, axis=1) if rsrs_parts else pd.DataFrame()
    elif factor_name == "etf_north_inflow_10d":
        sig = compute_north_money_signal(start_date, end_date, lookback=10)
        out = _broadcast_to_close(close, sig)
    elif factor_name == "etf_margin_chg_5d":
        sig = compute_margin_balance_change(start_date, end_date, lookback=5)
        out = _broadcast_to_close(close, sig)
    elif factor_name == "etf_net_redemption":
        out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    else:
        return pd.DataFrame()
    if out is None or out.empty:
        return pd.DataFrame()
    if start_date:
        out = out[out.index >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out.index <= pd.Timestamp(end_date)]
    return out


def _load_etf_panel_local(start_date: str, end_date: str) -> pd.DataFrame:
    """从本地 etf_hist parquet 直接读 OHLCV，pivot 成 close wide panel。

    data_cache/market_data/daily/etf_hist/date=YYYY-MM-DD/data.parquet
    columns: [etf_code, open, high, low, close, volume, amount, _source]
    """
    base = Path("data_cache/market_data/daily/etf_hist")
    if not base.exists():
        return pd.DataFrame()
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    # 加 60 个 warmup 交易日
    warmup_start = start - pd.Timedelta(days=120)
    parts: list[pd.DataFrame] = []
    for d_dir in sorted(base.iterdir()):
        if not d_dir.name.startswith("date="):
            continue
        date_str = d_dir.name[5:]
        try:
            dt = pd.Timestamp(date_str)
        except Exception:
            continue
        if dt < warmup_start or dt > end:
            continue
        pq = d_dir / "data.parquet"
        if not pq.exists():
            continue
        try:
            df = pd.read_parquet(pq)
        except Exception:
            continue
        if df.empty or "etf_code" not in df.columns or "close" not in df.columns:
            continue
        df = df[["etf_code", "open", "high", "low", "close", "volume"]].copy()
        df["date"] = dt
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    long_df = pd.concat(parts, ignore_index=True)
    long_df = long_df.rename(columns={"etf_code": "symbol"})
    long_df = long_df.drop_duplicates(subset=["date", "symbol"], keep="first")
    wide = long_df.pivot(index="date", columns="symbol", values="close").sort_index()
    # 仅保留 27 ETF 池
    pool_syms = [s for s in ETF_POOL_27 if s in wide.columns]
    wide = wide[pool_syms]
    return wide.astype(float)


def _load_etf_ohlcv_local(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    """类似 _load_etf_panel_local 但返回 OHLCV 字典。"""
    base = Path("data_cache/market_data/daily/etf_hist")
    if not base.exists():
        return {}
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    warmup_start = start - pd.Timedelta(days=120)
    parts: list[pd.DataFrame] = []
    for d_dir in sorted(base.iterdir()):
        if not d_dir.name.startswith("date="):
            continue
        date_str = d_dir.name[5:]
        try:
            dt = pd.Timestamp(date_str)
        except Exception:
            continue
        if dt < warmup_start or dt > end:
            continue
        pq = d_dir / "data.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        if df.empty or "etf_code" not in df.columns:
            continue
        df = df[["etf_code", "open", "high", "low", "close", "volume"]].copy()
        df["date"] = dt
        parts.append(df)
    if not parts:
        return {}
    long_df = pd.concat(parts, ignore_index=True).rename(columns={"etf_code": "symbol"})
    pool_syms = [s for s in ETF_POOL_27 if s in long_df["symbol"].unique()]
    long_df = long_df[long_df["symbol"].isin(pool_syms)]
    # 去重 (date, symbol) — 同一日期可能多源多次写入，取首条
    long_df = long_df.drop_duplicates(subset=["date", "symbol"], keep="first")
    out: dict[str, pd.DataFrame] = {}
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = long_df.pivot(
            index="date", columns="symbol", values=col
        ).sort_index()
    return out


def _compute_returns_panel_local(start_date: str, end_date: str) -> pd.DataFrame:
    """从本地 etf_hist 算次日 forward returns."""
    close = _load_etf_panel_local(start_date, end_date)
    if close.empty:
        return pd.DataFrame()
    return close.pct_change().shift(-1)


# ── 主流程 ──────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--pool", choices=["etf27"], default="etf27")
    args = parser.parse_args()

    t0 = time.time()
    run_dir = _create_run_dir()
    print(f"[INFO] run dir: {run_dir}", file=sys.stderr)

    # 数据源
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()

    symbols = ETF_POOL_27 if args.pool == "etf27" else ETF_POOL_27
    print(f"[INFO] pool: {args.pool} ({len(symbols)} ETFs)", file=sys.stderr)
    print(f"[INFO] date range: {args.start} → {args.end}", file=sys.stderr)

    # 1) 加载 OHLCV 面板（本地缓存）
    print("[INFO] loading OHLCV from local etf_hist cache...", file=sys.stderr)
    ohlcv = _load_etf_ohlcv_local(args.start, args.end)
    if not ohlcv or "close" not in ohlcv or ohlcv["close"].empty:
        print("[ERROR] OHLCV panel empty, exiting", file=sys.stderr)
        _write_outputs(
            run_dir, [], pd.DataFrame(), args, exit_code=1, elapsed=time.time() - t0
        )
        return 1
    print(f"[INFO] close panel shape: {ohlcv['close'].shape}", file=sys.stderr)

    # 2) 计算 returns 面板
    print("[INFO] computing forward returns panel...", file=sys.stderr)
    returns = _compute_returns_panel_local(args.start, args.end)
    if returns.empty:
        print("[ERROR] returns panel empty, exiting", file=sys.stderr)
        _write_outputs(
            run_dir, [], pd.DataFrame(), args, exit_code=1, elapsed=time.time() - t0
        )
        return 1
    print(f"[INFO] returns panel shape: {returns.shape}", file=sys.stderr)

    # 3) 逐因子算 panel + IC
    eval = FactorEval()
    ic_results: dict[str, pd.Series] = {}
    summary_rows: list[dict] = []

    for fname in ETF_TIMING_FACTORS:
        print(f"\n[INFO] === {fname} ===", file=sys.stderr)
        panel = _compute_factor_panel(fname, symbols, args.start, args.end, ohlcv, ds)
        if panel.empty:
            print(f"[WARN] {fname} panel empty, skipping", file=sys.stderr)
            summary_rows.append(
                {
                    "factor": fname,
                    "n_days": 0,
                    "mean_ic": np.nan,
                    "std_ic": np.nan,
                    "ir": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "pos_pct": np.nan,
                    "status": "EMPTY_PANEL",
                }
            )
            continue
        # 对齐
        common_idx = panel.index.intersection(returns.index)
        common_cols = panel.columns.intersection(returns.columns)
        if len(common_idx) < 30 or len(common_cols) < 5:
            print(
                f"[WARN] {fname} aligned shape too small: "
                f"idx={len(common_idx)} cols={len(common_cols)}",
                file=sys.stderr,
            )
            summary_rows.append(
                {
                    "factor": fname,
                    "n_days": 0,
                    "mean_ic": np.nan,
                    "std_ic": np.nan,
                    "ir": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "pos_pct": np.nan,
                    "status": "INSUFFICIENT_ALIGNMENT",
                }
            )
            continue
        f = panel.loc[common_idx, common_cols]
        r = returns.loc[common_idx, common_cols]
        try:
            ic = eval.ic(f, r, method="rank", min_stocks=5)
        except Exception as e:
            print(f"[ERROR] {fname} IC computation failed: {e}", file=sys.stderr)
            summary_rows.append(
                {
                    "factor": fname,
                    "n_days": 0,
                    "mean_ic": np.nan,
                    "std_ic": np.nan,
                    "ir": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "pos_pct": np.nan,
                    "status": f"IC_ERROR: {e}",
                }
            )
            continue
        ic_results[fname] = ic
        s = eval.ic_summary(ic)
        s["factor"] = fname
        s["status"] = "OK"
        summary_rows.append(s)
        print(
            f"[INFO] {fname} mean_ic={s.get('mean_ic'):.4f} "
            f"ir={s.get('ir'):.3f} n_days={s.get('n_days')}",
            file=sys.stderr,
        )

    # 3) 输出
    return _write_outputs(
        run_dir,
        summary_rows,
        pd.DataFrame(ic_results),
        args,
        exit_code=0,
        elapsed=time.time() - t0,
    )


def _write_outputs(
    run_dir: Path,
    summary_rows: list[dict],
    ic_df: pd.DataFrame,
    args: argparse.Namespace,
    exit_code: int,
    elapsed: float,
) -> int:
    # ic_summary.csv
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).set_index("factor")
        summary_df.to_csv(run_dir / "ic_summary.csv")
    else:
        pd.DataFrame().to_csv(run_dir / "ic_summary.csv")

    # ic_per_factor.csv (long format)
    if not ic_df.empty:
        ic_long = ic_df.reset_index().melt(
            id_vars=ic_df.index.name or "date", var_name="factor", value_name="ic"
        )
        ic_long = ic_long.rename(columns={ic_df.index.name or "date": "date"})
        ic_long.to_csv(run_dir / "ic_per_factor.csv", index=False)
    else:
        pd.DataFrame(columns=["date", "factor", "ic"]).to_csv(
            run_dir / "ic_per_factor.csv", index=False
        )

    # report.md
    md = ["# ETF 择时因子 IC 评估报告\n"]
    md.append(f"- 时间范围: {args.start} → {args.end}\n")
    md.append(f"- ETF 池: {args.pool} (27 ETFs)\n")
    md.append(f"- 退出码: {exit_code}\n")
    md.append(f"- 耗时: {elapsed:.1f}s\n\n")
    md.append("## IC 汇总\n\n")
    md.append(
        "| factor | n_days | mean_ic | std_ic | ir | t_stat | p_value | pos_pct | status |\n"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for r in summary_rows:
        md.append(
            f"| {r['factor']} | {r.get('n_days', 0)} | "
            f"{r.get('mean_ic', float('nan')):.4f} | "
            f"{r.get('std_ic', float('nan')):.4f} | "
            f"{r.get('ir', float('nan')):.3f} | "
            f"{r.get('t_stat', float('nan')):.2f} | "
            f"{r.get('p_value', float('nan')):.3f} | "
            f"{r.get('pos_pct', float('nan')):.3f} | "
            f"{r.get('status', '')} |\n"
        )
    (run_dir / "report.md").write_text("".join(md))

    # result.json (机器读)
    result = {
        "run_id": run_dir.name,
        "exit_code": exit_code,
        "elapsed_sec": elapsed,
        "n_factors_total": len(summary_rows),
        "n_factors_ok": sum(1 for r in summary_rows if r.get("status") == "OK"),
        "n_factors_significant": sum(
            1
            for r in summary_rows
            if r.get("status") == "OK"
            and not np.isnan(r.get("p_value", 1.0))
            and r.get("p_value", 1.0) < 0.05
            and abs(r.get("mean_ic", 0.0)) > 0.03
        ),
        "factors": summary_rows,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    # manifest.json
    manifest = {
        "run_id": run_dir.name,
        "command": " ".join(sys.argv),
        "args": vars(args),
        "exit_code": exit_code,
        "timestamp": datetime.now().isoformat(),
        "git_sha": _git_sha(),
        "elapsed_sec": elapsed,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    print(f"\n[DONE] exit={exit_code}, run={run_dir}", file=sys.stderr)
    return exit_code


def _git_sha() -> str:
    try:
        import subprocess

        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        traceback.print_exc()
        sys.exit(1)
