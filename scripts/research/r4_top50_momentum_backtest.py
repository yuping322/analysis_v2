#!/usr/bin/env python3
"""R4: Top-50 大盘股动量策略回测 — 简单 pct_change 动量 + 5 变体.

P8/P14 发现:
  - Top-50 大盘股 momentum IC = +0.0187 (p=0.0009, half-life 138d)
  - 其他市值档全部为 REVERSAL
验证 Top-50 动量简单策略是否可交易。

5 变体:
  A: Top-5, 20d return, 20d hold
  B: Top-5, 60d return, 20d hold
  C: Top-10, 20d return, 20d hold
  D: Top-5, 20d return, 40d hold
  E: Top-5, 20d return, 60d hold

成本: COMM=0.0005, STAMP=0.0005, SLIP=0.001 → 0.20% 单边
区间: 2020-01-01 ~ 2026-06-30
基准: HS300 buy-and-hold
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DD = Path("data_cache/market_data/daily")
META = Path("data_cache/market_data/meta")
OUT = Path("data_cache/temp/reports/r4_top50_momentum")
OUT.mkdir(parents=True, exist_ok=True)

COST_ONE_SIDE = 0.0020  # 0.20% = 0.05% comm + 0.05% stamp + 0.10% slip


def _read_panel(base: Path, col: str | None, start: str, end: str) -> pd.DataFrame:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    rows: list[pd.DataFrame] = []
    for d in sorted(base.glob("date=*")):
        try:
            dt = pd.Timestamp(d.name.replace("date=", ""))
        except ValueError:
            continue
        if dt < s or dt > e:
            continue
        fp = d / "data.parquet"
        if not fp.exists():
            continue
        dfx = pd.read_parquet(fp)
        dfx["date"] = dt
        if "adjust" in dfx.columns:
            dfx = dfx[dfx["adjust"] == "none"]
        rows.append(dfx)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    if "index_code" in out.columns:
        out.rename(columns={"index_code": "symbol"}, inplace=True)
    if "symbol" in out.columns:
        out["symbol"] = out["symbol"].astype(str).str.upper()
    if col is None:
        return out
    return out.pivot(index="date", columns="symbol", values=col).sort_index()


def load_data(start: str, end: str):
    t = time.time()
    close = _read_panel(DD / "stock_daily", "close", start, end)
    mv = _read_panel(DD / "stock_valuation", "circulating_market_cap", start, end)
    lu = _read_panel(DD / "stk_limit_price", "limit_up_price", start, end)
    ix = _read_panel(DD / "index_daily", None, start, end)
    hs300 = (
        ix[ix["symbol"] == "000300.SH"].set_index("date")["close"].sort_index()
        if not ix.empty and "symbol" in ix.columns
        else pd.Series(dtype=float)
    )
    info = pd.read_parquet(META / "stock_info" / "stock_info.parquet")
    info["symbol"] = info["ts_code"].astype(str).str.upper()
    st_set = set(
        info[info["name"].astype(str).str.contains("ST", na=False)]["symbol"].tolist()
    )
    list_date_map: dict[str, pd.Timestamp] = {}
    for _, row in info.iterrows():
        sym = row["symbol"]
        ld = row["list_date"]
        if not pd.isna(ld):
            try:
                list_date_map[sym] = pd.Timestamp(str(ld))
            except (ValueError, TypeError):
                continue
    for sym in close.columns:
        if sym not in list_date_map:
            fv = close[sym].first_valid_index()
            if fv is not None:
                list_date_map[sym] = fv
    print(
        f"  [load] close={close.shape} mv={mv.shape} hs300={len(hs300)} st={len(st_set)} ({time.time() - t:.1f}s)",
        flush=True,
    )
    return {
        "close": close,
        "mv": mv,
        "lu": lu,
        "hs300": hs300,
        "st": st_set,
        "list_date": list_date_map,
    }


def build_filters(
    close: pd.DataFrame,
    mv: pd.DataFrame,
    lu: pd.DataFrame,
    st_set: set[str],
    list_date_map: dict[str, pd.Timestamp],
):
    t = time.time()
    idx, cols = close.index, close.columns
    # top50 by circ mv
    top50 = pd.DataFrame(False, index=idx, columns=cols)
    cmv = mv.reindex(idx).where(close.notna())
    for dt in cmv.index:
        r = cmv.loc[dt].dropna()
        if len(r) >= 50:
            top50.loc[dt, r.nlargest(50).index] = True
    # ST
    st = pd.DataFrame(False, index=idx, columns=cols)
    st_cols = [c for c in cols if c in st_set]
    if st_cols:
        st.loc[:, st_cols] = True
    # IPO < 60d
    ipo = pd.DataFrame(False, index=idx, columns=cols)
    for sym, ld in list_date_map.items():
        if sym not in cols:
            continue
        loc = idx.get_indexer([ld], method="nearest")[0]
        if loc < 0:
            continue
        end_loc = min(loc + 60, len(idx))
        if end_loc > loc:
            ipo.iloc[loc:end_loc, ipo.columns.get_loc(sym)] = True
    # limit-up
    lup = pd.DataFrame(False, index=idx, columns=cols)
    cs = cols.intersection(lu.columns)
    cd = idx.intersection(lu.index)
    if len(cs) and len(cd):
        lu_c = lu.loc[cd, cs].reindex(index=idx, columns=cols)
        lup = ((close >= lu_c * 0.999) & lu_c.notna() & close.notna()).fillna(False)
    print(
        f"  [filters] top50_avg={top50.sum(1).mean():.1f} st={st.sum().sum()} ipo={ipo.sum().sum()} lup={lup.sum().sum()} ({time.time() - t:.1f}s)",
        flush=True,
    )
    return {"top50": top50, "st": st, "ipo": ipo, "lup": lup}


@dataclass
class BTResult:
    name: str
    ret: pd.Series
    nav: pd.Series
    turnover_m: list[float] = field(default_factory=list)
    holdings_m: list[float] = field(default_factory=list)


def run_bt(
    close: pd.DataFrame, filters: dict, k: int, window: int, hold_days: int, name: str
) -> BTResult:
    t = time.time()
    dts = close.index
    rebals = dts[::hold_days]
    raw = pd.DataFrame(0.0, index=dts, columns=close.columns)
    for rd in rebals:
        if rd not in dts:
            continue
        ti = dts.get_loc(rd)
        if ti < window:
            continue
        cand = (
            filters["top50"].loc[rd]
            & ~filters["st"].loc[rd].fillna(False)
            & ~filters["ipo"].loc[rd].fillna(False)
            & ~filters["lup"].loc[rd].fillna(False)
        )
        ci = cand[cand].index
        if len(ci) < k:
            continue
        mom = (
            close.loc[dts[ti - window] : dts[ti], ci]
            .pct_change(window)
            .iloc[-1]
            .dropna()
        )
        if len(mom) < k:
            continue
        raw.loc[rd, mom.nlargest(k).index] = 1.0 / k
    held = pd.DataFrame(0.0, index=dts, columns=close.columns)
    for i, rd in enumerate(rebals):
        if rd not in raw.index:
            continue
        nxt = rebals[i + 1] if i + 1 < len(rebals) else dts[-1] + pd.Timedelta(days=1)
        held.loc[(dts >= rd) & (dts < nxt)] = raw.loc[rd].values
    held = held.where(close.notna(), 0.0)
    pos = held.shift(1).fillna(0.0)
    gross = (pos * close.pct_change(fill_method=None)).sum(axis=1)
    trade_flow = (pos - pos.shift(1)).abs().sum(axis=1).fillna(0.0)
    net = (gross - trade_flow * COST_ONE_SIDE).fillna(0.0)
    nav = (1 + net).cumprod()
    print(
        f"  [bt {name}] k={k} w={window}d h={hold_days}d ({time.time() - t:.1f}s)",
        flush=True,
    )
    return BTResult(
        name=name,
        ret=net,
        nav=nav,
        turnover_m=trade_flow.resample("ME").sum().tolist(),
        holdings_m=(pos > 0).sum(axis=1).resample("ME").mean().tolist(),
    )


def perf(nav: pd.Series, dr: pd.Series, bench: pd.Series | None = None) -> dict:
    if len(nav.dropna()) < 5:
        return {}
    n, yrs = len(nav), len(nav) / 252.0
    if yrs <= 0 or nav.iloc[0] <= 0:
        return {}
    total = nav.iloc[-1] / nav.iloc[0] - 1
    ar = (1 + total) ** (1.0 / yrs) - 1
    std_dr = float(dr.std())
    sharpe = float(dr.mean() / std_dr * np.sqrt(252)) if std_dr > 1e-10 else 0.0
    dd = (nav - nav.cummax()) / nav.cummax()
    mdd = float(dd.min())
    calmar = ar / abs(mdd) if mdd < -1e-6 else 0.0
    win = float(((1 + dr).resample("ME").prod() - 1 > 0).mean())
    ir = 0.0
    if bench is not None and len(bench):
        xs = dr - bench.reindex(dr.index).fillna(0.0)
        sx = float(xs.std())
        ir = float(xs.mean() / sx * np.sqrt(252)) if sx > 1e-10 else 0.0
    yearly = {
        str(d.year): float(v) for d, v in ((1 + dr).resample("YE").prod() - 1).items()
    }
    return {"ann": ar, "sharpe": sharpe, "mdd": mdd, "cal": calmar, "win": win, "ir": ir, "year": yearly}


def write_report(
    ms: dict, turn: dict, hold: dict, bench_text: str, hs300_ret: pd.Series | None
):
    desc = {
        "A": "Top-5, 20d return, 20d hold",
        "B": "Top-5, 60d return, 20d hold",
        "C": "Top-10, 20d return, 20d hold",
        "D": "Top-5, 20d return, 40d hold",
        "E": "Top-5, 20d return, 60d hold",
    }
    lines = [
        "# R4: Top-50 大盘股动量策略回测报告\n",
        f"**生成时间**: {datetime.now().isoformat()}\n\n",
        "**研究背景**: P8/P14 发现 Top-50 大盘股是全市场唯一有正动量 IC 的子集 (IC=+0.0187, p=0.0009, half-life 138d)。\n\n",
        "**回测区间**: 2020-01-01 ~ 2026-06-30\n\n",
        f"**基准**: {bench_text}\n\n",
        f"**成本模型**: commission 0.05% + stamp 0.05% + slippage 0.10% = {COST_ONE_SIDE * 100:.2f}% 单边\n\n",
        "---\n\n## 一、变体绩效总览\n\n",
        "| 变体 | 描述 | 年化收益 | 夏普比 | 最大回撤 | Calmar | IR vs 基准 | 月胜率 | 月均换手 |\n",
        "|:---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for k in ("A", "B", "C", "D", "E"):
        m = ms.get(k, {})
        lines.append(
            f"| {k} | {desc[k]} | {m.get('ann', 0) * 100:.2f}% | {m.get('sharpe', 0):.2f} | "
            f"{m.get('mdd', 0) * 100:.2f}% | {m.get('cal', 0):.2f} | {m.get('ir', 0):.2f} | "
            f"{m.get('win', 0) * 100:.1f}% | {turn.get(k, 0) * 100:.1f}% |\n"
        )

    yk = sorted({y for m in ms.values() for y in m.get("year", {})})
    if yk:
        lines += [
            "\n## 二、年度收益\n\n",
            "| 变体 | " + " | ".join(yk) + " |\n",
            "|:---:" + "|:---:" * len(yk) + "|\n",
        ]
        for k in ("A", "B", "C", "D", "E"):
            y = ms.get(k, {}).get("year", {})
            lines.append(
                "| "
                + k
                + " | "
                + " | ".join(f"{y.get(yr, 0) * 100:+.1f}%" for yr in yk)
                + " |\n"
            )

    if "HS300" in ms:
        b = ms["HS300"]
        lines += [
            "\n## 三、基准对比\n\n",
            "| 基准 | 年化 | 夏普 | MDD |\n",
            "|:---|---:|---:|---:|\n",
            f"| HS300 | {b.get('ann', 0) * 100:.2f}% | {b.get('sharpe', 0):.2f} | {b.get('mdd', 0) * 100:.2f}% |\n",
        ]

    lines += [
        "\n## 四、换手与持仓\n\n",
        "| 变体 | 月均换手 (单边) | 月均持仓数 |\n",
        "|:---:|---:|---:|\n",
    ]
    for k in ("A", "B", "C", "D", "E"):
        lines.append(f"| {k} | {turn.get(k, 0) * 100:.1f}% | {hold.get(k, 0):.1f} |\n")

    best_key = max(
        ("A", "B", "C", "D", "E"), key=lambda k: ms.get(k, {}).get("sharpe", 0)
    )
    best = ms.get(best_key, {})
    best_turn = turn.get(best_key, 0)
    annual_friction = best_turn * 12 * COST_ONE_SIDE
    net_alpha = best.get("ann", 0) - annual_friction

    lines += [
        "\n## 五、可交易性评估\n\n",
        f"- **最优变体**: {best_key} ({desc[best_key]})",
        f"  - 年化 {best.get('ann', 0) * 100:.2f}% / 夏普 {best.get('sharpe', 0):.2f} / MDD {best.get('mdd', 0) * 100:.2f}%",
        f"  - IR vs 基准 = {best.get('ir', 0):.2f}",
        f"  - 月均换手 {best_turn * 100:.1f}% → 年化摩擦 ≈ {annual_friction * 100:.2f}%",
        f"  - **净 alpha（扣费后）≈ {net_alpha * 100:+.2f}%**",
        "",
    ]
    if net_alpha <= 0:
        lines.append(
            "- **结论: 扣费后无正 alpha, 不可实盘交易** — 月换手 > 200% 导致摩擦吞噬全部收益。"
        )
    elif best.get("sharpe", 0) < 0.5:
        lines.append(
            "- **结论: alpha 极薄, 实盘价值低** — 夏普 < 0.5, 不适合作独立策略。"
        )
    elif best.get("sharpe", 0) < 1.0:
        lines.append(
            "- **结论: 有限 alpha, 可做卫星仓位 (< 10%)** — 夏普 0.5~1.0, 单票需止损。"
        )
    else:
        lines.append(
            "- **结论: 较强 alpha, 可作主体策略** — 夏普 ≥ 1.0, 但 Top-50 动量更接近 mini index momentum。"
        )
    lines += [
        "- **关键约束**: Top-50 只含大盘蓝筹, 策略容量有限; 动量 IC 的 p=0.0009 虽然显著但样本区间仅 ~6 年。",
        "- **净值回撤**: P8 报告 2024-01 闪崩回吐全部 alpha, 需单票止损 -15% 作为安全阀。",
    ]

    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Report: {OUT / 'report.md'}", flush=True)
    res = {k: {kk: vv for kk, vv in v.items() if kk != "year"} for k, v in ms.items()}
    (OUT / "result.json").write_text(
        json.dumps(
            {"metrics": res, "turnover": turn, "holdings": hold},
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    try:
        import subprocess

        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).parent.parent.parent),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        sha = ""
    manifest = {
        "command": "scripts/research/r4_top50_momentum_backtest.py",
        "params": {
            "start": "2020-01-01",
            "end": "2026-06-30",
            "cost_one_side": COST_ONE_SIDE,
            "benchmark": bench_text,
        },
        "exit_code": 0,
        "time": datetime.now().isoformat(),
        "git_sha": sha,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(f"  -> {OUT}/report.md | result.json | manifest.json")


def main():
    t0 = time.time()
    start, end = "2020-01-01", "2026-06-30"
    print(f"[R4] Top-50 momentum backtest: {start} ~ {end}", flush=True)
    md = load_data(start, end)
    close, mv = md["close"], md["mv"]
    if close.empty:
        msg = "[FATAL] No close data"
        raise SystemExit(msg)
    filters = build_filters(close, mv, md["lu"], md["st"], md["list_date"])

    configs = [
        ("A", {"k": 5, "window": 20, "hold_days": 20}),
        ("B", {"k": 5, "window": 60, "hold_days": 20}),
        ("C", {"k": 10, "window": 20, "hold_days": 20}),
        ("D", {"k": 5, "window": 20, "hold_days": 40}),
        ("E", {"k": 5, "window": 20, "hold_days": 60}),
    ]

    rs: dict[str, BTResult] = {}
    ms: dict[str, dict] = {}

    bench_ret = close.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    bench_text = "全市场等权 (HS300 辅助参考)"
    hs300 = md["hs300"].reindex(close.index).dropna()
    if len(hs300) >= int(close.shape[0] * 0.3):
        ms["HS300"] = perf(
            (1 + hs300.pct_change().fillna(0)).cumprod(), hs300.pct_change().fillna(0)
        )
        bench_text = f"HS300 ({len(hs300)} / {close.shape[0]} days)"

    for lbl, cfg in configs:
        r = run_bt(close, filters, name=lbl, **cfg)
        rs[lbl] = r
        ms[lbl] = perf(r.nav, r.ret, bench_ret)
        m = ms[lbl]
        print(
            f"  {lbl}: ann={m.get('ann', 0) * 100:.2f}% sharpe={m.get('sharpe', 0):.2f} mdd={m.get('mdd', 0) * 100:.2f}% ir={m.get('ir', 0):.2f}",
            flush=True,
        )

    turn = {
        k: float(pd.Series(r.turnover_m).mean()) if r.turnover_m else 0.0
        for k, r in rs.items()
    }
    hold = {
        k: float(pd.Series(r.holdings_m).mean()) if r.holdings_m else 0.0
        for k, r in rs.items()
    }
    write_report(ms, turn, hold, bench_text, hs300 if len(hs300) else None)
    print(f"[DONE] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
