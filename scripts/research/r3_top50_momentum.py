#!/usr/bin/env python3
"""R3: Top-50 大盘股动量策略 — 实盘可交易性验证.

任务描述（来自 P8/P14 研究延续）：
  - P8 发现 Top-50 大盘股有正动量 IC（+138d 半衰期），其他市值档为反向。
  - P14 验证 Top-50 moment IC = +0.0187 (p=0.0009)。
  - 本脚本用真实回测验证 Top-50 动量是否实盘可交易、扣费后净收益如何。

5 个变体：
  A: Top-5,  20d return, 20d hold, equal weight
  B: Top-5,  60d return, 20d hold, equal weight
  C: Top-10, 20d return, 20d hold, equal weight
  D: Top-5,  20d return, 20d hold, market-cap weighted (VWAP proxy)
  E: Top-5,  20d return, 60d hold, equal weight (longer hold to match 138d half-life)

回测区间: 2020-01-01 ~ 2026-06-30
成本模型: commission 0.05% + stamp 0.05% + slippage 0.10% = 0.20% per trade (双边 0.40%)
基准: HS300 指数日线（不足时用全市场等权）
过滤:
  - Top-50 按流通市值（circulating_market_cap）选
  - 排除当前 ST/*ST 股票（基于 stock_info.name 静态快照）
  - 排除上市未满 60 日的新股
  - 排除当日一字涨停（close >= 涨停价 * 0.999）
输出: data_cache/temp/reports/r3_top50_momentum/{report.md,result.json,manifest.json}
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DD = Path("data_cache/market_data/daily")
META = Path("data_cache/market_data/meta")
OUT = Path("data_cache/temp/reports/r3_top50_momentum")
OUT.mkdir(parents=True, exist_ok=True)

# 单边成本: commission 0.05% + stamp 0.05% + slippage 0.10% = 0.20%
COST_ONE_SIDE = 0.0020  # 0.20%

# 数据读取 ------------------------------------------------------------------


def _read_panel(base: Path, col: str | None, start: str, end: str) -> pd.DataFrame:
    """读 daily 分区 parquet 并透视为 date×symbol 面板。"""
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
        # 默认取 adjust="none" 行情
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


def load_market_data(start: str, end: str) -> dict[str, pd.DataFrame]:
    """加载 close / circ_mv / limit_up / index_close。"""
    t = time.time()
    close = _read_panel(DD / "stock_daily", "close", start, end)
    mv = _read_panel(DD / "stock_valuation", "circulating_market_cap", start, end)
    lu = _read_panel(DD / "stk_limit_price", "limit_up_price", start, end)
    # HS300
    ix = _read_panel(DD / "index_daily", None, start, end)
    hs300 = (
        ix[ix["symbol"] == "000300.SH"].set_index("date")["close"].sort_index()
        if not ix.empty and "symbol" in ix.columns
        else pd.Series(dtype=float)
    )
    print(
        f"  [load] close={close.shape} mv={mv.shape} hs300={len(hs300)} "
        f"lu={lu.shape} ({time.time() - t:.1f}s)",
        flush=True,
    )
    return {"close": close, "mv": mv, "lu": lu, "hs300": hs300}


def load_filter_startup(close: pd.DataFrame) -> dict[str, Any]:
    """加载并构建 ST 过滤集合 + 上市日字典。"""
    t = time.time()
    info = pd.read_parquet(META / "stock_info" / "stock_info.parquet")
    info["symbol"] = info["ts_code"].astype(str).str.upper()
    # ST 静态快照（基于当前名称包含 ST 或 *ST）
    name_st = info[info["name"].astype(str).str.contains("ST", na=False)]
    st_set = set(name_st["symbol"].tolist())
    print(
        f"  [filters] ST snapshot: {len(st_set)} stocks ({time.time() - t:.1f}s)",
        flush=True,
    )
    # 上市日字典（部分股票可能不在 stock_info，用首日行情近似）
    list_date_map: dict[str, pd.Timestamp] = {}
    for _, row in info.iterrows():
        sym = row["symbol"]
        ld = row["list_date"]
        if pd.isna(ld):
            continue
        try:
            list_date_map[sym] = pd.Timestamp(str(ld))
        except (ValueError, TypeError):
            continue
    # 补充：行情面板中首日可见，作为兜底
    for sym in close.columns:
        if sym in list_date_map:
            continue
        fv = close[sym].first_valid_index()
        if fv is not None:
            list_date_map[sym] = fv
    return {"st": st_set, "list_date": list_date_map}


# 过滤器构建 ----------------------------------------------------------------


@dataclass
class Filters:
    top50: pd.DataFrame
    st: pd.DataFrame
    ipo_new: pd.DataFrame
    limit_up: pd.DataFrame


def build_filters(
    close: pd.DataFrame,
    mv: pd.DataFrame,
    lu: pd.DataFrame,
    st_set: set[str],
    list_date_map: dict[str, pd.Timestamp],
) -> Filters:
    """逐交易日构建四张布尔面板：top50 / st / ipo_new / limit_up。

    - top50: 当日流通市值 Top-50
    - st: 静态 ST 排除（为 True 表示需排除）
    - ipo_new: 上市未满 60 日（为 True 表示需排除）
    - limit_up: 当日一字涨停（为 True 表示无法买入，需排除）
    """
    t = time.time()
    idx, cols = close.index, close.columns

    # Top-50 by circulating market cap
    top50 = pd.DataFrame(False, index=idx, columns=cols)
    cmv = mv.reindex(idx).where(close.notna())
    for dt in cmv.index:
        r = cmv.loc[dt].dropna()
        if len(r) < 50:
            continue
        top50.loc[dt, r.nlargest(50).index] = True

    # ST 排除（静态集合 → 在所有日期均为 True）
    st = pd.DataFrame(False, index=idx, columns=cols)
    st_cols = [c for c in cols if c in st_set]
    if st_cols:
        st.loc[:, st_cols] = True

    # IPO new < 60 trading days
    ipo_new = pd.DataFrame(False, index=idx, columns=cols)
    for sym, ld in list_date_map.items():
        if sym not in cols:
            continue
        # 60 trading days from listing date
        # simple: first (60) trading bars after ld
        try:
            loc = idx.get_indexer([ld], method="nearest")[0]
        except (KeyError, ValueError):
            continue
        if loc < 0:
            continue
        end_loc = min(loc + 60, len(idx))
        if end_loc > loc:
            ipo_new.iloc[loc:end_loc, ipo_new.columns.get_loc(sym)] = True

    # Limit-up one-字涨停 (close >= 涨停价 * 0.999)
    limit_up = pd.DataFrame(False, index=idx, columns=cols)
    cs = cols.intersection(lu.columns)
    cd = idx.intersection(lu.index)
    if len(cs) and len(cd):
        lu_close = lu.loc[cd, cs].reindex(index=idx, columns=cols)
        # 当天 stop 价存在且 close >= lu*0.999
        cond = (close >= lu_close * 0.999) & lu_close.notna() & close.notna()
        limit_up = cond.fillna(False)

    print(
        f"  [filters built] top50 mean/day={top50.sum(1).mean():.1f} "
        f"st total={st.sum().sum()} ipo total={ipo_new.sum().sum()} "
        f"lu total={limit_up.sum().sum()} ({time.time() - t:.1f}s)",
        flush=True,
    )
    return Filters(top50, st, ipo_new, limit_up)


# 回测 --------------------------------------------------------------------


@dataclass
class BTResult:
    name: str
    ret: pd.Series  # 日 net 收益率（含成本）
    nav: pd.Series  # 累计净值
    turnover_monthly: list[float] = field(default_factory=list)
    holdings_monthly: list[float] = field(default_factory=list)  # 月平均持仓股数
    raw_weights_used: int = 0


def _select_topk(
    close: pd.DataFrame,
    f: Filters,
    rebal_date: pd.Timestamp,
    dts: pd.DatetimeIndex,
    k: int,
    window: int,
    weight_mode: str,  # "equal" or "mcap"
    mv: pd.DataFrame,
) -> pd.Series:
    """在 rebal_date 当日选出 Top-k 动量股票，返回权重序列。"""
    if rebal_date not in close.index:
        return pd.Series(dtype=float)
    ti = dts.get_loc(rebal_date)
    if ti < window:
        return pd.Series(dtype=float)
    # 候选集合：top50 ∩ ~st ∩ ~ipo_new ∩ ~limit_up
    cand = (
        f.top50.loc[rebal_date]
        & ~f.st.loc[rebal_date].fillna(False)
        & ~f.ipo_new.loc[rebal_date].fillna(False)
        & ~f.limit_up.loc[rebal_date].fillna(False)
    )
    ci = cand[cand].index
    if len(ci) < k:
        return pd.Series(dtype=float)
    # 计算 window 日动量 = close[t] / close[t-window] - 1
    hist = close.loc[dts[ti - window] : dts[ti], ci]
    # 要求起止都非空（用 dropna(axis=1, how='any')）
    hist = hist.dropna(axis=1, how="any")
    if hist.shape[1] < k:
        return pd.Series(dtype=float)
    mom = hist.iloc[-1] / hist.iloc[0] - 1.0
    mom = mom.dropna()
    if len(mom) < k:
        return pd.Series(dtype=float)
    picks = mom.nlargest(k).index
    if weight_mode == "equal":
        weights = pd.Series(1.0 / k, index=picks)
    else:  # "mcap" - 用流通市值权重
        mv_row = (
            mv.loc[rebal_date, picks]
            if rebal_date in mv.index
            else pd.Series(dtype=float)
        )
        mv_row = mv_row.dropna()
        if mv_row.empty or (mv_row <= 0).any():
            # fallback equal
            weights = pd.Series(1.0 / k, index=picks)
        else:
            w = mv_row / mv_row.sum()
            weights = w.reindex(picks).fillna(1.0 / k)
    return weights


def run_backtest(
    close: pd.DataFrame,
    mv: pd.DataFrame,
    f: Filters,
    k: int,
    hold_days: int,
    window: int,
    name: str,
    weight_mode: str = "equal",
) -> BTResult:
    """基本循环回测：每 hold_days 个交易日换仓，权重在 hold 期内保持。"""
    t = time.time()
    dts = close.index
    n_dts = len(dts)
    rebals = dts[::hold_days]
    raw_weights = pd.DataFrame(0.0, index=dts, columns=close.columns)
    for rd in rebals:
        w = _select_topk(close, f, rd, dts, k, window, weight_mode, mv)
        if w.empty:
            continue
        raw_weights.loc[rd, w.index] = w.values

    # 持仓 = rebal 当日的权重，保持到下个 rebal 之前
    held = pd.DataFrame(0.0, index=dts, columns=close.columns)
    for i, rd in enumerate(rebals):
        if rd not in raw_weights.index:
            continue
        nxt = rebals[i + 1] if i + 1 < len(rebals) else dts[-1] + pd.Timedelta(days=1)
        held.loc[(dts >= rd) & (dts < nxt)] = raw_weights.loc[rd].values

    held = held.where(close.notna(), 0.0)
    pos = held.shift(1).fillna(0.0)
    gross = (pos * close.pct_change(fill_method=None)).sum(axis=1)
    trade_flow = (pos - pos.shift(1)).abs().sum(axis=1).fillna(0.0)
    # 单边成本 0.20%，故 round-trip 时一边计入 0.20%（trade_flow 单位是单边仓位换手）
    net = (gross - trade_flow * COST_ONE_SIDE).fillna(0.0)

    nav = (1 + net).cumprod()
    # 月度换手：trade_flow 是单边仓位替换比例（日级别的 Σ|Δw|/2）
    # 注意 trade_flow.sum() 表示一段时间的总换手，月度 resample('ME').sum() → 月度单边换手率
    turnover_m = trade_flow.resample("ME").sum().tolist()
    # 月平均持仓股数：先计算每日持仓股数 (pos > 0).sum(axis=1)，再 resample('ME').mean()
    n_per_day = (pos > 0).sum(axis=1)
    holdings_m = n_per_day.resample("ME").mean().tolist()
    n_rebals_used = int((raw_weights.sum(axis=1) > 0).sum())
    print(
        f"  [bt {name}] k={k} w={window}d h={hold_days}d wt={weight_mode} "
        f"ann_rebals={n_rebals_used} ({time.time() - t:.1f}s)",
        flush=True,
    )
    return BTResult(
        name=name,
        ret=net,
        nav=nav,
        turnover_monthly=turnover_m,
        holdings_monthly=holdings_m,
        raw_weights_used=n_rebals_used,
    )


# 绩效统计 ----------------------------------------------------------------


def perf_stats(
    nav: pd.Series,
    dr: pd.Series,
    bench_ret: pd.Series | None = None,
) -> dict[str, Any]:
    if len(nav.dropna()) < 5:
        return {}
    n = len(nav)
    yrs = n / 252.0
    if yrs <= 0 or nav.iloc[0] <= 0:
        return {}
    total = nav.iloc[-1] / nav.iloc[0] - 1
    ar = (1 + total) ** (1.0 / yrs) - 1
    std_dr = float(dr.std())
    sharpe = float(dr.mean() / std_dr * np.sqrt(252)) if std_dr > 1e-10 else 0.0
    peak = nav.cummax()
    dd = (nav - peak) / peak
    mdd = float(dd.min())
    calmar = ar / abs(mdd) if mdd < -1e-6 else 0.0
    win = float(((1 + dr).resample("ME").prod() - 1 > 0).mean())

    ir = 0.0
    if bench_ret is not None and len(bench_ret) > 0:
        bret = bench_ret.reindex(dr.index).fillna(0.0)
        xs = dr - bret
        sx = float(xs.std())
        ir = float(xs.mean() / sx * np.sqrt(252)) if sx > 1e-10 else 0.0
    yearly = {}
    for d, v in ((1 + dr).resample("YE").prod() - 1).items():
        yearly[str(d.year)] = float(v)
    return {"ann": ar, "sharpe": sharpe, "mdd": mdd, "cal": calmar, "win": win, "ir": ir, "year": yearly}


# 报告 --------------------------------------------------------------------


def write_report(
    ms: dict[str, dict],
    mst_turn: dict[str, float],
    mst_hold: dict[str, float],
    bench_text: str,
) -> None:
    lines = [
        "# R3: Top-50 大盘股动量策略回测报告\n",
        f"**生成时间**: {datetime.now().isoformat()}\n\n",
        "**研究背景**: P8 发现 Top-50 大盘股有正动量 IC（+138d 半衰期），"
        "P14 验证 Top-50 momentum IC = +0.0187 (p=0.0009)。"
        "本回测用真实成交数据验证 Top-50 动量是否实盘可交易、扣费后净收益如何。\n\n",
        "**回测区间**: 2020-01-01 ~ 2026-06-30\n\n",
        f"**基准**: {bench_text}\n\n",
        "**成本模型**: commission 0.05% + stamp 0.05% + slippage 0.10% = "
        f"{COST_ONE_SIDE * 100:.2f}% 单边（双边 {COST_ONE_SIDE * 200:.2f}%）\n\n",
        "**过滤**: Top-50 by circulating_market_cap；排除 ST/*ST（静态快照）；"
        "排除上市未满 60 日；排除当日一字涨停。\n\n",
        "---\n\n## 一、变体绩效总览\n\n",
        "| 变体 | 描述 | 年化收益 | 夏普比 | 最大回撤 | Calmar | IR vs 基准 | 月胜率 | 月均换手 |",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    desc = {
        "A": "Top-5, 20d return, 20d hold, equal",
        "B": "Top-5, 60d return, 20d hold, equal",
        "C": "Top-10, 20d return, 20d hold, equal",
        "D": "Top-5, 20d return, 20d hold, mcap-VWAP",
        "E": "Top-5, 20d return, 60d hold, equal",
    }
    for k in ("A", "B", "C", "D", "E"):
        m = ms.get(k, {})
        lines.append(
            f"| {k} | {desc[k]} | {m.get('ann', 0) * 100:.2f}% | "
            f"{m.get('sharpe', 0):.2f} | {m.get('mdd', 0) * 100:.2f}% | "
            f"{m.get('cal', 0):.2f} | {m.get('ir', 0):.2f} | "
            f"{m.get('win', 0) * 100:.1f}% | {mst_turn.get(k, 0) * 100:.1f}% |\n"
        )

    # 年度收益
    yk = sorted({y for m in ms.values() for y in m.get("year", {})})
    if yk:
        lines += [
            "\n## 二、年度收益\n\n",
            "| 变体 | " + " | ".join(yk) + " |",
            "|:---:" + "|:---:" * len(yk) + "|",
        ]
        for k in ("A", "B", "C", "D", "E"):
            y = ms.get(k, {}).get("year", {})
            line = (
                "| "
                + k
                + " | "
                + " | ".join(f"{y.get(yr, 0) * 100:+.1f}%" for yr in yk)
                + " |"
            )
            lines.append(line)

    # 基准对比
    if "IDX" in ms or "HS300" in ms:
        lines += [
            "\n## 三、基准对比\n\n",
            "| 基准 | 年化 | 夏普 | MDD |",
            "|:---|---:|---:|---:|",
        ]
        if "IDX" in ms:
            b = ms["IDX"]
            lines.append(
                f"| 等权全市场 | {b.get('ann', 0) * 100:.2f}% | "
                f"{b.get('sharpe', 0):.2f} | {b.get('mdd', 0) * 100:.2f}% |"
            )
        if "HS300" in ms:
            b = ms["HS300"]
            lines.append(
                f"| HS300 | {b.get('ann', 0) * 100:.2f}% | "
                f"{b.get('sharpe', 0):.2f} | {b.get('mdd', 0) * 100:.2f}% |"
            )

    # 换手
    lines += [
        "\n## 四、换手与持仓\n\n",
        "| 变体 | 月均换手 (单边) | 月均持仓数 |",
        "|:---:|---:|---:|",
    ]
    for k in ("A", "B", "C", "D", "E"):
        lines.append(
            f"| {k} | {mst_turn.get(k, 0) * 100:.1f}% | {mst_hold.get(k, 0):.1f} |"
        )

    # 评估
    lines += [
        "\n## 五、可交易性评估\n\n",
    ]
    # 自动判断
    best = max(ms.get(k, {}).get("sharpe", 0) for k in ("A", "B", "C", "D", "E"))
    best_name = max(
        ("A", "B", "C", "D", "E"),
        key=lambda k: ms.get(k, {}).get("sharpe", 0),
    )
    best_ann = ms.get(best_name, {}).get("ann", 0)
    best_mdd = ms.get(best_name, {}).get("mdd", 0)
    best_turn = mst_turn.get(best_name, 0)

    # 估算年化摩擦成本
    # monthly_turn 已是 trade_flow 月度总和 = 单边买卖绝对值累计（含买+卖两边）
    # 单边 0.20% × 月度总和 × 12 = 年度摩擦
    annual_friction = best_turn * 12 * COST_ONE_SIDE  # 已含双边，无需再 ×2

    lines += [
        f"- **最优变体**: {best_name} ({desc[best_name]})",
        f"  - 年化 {best_ann * 100:.2f}% / 夏普 {ms.get(best_name, {}).get('sharpe', 0):.2f} "
        f"/ MDD {best_mdd * 100:.2f}%",
        f"  - IR vs 基准 = {ms.get(best_name, {}).get('ir', 0):.2f}",
        f"  - 月均换手 {best_turn * 100:.1f}% → 年化换手 {best_turn * 12 * 100:.0f}%",
        f"  - 估算年化摩擦成本 ≈ {annual_friction * 100:.2f}%",
        "",
        "### 结论要点",
    ]
    # 显式结论判断
    if best_ann - annual_friction <= 0:
        verdict_alpha = "**扣费后无正 alpha**：纯收益不抵摩擦成本，不可实盘。"
    elif best < 0.5:
        verdict_alpha = "扣费后正 alpha 极薄（夏普 < 0.5），实盘价值低。"
    elif best < 1.0:
        verdict_alpha = (
            "扣费后有一定 alpha（0.5 ≤ 夏普 < 1.0），适合做卫星仓位（< 10% weight）。"
        )
    else:
        verdict_alpha = "扣费后 alpha 较强（夏普 ≥ 1.0），可作为主体策略。"
    lines += [
        f"- {verdict_alpha}",
        f"- 净 alpha（年化 - 年化摩擦）≈ {(best_ann - annual_friction) * 100:+.2f}%",
        "- 仍需考虑：未对 5 个尾部策略做样本外验证；P14 IC 显著但样本极有限；",
        "  Top-50 大盘股动量更接近「mini index momentum」而非纯 alpha。",
    ]

    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  Report: {OUT / 'report.md'}", flush=True)
    # result.json
    res = {k: {kk: vv for kk, vv in v.items() if kk != "year"} for k, v in ms.items()}
    (OUT / "result.json").write_text(
        json.dumps(
            {
                "metrics": res,
                "monthly_turnover": mst_turn,
                "monthly_holdings": mst_hold,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    # manifest.json
    manifest = {
        "command": "scripts/research/r3_top50_momentum.py",
        "params": {
            "start": "2020-01-01",
            "end": "2026-06-30",
            "cost_one_side": COST_ONE_SIDE,
            "benchmark": bench_text,
        },
        "exit_code": 0,
        "time": datetime.now().isoformat(),
        "git_sha": _git_sha(),
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _git_sha() -> str:
    try:
        import subprocess

        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).parent.parent.parent),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return ""


# 主流程 ------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    start, end = "2020-01-01", "2026-06-30"
    print(f"[R3] Top-50 momentum backtest: {start} ~ {end}", flush=True)
    md = load_market_data(start, end)
    close = md["close"]
    mv = md["mv"]
    lu = md["lu"]
    hs300 = md["hs300"]
    if close.empty:
        msg = "[FATAL] No close data"
        raise SystemExit(msg)
    fl = load_filter_startup(close)
    f = build_filters(close, mv, lu, fl["st"], fl["list_date"])

    # 5 个变体
    configs = [
        ("A", {"k": 5, "hold_days": 20, "window": 20, "weight_mode": "equal"}),
        ("B", {"k": 5, "hold_days": 20, "window": 60, "weight_mode": "equal"}),
        ("C", {"k": 10, "hold_days": 20, "window": 20, "weight_mode": "equal"}),
        ("D", {"k": 5, "hold_days": 20, "window": 20, "weight_mode": "mcap"}),
        ("E", {"k": 5, "hold_days": 60, "window": 20, "weight_mode": "equal"}),
    ]
    rs: dict[str, BTResult] = {}
    ms: dict[str, dict] = {}

    # 基准
    bench_ret = close.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    bench_text = "全市场等权 (HS300 仅覆盖至 2022-12-22，作为辅助参考)"
    hs300_in_range = hs300.reindex(close.index).dropna()
    if len(hs300_in_range) >= int(close.shape[0] * 0.3):
        ms["HS300"] = perf_stats(
            (1 + hs300_in_range.pct_change().fillna(0)).cumprod(),
            hs300_in_range.pct_change().fillna(0),
        )
    for lbl, cfg in configs:
        r = run_backtest(close, mv, f, name=lbl, **cfg)
        rs[lbl] = r
        ms[lbl] = perf_stats(r.nav, r.ret, bench_ret)
        print(
            f"  {lbl}: ann={ms[lbl].get('ann', 0) * 100:.2f}% "
            f"sharpe={ms[lbl].get('sharpe', 0):.2f} "
            f"mdd={ms[lbl].get('mdd', 0) * 100:.2f}% "
            f"ir={ms[lbl].get('ir', 0):.2f}",
            flush=True,
        )

    # 基准绩效 — 已由前面的 bench 逻辑写入 ms

    # 月均换手 / 月均持仓
    mst_turn: dict[str, float] = {}
    mst_hold: dict[str, float] = {}
    for k, r in rs.items():
        # 单边换手率：trade_flow 是单边仓位替换比例（日）。月度 resample('ME').sum()。
        # 每月总单边换手率（>0 表示买卖总仓位比例，单边）
        monthly_turn = pd.Series(r.turnover_monthly)
        # 每月平均持仓数
        monthly_hold = pd.Series(r.holdings_monthly)
        mst_turn[k] = float(monthly_turn.mean()) if len(monthly_turn) else 0.0
        mst_hold[k] = float(monthly_hold.mean()) if len(monthly_hold) else 0.0

    write_report(ms, mst_turn, mst_hold, bench_text)
    print(f"[DONE] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
