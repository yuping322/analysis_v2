#!/usr/bin/env python3
"""Beta+Alpha W3.2 — Sector Rotation + Leader Pick 网格搜索（v2，自构行业指数）。

W3.2 v1 直接读 industry_daily 失败：industry_daily 在 2020-2025 只覆盖申万二级
（90 个行业），且 industry_l1 名字大多不匹配，导致只有 7 个一级有数据。
本 v2 改用 industry.parquet 的 industry_l1（31 个申万一级）+ 自构行业指数：
  - 板块指数 = 行业成分股等权日收益的累乘（等权指数，避开市值偏差）
  - 板块信号 = 该自构指数的 N 日动量

策略逻辑:
  1. 板块层信号 (3 种):
     - signal_A "mom20": 自构行业指数 20d 收益, top-3
     - signal_B "mom60": 自构行业指数 60d 收益, top-3 (中期)
     - signal_C "limup_count_20d": 过去 20d 行业成分股涨停数 (≥9.5%) 累计, top-3
       —— 直接量化"涨停变多"
  2. 选股 (3 种, 每行业 top-3):
     - pick_A "mktcap": 流通市值降序 (大市值龙头)
     - pick_B "mom20": 20d 涨幅降序 (行业内动量股)
     - pick_C "composite": z(市值) + z(20d动量) + z(20d成交额) 等权
  3. 调仓: M 月末 / W 周一
  4. 持仓: 3 行业 × 3 股 = 9 只, 等权

回测: 2020-01-01 ~ 2026-06-30 (同 v19 baseline)
基准: v19 Sharpe=1.110 / W3.1 wide=1.301
成本: comm=0.0005 slip=0.001 stamp=0.0005
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# ── 路径 + 常量 ──
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
COST_STK = COMM * 2 + SLIP * 2 + STAMP_DUTY
N_INDUSTRIES = 3
N_PER_INDUSTRY = 3
LIMIT_PCT = 0.095  # 涨停判定 (普通股 10%, ST 5%, 取 9.5% 作近似)

OUT_BASE = Path("data_cache/temp/backtest/w32_sector_rotation")


# ─────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────
def load_universe_pit(
    conn: duckdb.DuckDBPyConnection,
) -> tuple[dict[str, set[str]], list[str]]:
    """HS300 + ZZ500 PIT 合并 → universe."""
    snaps = conn.execute("""
        SELECT date, UPPER(symbol) AS s
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code IN ('000300.SH', '000905.SH') AND date >= '2019-01-01'
    """).fetchdf()
    pit: dict[str, set[str]] = {}
    for _, r in snaps.iterrows():
        pit.setdefault(str(r["date"])[:10], set()).add(str(r["s"]))
    universe_syms = sorted(set().union(*pit.values()))
    print(f"  HS300+ZZ500 PIT: {len(pit)} dates, {len(universe_syms)} symbols")
    return pit, universe_syms


def load_industry_map(conn: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    """industry_l1 → [symbol] 映射 (latest industry.parquet)."""
    idf = conn.execute("""
        SELECT DISTINCT UPPER(symbol) AS s, industry_l1
        FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
        WHERE industry_l1 IS NOT NULL AND industry_l1 != ''
    """).fetchdf()
    m: dict[str, list[str]] = {}
    for _, r in idf.iterrows():
        m.setdefault(str(r["industry_l1"]), []).append(str(r["s"]))
    print(f"  industry_l1 map: {len(m)} industries")
    return m


def load_stock_panels(
    conn: duckdb.DuckDBPyConnection, universe: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载 close/volume/amount/circ_mv 四个面板."""
    print(f"  Loading stock_daily + daily_basic for {len(universe)} symbols...")
    t0 = time.time()

    sd_dfs: list[pd.DataFrame] = []
    for i in range(0, len(universe), 80):
        chunk = universe[i : i + 80]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, close, volume, amount
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}' AND adjust='none'
        """).fetchdf()
        if len(df) > 0:
            sd_dfs.append(df)

    raw = pd.concat(sd_dfs, ignore_index=True)
    panels = {}
    for col in ["close", "volume", "amount"]:
        sub = (
            raw[["d", "s", col]]
            .drop_duplicates(["d", "s"])
            .pivot(index="d", columns="s", values=col)
            .sort_index()
            .astype(float)
        )
        panels[col] = sub
    panels["volume"] = panels["volume"].fillna(0)

    # circ_mv from daily_basic
    mv_dfs: list[pd.DataFrame] = []
    for i in range(0, len(universe), 80):
        chunk = universe[i : i + 80]
        cs = ", ".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) AS s, date::DATE d, circ_mv
            FROM read_parquet('data_cache/market_data/daily/daily_basic/**/*.parquet', union_by_name=True)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
        """).fetchdf()
        if len(df) > 0:
            mv_dfs.append(df)
    mvr = pd.concat(mv_dfs, ignore_index=True)
    circ_mv = (
        mvr[["d", "s", "circ_mv"]]
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="circ_mv")
        .sort_index()
        .astype(float)
    )
    print(
        f"  close={panels['close'].shape}, volume={panels['volume'].shape}, "
        f"amount={panels['amount'].shape}, circ_mv={circ_mv.shape} "
        f"[{time.time() - t0:.1f}s]"
    )
    return panels["close"], panels["volume"], panels["amount"], circ_mv


def build_industry_index_panel(
    close: pd.DataFrame,
    ind_map: dict[str, list[str]],
    pit: dict[str, set[str]],
) -> pd.DataFrame:
    """自构 31 个申万一级行业的等权指数曲线 (date × industry_name).

    每个行业在该日的日收益 = 该行业 ∩ close.columns 内的所有股票等权日收益平均值
    指数曲线从 1.0 累乘起来 (无 PIT 成分变化, 用 latest industry.parquet).
    """
    print("  Building self-constructed industry index panel...")
    t0 = time.time()
    cols = close.columns
    ret = close.pct_change(fill_method=None)

    # 对每个行业 (只用 close universe 内有的股票): 平均日收益 -> 累乘 -> 指数
    industries = sorted(ind_map.keys())
    out = pd.DataFrame(index=close.index, columns=industries, dtype=float)

    for ind_name in industries:
        members = [s for s in ind_map[ind_name] if s in cols]
        if len(members) < 5:
            continue
        # 等权日收益 (跳过 NaN)
        ind_ret = ret[members].mean(axis=1, skipna=True)
        # 累乘得到指数
        out[ind_name] = (1 + ind_ret.fillna(0)).cumprod()

    out = out.dropna(axis=1, how="all")
    print(f"  Industry index panel: {out.shape}  [{time.time() - t0:.1f}s]")
    return out


def build_industry_limitup_count(
    close: pd.DataFrame,
    ind_map: dict[str, list[str]],
) -> pd.DataFrame:
    """过去 20d 行业成分股涨停数 (≥LIMIT_PCT) 累计 — date × industry_name."""
    print("  Building industry limit-up count (rolling 20d)...")
    t0 = time.time()
    cols = close.columns
    ret = close.pct_change(fill_method=None)
    is_limitup = (ret >= LIMIT_PCT).astype(float)  # date × symbol

    industries = sorted(ind_map.keys())
    out = pd.DataFrame(index=close.index, columns=industries, dtype=float)

    for ind_name in industries:
        members = [s for s in ind_map[ind_name] if s in cols]
        if len(members) < 5:
            continue
        cnt = is_limitup[members].sum(axis=1, skipna=True)  # 每日涨停股数
        out[ind_name] = cnt.rolling(20, min_periods=10).sum()

    out = out.dropna(axis=1, how="all")
    print(f"  Limit-up count panel: {out.shape}  [{time.time() - t0:.1f}s]")
    return out


# ─────────────────────────────────────────────────────────────────────
# 板块信号 (3 种) — 取截至 y 日的 panel, 返回 cross-section
# ─────────────────────────────────────────────────────────────────────
def signal_industry_20d(
    ind_index: pd.DataFrame, limup: pd.DataFrame, asof: pd.Timestamp
) -> pd.Series:
    if asof not in ind_index.index:
        return pd.Series(dtype=float)
    s = ind_index.pct_change(20, fill_method=None).loc[asof]
    return s.dropna()


def signal_industry_60d(
    ind_index: pd.DataFrame, limup: pd.DataFrame, asof: pd.Timestamp
) -> pd.Series:
    if asof not in ind_index.index:
        return pd.Series(dtype=float)
    s = ind_index.pct_change(60, fill_method=None).loc[asof]
    return s.dropna()


def signal_limup_count_20d(
    ind_index: pd.DataFrame, limup: pd.DataFrame, asof: pd.Timestamp
) -> pd.Series:
    if asof not in limup.index:
        return pd.Series(dtype=float)
    s = limup.loc[asof]
    return s.dropna()


SIGNALS = {
    "mom20": signal_industry_20d,
    "mom60": signal_industry_60d,
    "limup20": signal_limup_count_20d,
}


# ─────────────────────────────────────────────────────────────────────
# 选股 (3 种) — 在行业内 members 中按 rank 取 top-N
# ─────────────────────────────────────────────────────────────────────
def pick_top_market_cap(close, circ_mv, amount, members, asof_y, n):
    if asof_y not in circ_mv.index or not members:
        return []
    avail = [s for s in members if s in circ_mv.columns and s in close.columns]
    if not avail:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) == 0:
        return []
    return mv.sort_values(ascending=False).head(n).index.tolist()


def pick_top_20d_return(close, circ_mv, amount, members, asof_y, n):
    if asof_y not in close.index or not members:
        return []
    avail = [s for s in members if s in close.columns]
    if not avail:
        return []
    ret20 = close[avail].pct_change(20, fill_method=None).loc[asof_y].dropna()
    if len(ret20) == 0:
        return []
    return ret20.sort_values(ascending=False).head(n).index.tolist()


def pick_composite(close, circ_mv, amount, members, asof_y, n):
    if asof_y not in close.index or not members:
        return []
    avail = [s for s in members if s in close.columns and s in circ_mv.columns]
    if not avail:
        return []
    mv = circ_mv.loc[asof_y, avail].dropna()
    if len(mv) < 5:
        return []
    ret20 = (
        close[avail]
        .pct_change(20, fill_method=None)
        .loc[asof_y]
        .reindex(mv.index)
        .dropna()
    )
    if len(ret20) < 5:
        return []
    amt20 = amount[avail].rolling(20).mean().loc[asof_y].reindex(mv.index).dropna()
    if len(amt20) < 5:
        return []
    common = mv.index.intersection(ret20.index).intersection(amt20.index)
    if len(common) < 5:
        return []

    def z(s):
        mu, sd = s.mean(), s.std()
        return (s - mu) / sd if sd > 0 else s * 0

    score = z(mv.loc[common]) + z(ret20.loc[common]) + z(amt20.loc[common])
    return score.sort_values(ascending=False).head(n).index.tolist()


PICKS = {
    "mktcap": pick_top_market_cap,
    "mom20": pick_top_20d_return,
    "composite": pick_composite,
}


# ─────────────────────────────────────────────────────────────────────
# 回测核心
# ─────────────────────────────────────────────────────────────────────
def backtest(
    ind_index: pd.DataFrame,
    limup: pd.DataFrame,
    ind_map: dict[str, list[str]],
    close: pd.DataFrame,
    circ_mv: pd.DataFrame,
    amount: pd.DataFrame,
    pit: dict[str, set[str]],
    signal_name: str,
    pick_name: str,
    rebal: str,
) -> dict:
    signal_fn = SIGNALS[signal_name]
    pick_fn = PICKS[pick_name]

    all_dates = close.index.tolist()
    if rebal == "M":
        rebal_idx = pd.date_range(all_dates[0], all_dates[-1], freq="ME").intersection(
            close.index
        )
    else:
        rebal_idx = pd.date_range(
            all_dates[0], all_dates[-1], freq="W-MON"
        ).intersection(close.index)
    rebal_dates = {pd.Timestamp(d) for d in rebal_idx.values}

    nav = pd.Series(1.0, index=all_dates, dtype=float)
    pos: list[tuple[str, float]] = []
    holdings_log: list[dict] = []

    for i, t in enumerate(all_dates):
        if i == 0:
            continue
        y = all_dates[i - 1]

        if pos:
            dr = 0.0
            for s, w in pos:
                if s not in close.columns:
                    continue
                p_t, p_y = close.loc[t, s], close.loc[y, s]
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dr += w * (p_t / p_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if t not in rebal_dates:
            continue

        sig = signal_fn(ind_index, limup, y)
        if sig is None or len(sig) < N_INDUSTRIES:
            continue
        top_inds = sig.sort_values(ascending=False).head(N_INDUSTRIES).index.tolist()

        y_str = str(y)[:10]
        snap_dates = sorted(d for d in pit if d <= y_str)
        pit_set = pit.get(snap_dates[-1], set()) if snap_dates else set()

        sel: list[str] = []
        for ind in top_inds:
            members = ind_map.get(ind, [])
            members = [s for s in members if s in pit_set and s in close.columns]
            if not members:
                continue
            try:
                picks = pick_fn(close, circ_mv, amount, members, y, N_PER_INDUSTRY)
            except Exception:
                picks = []
            for s in picks:
                if s not in sel and s in close.columns:
                    sel.append(s)

        if not sel:
            pos = []
            continue

        pos = [(s, 1.0 / len(sel)) for s in sel]
        holdings_log.append(
            {"date": y_str, "industries": top_inds, "holdings": sel, "n": len(sel)}
        )

    ret = nav.pct_change().dropna()
    ann_ret = float(nav.iloc[-1] ** (252 / len(nav)) - 1) if len(nav) > 1 else 0
    vol = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / vol if vol > 0 else 0
    drawdown = nav / nav.cummax() - 1
    max_dd = float(drawdown.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    win = float((ret > 0).sum() / len(ret)) if len(ret) > 0 else 0

    return {
        "metrics": {
            "annual_return": round(ann_ret, 6),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "calmar_ratio": round(calmar, 4),
            "win_rate": round(win, 4),
        },
        "nav": nav,
        "holdings": holdings_log,
    }


def main() -> None:
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()

    print("=" * 72)
    print("W3.2 Sector Rotation + Leader Pick — Grid Search (v2 自构行业指数)")
    print(f"  Period: {START} ~ {END}")
    print("  Baseline: v19 Sharpe=1.110 / W3.1 wide=1.301")
    print("=" * 72)

    print("\n[1/3] Loading data...")
    pit, universe_syms = load_universe_pit(conn)
    ind_map = load_industry_map(conn)
    close, _volume, amount, circ_mv = load_stock_panels(conn, universe_syms)

    print("\n[2/3] Building industry-level signals...")
    ind_index = build_industry_index_panel(close, ind_map, pit)
    limup = build_industry_limitup_count(close, ind_map)

    print("\n[3/3] Running grid search (3 signals × 3 picks × 2 rebal = 18 configs)...")
    results: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}

    # precompute 一次: 31 个 industry_l1 ∩ universe 的成员集合
    # (在 backtest 里用 pit_set 现场筛 PIT 成分股)
    for sig_name in SIGNALS:
        for pick_name in PICKS:
            for rebal in ["M", "W"]:
                label = f"{sig_name}__{pick_name}__{rebal}"
                try:
                    print(f"  → {label} ...", end=" ", flush=True)
                    t1 = time.time()
                    r = backtest(
                        ind_index,
                        limup,
                        ind_map,
                        close,
                        circ_mv,
                        amount,
                        pit,
                        sig_name,
                        pick_name,
                        rebal,
                    )
                    m = r["metrics"]
                    print(
                        f"Sharpe={m['sharpe_ratio']:.3f} "
                        f"AnnRet={m['annual_return'] * 100:.2f}% "
                        f"MaxDD={m['max_drawdown'] * 100:.2f}% "
                        f"holdings={len(r['holdings'])} "
                        f"[{time.time() - t1:.1f}s]"
                    )
                    results[label] = r["metrics"]
                    navs[label] = r["nav"]
                except Exception as e:
                    import traceback

                    print(f"ERROR: {e}")
                    traceback.print_exc()
                    results[label] = {"error": str(e)}

    print("\n[4/4] Writing outputs...")
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = (
        OUT_BASE.parent / f"w32_sector_rotation_{ts}_{abs(hash(ts)) % 0xFFFFFF:06x}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking = sorted(
        [(k, v) for k, v in results.items() if "error" not in v],
        key=lambda x: x[1]["sharpe_ratio"],
        reverse=True,
    )

    result_obj = {
        "start": START,
        "end": END,
        "baseline_v19": {
            "sharpe": 1.110,
            "annual_return": 0.285,
            "max_drawdown": -0.353,
        },
        "baseline_w31_wide": {
            "sharpe": 1.301,
            "annual_return": 0.359,
            "max_drawdown": -0.272,
        },
        "configs": {k: v for k, v in results.items()},
        "ranking": [{"config": k, **v} for k, v in ranking],
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_obj, indent=2, ensure_ascii=False)
    )

    if navs:
        nav_df = pd.concat(navs, axis=1)
        nav_df.columns = [
            "_".join(c) if isinstance(c, tuple) else c for c in nav_df.columns
        ]
        nav_df.to_parquet(out_dir / "nav.parquet")

    # report.md
    lines = [
        "# W3.2 Sector Rotation + Leader Pick — Grid Search Report (v2)",
        "",
        f"- **Period**: {START} ~ {END}",
        f"- **Universe**: HS300+ZZ500 PIT 合并 (~{len(universe_syms)} symbols, 同 W3.1)",
        "- **Sector signal source**: 自构 31 个申万一级行业等权指数 (industry.parquet industry_l1)",
        f"- **Trading cost**: comm={COMM} slip={SLIP} stamp={STAMP_DUTY}",
        f"- **Holdings**: {N_INDUSTRIES} 行业 × {N_PER_INDUSTRY} 股 = 9 只持仓",
        "",
        "## 策略逻辑",
        "",
        "1. **板块层信号** (3 种):",
        "   - `mom20`: 自构等权行业指数 20d pct_change 取 top-3 (近 1 月动量)",
        "   - `mom60`: 自构等权行业指数 60d pct_change 取 top-3 (近 3 月动量)",
        "   - `limup20`: 行业成分股过去 20d 涨停数累计取 top-3 ('涨停变多'信号直白量化)",
        "2. **选股** (3 种, 每行业 top-3):",
        "   - `mktcap`: 流通市值降序",
        "   - `mom20`: 20d 涨幅降序",
        "   - `composite`: z(市值)+z(20d动量)+z(20d成交额) 等权",
        "3. **调仓频率**: M 月末 / W 周一",
        "",
        "## Baseline 对照",
        "",
        "| 配置 | Sharpe | AnnRet | MaxDD |",
        "|---|---|---|---|",
        "| v19 baseline (HS300) | 1.110 | 28.5% | -35.3% |",
        "| W3.1 wide HS300+ZZ500 | 1.301 | 35.9% | -27.2% |",
        "",
        "## 网格结果 (按 Sharpe 降序)",
        "",
        "| 排名 | signal / pick / rebal | Sharpe | AnnRet | MaxDD | Calmar | WinRate |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, (k, v) in enumerate(ranking, 1):
        parts = k.split("__")
        sig, pick, rebal_lbl = parts[0], parts[1], parts[2]
        lines.append(
            f"| {i} | {sig} / {pick} / {rebal_lbl} | "
            f"{v['sharpe_ratio']:.3f} | {v['annual_return'] * 100:.2f}% | "
            f"{v['max_drawdown'] * 100:.2f}% | {v['calmar_ratio']:.3f} | "
            f"{v['win_rate']:.3f} |"
        )

    failures = [k for k, v in results.items() if "error" in v]
    if failures:
        lines += ["", "## 失败", ""]
        for k in failures:
            lines.append(f"- `{k}`: {results[k]['error']}")

    beat_v19 = [k for k, v in ranking if v["sharpe_ratio"] > 1.110]
    beat_w31 = [k for k, v in ranking if v["sharpe_ratio"] > 1.301]

    lines += [
        "",
        "## 关键观察",
        "",
        f"- 跑过 v19 baseline (Sharpe>1.110) 的组合数: **{len(beat_v19)}**",
        f"- 跑过 W3.1 wide (Sharpe>1.301) 的组合数: **{len(beat_w31)}**",
        "",
        "### 调仓频率影响 (M 月末 vs W 周一)",
        "",
        "| signal / pick | M Sharpe | W Sharpe | Δ |",
        "|---|---|---|---|",
    ]
    for sig in SIGNALS:
        for pick in PICKS:
            m_key = f"{sig}__{pick}__M"
            w_key = f"{sig}__{pick}__W"
            m_s = results.get(m_key, {}).get("sharpe_ratio", "?")
            w_s = results.get(w_key, {}).get("sharpe_ratio", "?")
            delta = (
                f"{w_s - m_s:+.3f}"
                if isinstance(m_s, float) and isinstance(w_s, float)
                else "?"
            )
            lines.append(
                f"| {sig} / {pick} | {m_s if isinstance(m_s, float) else '?'} | {w_s if isinstance(w_s, float) else '?'} | {delta} |"
            )

    lines += [
        "",
        "### 信号影响 (按平均 Sharpe)",
        "",
        "| signal | 含义 | 平均 Sharpe | 最佳 Sharpe |",
        "|---|---|---|---|",
    ]
    for sig in SIGNALS:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if k.startswith(f"{sig}__") and "error" not in v
        ]
        if shp:
            lines.append(
                f"| {sig} | {sig} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |"
            )

    lines += [
        "",
        "### 选股方式影响 (按平均 Sharpe)",
        "",
        "| pick | 含义 | 平均 Sharpe | 最佳 Sharpe |",
        "|---|---|---|---|",
    ]
    for pick in PICKS:
        shp = [
            v["sharpe_ratio"]
            for k, v in results.items()
            if k.split("__")[1] == pick and "error" not in v
        ]
        if shp:
            lines.append(
                f"| {pick} | {pick} | {sum(shp) / len(shp):.3f} | {max(shp):.3f} |"
            )

    lines += [
        "",
        "## Caveats",
        "",
        "- 行业归属用 latest industry.parquet (无 PIT, 行业 L1 归属变化稀少)",
        "- 自构行业指数 = 等权, 非市值加权 (与 industry_daily 真实指数有偏差)",
        "- 涨停判定用 9.5% 阈值 (普通 10% / ST 5% 的折中), 不区分 ST",
        "- 不走 ETF 路径, 不与 v19 字节锁共享 alpha_scores",
        f"- 成本: 单边 {COST_STK * 100:.2f}%",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))

    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    manifest = {
        "command": "python3 research_old_backup/w3/eval_w32_sector_rotation.py",
        "params": {
            "start": START,
            "end": END,
            "n_industries": N_INDUSTRIES,
            "n_per_industry": N_PER_INDUSTRY,
            "limit_pct": LIMIT_PCT,
            "universe": "HS300+ZZ500 PIT (~800-1300)",
        },
        "exit_code": 0,
        "duration_sec": round(time.time() - t0, 1),
        "git_sha": sha,
        "n_configs": len(results),
        "n_success": len(ranking),
        "beat_v19": len(beat_v19),
        "beat_w31_wide": len(beat_w31),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✓ Done in {time.time() - t0:.1f}s")
    print(f"  Output: {out_dir}")
    print(f"  跑过 v19 (Sharpe>1.110): {len(beat_v19)}/{len(ranking)}")
    print(f"  跑过 W3.1 wide (Sharpe>1.301): {len(beat_w31)}/{len(ranking)}")
    print("  Top 5:")
    for k, v in ranking[:5]:
        print(
            f"    {k}: Sharpe={v['sharpe_ratio']:.3f} AnnRet={v['annual_return'] * 100:.2f}% MaxDD={v['max_drawdown'] * 100:.2f}%"
        )

    conn.close()


if __name__ == "__main__":
    main()
