"""跑全部本地 81 个同花顺概念板块 vs v19 baseline (HS300 only) 与 wide HS300+ZZ500 baseline。

按 AGENTS.md 既有 W3.1 path：
- baseline_HS300     Sharpe=1.110 (v19 default)
- wide_HS300_ZZ500   Sharpe=1.301
这两个数字会从本脚本同步跑出来对比，避免环境差异。

数据源说明：
- 本地 concept_member.parquet 只有 81 个同花顺风格/省份板块
  （不是真概念板块 CPO/MLOps 等 462 个 EM 板块）
- include_date 100% NaT → lookahead bias, 仅乐观估计上界
- AGENTS.md 里之前跑过的 8 个 .TI 中等大小概念板块，部分 concept_code 已不在表里

如果 81 个里有一个 Sharpe > 1.30, 说明该方向值得进一步投资 PIT 重建；
如果都 < 1.30, 与 AGENTS.md §0.5 假设吻合："universe 宽度比换因子更关键"。

输出：
  data_cache/temp/research/concept_batch_<run_id>/
    summary.csv          # 81 行 × (concept_code, name, n_members, sharpe, ann_ret, max_dd)
    summary.json
    manifest.json
    report.md
"""

from __future__ import annotations

import argparse
import json
import time

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.backtesting.etf_backtest import (
    _compute_metrics,
    run_beta_alpha,
)
from analysis_v2.cli_commands.etf import (
    ETF_CODES,
    _load_hs300_pit,
    _load_index_pit,
    _load_industry_map,
    _merge_pit,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context

CONCEPT_MEMBER_PATH = (
    "data_cache/market_data/meta/concept_member/fetch_date=2026-07-08/data.parquet"
)
CONCEPT_LIST_PATH = (
    "data_cache/market_data/meta/concept_list/fetch_date=2026-07-08/data.parquet"
)


def _load_concepts() -> pd.DataFrame:
    """返回 [(concept_code, concept_name, n_members, symbols_set), ...]."""
    cm = pd.read_parquet(CONCEPT_MEMBER_PATH)
    cl = pd.read_parquet(CONCEPT_LIST_PATH)
    name_map = cl.set_index("concept_code")["concept_name"].to_dict()
    counts = cm.groupby("concept_code")["symbol"].nunique().sort_values(ascending=False)

    rows = []
    for code, n in counts.items():
        syms = cm.loc[cm["concept_code"] == code, "symbol"].unique().tolist()
        syms = [s.upper() for s in syms if isinstance(s, str)]
        rows.append(
            {
                "concept_code": code,
                "concept_name": name_map.get(code, ""),
                "n_members": n,
                "symbols": syms,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("n_members", ascending=False)
        .reset_index(drop=True)
    )


def _load_etf_close(conn, start, end):
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    df = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    close = (
        df.drop(columns=["volume"])
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    vol = (
        df.drop(columns=["close"])
        .drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    if "511880.SH" not in close.columns:
        close["511880.SH"] = np.nan
    if "511880.SH" not in vol.columns:
        vol["511880.SH"] = np.nan
    return close, vol


def _load_warehouse_stocks(conn, all_symbols, start, end, min_obs=200):
    """Load stock close+volume for the universe aggregate."""
    sl_c, sl_v = [], []
    syms = sorted(set(s for s in all_symbols if isinstance(s, str)))
    for i in range(0, len(syms), 200):
        chunk = syms[i : i + 200]
        cs = ",".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}'
              AND adjust='none'
        """).fetchdf()
        if not df.empty:
            sl_c.append(df.drop(columns=["volume"]))
            sl_v.append(df.drop(columns=["close"]))
    if not sl_c:
        return pd.DataFrame(), pd.DataFrame()
    cdf = pd.concat(sl_c, ignore_index=True)
    vdf = pd.concat(sl_v, ignore_index=True)
    close = (
        cdf.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    vol = (
        vdf.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    # Filter min_obs
    gs = [s for s in close.columns if close[s].notna().sum() >= min_obs]
    close = close[gs]
    common = [s for s in close.columns if s in vol.columns]
    return close[common], vol[common]


def main(start: str = "2020-01-01", end: str = "2026-06-30"):
    ctx = init_run_context(domain="research", command="concept-batch")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[concept-batch] {start} → {end}")
    print(f"[concept-batch] out_dir={out_dir}")

    concepts = _load_concepts()
    print(
        f"[concept-batch] loaded {len(concepts)} concepts, "
        f"members range {concepts['n_members'].min()}~{concepts['n_members'].max()}"
    )

    conn = duckdb.connect()
    etf_close, etf_volume = _load_etf_close(conn, start, end)
    print(f"[concept-batch] etf_close={etf_close.shape} [{time.time() - t0:.0f}s]")

    ind_map = _load_industry_map(conn)
    hs300_pit = _load_hs300_pit(conn)
    print(
        f"[concept-batch] HS300 PIT: {len(hs300_pit)} dates, "
        f"industry_map: {len(ind_map)} industries [{time.time() - t0:.0f}s]"
    )

    # Pre-load ALL concept symbols once to share stock_close/volume load
    all_sym = set()
    for s in concepts["symbols"]:
        all_sym.update(s)
    inter = all_sym & set().union(*hs300_pit.values())
    print(
        f"[concept-batch] all concept symbols: {len(all_sym)}, "
        f"intersect with HS300 PIT: {len(inter)}"
    )

    stock_close, stock_volume = _load_warehouse_stocks(
        conn, list(all_sym), start, end, min_obs=150
    )
    print(f"[concept-batch] stock_close={stock_close.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    zz500_pit = _load_index_pit(duckdb.connect(), "000905.SH")
    wide_pit = _merge_pit(hs300_pit, zz500_pit) if zz500_pit else hs300_pit
    wide_syms = sorted(wide_pit[max(wide_pit.keys())])
    conn2 = duckdb.connect()
    sc_wide, sv_wide = _load_warehouse_stocks(conn2, wide_syms, start, end, min_obs=200)
    conn2.close()
    print(f"[concept-batch] wide stock_close={sc_wide.shape} [{time.time() - t0:.0f}s]")

    # ── A. baseline HS300 only (v19) ──
    latest_hs300 = max(hs300_pit.keys())
    stocks_300 = sorted(hs300_pit[latest_hs300])
    conn3 = duckdb.connect()
    sc_300, sv_300 = _load_warehouse_stocks(conn3, stocks_300, start, end, min_obs=250)
    conn3.close()
    nav_hs300 = run_beta_alpha(
        etf_close, etf_volume, sc_300, sv_300, hs300_pit, ind_map
    )
    m_hs300 = _compute_metrics(nav_hs300)
    print(
        f"[concept-batch] baseline HS300 Sharpe={m_hs300['sharpe_ratio']:.4f} "
        f"AnnRet={m_hs300['annual_return']:.4f} MaxDD={m_hs300['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── B. wide HS300+ZZ500 ──
    nav_wide = run_beta_alpha(
        etf_close, etf_volume, sc_wide, sv_wide, wide_pit, ind_map
    )
    m_wide = _compute_metrics(nav_wide)
    print(
        f"[concept-batch] wide HS300+ZZ500 Sharpe={m_wide['sharpe_ratio']:.4f} "
        f"AnnRet={m_wide['annual_return']:.4f} MaxDD={m_wide['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── C. 81 个 concept ──
    rows = []
    for i, r in concepts.iterrows():
        code = r["concept_code"]
        name = r["concept_name"]
        syms = r["symbols"]
        # concept PIT: 把 latest snapshot 复用到所有 HS300 PIT 日期
        concept_pit = {d: set(syms) for d in hs300_pit.keys()}
        # stock_close 在该 concept 上有数据
        avail_cols = [s for s in syms if s in stock_close.columns]
        if len(avail_cols) < 10:
            rows.append(
                {
                    "concept_code": code,
                    "concept_name": name,
                    "n_members": r["n_members"],
                    "stocks_w_data": len(avail_cols),
                    "sharpe_ratio": np.nan,
                    "annual_return": np.nan,
                    "max_drawdown": np.nan,
                    "n_rebal_dates": 0,
                    "error": "too few stocks",
                }
            )
            print(
                f"[{i + 1:3d}/{len(concepts)}] {code:>10}  {str(name)[:18]:<18}  SKIP "
                f"({len(avail_cols)}<10 stocks)"
            )
            continue
        try:
            sc = stock_close[avail_cols]
            sv = (
                stock_volume[avail_cols]
                if avail_cols[0] in stock_volume.columns
                else sc * 1000
            )
            nav = run_beta_alpha(etf_close, etf_volume, sc, sv, concept_pit, ind_map)
            m = _compute_metrics(nav)
            rows.append(
                {
                    "concept_code": code,
                    "concept_name": name,
                    "n_members": r["n_members"],
                    "stocks_w_data": len(avail_cols),
                    "sharpe_ratio": m["sharpe_ratio"],
                    "annual_return": m["annual_return"],
                    "max_drawdown": m["max_drawdown"],
                    "n_rebal_dates": int((nav.index[1:] != nav.index[:-1]).sum()),
                    "error": "",
                }
            )
            print(
                f"[{i + 1:3d}/{len(concepts)}] {code:>10}  {str(name)[:18]:<18}  "
                f"Sh={m['sharpe_ratio']:.3f}  Ret={m['annual_return']:.3f}  "
                f"DD={m['max_drawdown']:.3f}  [{time.time() - t0:.0f}s]"
            )
        except Exception as e:
            rows.append(
                {
                    "concept_code": code,
                    "concept_name": name,
                    "n_members": r["n_members"],
                    "stocks_w_data": len(avail_cols),
                    "sharpe_ratio": np.nan,
                    "annual_return": np.nan,
                    "max_drawdown": np.nan,
                    "n_rebal_dates": 0,
                    "error": str(e)[:80],
                }
            )
            print(
                f"[{i + 1:3d}/{len(concepts)}] {code:>10}  {str(name)[:18]:<18}  ERR: {e}"
            )

    df = pd.DataFrame(rows).sort_values(
        "sharpe_ratio", ascending=False, na_position="last"
    )
    df.to_csv(out_dir / "concept_summary.csv", index=False)
    print(f"\n[concept-batch] Wrote {out_dir / 'concept_summary.csv'}")
    print(f"[concept-batch] Total time: {time.time() - t0:.0f}s")

    # ── Summary report ──
    summary = {
        "start": start,
        "end": end,
        "n_concepts": len(df),
        "n_concepts_ran": int(df["sharpe_ratio"].notna().sum()),
        "baselines": {
            "HS300_only": m_hs300,
            "HS300_ZZ500_wide": m_wide,
        },
        "best_5_concepts": df.head(5)[
            [
                "concept_code",
                "concept_name",
                "n_members",
                "sharpe_ratio",
                "annual_return",
                "max_drawdown",
            ]
        ].to_dict(orient="records"),
        "worst_5_concepts": df.dropna(subset=["sharpe_ratio"])
        .tail(5)[
            [
                "concept_code",
                "concept_name",
                "n_members",
                "sharpe_ratio",
                "annual_return",
                "max_drawdown",
            ]
        ]
        .to_dict(orient="records"),
    }
    (out_dir / "concept_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )

    md = [
        "# Concept Batch Backtest Report",
        "",
        f"- Period: {start} → {end}",
        f"- Concepts tried: {len(df)}",
        f"- Concepts ran (with valid NAV): {int(df['sharpe_ratio'].notna().sum())}",
        f"- Total time: {time.time() - t0:.0f}s",
        "",
        "## Baselines",
        "",
        "| Universe | Sharpe | AnnRet | MaxDD |",
        "|---|---:|---:|---:|",
        f"| HS300 only (v19)      | {m_hs300['sharpe_ratio']:.4f} | {m_hs300['annual_return']:.4f} | {m_hs300['max_drawdown']:.4f} |",
        f"| HS300+ZZ500 (wide W3.1) | {m_wide['sharpe_ratio']:.4f} | {m_wide['annual_return']:.4f} | {m_wide['max_drawdown']:.4f} |",
        "",
        "## Top 10 Concepts by Sharpe",
        "",
        "| rank | concept_code | name | members | stocks_w_data | Sharpe | AnnRet | MaxDD |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for i, r in df.head(10).iterrows():
        if pd.isna(r["sharpe_ratio"]):
            continue
        md.append(
            f"| {i + 1} | {r['concept_code']} | {r['concept_name']} | {r['n_members']} | {r['stocks_w_data']} | {r['sharpe_ratio']:.4f} | {r['annual_return']:.4f} | {r['max_drawdown']:.4f} |"
        )
    md += [
        "",
        "## Bottom 10 Concepts",
        "",
        "| concept_code | name | members | Sharpe | AnnRet | MaxDD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in df.dropna(subset=["sharpe_ratio"]).tail(10).iterrows():
        md.append(
            f"| {r['concept_code']} | {r['concept_name']} | {r['n_members']} | {r['sharpe_ratio']:.4f} | {r['annual_return']:.4f} | {r['max_drawdown']:.4f} |"
        )
    md += [
        "",
        f"## Concepts that BEAT wide HS300+ZZ500 (Sharpe > {m_wide['sharpe_ratio']:.4f})",
        "",
    ]
    beat = df[df["sharpe_ratio"] > m_wide["sharpe_ratio"]]
    if beat.empty:
        md.append(
            "**None** — all 81 concepts lose to wide HS300+ZZ500. "
            "Confirms AGENTS.md §0.5 hypothesis: universe width beats factor swap."
        )
    else:
        md.append("| concept_code | name | members | Sharpe | vs wide |")
        md.append("|---|---|---:|---:|---:|")
        for _, r in beat.iterrows():
            md.append(
                f"| {r['concept_code']} | {r['concept_name']} | {r['n_members']} | {r['sharpe_ratio']:.4f} | +{r['sharpe_ratio'] - m_wide['sharpe_ratio']:.4f} |"
            )

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("[concept-batch] report.md written")
    print(f"[concept-batch] out_dir={out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()
    main(args.start, args.end)
