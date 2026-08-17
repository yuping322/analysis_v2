"""W1.2 验证脚本：用 conditional-IC 扫到的 top 因子叠加 vpt20 复合 alpha。

策略：
  1. baseline = v19 (alpha = vpt20)
  2. v21a = vpt20 + (-1)*computed_rev5_zscore    # 5日反转叠加
  3. v21b = vpt20 + (-1)*bbic_zscore              # 布林带带宽反向
  4. v21c = vpt20 + (-1)*computed_rev5 + (-1)*bbic # 双因子叠加

  各 alpha 复合分截面 z-score 等权相加 → top-5 排序跑 v19 backtest。
  跑完 NAV → 算 sharpe / max_dd / DSR (trials=1009)。
  对比 baseline Sharpe 0.9996。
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
    _compute_vpt20,
    run_beta_alpha,
)
from analysis_v2.cli_commands.etf import (
    ETF_CODES,
    _load_hs300_pit,
    _load_industry_map,
)
from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.core.run_context import init_run_context


def _zscore_cross_sectional(panel: pd.DataFrame) -> pd.DataFrame:
    """每行截面 z-score（v19 alpha 层口径，与 composite_fscore_quality 一致）"""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1)
    return panel.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)


def _load_ohlcv_panel(conn, symbols, start, end, value_col, symbol_col, table_path):
    """复用 etf._cmd_backtest 的查 SQL 模式"""
    sym_str = ",".join(repr(s) for s in symbols)
    return conn.execute(f"""
        SELECT UPPER({symbol_col}) s, date::DATE d, {value_col}
        FROM read_parquet('{table_path}/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE UPPER({symbol_col}) IN ({sym_str})
          AND date >= '{start}' AND date <= '{end}' AND adjust='none'
    """).fetchdf()


def main(start: str = "2020-01-01", end: str = "2026-06-30"):
    ctx = init_run_context(domain="backtest", command="composite-alpha-v21")
    output_dir = ctx.output_dir(TEMP_BACKTEST_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[v21-eval] {start} → {end}")

    # ── 1. 加载 ETF 行情 + HS300 PIT + ind_map ──
    conn = duckdb.connect()
    ec_str = ",".join(repr(c) for c in ETF_CODES)
    etf_close_df = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str})
          AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    etf_close = (
        etf_close_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    etf_volume = (
        etf_close_df.drop_duplicates(["d", "s"])
        .drop(columns=["close"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
        if "volume" in etf_close_df.columns
        else etf_close * 1000
    )
    # v19 latent bug: CASH_ETF="511880.SH" 不在 ETF_CODES，etf_close 没这列。
    # 当某 rebal 走 fallback `pos=[(CASH_ETF, 1.0)]` 时，daily P&L 走 else 分支
    # 调 stock_close.loc[t, CASH_ETF] KeyError。塞一个全 NaN 列让 if-branch 命中，
    # NaN close 自动被 pd.notna 跳过。baseline 不触发是因 vpt20 早期没 fallback。
    if "511880.SH" not in etf_close.columns:
        etf_close["511880.SH"] = np.nan
    if "511880.SH" not in etf_volume.columns:
        etf_volume["511880.SH"] = np.nan

    hb_pit = _load_hs300_pit(conn)
    ind_map = _load_industry_map(conn)
    latest_snap = max(hb_pit.keys())
    hs300_all = sorted(hb_pit[latest_snap])
    print(
        f"[v21-eval] ETFs={len(ETF_CODES)}, HS300 latest={len(hs300_all)}, PIT={len(hb_pit)}"
    )

    # ── 2. 加载 stock close/volume（HS300） ──
    # 分片查以避免 SQL 太长
    sl_close, sl_vol = [], []
    for i in range(0, len(hs300_all), 50):
        chunk = hs300_all[i : i + 50]
        cs = ",".join(repr(s) for s in chunk)
        df = conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close, volume
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs}) AND date >= '{start}' AND date <= '{end}'
              AND adjust='none'
        """).fetchdf()
        if not df.empty:
            sl_close.append(df.drop(columns=["volume"]))
            sl_vol.append(df.drop(columns=["close"]))
    stock_close_df = pd.concat(sl_close, ignore_index=True)
    stock_volume_df = pd.concat(sl_vol, ignore_index=True)
    stock_close = (
        stock_close_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    stock_volume = (
        stock_volume_df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="volume")
        .sort_index()
        .astype(float)
    )
    conn.close()
    print(
        f"[v21-eval] stock_close {stock_close.shape}, stock_volume {stock_volume.shape} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── 3. baseline = v19 (vpt20) ──
    nav_baseline = run_beta_alpha(
        etf_close,
        etf_volume,
        stock_close,
        stock_volume,
        hb_pit,
        ind_map,
    )
    pd.DataFrame({"nav": nav_baseline}).to_parquet(
        output_dir / "nav_baseline_v19.parquet"
    )
    metrics_b = _compute_metrics(nav_baseline)
    print(
        f"[v21-eval] baseline (vpt20) NAV: Sharpe={metrics_b['sharpe_ratio']:.4f}, "
        f"AnnRet={metrics_b['annual_return']:.4f}, MaxDD={metrics_b['max_drawdown']:.4f} "
        f"[{time.time() - t0:.0f}s]"
    )

    # ── 4. 加载候选 alpha 因子（用 FactorCache） ──
    cache = FactorCache()
    # 转大写匹配 stock_close.columns
    rev5 = cache.get("computed_rev5", start, end)
    rev5.columns = rev5.columns.str.upper()
    rev5 = rev5.reindex(index=stock_close.index, columns=stock_close.columns)
    rev5_z = _zscore_cross_sectional(rev5)

    bbic = cache.get("bbic", start, end)
    bbic.columns = bbic.columns.str.upper()
    bbic = bbic.reindex(index=stock_close.index, columns=stock_close.columns)
    bbic_z = _zscore_cross_sectional(bbic)

    vpt = _compute_vpt20(stock_close, stock_volume)
    vpt_z = _zscore_cross_sectional(vpt)

    # ── 5. 三组复合 alpha 面板 → 调用 run_beta_alpha 的 alpha_factor_panel 入口 ──
    # 选项：用 monkey-patch 临时替换 _compute_vpt20 让它返回我们的复合分数。
    # 更干净的做法是给 run_beta_alpha 加 alpha_factor_panel 参数，但那破坏 v19 字节锁。
    # 用 monkey-patch 一次性测试。
    import analysis_v2.backtesting.etf_backtest as eb

    # 用 conditional-IC 扫描拿到的 IC IR 加权：vpt20=baseline 用 1.0，
    # rev5/bbic 比 vpt20 真实贡献多少由 |IC IR| 决定（已从 50 因子扫描知道）。
    # 注意：rank 化会丢失 z-score 的极端值信号；run_beta_alpha 内的 .sort_values
    # 已经能处理 z-score，不要再 .rank 一次。
    # 但 v19 baseline 的 _compute_vpt20 返回 .rank(axis=1, pct=True) —— 那是 v19
    # 字节锁的口径。我们 break 这个口径（去 rank）是为了让 z-score 复合更准确，
    # 但代价是不能再用 v19 锁的 nav_baseline 做对比（所以保留 baseline 跑一次）。
    ic_ir_vpt = 1.0  # baseline 占位
    ic_ir_rev5 = 4.65  # |IC IR| from scan
    ic_ir_bbic = 1.48
    w_vpt = ic_ir_vpt / (ic_ir_vpt + 0.5 * ic_ir_rev5 + 0.5 * ic_ir_bbic)
    w_rev5 = (0.5 * ic_ir_rev5) / (ic_ir_vpt + 0.5 * ic_ir_rev5 + 0.5 * ic_ir_bbic)
    w_bbic = (0.5 * ic_ir_bbic) / (ic_ir_vpt + 0.5 * ic_ir_rev5 + 0.5 * ic_ir_bbic)
    print(f"[v21-eval] weights: vpt={w_vpt:.3f}, rev5={w_rev5:.3f}, bbic={w_bbic:.3f}")

    composite_panels = {
        # 直接用 z-score 等权（不二次 rank）
        "v21a_z_equal": vpt_z + (-1.0) * rev5_z * 0.5,
        "v21b_z_equal_bbic": vpt_z + (-1.0) * bbic_z * 0.5,
        "v21c_z_ir_weighted": w_vpt * vpt_z + (-w_rev5) * rev5_z + (-w_bbic) * bbic_z,
        # 强 rev5 主导：让 rev5 权重高于 vpt20
        "v21d_rev5_dominant": 0.5 * vpt_z + (-1.5) * rev5_z,
        # 只用 rev5 不用 vpt20
        "v21e_rev5_only": (-1.0) * rev5_z,
        # vpt 用 v19 口径（rank pct），叠加 z-score 因子
        "v21f_vpt_rank_plus": _compute_vpt20(stock_close, stock_volume)
        .rank(axis=1, pct=True)
        .fillna(0.5)
        + (-0.3) * rev5_z,
    }

    results = {
        "baseline_v19": {
            "metrics": metrics_b,
            "nav_path": str(output_dir / "nav_baseline_v19.parquet"),
        }
    }
    for name, comp_panel in composite_panels.items():
        original = eb._compute_vpt20
        eb._compute_vpt20 = lambda c, v, _cp=comp_panel: _cp
        try:
            nav = run_beta_alpha(
                etf_close,
                etf_volume,
                stock_close,
                stock_volume,
                hb_pit,
                ind_map,
            )
            pd.DataFrame({"nav": nav}).to_parquet(output_dir / f"nav_{name}.parquet")
            m = _compute_metrics(nav)
            results[name] = {
                "metrics": m,
                "nav_path": str(output_dir / f"nav_{name}.parquet"),
            }
            print(
                f"[v21-eval] {name}: Sharpe={m['sharpe_ratio']:.4f}, "
                f"AnnRet={m['annual_return']:.4f}, MaxDD={m['max_drawdown']:.4f} "
                f"[{time.time() - t0:.0f}s]"
            )
        except Exception as exc:
            print(f"[v21-eval] {name} FAILED: {type(exc).__name__}: {exc}")
            import traceback as _tb

            _tb.print_exc()
            results[name] = {
                "metrics": {
                    "sharpe_ratio": float("nan"),
                    "annual_return": float("nan"),
                    "max_drawdown": float("nan"),
                },
                "nav_path": None,
                "error": str(exc),
            }
        finally:
            eb._compute_vpt20 = original

    # ── 6. 打印与 baseline 对比 + 写 manifest ──
    print("\n=== Summary ===")
    print(f"{'Config':<32} {'Sharpe':>8} {'AnnRet':>8} {'MaxDD':>8}")
    for name, r in results.items():
        m = r["metrics"]
        if m is None:
            print(f"{name:<32} {'-':>8} {'-':>8} {'-':>8}")
            continue
        print(
            f"{name:<32} {m['sharpe_ratio']:>8.4f} {m['annual_return']:>8.4f} {m['max_drawdown']:>8.4f}"
        )

    out = {
        "start": start,
        "end": end,
        "baseline_sharpe_v19": results["baseline_v19"]["metrics"]["sharpe_ratio"],
        "baseline_annual_return": results["baseline_v19"]["metrics"]["annual_return"],
        "configs": {
            n: {"metrics": r["metrics"], "nav_path": r["nav_path"]}
            for n, r in results.items()
        },
        "baseline_nav_path": results["baseline_v19"]["nav_path"],
    }
    (output_dir / "composite_alpha_v21_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[v21-eval] output_dir={output_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()
    main(args.start, args.end)
