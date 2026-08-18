#!/usr/bin/env python3
"""Task 07 — 集成底仓: P4+P6+C7 / P6+GrowthDefense+YoyOnly 等权集成
   + 所有已知策略同口径对齐输出.

2018-2025, 千三成本, Top30, 20d调仓
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
REBALANCE_DAYS = 20
COST_BP = 3
MIN_STOCKS = 200
OUT_DIR = ROOT / "data_cache/temp/research/task07_integrated_portfolios"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header("Task 07 — 集成底仓策略 & 全策略综合对比")

    cache = FactorCache()

    # ── 行情 ──
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    returns = close.pct_change(fill_method=None)
    fwd_ret = returns.shift(-1)

    print(f"  close: {close.shape}, returns: {returns.shape}", flush=True)

    def _get(name: str, ffill: int = 0) -> pd.DataFrame:
        try:
            p = cache.get(name, START, END)
            if p is not None and not p.empty and p.notna().sum().sum() > 0:
                if ffill > 0:
                    p = p.ffill(limit=ffill)
                return p
        except Exception:
            pass
        return pd.DataFrame()

    def _rank(p: pd.DataFrame) -> pd.DataFrame:
        return p.rank(axis=1, pct=True)

    def _composite(
        panels: dict[str, pd.DataFrame], weights: dict[str, float]
    ) -> pd.DataFrame:
        ps = []
        for n, w in weights.items():
            p = panels.get(n)
            if p is None or p.empty:
                continue
            ps.append(w * _rank(p))
        if not ps:
            return pd.DataFrame()
        idx = ps[0].index
        cols = set(ps[0].columns)
        for p in ps[1:]:
            idx = idx.intersection(p.index)
            cols = cols.intersection(p.columns)
        if len(idx) < 10 or len(cols) < MIN_STOCKS:
            return pd.DataFrame()
        cols = sorted(cols)
        r = pd.DataFrame(0.0, index=idx, columns=cols)
        for p in ps:
            r += p.reindex(index=idx, columns=cols).fillna(0.0)
        return r

    # ── 加载所有需要的因子 ──
    done("Loading factors...")

    # Baseline factors
    yoy = _get("yoy_eps_q", ffill=120)
    dq = _get("dim_quality", ffill=120)
    defprof = _get("defense_profitability", ffill=120)
    liq = _get("liquidity_amihud", ffill=120)
    flow = _get("flow_net_mom_20", ffill=5)

    # New factors
    corr = _get("corr_c10_amt20", ffill=5)
    val = _get("val_pb_amt_corr", ffill=5)
    xa = _get("xa_qvix500_mom10_amt_corr", ffill=5)
    llr = _get("llr_low_corr_amt", ffill=5)
    corr_only = _get("corr_c10_only", ffill=5)
    val_pb_corr = _get("val_pb_corr_only", ffill=5)
    corr_vol60 = _get("corr_c10_vol60", ffill=5)
    v34a = _get("v34a_simple", ffill=5)

    # Prod factors
    prod_amt_std = _get("prod_amt_std")
    prod_pv = _get("prod_pv_anomaly_std")
    prod_close_rank = _get("prod_close_rank_std")
    prod_amp_vol = _get("prod_amp_vol_std")
    prod_low_close = _get("prod_low_close_var")
    prod_low_vol = _get("prod_low_volume_var")
    prod_low_turn = _get("prod_low_turnover_20d")
    prod_indneut_ret_amt = _get("prod_indneut_ret_amt_std")
    prod_vol_mean = _get("prod_vol_mean_decline")
    prod_rev5 = _get("prod_reversal_5d")
    prod_vol_exchange = _get("prod_vol_exchange_ratio")
    prod_fund_flow = _get("prod_fund_flow_corr")
    prod_close_std = _get("prod_close_std")
    prod_mcap_inv = _get("prod_market_cap_inv")
    prod_pb_inv = _get("prod_pb_inv")
    prod_ret_amt_std = _get("prod_ret_amt_std")
    prod_vol_amp = _get("prod_volume_amplitude")
    prod_vwap_price_std = _get("prod_vwap_price_std")
    prod_vwap_vol = _get("prod_vwap_vol_combo")
    prod_rel_vol_mom = _get("prod_rel_volume_momentum")
    prod_delta_pv_neg = _get("prod_delta_pv_neg_corr")
    prod_indneut_price_mom = _get("prod_indneut_price_momentum")
    prod_indneut_pv_neg = _get("prod_indneut_pv_neg_corr")
    prod_indneut_ret_vol = _get("prod_indneut_ret_vol")
    prod_intraday_ret_std = _get("prod_intraday_ret_std")
    prod_pv_neg_corr_10d = _get("prod_pv_neg_corr_10d")
    prod_ret_vol_combo = _get("prod_ret_vol_combo")
    prod_vwap_deviation = _get("prod_vwap_deviation_decay")

    ALL = {
        "yoy_eps_q": yoy,
        "dim_quality": dq,
        "defense_profitability": defprof,
        "liquidity_amihud": liq,
        "flow_net_mom_20": flow,
        "corr_c10_amt20": corr,
        "val_pb_amt_corr": val,
        "xa_qvix500_mom10_amt_corr": xa,
        "llr_low_corr_amt": llr,
        "corr_c10_only": corr_only,
        "val_pb_corr_only": val_pb_corr,
        "corr_c10_vol60": corr_vol60,
        "v34a_simple": v34a,
        "prod_amt_std": prod_amt_std,
        "prod_pv_anomaly_std": prod_pv,
        "prod_close_rank_std": prod_close_rank,
        "prod_amp_vol_std": prod_amp_vol,
        "prod_low_close_var": prod_low_close,
        "prod_low_volume_var": prod_low_vol,
        "prod_low_turnover_20d": prod_low_turn,
        "prod_indneut_ret_amt_std": prod_indneut_ret_amt,
        "prod_vol_mean_decline": prod_vol_mean,
        "prod_reversal_5d": prod_rev5,
        "prod_vol_exchange_ratio": prod_vol_exchange,
        "prod_fund_flow_corr": prod_fund_flow,
        "prod_close_std": prod_close_std,
        "prod_market_cap_inv": prod_mcap_inv,
        "prod_pb_inv": prod_pb_inv,
        "prod_ret_amt_std": prod_ret_amt_std,
        "prod_volume_amplitude": prod_vol_amp,
        "prod_vwap_price_std": prod_vwap_price_std,
        "prod_vwap_vol_combo": prod_vwap_vol,
        "prod_rel_volume_momentum": prod_rel_vol_mom,
        "prod_delta_pv_neg_corr": prod_delta_pv_neg,
        "prod_indneut_price_momentum": prod_indneut_price_mom,
        "prod_indneut_pv_neg_corr": prod_indneut_pv_neg,
        "prod_indneut_ret_vol": prod_indneut_ret_vol,
        "prod_intraday_ret_std": prod_intraday_ret_std,
        "prod_pv_neg_corr_10d": prod_pv_neg_corr_10d,
        "prod_ret_vol_combo": prod_ret_vol_combo,
        "prod_vwap_deviation_decay": prod_vwap_deviation,
    }

    # ── 策略定义 ──
    STRATEGIES = {
        # === Mega 24 ===
        "S3_LiqOnly": {"liquidity_amihud": 1.0},
        "S1_YoyOnly": {"yoy_eps_q": 1.0},
        "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
        "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
        "S7_Combo": {
            "yoy_eps_q": 0.36,
            "defense_profitability": 0.24,
            "xa_qvix500_mom10_amt_corr": 0.40,
        },
        "S5_DimOnly": {"dim_quality": 1.0},
        "S4_DefOnly": {"defense_profitability": 1.0},
        "S6_FlowOnly": {"flow_net_mom_20": 1.0},
        "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
        "S1_CorrCore": {"corr_c10_amt20": 1.0},
        "S2_ValStable": {"val_pb_amt_corr": 1.0},
        "S3_XaRisk": {"xa_qvix500_mom10_amt_corr": 1.0},
        "S4_Composite": {
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "llr_low_corr_amt": 0.05,
        },
        "S5_Quick": {"corr_c10_amt20": 0.50, "val_pb_corr_only": 0.50},
        "S6_Full": {
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.30,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "v34a_simple": 0.10,
        },
        "F1_CorrOnly": {"corr_c10_only": 1.0},
        "F2_CorrVol60": {"corr_c10_vol60": 1.0},
        "F3_ValPbCorr": {"val_pb_corr_only": 1.0},
        "F4_LlrLow": {"llr_low_corr_amt": 1.0},
        "F5_V34a": {"v34a_simple": 1.0},
        "S12_StrategyA": {
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        },
        # === Production ===
        "P4_BestV5": {
            "prod_amt_std": 0.04,
            "prod_pv_anomaly_std": 0.04,
            "prod_vol_mean_decline": 0.04,
            "prod_close_rank_std": 0.04,
            "prod_amp_vol_std": 0.04,
            "prod_indneut_ret_amt_std": 0.04,
            "prod_reversal_5d": 0.04,
            "prod_low_turnover_20d": 0.04,
            "prod_vol_exchange_ratio": 0.06,
            "prod_fund_flow_corr": 0.06,
            "prod_close_std": 0.04,
            "prod_market_cap_inv": 0.04,
            "prod_pb_inv": 0.04,
            "prod_ret_amt_std": 0.04,
            "prod_volume_amplitude": 0.04,
            "prod_vwap_price_std": 0.04,
            "prod_vwap_vol_combo": 0.04,
            "prod_rel_volume_momentum": 0.04,
            "prod_delta_pv_neg_corr": 0.04,
            "prod_indneut_price_momentum": 0.04,
            "prod_indneut_pv_neg_corr": 0.04,
            "prod_indneut_ret_vol": 0.04,
            "prod_intraday_ret_std": 0.04,
            "prod_pv_neg_corr_10d": 0.04,
        },
        "P6_SecondSalaryV1": {
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
        "P1_ConcentratedV1": {
            "prod_amt_std": 1 / 6,
            "prod_pv_anomaly_std": 1 / 6,
            "prod_vol_mean_decline": 1 / 6,
            "prod_close_rank_std": 1 / 6,
            "prod_amp_vol_std": 1 / 6,
            "prod_indneut_ret_amt_std": 1 / 6,
        },
        "P5_CleanV1": {
            "prod_vol_exchange_ratio": 0.10,
            "prod_fund_flow_corr": 0.10,
            "prod_close_std": 0.10,
            "prod_reversal_5d": 0.10,
            "prod_market_cap_inv": 0.10,
            "prod_pb_inv": 0.10,
            "prod_ret_amt_std": 0.10,
            "prod_volume_amplitude": 0.10,
            "prod_vwap_price_std": 0.10,
            "prod_vwap_vol_combo": 0.10,
        },
        "P3_ConcentratedV3": {
            "prod_amt_std": 0.14167,
            "prod_pv_anomaly_std": 0.14167,
            "prod_vol_mean_decline": 0.14167,
            "prod_close_rank_std": 0.14167,
            "prod_amp_vol_std": 0.14167,
            "prod_indneut_ret_amt_std": 0.14167,
            "prod_reversal_5d": 0.075,
            "prod_low_turnover_20d": 0.075,
        },
        # === Integrated ===
        "Int_P4_P6_C7_EW": {},  # built below
        "Int_P6_GrowthDef_Yoy_EW": {},
    }

    # Integrated: P4+P6+C7
    for n in list(STRATEGIES["P4_BestV5"].keys()) + list(
        STRATEGIES["P6_SecondSalaryV1"].keys()
    ):
        STRATEGIES["Int_P4_P6_C7_EW"][n] = 1.0
    for n in [
        "corr_c10_amt20",
        "dim_quality",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
    ]:
        STRATEGIES["Int_P4_P6_C7_EW"][n] = 1.0

    # Integrated: P6 + GrowthDefense + YoyOnly
    STRATEGIES["Int_P6_GrowthDef_Yoy_EW"] = {
        "prod_low_close_var": 0.30 / 3,
        "prod_low_volume_var": 0.25 / 3,
        "prod_low_turnover_20d": 0.25 / 3,
        "prod_close_rank_std": 0.20 / 3,
        "yoy_eps_q": 1.0 / 3,
        "dim_quality": 0.5 / 3,
        "defense_profitability": 0.5 / 3,
    }

    # ── 回测核心 ──
    def _bt(composite: pd.DataFrame, ret: pd.DataFrame) -> dict:
        dates = sorted(composite.index.intersection(ret.index))
        if len(dates) < 60:
            return {
                "ann_ret": 0.0,
                "sharpe": 0.0,
                "mdd": 0.0,
                "n_days": 0,
                "win_rate": 0.0,
            }
        cpb = COST_BP / 10000.0
        dr = pd.Series(0.0, index=dates, dtype=float)
        pos = None
        reb_cnt = 0
        turn_sum = 0.0
        for i, dt in enumerate(dates):
            is_reb = i % REBALANCE_DAYS == 0
            if is_reb:
                fv = composite.loc[dt].dropna()
                if len(fv) < TOP_K:
                    dr[dt] = np.nan
                    pos = None
                    continue
                new_pos = set(fv.nlargest(TOP_K).index)
                if pos is not None:
                    turn_sum += (
                        len(new_pos.symmetric_difference(pos)) / 2 / max(TOP_K, 1)
                    )
                pos = new_pos
                reb_cnt += 1
            if pos is None or len(pos) == 0:
                dr[dt] = np.nan
                continue
            holders = [
                s for s in pos if s in ret.index and not np.isnan(ret.loc[dt, s])
            ]
            if not holders:
                dr[dt] = 0.0
                continue
            gross = float(ret.loc[dt, holders].mean())
            if is_reb and reb_cnt > 1:
                avg_t = turn_sum / max(reb_cnt - 1, 1)
                gross -= 2 * cpb * avg_t
            dr[dt] = gross
        r = dr.dropna()
        n = len(r)
        if n < 60:
            return {
                "ann_ret": 0.0,
                "sharpe": 0.0,
                "mdd": 0.0,
                "n_days": n,
                "win_rate": 0.0,
            }
        ann = float(np.exp(np.log1p(r).sum() * 252 / n) - 1)
        std = float(r.std())
        sh = float(r.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
        cum = np.cumprod(1 + r.values)
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak))
        win = float((r > 0).mean())
        avg_t = float(turn_sum / max(reb_cnt - 1, 1)) if reb_cnt > 1 else 0.0
        return {
            "ann_ret": ann,
            "sharpe": sh,
            "mdd": mdd,
            "n_days": n,
            "win_rate": win,
            "avg_turnover": avg_t,
        }

    def _eval_ic(composite: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
        if composite.empty:
            return {"ic_mean": 0.0, "ir": 0.0}
        ev = FactorEval()
        c = composite.columns.intersection(fwd_ret.columns)
        d = composite.index.intersection(fwd_ret.index)
        if len(c) < 50 or len(d) < 50:
            return {"ic_mean": 0.0, "ir": 0.0}
        ic = ev.ic(composite.loc[d, c], fwd_ret.loc[d, c], min_stocks=MIN_STOCKS)
        s = ev.ic_summary(ic)
        return {"ic_mean": s.get("mean_ic", 0.0), "ir": s.get("ir", 0.0)}

    # ── 运行所有策略 ──
    done(f"\nRunning {len(STRATEGIES)} strategies...")
    results = {}
    for sname, weights in STRATEGIES.items():
        panels = {}
        missing = []
        for fn in weights:
            p = ALL.get(fn)
            if p is None or p.empty:
                missing.append(fn)
                continue
            panels[fn] = p
        cov = len(panels) / max(len(weights), 1)
        if cov < 0.5 or len(panels) == 0:
            print(f"  {sname:32s} SKIP cov={cov:.0%} missing={missing[:3]}", flush=True)
            continue
        comp = _composite(panels, weights)
        if comp.empty:
            print(f"  {sname:32s} SKIP empty composite", flush=True)
            continue
        cd = sorted(comp.index.intersection(returns.index))
        cs = comp.columns.intersection(returns.columns)
        if len(cd) < 60 or len(cs) < MIN_STOCKS:
            print(f"  {sname:32s} SKIP {len(cd)}d x {len(cs)}s", flush=True)
            continue
        bt = _bt(comp.loc[cd, cs], returns.loc[cd, cs])
        ic = _eval_ic(comp.loc[cd, cs], fwd_ret.loc[cd, cs])
        results[sname] = {**bt, **ic}
        if bt["sharpe"] == 0:
            print(
                f"  {sname:32s} Sharpe=0.000  AnnRet={bt['ann_ret']:.2%}  MDD={bt['mdd']:.2%}  n={bt['n_days']}d",
                flush=True,
            )
        else:
            print(
                f"  {sname:32s} Sharpe={bt['sharpe']:+7.3f}  AnnRet={bt['ann_ret']:+7.2%}  MDD={bt['mdd']:+7.2%}  n={bt['n_days']}d",
                flush=True,
            )

    # 基准
    mk = returns.mean(axis=1).dropna()
    ann = float(np.exp(np.log1p(mk).sum() * 252 / len(mk)) - 1)
    std = float(mk.std())
    sh = float(mk.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + mk.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    results["Market_Benchmark"] = {
        "ann_ret": ann,
        "sharpe": sh,
        "mdd": mdd,
        "n_days": len(mk),
        "win_rate": float((mk > 0).mean()),
    }
    print(
        f"  Market_Benchmark               Sharpe={sh:+7.3f}  AnnRet={ann:+7.2%}  MDD={mdd:+7.2%}",
        flush=True,
    )

    # ── 报告 ──
    rows = []
    for name, r in results.items():
        rows.append(
            (
                name,
                r.get("sharpe", 0),
                r.get("ann_ret", 0),
                r.get("mdd", 0),
                r.get("win_rate", 0),
                r.get("n_days", 0),
                r.get("avg_turnover", 0),
                r.get("ic_mean", 0),
                r.get("ir", 0),
            )
        )
    rows.sort(key=lambda x: -x[1])

    md = [
        "## 综合策略对比 (2018-2025, 千三成本, Top30等权, 20d调仓)\n\n",
        "|Rank|Strategy|Sharpe|AnnRet|MDD|WinRate|Days|Turnover|IC|IR|\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, (n, sh, ar, mdv, wr, nd, to, ic, ir) in enumerate(rows):
        rank = "—" if n == "Market_Benchmark" else str(i + 1)
        md.append(
            f"|{rank}|{n}|{sh:+.3f}|{ar:+.2%}|{mdv:+.2%}|{wr:.1%}|{nd}|{to:.1%}|{ic:.4f}|{ir:.2f}|\n"
        )

    md.insert(
        0,
        f"# Task 07 — 集成底仓 & 全策略综合对比\n\n**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n**参数**: {START}~{END}, Top{TOP_K}, {REBALANCE_DAYS}d调仓, {COST_BP}bp成本\n\n",
    )

    md.append("\n### 集成策略说明\n\n")
    md.append("| 集成策略 | 构成 | 权重 |\n|---|---|---|\n")
    md.append(
        "| Int_P4_P6_C7_EW | P4 24因子 + P6 4因子 + C7 4因子 | 各因子等权(1.0), 共32因子 |\n"
    )
    md.append(
        "| Int_P6_GrowthDef_Yoy_EW | P6(1/3) + YoyOnly(1/3) + GrowthDefense(1/3) | 4因子各0.075 + yoy_eps_q 0.333 + dim_quality 0.167 + def_profitability 0.167 |\n"
    )

    (OUT_DIR / "report.md").write_text("".join(md), encoding="utf-8")
    print(f"\nReport: {OUT_DIR / 'report.md'}", flush=True)

    (OUT_DIR / "result.json").write_text(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    done(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
