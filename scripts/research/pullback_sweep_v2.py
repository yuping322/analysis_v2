"""参数 sweep + walkforward 验证 (pullback_uptrend v2 winner)。

锁定 winner 参数集 (V4)，对每个参数做 ±扰动 sweep 验证稳健性。
同时做 walkforward 滚动验证（每年滚动训练）。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

from analysis_v2.core.config import TEMP_DIR

logger = logging.getLogger(__name__)

# 锁定的 winner 参数集 (variant AF — industry_top_n=15)
WINNER_PARAMS = {
    "breakout_mode": True,
    "breakout_confirm": True,
    "vol_confirm": True,
    "max_hold": 40,
    "stop_atr_mult": 2.5,
    "atr_mult": 3.5,
    "max_names": 35,
    "regime_gate": True,
    "regime_ma_period": 20,
    "ma_period": 20,
    "ma_slope_lookback": 5,
    "high_lookback": 20,
    "pullback_pct": 0.06,
    "atr_period": 14,
    "stop_loss_pct": 0.02,
    "industry_top_n": 15,
    "industry_lookback": 10,
}

# sweep 设计：每次只变一个参数
SWEEP_GRID = {
    "max_hold": [30, 35, 40, 45, 50],
    "atr_mult": [3.0, 3.5, 4.0],
    "stop_atr_mult": [2.0, 2.5, 3.0],
    "max_names": [25, 30, 35, 40],
    "regime_ma_period": [15, 20, 30],
    "industry_top_n": [10, 12, 15, 18, 20],
    "industry_lookback": [5, 10, 15],
}

# walkforward 切片：(train_start, train_end, test_start, test_end)
WF_SLICES = [
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("2020-01-01", "2024-12-31", "2025-01-01", "2026-06-30"),
]


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "pullback_uptrend_v1", Path(__file__).parent / "pullback_uptrend_v1.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set_params(mod, override: dict | None = None):
    """Reset PARAMS to WINNER + override."""
    mod.PARAMS.clear()
    mod.PARAMS.update(
        {
            "start": "2020-01-01",
            "end": "2026-06-30",
            "commission": 0.0003,
            "slippage": 0.001,
            "stamp_tax": 0.001,
            "initial_capital": 1_000_000.0,
            "pool": "HS300",
            "index_code": "000300.SH",
            "vol_confirm_mult": 1.2,
            "per_cap": 0.05,
        }
    )
    mod.PARAMS.update(WINNER_PARAMS)
    if override:
        # 同步 per_cap = min(1/max_names, 0.10)
        if "max_names" in override:
            mod.PARAMS["per_cap"] = min(1.0 / override["max_names"], 0.10)
        mod.PARAMS.update(override)


def _load_data(mod, start: str, end: str):
    ohlcv = mod.load_ohlcv(start, end)
    pool = mod.PARAMS.get("pool", "HS300")
    hs_pit = mod.load_universe_pit(start, end, pool=pool)
    common_idx = ohlcv["close"].index.intersection(hs_pit.index)
    common_col = ohlcv["close"].columns.intersection(hs_pit.columns)
    for k in ohlcv:
        ohlcv[k] = ohlcv[k].loc[common_idx, common_col]
    hs_pit = hs_pit.loc[common_idx, common_col]
    return ohlcv, hs_pit


def _run_one(mod, ohlcv, hs_pit, override: dict | None = None, label: str = "") -> dict:
    _set_params(mod, override)
    # 行业动量 mask（industry_top_n>0 时生成）
    industry_mom_mask = None
    if mod.PARAMS.get("industry_top_n", 0) > 0:
        ind_map = mod.load_industry_map()
        if ind_map:
            ind_mom = mod.compute_industry_momentum(
                ohlcv["close"],
                ind_map,
                lookback=mod.PARAMS.get("industry_lookback", 20),
            )
            industry_mom_mask = mod.compute_industry_top_mask(
                ind_mom, ind_map, top_n=mod.PARAMS["industry_top_n"]
            )
    res = mod.compute_weights_with_exits(
        ohlcv,
        hs_pit,
        return_diag=True,
        industry_mom_mask=industry_mom_mask,
    )
    w_strat = res[0] if isinstance(res, tuple) else res
    diag = res[1] if isinstance(res, tuple) else {}
    close = ohlcv["close"]
    w_bh = mod.buy_and_hold_weights(hs_pit)
    metrics = [
        mod.run_backtest(w_strat, close, label=label),
        mod.run_backtest(w_bh, close, label="buy_and_hold"),
    ]
    return {
        "label": label,
        "params": dict(mod.PARAMS),
        "metrics": metrics,
        "diag": diag,
    }


def _extract_kpis(metrics_list: list[dict]) -> dict:
    """从 run_backtest 返回的 list 找 strategy uitrs."""
    out = {}
    for x in metrics_list:
        out[x["label"]] = {
            "sharpe": x["sharpe"],
            "annual_return": x["annual_return"],
            "max_drawdown": x["max_drawdown"],
            "win_rate": x["win_rate"],
            "avg_names": x.get("avg_names", 0),
            "trades": x.get("trades", 0),
        }
    return out


def sweep(mod, ohlcv, hs_pit) -> dict:
    """对每个参数做单变量 sweep（其他固定为 winner）。"""
    base = _run_one(mod, ohlcv, hs_pit, override=None, label="V4_winner")
    base_kpis = _extract_kpis(base["metrics"])
    logger.info(
        "[base V4] sharpe=%.3f ann_ret=%.2f%% max_dd=%.2f%%",
        base_kpis["V4_winner"]["sharpe"],
        base_kpis["V4_winner"]["annual_return"] * 100,
        base_kpis["V4_winner"]["max_drawdown"] * 100,
    )

    results = {"base": {"params": WINNER_PARAMS, "kpis": base_kpis}, "sweep": {}}
    for param, values in SWEEP_GRID.items():
        results["sweep"][param] = []
        for v in values:
            label = f"sweep_{param}={v}"
            res = _run_one(mod, ohlcv, hs_pit, override={param: v}, label=label)
            kpis = _extract_kpis(res["metrics"])
            sh = kpis.get(label, {}).get("sharpe", float("nan"))
            ar = kpis.get(label, {}).get("annual_return", float("nan"))
            md = kpis.get(label, {}).get("max_drawdown", float("nan"))
            logger.info(
                "  %s: sharpe=%.3f ann_ret=%.2f%% max_dd=%.2f%%",
                label,
                sh,
                ar * 100,
                md * 100,
            )
            results["sweep"][param].append(
                {
                    "value": v,
                    "kpis": kpis.get(label, {}),
                }
            )
    return results


def walkforward(mod) -> dict:
    """滚动 train→test 切片验证 winner 是否过拟合。"""
    wf_results = []
    for train_start, train_end, test_start, test_end in WF_SLICES:
        # 用 IS 选最优 max_hold (粗 sweep on train)
        _set_params(mod)
        # 训练集 sweep max_hold (其他参数锁死)
        train_ohlcv, train_hs = _load_data(mod, train_start, train_end)
        best_sharpe = -999
        best_mh = WINNER_PARAMS["max_hold"]
        for mh in [30, 40, 50, 60]:
            _set_params(mod, override={"max_hold": mh})
            # 行业 mask
            industry_mom_mask = None
            if mod.PARAMS.get("industry_top_n", 0) > 0:
                ind_map = mod.load_industry_map()
                if ind_map:
                    ind_mom = mod.compute_industry_momentum(
                        train_ohlcv["close"],
                        ind_map,
                        lookback=mod.PARAMS.get("industry_lookback", 20),
                    )
                    industry_mom_mask = mod.compute_industry_top_mask(
                        ind_mom, ind_map, top_n=mod.PARAMS["industry_top_n"]
                    )
            res = mod.compute_weights_with_exits(
                train_ohlcv,
                train_hs,
                return_diag=True,
                industry_mom_mask=industry_mom_mask,
            )
            w = res[0] if isinstance(res, tuple) else res
            m = mod.run_backtest(w, train_ohlcv["close"], label=f"train_mh={mh}")
            sh = m["sharpe"] if isinstance(m, dict) else -999
            if sh > best_sharpe:
                best_sharpe = sh
                best_mh = mh
        logger.info(
            "WF train [%s ~ %s]: best max_hold=%d (Sharpe=%.3f)",
            train_start,
            train_end,
            best_mh,
            best_sharpe,
        )
        # 用 best_mh 跑 test
        test_ohlcv, test_hs = _load_data(mod, test_start, test_end)
        _set_params(mod, override={"max_hold": best_mh})
        # 行业 mask
        industry_mom_mask = None
        if mod.PARAMS.get("industry_top_n", 0) > 0:
            ind_map = mod.load_industry_map()
            if ind_map:
                ind_mom = mod.compute_industry_momentum(
                    test_ohlcv["close"],
                    ind_map,
                    lookback=mod.PARAMS.get("industry_lookback", 20),
                )
                industry_mom_mask = mod.compute_industry_top_mask(
                    ind_mom, ind_map, top_n=mod.PARAMS["industry_top_n"]
                )
        res = mod.compute_weights_with_exits(
            test_ohlcv,
            test_hs,
            return_diag=True,
            industry_mom_mask=industry_mom_mask,
        )
        w_test = res[0] if isinstance(res, tuple) else res
        w_bh_test = mod.buy_and_hold_weights(test_hs)
        m_test = [
            mod.run_backtest(w_test, test_ohlcv["close"], label="wf_test"),
            mod.run_backtest(w_bh_test, test_ohlcv["close"], label="buy_and_hold"),
        ]
        kpis = _extract_kpis(m_test)
        wf_results.append(
            {
                "train": (train_start, train_end, "max_hold", best_mh, best_sharpe),
                "test": (test_start, test_end, kpis),
            }
        )
        logger.info(
            "WF test  [%s ~ %s] sharpe=%.3f ann_ret=%.2f%% max_dd=%.2f%%",
            test_start,
            test_end,
            kpis["wf_test"]["sharpe"],
            kpis["wf_test"]["annual_return"] * 100,
            kpis["wf_test"]["max_drawdown"] * 100,
        )
    return wf_results


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mod = _load_mod()
    full_ohlcv, full_hs = _load_data(mod, "2020-01-01", "2026-06-30")

    sweep_results = sweep(mod, full_ohlcv, full_hs)
    wf_results = walkforward(mod)

    run_id = f"pullback_sweep_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = TEMP_DIR / "research" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 写结果
    (out_dir / "sweep_results.json").write_text(
        json.dumps(sweep_results, indent=2, default=str)
    )
    (out_dir / "walkforward_results.json").write_text(
        json.dumps(wf_results, indent=2, default=str)
    )

    # 写 Markdown 报告
    md = ["# Pullback Uptrend v2 — 参数 sweep + Walkforward 验证报告", ""]
    md.append("## Winner 参数集 (V4)")
    md.append("")
    md.append("| 参数 | 值 |")
    md.append("|---|---|")
    for k, v in WINNER_PARAMS.items():
        md.append(f"| {k} | {v} |")
    md.append("")
    md.append("## 全期 baseline 表现")
    md.append("")
    md.append("| 策略 | Sharpe | AnnRet | MaxDD | WinRate | AvgNames |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for lbl, k in sweep_results["base"]["kpis"].items():
        md.append(
            f"| {lbl} | {k['sharpe']:.3f} | {k['annual_return'] * 100:.2f}% | {k['max_drawdown'] * 100:.2f}% | {k['win_rate'] * 100:.1f}% | {k.get('avg_names', 0):.1f} |"
        )
    md.append("")
    md.append("## 参数敏感性 sweep")
    md.append("")
    for param, rows in sweep_results["sweep"].items():
        md.append(f"### {param}")
        md.append("")
        md.append("| 值 | Sharpe | AnnRet | MaxDD |")
        md.append("|---:|---:|---:|---:|")
        for r in rows:
            k = r["kpis"]
            md.append(
                f"| {r['value']} | {k['sharpe']:.3f} | {k['annual_return'] * 100:.2f}% | {k['max_drawdown'] * 100:.2f}% |"
            )
        md.append("")
    md.append("## Walkforward 验证")
    md.append("")
    md.append(
        "| Train | Best max_hold | Train Sharpe | Test | Test Sharpe | Test AnnRet | Test MaxDD |"
    )
    md.append("|---|---:|---:|---|---:|---:|---:|")
    for r in wf_results:
        tr = r["train"]
        te = r["test"]
        md.append(
            f"| {tr[0]} ~ {tr[1]} | {tr[3]} | {tr[4]:.3f} | {te[0]} ~ {te[1]} | {te[2]['wf_test']['sharpe']:.3f} | {te[2]['wf_test']['annual_return'] * 100:.2f}% | {te[2]['wf_test']['max_drawdown'] * 100:.2f}% |"
        )

    (out_dir / "report.md").write_text("\n".join(md))
    print(f"\nDone → {out_dir}")
    print("\n=== summary ===")
    print(
        f"V4 winner: Sharpe={sweep_results['base']['kpis']['V4_winner']['sharpe']:.3f} "
        f"AnnRet={sweep_results['base']['kpis']['V4_winner']['annual_return'] * 100:.2f}% "
        f"MaxDD={sweep_results['base']['kpis']['V4_winner']['max_drawdown'] * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
