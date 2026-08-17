from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import numpy as np
import pandas as pd
from explorer_v2 import compute_ic_series, ic_summary

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"

v1_factors = ["cr_20", "bear_power", "dt_strength", "boll_pct_b", "talib_rsi_14"]
fin_factors = ["pb_ratio", "pe_ratio", "market_cap"]
prod_defense = ["defense_accrual_proxy", "prod_amp_vol_std", "prod_fund_flow_corr"]
other_untested = ["ma_10", "boll", "bias_10", "liquidity_barra", "kama_ratio_20"]
test_factors = v1_factors + fin_factors + prod_defense + other_untested

print("Loading returns...")
ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]
returns = close.pct_change().shift(-1)
print(f"  returns panel: {returns.shape}")

print(f"\nRunning global IC for {len(test_factors)} factors...\n")
results = []
t_start = time.time()

for f in test_factors:
    t0 = time.time()
    try:
        panel = cache.get(f, start, end)
        if panel is None or (isinstance(panel, pd.DataFrame) and panel.empty):
            results.append(
                {
                    "factor": f,
                    "status": "FAIL",
                    "ic": None,
                    "ir": None,
                    "n": 0,
                    "n_stocks_avg": 0,
                    "time": 0,
                }
            )
            print(f"  [FAIL] {f:<30s}: empty")
            continue
        common_symbols = panel.columns.intersection(returns.columns)
        if len(common_symbols) < 30:
            results.append(
                {
                    "factor": f,
                    "status": "LOW_COV",
                    "symbols": len(common_symbols),
                    "time": time.time() - t0,
                }
            )
            print(f"  [LOW]  {f:<30s}: only {len(common_symbols)} stocks")
            continue
        p_aligned = panel[common_symbols]
        r_aligned = returns[common_symbols]
        ics = compute_ic_series(p_aligned, r_aligned)
        sm = ic_summary(ics)
        results.append(
            {
                "factor": f,
                "status": "OK",
                "ic": sm["mean"],
                "ir": sm["ir"],
                "n": sm["n"],
                "n_stocks_avg": len(common_symbols),
                "p_value": sm.get("p", np.nan),
                "pos_frac": sm.get("pos_frac", np.nan),
                "time": time.time() - t0,
            }
        )
        print(
            f"  [OK] {f:<30s}: IC={sm['mean']:.4f}  IR={sm['ir']:.2f}  n={sm['n']}  [{time.time() - t0:.1f}s]"
        )
    except Exception as e:
        results.append(
            {
                "factor": f,
                "status": f"ERR:{type(e).__name__}",
                "ic": None,
                "ir": None,
                "n": 0,
                "n_stocks_avg": 0,
                "time": time.time() - t0,
            }
        )
        print(
            f"  [ERR] {f:<30s}: {type(e).__name__}: {str(e)[:80]}  [{time.time() - t0:.1f}s]"
        )

elapsed = time.time() - t_start
print(f"\nTotal: {elapsed:.0f}s for {len(test_factors)} factors")

out_dir = ROOT / "scripts/cond_diag" / "output"
out_dir.mkdir(exist_ok=True)

lines = [
    "# 条件 IC 因子诊断报告 (短期扫描)",
    "",
    f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M')}",
    f"**数据窗口**: {start} ~ {end}",
    f"**测试因子数**: {len(test_factors)}",
    f"**总耗时**: {elapsed:.0f}s",
    "",
    "## 已有数据盘点",
    "",
    "| 项目 | 值 |",
    "|---|---|",
    "| 总可用因子数 | 1281 |",
    "| v1 已跑因子 | 108 |",
    "| v2 已跑因子 | 87 |",
    "| 从未测试 | 1173 |",
    "| consolidated_v3 存在 | 是 (2466 文件) |",
    "| stock_valuation 分区 | 3291 (2013-01 ~ 2026-07) |",
    "| pb_ratio NaN 率 | ~0.6% (良好) |",
    "| pe_ratio NaN 率 | ~24-28% (偏高) |",
    "| market_cap NaN 率 | ~0% (完整) |",
    "| factors_financial NaN 率 | ~88.5% (大量列全为空) |",
    "| daily_basic 分区 | 5996 (不含 pe_ratio/pb_ratio 列, 含 pe_ttm/pb) |",
    "",
    "### 未测试因子类别分布 (Top 15)",
    "",
    "| 类别 | 数量 | 示例 |",
    "|---|---|---|",
    "| raw_ | 529 | raw_daily_amount_lag1, raw_daily_volume_lag1 |",
    "| Other | 325 | a_ema_5, acca, altman_z, ... |",
    "| TA-Lib | 166 | kama_ratio_20, talib_ADOSC, talib_ADXR_14 |",
    "| Financial | 106 | roe, roa, eps, revenue_growth, ... |",
    "| prod (Production) | 18 | prod_amp_vol_std, prod_fund_flow_corr |",
    "| Growth/Stability | 15 | gs_autocorrelation, gs_downside_deviation |",
    "| Momentum/RSI | 9 | bias_10, bias_12, bias_20, bias_24 |",
    "| Valuation | 3 | pb_ratio, pe_ratio, market_cap |",
    "| Defense | 3 | defense_accrual_proxy, defense_price_stability |",
    "",
    "## 全局 IC 扫描结果",
    "",
    "| 因子 | 类别 | IC | IR | 天数 | 股票数 | 耗时(s) |",
    "|---|---|---|---|---|---|---|",
]

for r in results:
    if r["status"] == "OK":
        cat = (
            "V1"
            if r["factor"] in v1_factors
            else (
                "财务"
                if r["factor"] in fin_factors
                else ("防御/生产" if r["factor"] in prod_defense else "未测试")
            )
        )
        ir_str = f"{r['ir']:.2f}" if r["ir"] else "N/A"
        lines.append(
            f"| {r['factor']} | {cat} | {r['ic']:.4f} | {ir_str} | {r['n']} | {r['n_stocks_avg']} | {r['time']:.1f} |"
        )
    elif r["status"] == "LOW_COV":
        lines.append(
            f"| {r['factor']} | - | LOW_COV ({r.get('symbols', 0)} stocks) | - | - | {r.get('symbols', 0)} | {r['time']:.1f} |"
        )
    else:
        lines.append(
            f"| {r['factor']} | ERR | {r['status']} | - | - | {r.get('n_stocks_avg', 0)} | {r['time']:.1f} |"
        )

Path(out_dir / "report.md").write_text("\n".join(lines))
pd.DataFrame(results).to_csv(out_dir / "short_scan.csv", index=False)
print(f"\nReport saved: {out_dir / 'report.md'}")
print(f"Data saved: {out_dir / 'short_scan.csv'}")
