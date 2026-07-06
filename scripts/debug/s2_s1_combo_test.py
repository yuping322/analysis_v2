#!/usr/bin/env python3
"""
S2 + S1 组合策略验证

核心问题: 用S1溢价率择时作为市场开关, 能否提升S2封板质量截面策略的表现?

假设:
  - 在"溢价率高"的市场, S2 IC 更高(封板质量信号更可靠)
  - 在"溢价率低/亏钱效应"的市场, S2 IC 低或反转

验证方法:
  1. 按S1溢价率分位分层(高/中/低) → 分别算S2的Rank IC
  2. 模拟一个简单策略: 每天选S2最高Q的股票
     - 无条件: 全部时间都做
     - 有条件: 仅S1为bullish/中性时做, bearish空仓或做空

输出: data_cache/temp/research/s2_s1_combo_{timestamp}_{runid}/
"""

from __future__ import annotations

import json, logging, sys, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJ = Path(__file__).resolve().parent.parent.parent
OUTPUT_BASE = PROJ / "data_cache" / "temp" / "research"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
log = logging.getLogger("combo")

LUP_PATH = PROJ / "data_cache" / "market_data" / "limit_up_pool_tushare" / "limit_up_all.parquet"
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"


def run_analysis() -> dict:
    log.info("=" * 60)
    log.info("S2 + S1 组合验证: S1溢价率开关对S2截面IC的影响")
    log.info("=" * 60)

    # 1. 获取S2封板质量 + 每日IC
    from analysis_v2.signals.sentiment_cycle_tushare import TushareSealQualitySignal
    sq = TushareSealQualitySignal()
    sq_df = sq.detect(end_date="2026-07-01")
    if len(sq_df) == 0:
        return {"error": "No S2 signal data"}

    sq_df['sq_score'] = sq_df['metadata'].apply(lambda x: x.get('seal_quality', 0))
    sq_df['premium'] = sq_df['metadata'].apply(lambda x: x.get('premium', 0))

    # 2. 按天算IC
    daily_ic = []
    for date, grp in sq_df.groupby('date'):
        if len(grp) >= 10:
            ic, pv = stats.spearmanr(grp['sq_score'], grp['premium'])
            if not np.isnan(ic):
                daily_ic.append({"date": date, "ic": ic, "p": pv, "n": len(grp)})
    ic_df = pd.DataFrame(daily_ic)
    log.info("S2 baseline IC: %.4f (n=%d)", ic_df['ic'].mean(), len(ic_df))

    # 3. 获取S1溢价率信号
    from analysis_v2.signals.sentiment_cycle_tushare import TusharePremiumTimingSignal
    pt = TusharePremiumTimingSignal(premium_high_quantile=0.7, premium_low_quantile=0.3)
    pt_df = pt.detect(end_date="2026-07-01")
    pt_df['date'] = pd.to_datetime(pt_df['date'])
    pt_df['premium_mean'] = pt_df['metadata'].apply(lambda x: x.get('premium_mean', 0))

    # 4. 按S1溢价率分三层(Top/Mid/Bottom 各1/3), 算各层内S2的IC
    prem_th = pt_df['premium_mean'].quantile([1/3, 2/3]).values
    pt_df['prem_group'] = pd.cut(pt_df['premium_mean'], 
                                   bins=[-np.inf, prem_th[0], prem_th[1], np.inf],
                                   labels=['low', 'mid', 'high'])

    ic_df['date'] = pd.to_datetime(ic_df['date'])
    pt_df['date'] = pd.to_datetime(pt_df['date'])
    merged = ic_df.merge(pt_df[['date', 'premium_mean', 'prem_group']], on='date', how='inner')
    log.info("Merged %d days with S1 signal", len(merged))
    
    group_ics = {}
    for g in ['low', 'mid', 'high']:
        sub = merged[merged['prem_group'] == g]
        if len(sub) >= 10:
            ic_mean = sub['ic'].mean()
            ic_std = sub['ic'].std()
            t, p = stats.ttest_1samp(sub['ic'], 0)
            group_ics[g] = {
                "ic": float(ic_mean),
                "ir": float(ic_mean / ic_std) if ic_std > 0 else 0,
                "n_days": len(sub),
                "t_stat": float(t),
                "p_value": float(p),
                "label": {"low": "低溢价(亏钱)", "mid": "中等溢价", "high": "高溢价(赚钱)"}[g]
            }
    
    # 5. 按S1方向(多/空/中) 分层算S2 IC
    merged2 = ic_df.merge(pt_df[['date', 'direction']], on='date', how='inner')
    dir_ics = {}
    for d in ['bullish', 'neutral', 'bearish']:
        sub = merged2[merged2['direction'] == d]
        if len(sub) >= 10:
            dir_ics[d] = {
                "ic": float(sub['ic'].mean()),
                "ir": float(sub['ic'].mean() / sub['ic'].std()) if sub['ic'].std() > 0 else 0,
                "n_days": len(sub),
                "label": {"bullish": "多头(溢价高)", "neutral": "中性", "bearish": "空头(溢价低)"}[d]
            }
    
    # 6. 模拟简单策略: 
    #    unconditional: 每天long top Q / short bottom Q, 等权
    #    conditional: 仅在S1=bullish/neutral时long, bearish时空仓
    log.info("Computing strategy simulation...")
    
    # 按天分组: S2 top Q1 avg premium vs bottom Q1 avg premium
    strategy = {"unconditional": {"long_avg_prem": 0, "short_avg_prem": 0, "spread": 0, "n_days": 0},
                "conditional_bullish": {"long_avg_prem": 0, "short_avg_prem": 0, "spread": 0, "n_days": 0},
                "conditional_bullish_neutral": {"long_avg_prem": 0, "short_avg_prem": 0, "spread": 0, "n_days": 0}}
    
    spreads_uncond = []
    spreads_bull = []
    spreads_bull_neu = []
    
    for date, grp in sq_df.groupby('date'):
        if len(grp) < 20:
            continue
        grp_sorted = grp.sort_values('sq_score')
        n = len(grp_sorted)
        n_q = max(1, n // 5)
        bottom_q = grp_sorted.head(n_q)
        top_q = grp_sorted.tail(n_q)
        spread = top_q['premium'].mean() - bottom_q['premium'].mean()
        spreads_uncond.append(spread)
        
        # conditional on S1 direction
        if len(pt_df) > 0:
            pt_df_date = pd.to_datetime(pt_df['date'])
            row = pt_df[pt_df['date'] == pd.Timestamp(date)]
            if len(row) > 0:
                dir_val = row['direction'].iloc[0]
                if dir_val in ['bullish', 'neutral']:
                    spreads_bull_neu.append(spread)
                if dir_val == 'bullish':
                    spreads_bull.append(spread)
    
    strategy["unconditional"] = {
        "avg_spread": float(np.mean(spreads_uncond)) if spreads_uncond else 0,
        "std_spread": float(np.std(spreads_uncond)) if spreads_uncond else 0,
        "sharpe": float(np.mean(spreads_uncond) / np.std(spreads_uncond) * np.sqrt(252)) if len(spreads_uncond) > 5 else 0,
        "n_days": len(spreads_uncond),
    }
    strategy["conditional_bullish"] = {
        "avg_spread": float(np.mean(spreads_bull)) if spreads_bull else 0,
        "std_spread": float(np.std(spreads_bull)) if spreads_bull else 0,
        "sharpe": float(np.mean(spreads_bull) / np.std(spreads_bull) * np.sqrt(252)) if len(spreads_bull) > 5 else 0,
        "n_days": len(spreads_bull),
    }
    strategy["conditional_bullish_neutral"] = {
        "avg_spread": float(np.mean(spreads_bull_neu)) if spreads_bull_neu else 0,
        "std_spread": float(np.std(spreads_bull_neu)) if spreads_bull_neu else 0,
        "sharpe": float(np.mean(spreads_bull_neu) / np.std(spreads_bull_neu) * np.sqrt(252)) if len(spreads_bull_neu) > 5 else 0,
        "n_days": len(spreads_bull_neu),
    }

    return {
        "s2_baseline_ic": {
            "overall_ic": float(ic_df['ic'].mean()),
            "ic_ir": float(ic_df['ic'].mean() / ic_df['ic'].std()),
            "n_days": len(ic_df),
        },
        "s1_premium_conditioned_ic": group_ics,
        "s1_direction_conditioned_ic": dir_ics,
        "strategy_simulation": strategy,
    }


def generate_report(results: dict, output_dir: Path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"# S2 + S1 组合策略验证\n"]
    lines.append(f"生成时间: {now}\n")
    
    # S2 baseline
    b = results['s2_baseline_ic']
    lines.append("## 1. S2 Baseline\n")
    lines.append(f"| 指标 | 值 |")
    lines.append(f"|------|-----|")
    lines.append(f"| Rank IC | **{b['overall_ic']:.4f}** |")
    lines.append(f"| IC IR | {b['ic_ir']:.2f} |")
    lines.append(f"| 天数 | {b['n_days']} |\n")
    
    # S1溢价率分层IC
    lines.append("## 2. S1溢价率分层 → S2截面IC\n")
    lines.append("| S1状态 | 含义 | S2 Rank IC | IC IR | 天数 |")
    lines.append("|--------|------|-----------|-------|------|")
    for g in ['low', 'mid', 'high']:
        r = results['s1_premium_conditioned_ic'].get(g, {})
        if r:
            lines.append(f"| {g} | {r['label']} | **{r['ic']:.4f}** | {r['ir']:.2f} | {r['n_days']} |")
    lines.append("")
    
    # S1方向分层IC
    lines.append("## 3. S1买卖方向 → S2截面IC\n")
    lines.append("| S1方向 | 含义 | S2 Rank IC | IC IR | 天数 |")
    lines.append("|--------|------|-----------|-------|------|")
    for d in ['bullish', 'neutral', 'bearish']:
        r = results['s1_direction_conditioned_ic'].get(d, {})
        if r:
            lines.append(f"| {d:10s} | {r['label']} | **{r['ic']:.4f}** | {r['ir']:.2f} | {r['n_days']} |")
    lines.append("")

    # 策略模拟
    lines.append("## 4. 策略模拟 (多空Spread)\n")
    lines.append("买入S2最高Q1股票, 卖出S2最低Q1股票, 看次日溢价差\n")
    lines.append("| 策略 | 平均日溢价差 | 标准差 | 年化Sharpe | 天数 |")
    lines.append("|------|------------|-------|-----------|------|")
    s = results['strategy_simulation']
    for k, v in s.items():
        label = {"unconditional": "无条件(天天做)", "conditional_bullish": "S1仅多头日", 
                 "conditional_bullish_neutral": "S1多头+中性日"}.get(k, k)
        lines.append(f"| {label} | {v['avg_spread']:.2f}% | {v['std_spread']:.2f}% | {v['sharpe']:.2f} | {v['n_days']} |")
    
    # 结论
    lines.append("")
    lines.append("## 5. 结论\n")
    
    gp = results.get('s1_premium_conditioned_ic', {})
    high_ic = gp.get('high', {}).get('ic', 0)
    low_ic = gp.get('low', {}).get('ic', 0)
    
    if high_ic > low_ic:
        lines.append("✅ **假设成立**: S1溢价率高时S2截面IC更高, 说明S1可以做开关")
        lines.append(f"  - 高溢价市场 S2 IC={high_ic:.4f}")
        lines.append(f"  - 低溢价市场 S2 IC={low_ic:.4f}")
    else:
        lines.append("❌ **假设不成立**: S1溢价率分层未显著改善S2截面IC")
    
    dp = results.get('s1_direction_conditioned_ic', {})
    bull_ic = dp.get('bullish', {}).get('ic', 0)
    bear_ic = dp.get('bearish', {}).get('ic', 0)
    if bull_ic > bear_ic:
        lines.append("✅ S1 bullish方向时S2 IC更高, 方向开关有效")
    else:
        lines.append("❌ S1方向开关对S2 IC无改善效果")
    
    lines.append(f"\n### 最优策略")
    best_strat = max(s.items(), key=lambda x: x[1].get('sharpe', 0))
    lines.append(f"- **{best_strat[0]}**: 日溢价差={best_strat[1]['avg_spread']:.2f}%, 年化Sharpe={best_strat[1]['sharpe']:.2f}")
    
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    run_id = uuid.uuid4().hex[:6]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_BASE / f"s2_s1_combo_{ts}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = run_analysis()
    generate_report(results, output_dir)
    (output_dir / "result.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps({"command": "s2-s1-combo", "timestamp": ts, "exit_code": 0}, indent=2))
    
    print(f"\n✅ 组合验证报告: {output_dir / 'report.md'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
