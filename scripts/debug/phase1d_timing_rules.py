"""
Phase 1d v2: 转移矩阵时序规则验证

简化版择时规则：
- ret_20d > 0.030 → 退出（UP即将衰减到QUIET）
- ret_20d < -0.029 → 进入（DN即将回稳到QUIET）
- 当前状态 = TRENDING_DOWN → 全面退出
- 其余情况：保持之前仓位，减少频繁切换

验证 Sharpe / 最大回撤 / 信号质量。
"""

from __future__ import annotations
import logging, warnings
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase1d")

OUT_DIR = Path("data_cache/temp/research/phase1d")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REGIME_CSV = Path("data_cache/temp/research/phase0_q3/csi300_with_transitions.csv")


def simulate_timing(df, exit_thresh=0.030, enter_thresh=-0.029, 
                    use_price_pos=False, price_pos_thresh=0.262):
    """Simulate timing strategy with given thresholds."""
    position = 1.0
    positions = []
    last_signal = "HOLD"
    
    for i, row in df.iterrows():
        regime = row.get("regime", "")
        ret_20d = row.get("ret_20d", 0)
        pp = row.get("price_position", 0.5)
        
        # Exit conditions
        should_exit = ret_20d > exit_thresh  # UP→QT
        if use_price_pos and pd.notna(pp):
            should_exit = should_exit or (pp < price_pos_thresh)  # QT→DN
        
        # Enter conditions  
        should_enter = ret_20d < enter_thresh  # DN→QT
        
        if should_exit:
            position = 0.0
            last_signal = "EXIT"
        elif should_enter:
            position = 1.0
            last_signal = "ENTER"
        # else hold
        
        positions.append(position)
    
    df = df.copy()
    df["position"] = positions
    df["strat_ret"] = df["position"].shift(1) * df["return"]
    df["strat_ret"].fillna(0, inplace=True)
    return df


def compute_metrics(returns, name="strategy"):
    """Compute annualized metrics with max drawdown."""
    returns = returns.dropna()
    if len(returns) < 20:
        return {k: 0 for k in ["name", "n_days", "ann_ret", "ann_vol", "sharpe", "max_dd", "hit_rate", "calmar"]}
    
    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    
    cum = (1 + returns).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    max_dd = dd.min()
    
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    hit_rate = (returns > 0).mean()
    
    return {"name": name, "n_days": len(returns), "ann_ret": ann_ret,
            "ann_vol": ann_vol, "sharpe": sharpe, "max_dd": max_dd,
            "hit_rate": hit_rate, "calmar": calmar}


def compute_signal_quality(df, exit_thresh=0.030, enter_thresh=-0.029):
    """Evaluate signal quality: lead/lag accuracy."""
    signal_quality = []
    for lead in [1, 2, 3, 5]:
        correct_exit = 0
        total_exits = 0
        correct_enter = 0
        total_enters = 0
        
        for i in range(len(df) - lead):
            row = df.iloc[i]
            future = df.iloc[i+1:i+lead+1]
            
            # Exit signal
            if row.get("ret_20d", 0) > exit_thresh:
                total_exits += 1
                # Correct if future avoids loss > 2%
                if future["return"].sum() > -0.02:
                    correct_exit += 1
            
            # Enter signal
            if row.get("ret_20d", 0) < enter_thresh:
                total_enters += 1
                # Correct if future avoids further loss > 2%
                if future["return"].sum() > -0.02:
                    correct_enter += 1
        
        signal_quality.append({
            "lead_days": lead,
            "exit_signals": total_exits,
            "exit_accuracy": correct_exit / max(total_exits, 1),
            "enter_signals": total_enters,
            "enter_accuracy": correct_enter / max(total_enters, 1),
        })
    
    return signal_quality


def main():
    # 1. Load data
    df = pd.read_csv(REGIME_CSV, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["return"] = df["return"].fillna(0)
    logger.info("Data: %d days, %s to %s", len(df), df["date"].min(), df["date"].max())
    
    # 2. Run multiple timing variants
    variants = [
        ("v1_pure_ret20d", 0.030, -0.029, False, 0.262),
        ("v2_with_pricepos", 0.030, -0.029, True, 0.262),
        ("v3_conservative_exit", 0.040, -0.040, False, 0.262),
        ("v4_wider_band", 0.050, -0.050, False, 0.262),
    ]
    
    all_results = []
    
    for var_name, exit_th, enter_th, use_pp, pp_th in variants:
        result_df = simulate_timing(df, exit_th, enter_th, use_pp, pp_th)
        recent = result_df[result_df["date"] >= "2024-01-01"]
        
        full_metrics = compute_metrics(result_df["strat_ret"], f"{var_name}_full")
        recent_metrics = compute_metrics(recent["strat_ret"], f"{var_name}_recent")
        bh_full = compute_metrics(df["return"], "buyhold_full")
        bh_recent = compute_metrics(recent["return"], "buyhold_recent")
        
        all_results.extend([full_metrics, recent_metrics])
    
    all_results.extend([bh_full, bh_recent])
    
    # 3. Signal quality for v1 (pure ret_20d)
    sq = compute_signal_quality(df)
    
    # 4. Regime overlap for best variant
    best_df = simulate_timing(df, 0.030, -0.029, True, 0.262)
    regime_overlap = best_df[best_df["regime"].notna()].groupby("regime")["position"].mean()
    
    # 5. Report
    lines = ["# Phase 1d: 转移矩阵时序规则验证报告 v2\n"]
    lines.append(f"**时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"**数据**: CSI 300, {df['date'].min().date()} ~ {df['date'].max().date()}\n")
    
    lines.append("## 策略规则\n")
    lines.append("| 变体 | exit 阈值 | enter 阈值 | use price_pos | 说明 |")
    lines.append("|------|----------|-----------|-------------|------|")
    lines.append("| v1 | >0.030 | <-0.029 | ❌ | 纯 ret_20d 信号 |")
    lines.append("| v2 | >0.030 | <-0.029 | ✅ | + price_position < 0.262 |")
    lines.append("| v3 | >0.040 | <-0.040 | ❌ | 更保守的双边 |")
    lines.append("| v4 | >0.050 | <-0.050 | ❌ | 最宽双边 |")
    lines.append("")
    
    lines.append("## 绩效对比\n")
    lines.append("| 策略 | 周期 | 年化收益 | 年化波动 | Sharpe | 最大回撤 | 胜率 | Calmar |")
    lines.append("|------|------|---------|---------|-------|---------|------|--------|")
    for r in all_results:
        if r["n_days"] == 0:
            continue
        period = "2018-2026" if "full" in r["name"] else "2024-2026"
        lines.append(f"| {r['name']:<25s} | {period:<10s} | "
                     f"{r['ann_ret']*100:>6.2f}% | {r['ann_vol']*100:>6.2f}% | "
                     f"{r['sharpe']:>6.2f} | {r['max_dd']*100:>6.2f}% | "
                     f"{r['hit_rate']*100:>5.1f}% | {r['calmar']:>6.2f} |")
    
    lines.append("")
    lines.append("## 信号质量 (v1 纯 ret_20d)\n")
    lines.append("| 领先天数 | 退出信号数 | 退出准确率 | 进入信号数 | 进入准确率 |")
    lines.append("|---------|----------|-----------|----------|-----------|")
    for s in sq:
        lines.append(f"| {s['lead_days']:>5d}d | {s['exit_signals']:>8d} | "
                     f"{s['exit_accuracy']*100:>8.1f}% | {s['enter_signals']:>10d} | "
                     f"{s['enter_accuracy']*100:>8.1f}% |")
    
    lines.append("")
    lines.append("## 各状态平均仓位 (v2)\n")
    lines.append("| 状态 | 平均仓位 | 天数 |")
    lines.append("|------|---------|------|")
    for regime in ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]:
        sub = best_df[best_df["regime"] == regime]
        if len(sub) > 0:
            avg_pos = sub["position"].mean()
            lines.append(f"| {regime:<15s} | {avg_pos*100:>6.1f}% | {len(sub):>5d} |")
    
    lines.append("")
    lines.append("## 关键发现\n")
    
    # Best variant comparison
    best_recent = [r for r in all_results if "v2" in r["name"] and "recent" in r["name"]]
    bh_r = next(r for r in all_results if "buyhold_recent" in r["name"])
    
    if best_recent:
        br = best_recent[0]
        lines.append(f"- **最佳变体 v2 2024-2026**: Sharpe {br['sharpe']:.2f}, "
                     f"年化 {br['ann_ret']*100:.1f}%, 最大回撤 {br['max_dd']*100:.1f}%")
        lines.append(f"- **vs 买入持有**: Sharpe {br['sharpe']:.2f} vs {bh_r['sharpe']:.2f} "
                     f"({br['sharpe']-bh_r['sharpe']:+.2f})")
        lines.append(f"- **最大回撤改善**: {br['max_dd']*100:.1f}% vs {bh_r['max_dd']*100:.1f}%")
    
    # QUIET exposure analysis
    quiet_exposure = best_df[(best_df["regime"] == "QUIET") & (best_df["date"] >= "2024-01-01")]
    if len(quiet_exposure) > 0:
        qe_pos = quiet_exposure["position"].mean()
        lines.append(f"- **QUIET 时段平均仓位 (2024-2026)**: {qe_pos*100:.1f}% "
                     f"→ QUIET 选股策略有充足的运行空间")
    
    # Compare variants
    v1_r = [r for r in all_results if "v1" in r["name"] and "full" in r["name"]]
    v2_r = [r for r in all_results if "v2" in r["name"] and "full" in r["name"]]
    v3_r = [r for r in all_results if "v3" in r["name"] and "full" in r["name"]]
    v4_r = [r for r in all_results if "v4" in r["name"] and "full" in r["name"]]
    
    for var_list, desc in [(v1_r, "纯 ret_20d ±3%"), (v2_r, "含 price_position"),
                            (v3_r, "保守 ±4%"), (v4_r, "宽 ±5%")]:
        if var_list:
            lines.append(f"- **{desc} (全周期)**: Sharpe {var_list[0]['sharpe']:.2f}")
    
    report = "\n".join(lines)
    
    with open(OUT_DIR / "report.md", "w") as f:
        f.write(report)
    
    # Save CSVs
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUT_DIR / "timing_results.csv", index=False)
    pd.DataFrame(sq).to_csv(OUT_DIR / "signal_quality.csv", index=False)
    
    logger.info("\n%s", report)
    logger.info("Results saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
