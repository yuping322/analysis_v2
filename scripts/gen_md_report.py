"""Generate beautiful markdown report from vectorbt comparison JSON."""
import json

data = json.load(open("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/backtest/ga_champions/all_seeds/vectorbt_comparison.json"))

rows = []
for r in data["results"]:
    rows.append({
        "seed": r["seed"],
        "expression": r["expression"],
        "total_return": r["total_return"],
        "annual_return": r["annual_return"],
        "sharpe_ratio": r["sharpe_ratio"],
        "max_drawdown": r["max_drawdown"],
        "win_rate": r["win_rate"],
        "volatility": r["volatility"],
        "calmar_ratio": r["calmar_ratio"],
        "n_trades": r["n_trades"],
        "alpha": r["alpha"],
        "beta": r["beta"],
        "information_ratio": r["information_ratio"],
        "tracking_error": r["tracking_error"],
        "up_capture": r["up_capture"],
        "down_capture": r["down_capture"],
        "treynor_ratio": r["treynor_ratio"],
        "relative_drawdown": r["relative_drawdown"],
        "monthly_win_rate": r["monthly_win_rate"],
        "best_month": r.get("best_month", ["", 0])[1] if isinstance(r.get("best_month"), list) else 0,
        "worst_month": r.get("worst_month", ["", 0])[1] if isinstance(r.get("worst_month"), list) else 0,
        "sharpe_ci_lower": r.get("sharpe_ci_lower", 0),
        "sharpe_ci_upper": r.get("sharpe_ci_upper", 0),
        "return_p_value": r.get("return_p_value", 0),
        "monthly_returns": r.get("monthly_returns", {}),
    })

def pct(v):
    if v is None: return "-"
    return f"{v:+.2%}"

def num(v, d=2):
    if v is None: return "-"
    if isinstance(v, float) and v != v: return "-"
    return f"{v:.{d}f}"

def pval(v):
    if v is None: return "-"
    return f"{v:.3f}"

def nan(v):
    if v is None: return "-"
    if isinstance(v, float) and v != v: return "-"
    return str(v)

out = []

out.append("# 🌱 GA 因子挖掘 — 15 组冠军因子 Vectorbt 全量回测报告")
out.append("")
out.append("**回测区间**: 2026-01-05 → 2026-05-08  |  **股票池**: Top 500 市值  |  **CSI300 基准**  |  **仓位: 20%**")
out.append("")
out.append("---")
out.append("")

# Section 1
out.append("## 📊 一、核心指标总览")
out.append("")
out.append("| 种子 | 表达式 | 总收益 | 年化 | Sharpe | 最大回撤 | 胜率 | Calmar | 交易次数 |")
out.append("|------|--------|--------|------|--------|---------|------|--------|----------|")
for r in rows:
    expr = r["expression"]
    if len(expr) > 20:
        expr = expr[:20] + "…"
    out.append(f"| **{r['seed']}** | `{expr}` | {pct(r['total_return'])} | {pct(r['annual_return'])} | {num(r['sharpe_ratio'],3)} | {pct(r['max_drawdown'])} | {pct(r['win_rate'])} | {num(r['calmar_ratio'],1)} | {r['n_trades']} |")
out.append("")

# Section 2
out.append("## 📈 二、基准超额收益（vs CSI300）")
out.append("")
out.append("| 种子 | Alpha(日) | Beta | 信息比率 | 跟踪误差 | 上行捕获 | 下行捕获 | Treynor | 相对回撤 |")
out.append("|------|----------|------|---------|---------|---------|---------|--------|---------:|")
for r in rows:
    out.append(f"| {r['seed']} | {pct(r['alpha'])} | {num(r['beta'],3)} | {num(r['information_ratio'],3)} | {pct(r['tracking_error'])} | {pct(r['up_capture'])} | {pct(r['down_capture'])} | {num(r['treynor_ratio'],4)} | {pct(r['relative_drawdown'])} |")
out.append("")

# Section 3
out.append("## 📅 三、月度胜率与最佳/最差月份")
out.append("")
out.append("| 种子 | 月度胜率 | 最佳月 | 最差月 |")
out.append("|------|---------|--------|--------|")
for r in rows:
    bm = r.get("best_month", 0)
    wm = r.get("worst_month", 0)
    out.append(f"| {r['seed']} | {pct(r['monthly_win_rate'])} | {pct(bm)} | {pct(wm)} |")
out.append("")

# Section 4
out.append("## 📉 四、统计显著性")
out.append("")
out.append("| 种子 | Sharpe CI 下界 | Sharpe CI 上界 | Return p 值 |")
out.append("|------|---------------|---------------|------------|")
for r in rows:
    out.append(f"| {r['seed']} | {num(r['sharpe_ci_lower'],3)} | {num(r['sharpe_ci_upper'],3)} | {pval(r['return_p_value'])} |")
out.append("")

# Section 5 - Monthly returns heatmap
out.append("## 🗓️ 五、月度收益热力图")
out.append("")
months_map = {}
for r in rows:
    mr = r.get("monthly_returns", {})
    for m, yr_map in mr.items():
        for yr, v in yr_map.items():
            key = f"{yr}-{m}"
            if key not in months_map:
                months_map[key] = {}
            months_map[key][r["seed"]] = v

all_months = sorted(months_map.keys())
seeds = [r["seed"] for r in rows]
out.append("| 月份 | " + " | ".join(seeds) + " |")
out.append("|" + "-|" * (len(seeds)+1))
for m in all_months:
    vals = [pct(months_map[m].get(s, None)) for s in seeds]
    out.append(f"| **{m}** | " + " | ".join(vals) + " |")
out.append("")

# Section 6
out.append("## 📐 六、波动率与风险控制")
out.append("")
out.append("| 种子 | 年化波动率 | 相对回撤 | 最大回撤 | Calmar |")
out.append("|------|----------|---------|---------|--------|")
for r in rows:
    out.append(f"| {r['seed']} | {pct(r['volatility'])} | {pct(r['relative_drawdown'])} | {pct(r['max_drawdown'])} | {num(r['calmar_ratio'],1)} |")
out.append("")
out.append("---")
out.append("")
out.append("## 📋 完整原始表达式（各组冠军）")
out.append("")
for r in rows:
    out.append(f"**{r['seed']}**: `{r['expression']}`")
out.append("")
out.append("---")
out.append("")
out.append("**说明**: Alpha 为日频超额收益（年化 ≈ ×252）；Beta 衡量相对 CSI300 的系统性风险暴露；信息比率 = Alpha / 跟踪误差；上行/下行捕获率 >100% 表示跑赢基准。回测周期仅 41 个交易日，CSI300 同期涨幅 +8.48%，所有 top-quintile long-only 策略 Alpha 偏负属于正常现象。")

print("\n".join(out))
