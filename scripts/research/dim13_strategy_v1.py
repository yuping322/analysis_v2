"""13维 Alpha 维度组合策略 — 直接加权.

数据: 13dim_alpha_daily(2185天,13维), 每个值=该维度的日超额收益
组合: 对13列配权重→加权和日收益→净值
3个权重方案对比

重点: alpha 已经是超额收益, 净值才是真回测.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
FINAL_DIR = ROOT / "data_cache/temp/evaluation/market_analysis/final_report"
OUT_DIR = FINAL_DIR / "strategy_v1_opt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIMS = [
    "防御底仓(Defense)",
    "进攻Alpha(Alpha)",
    "成长性(Growth)",
    "杠杆风险(Leverage)",
    "会计质量(Accounting)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
    "流动性偿债(Liquidity)",
    "运营效率(Efficiency)",
    "现金流质量(CashFlow)",
    "分析师预期(Analyst)",
    "短线题材(Theme)",
    "小盘SMB(SMB)",
]

# === 权重方案 ===
SCHEMES = {
    "smb_only": {
        "小盘SMB(SMB)": 1.0,
    },
    "main5": {
        "小盘SMB(SMB)": 0.20,
        "现金流质量(CashFlow)": 0.20,
        "运营效率(Efficiency)": 0.20,
        "会计质量(Accounting)": 0.20,
        "分析师预期(Analyst)": 0.20,
    },
    "main5_penalty": {
        "小盘SMB(SMB)": 0.25,
        "现金流质量(CashFlow)": 0.20,
        "运营效率(Efficiency)": 0.20,
        "会计质量(Accounting)": 0.20,
        "分析师预期(Analyst)": 0.20,
        "交易活跃(Activity)": -0.05,
    },
    "triple_tier": {
        # T1 主力
        "小盘SMB(SMB)": 0.30,
        "现金流质量(CashFlow)": 0.20,
        "运营效率(Efficiency)": 0.15,
        "会计质量(Accounting)": 0.12,
        "分析师预期(Analyst)": 0.10,
        # T2 轮动 (小仓位择时型)
        "进攻Alpha(Alpha)": 0.08,
        "防御底仓(Defense)": 0.03,
        "技术摆动(Oscillator)": 0.02,
        # T3 惩罚
        "交易活跃(Activity)": -0.05,
    },
    "equal_13": dict.fromkeys(DIMS, 1 / 13),
}

# 跳过 杠杆风险(累计α -0.079), 成长性(-0.040), 流动性(-0.020), 短线题材(-0.142)


def load() -> pd.DataFrame:
    df = pd.read_csv(FINAL_DIR / "13dim_alpha_daily.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df[DIMS].fillna(0)


def calc(eq: pd.Series) -> dict:
    """给定周权净值序列, 算全期指标."""
    eq = eq.dropna()
    rets = eq.pct_change().dropna()
    n = len(eq)
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    ann = (1 + total) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 1e-8 else 0
    maxdd = (eq / eq.cummax() - 1).min()
    calmar = ann / abs(maxdd) if maxdd < -1e-8 else 0
    wins = (rets > 0).sum()
    win_rate = wins / len(rets)
    avg_gain = rets[rets > 0].mean()
    avg_loss = abs(rets[rets < 0].mean())
    pf = avg_gain / (avg_loss + 1e-10) * (wins / max(len(rets) - wins, 1))
    # 实际利润因子简化
    gross_gain = rets[rets > 0].sum()
    gross_loss = abs(rets[rets < 0].sum())
    pf2 = gross_gain / (gross_loss + 1e-10)

    return {
        "total": total,
        "ann": ann,
        "vol": vol,
        "sharpe": sharpe,
        "maxdd": maxdd,
        "calmar": calmar,
        "win_rate": win_rate,
        "profit_factor": pf2,
        "n_days": n,
        "years": years,
    }


def main():
    alpha = load()
    print(f"数据: {alpha.shape}, {alpha.index[0].date()} ~ {alpha.index[-1].date()}\n")

    all_curves = {}
    all_metrics = {}

    for name, w in SCHEMES.items():
        cols = [d for d in w if d in alpha.columns]
        w_arr = np.array([w[d] for d in cols])
        port = alpha[cols].values @ w_arr
        eq = (1 + port).cumprod()
        all_curves[name] = eq
        m = calc(eq)
        all_metrics[name] = m

        print(
            f"{name:20s}"
            f"总收益={m['total']:>8.2%} "
            f"年化={m['ann']:>7.2%} "
            f"波动={m['vol']:>6.2%} "
            f"夏普={m['sharpe']:>5.2f} "
            f"回撤={m['maxdd']:>7.2%}"
            f" 日月率={m['win_rate']:>5.2%}"
        )

    curve_df = pd.DataFrame(all_curves)
    curve_df.to_csv(OUT_DIR / "equity.csv")

    # 年度收益
    rets_df = curve_df.pct_change().dropna()
    yearly = rets_df.groupby(rets_df.index.year).apply(lambda x: (1 + x).prod() - 1)

    # 月度
    monthly_ret = (1 + rets_df).resample("ME").apply(lambda x: x.prod() - 1)
    monthly_win = (monthly_ret > 0).mean()

    # 滚动夏普 (252天)
    roll = rets_df.rolling(252).apply(
        lambda x: (
            x.mean() * 252 / (x.std() * np.sqrt(252) + 1e-10)
            if len(x) == 252 and x.std() > 1e-10
            else 0
        )
    )

    print("\n--- 年度收益 ---")
    print(yearly.to_string(float_format=lambda x: f"{x:.1%}"))

    print("\n--- 月度胜率 ---")
    for k, v in monthly_win.items():
        print(f"  {k}: {v:.1%}")

    # 保存
    result = {
        "schemes": {k: v for k, v in all_metrics.items()},
        "yearly": {
            str(y): {k: float(v) for k, v in row.items()}
            for y, row in yearly.iterrows()
        },
        "monthly_win_rate": {k: float(v) for k, v in monthly_win.items()},
        "weights": SCHEMES,
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"\n输出: {OUT_DIR}/")


if __name__ == "__main__":
    main()
