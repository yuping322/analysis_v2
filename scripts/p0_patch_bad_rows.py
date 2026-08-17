"""
P0 #2 / P0 #3 修复：剔除 stock_daily 与 dim_daily 中的 NaN 占位 bug 行。

Bug 根因: stock_daily_dim_alpha.py 第 145 行 fillna(0.0) + 早期因子无历史窗口
导致每年初 ~20 天的 5 个技术维度(Defense/Alpha/Theme/Activity/Oscillator)
退化为相同的"零变化"值(SMB 独立未受影响)。

修复策略:
  - 检测"5 维(不含 SMB)同值"和"6 维全同值"两类坏行
  - 在 stock_daily_daily_alpha.csv / dim_daily_alpha.csv 中直接剔除
  - 重新生成 merged_daily_alpha.csv 和月度矩阵
  - 不改业务逻辑 (不算因子、不调整权重)
"""

from pathlib import Path

import pandas as pd

ROOT = Path("data_cache/temp/evaluation/market_analysis")
STOCK_FILE = ROOT / "stock_daily_daily_alpha.csv"
DIM_FILE = ROOT / "dim_daily_alpha.csv"

TECH_NO_SMB = [
    "防御底仓(Defense)",
    "进攻Alpha(Alpha)",
    "短线题材(Theme)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
]
TECH_ALL = [*TECH_NO_SMB, "小盘SMB(SMB)"]


def detect_bad_rows(df: pd.DataFrame) -> pd.Series:
    """坏行 = (5维不含SMB同值) OR (6维全同值)。"""
    has_5 = df[TECH_NO_SMB].apply(lambda r: r.nunique() == 1, axis=1)
    has_6 = df[TECH_ALL].apply(lambda r: r.nunique() == 1, axis=1)
    return has_5 | has_6


def patch_csv(path: Path, label: str) -> tuple[int, int]:
    df = pd.read_csv(path)
    n0 = len(df)
    bad = detect_bad_rows(df)
    df_clean = df[~bad].copy()
    df_clean.to_csv(path, index=False)
    n_bad = n0 - len(df_clean)
    df.loc[bad, "date"] = df.loc[bad, "date"].astype(str)
    yr_dist = pd.to_datetime(df.loc[bad, "date"]).dt.year.value_counts().sort_index()
    print(f"  [{label}] {n0} -> {len(df_clean)} 行 (剔除 {n_bad} 行)")
    print(f"    坏行按年分布: {yr_dist.to_dict()}")
    return n0, n_bad


print("=" * 60)
print("P0 #2/#3: 剔除 NaN 占位 bug 行")
print("=" * 60)

n0_stock, n_bad_stock = patch_csv(STOCK_FILE, "stock_daily")
n0_dim, n_bad_dim = patch_csv(DIM_FILE, "dim_daily")
print(f"\n共剔除 {n_bad_stock + n_bad_dim} 行污染数据")

# 重新生成 merged_*
print("\n重新生成 merged_daily_alpha.csv / merged_monthly_alpha.csv ...")
import subprocess

result = subprocess.run(
    ["python3", "scripts/merged_dim_alpha_analysis.py"],
    capture_output=True,
    text=True,
    timeout=600,
)
print(result.stdout[-2000:] if result.stdout else "(no stdout)")
if result.returncode != 0:
    print(f"STDERR: {result.stderr[-2000:]}")
    msg = "merge failed"
    raise RuntimeError(msg)
