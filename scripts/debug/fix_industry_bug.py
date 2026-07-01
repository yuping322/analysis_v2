"""
修复 factors_industry.parquet BUG + 重建稳健的 meta 加载器

问题:
  1. factors_industry.parquet (5779, 30) 全部 sum=0
  2. stock_info PyArrow schema 不匹配 (timestamp[ms] vs dictionary<values=string>)
  3. industry meta 用 .sh/.sz, factor 用 .SH/.SZ, 必须归一化

修复:
  - 用 industry meta (3000 SH 股票, 31 申万一级) 重建 one-hot 编码
  - 写回 factors_industry.parquet (3000 SH 股票, 其余保持 NaN)
  - 提供稳健的 meta 加载器 (逐文件 ParquetFile, 绕开 dataset schema merge)
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import glob
from pathlib import Path

warnings.filterwarnings("ignore")

CACHE = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
FACTOR_DIR = CACHE / "factors" / "2026" / "2026-05-29"
META_DIR = CACHE / "market_data" / "meta"

# 申万一级行业 -> factors_industry 30 列
SW_L1_TO_FACTORS_COL = {
    "农林牧渔": "agriculture_forestry_fishery",
    "汽车": "automobile",
    "银行": "banking",
    "建筑装饰": "building_decoration",
    "建筑材料": "building_materials",
    "基础化工": "chemical",
    "通信": "communications",
    "计算机": "computer",
    "电子": "electronics",
    "环保": "environmental_protection",
    "食品饮料": "food_beverage",
    "家用电器": "household_appliances",
    "轻工制造": "light_manufacturing",
    "机械设备": "machinery",
    "传媒": "media",
    "煤炭": "mining",
    "石油石化": "mining",
    "国防军工": "national_defense",
    "非银金融": "nonbank_finance",
    "有色金属": "nonferrous_metals",
    "医药生物": "pharmaceutical_biotech",
    "电力设备": "power_equipment",
    "房地产": "real_estate",
    "商贸零售": "retail_trade",
    "社会服务": "social_services",
    "钢铁": "steel",
    "纺织服饰": "textile_apparel",
    "交通运输": "transportation",
    "公用事业": "utilities",
}

INDUSTRY_COLS = list(SW_L1_TO_FACTORS_COL.values())


def _read_pq_safe(path):
    """用 ParquetFile 单文件读, 绕开 dataset 层的 schema merge BUG"""
    return pq.ParquetFile(path).read().to_pandas()


def load_stock_info():
    """稳健加载 stock_info (所有 fetch_date 拼起来)"""
    files = sorted(glob.glob(str(META_DIR / "stock_info" / "fetch_date=*/data.parquet")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([_read_pq_safe(f) for f in files], ignore_index=True)
    df["symbol"] = df["symbol"].astype(str).str.upper()
    return df


def load_industry_meta():
    """加载 industry meta (申万一级 + 二级 + 三级)"""
    files = sorted(glob.glob(str(META_DIR / "industry" / "fetch_date=*/data.parquet")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([_read_pq_safe(f) for f in files], ignore_index=True)
    df["symbol"] = df["symbol"].astype(str).str.upper()
    return df


def fix_factors_industry(dry_run=False):
    """修复 factors_industry.parquet BUG

    1. industry meta (3000 SH) -> symbol -> industry_l1
    2. 对每只 SH 股票把对应列设为 1
    3. SZ/BJ 股票保持 NaN
    """
    fi_path = FACTOR_DIR / "factors_industry.parquet"
    fi = pd.read_parquet(fi_path)
    fi["symbol"] = fi["symbol"].astype(str).str.upper()
    print(f"[fix] factors_industry 原: {fi.shape}, sum={fi.iloc[:, 2:].sum().sum()}")

    cols = [c for c in fi.columns if c not in ("date", "symbol")]
    assert len(cols) == 28, f"expected 28, got {len(cols)}"

    ind = load_industry_meta()
    if ind.empty:
        print("[fix] WARN: industry meta 为空, 跳过")
        return fi
    print(f"[fix] industry meta: {ind.shape}, 行业: {ind['industry_l1'].nunique()} 个")

    ind["code6"] = ind["symbol"].str.split(".").str[0]
    fi["code6"] = fi["symbol"].str.split(".").str[0]
    sym_to_ind = ind.set_index("code6")["industry_l1"].to_dict()

    fi_new = fi.copy()
    for c in cols:
        fi_new[c] = np.nan

    n_filled = 0
    for idx, row in fi.iterrows():
        sw_name = sym_to_ind.get(row["code6"])
        if sw_name is None:
            continue
        fc = SW_L1_TO_FACTORS_COL.get(sw_name)
        if fc is None:
            continue
        fi_new.at[idx, fc] = 1.0
        n_filled += 1

    print(f"[fix] 填充 {n_filled:,} / {len(fi):,} ({n_filled/len(fi)*100:.1f}%)")
    print(f"[fix] 修复后 sum: {fi_new[cols].sum().sum():.0f}")

    fi_new = fi_new[list(fi.columns)].drop(columns=["code6"])
    if not dry_run:
        fi_new.to_parquet(fi_path, index=False)
        print(f"[fix] 写回: {fi_path}")
    return fi_new


if __name__ == "__main__":
    print("=" * 70)
    print("修复 factors_industry BUG")
    print("=" * 70)

    si = load_stock_info()
    print(f"\n[load] stock_info: {si.shape}")
    print(f"  symbol sample: {si['symbol'].head(3).tolist()}")

    ind = load_industry_meta()
    print(f"\n[load] industry meta: {ind.shape}")
    print(f"  行业覆盖: {ind['industry_l1'].nunique()}")

    print("\n" + "=" * 70)
    fi_fixed = fix_factors_industry(dry_run=False)
    print("\n" + "=" * 70)
    print("[verify] 修复后各行业股票数")
    print(fi_fixed[INDUSTRY_COLS].sum().sort_values(ascending=False).to_string())
