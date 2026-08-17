"""Phase A: 商业因子 catalog 盘点.

扫描 data_cache/ml_data/factors_all/ 所有 factors_YYYYMMDD.parquet，
输出每个因子的: n_dates, coverage, nan_ratio, first_date, last_date, value_range。
交叉对照 FactorCache.list_available() 标记"商业独有"vs"共有"。

输出:
- output/catalog.csv : 每个因子一行健康度指标
- output/catalog.json : catalog.csv 的 JSON 版
- output/CATALOG_SUMMARY.md : 人类可读总结
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis_v2.core import FactorCache

DATA = ROOT / "data_cache/ml_data/factors_all"
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)


def scan_one_file(path: Path, factor_cols: list[str]) -> dict | None:
    """读取一个 parquet, 返回 {date, factor_cols 统计}."""
    try:
        df = pd.read_parquet(path, columns=["date", *factor_cols])
    except Exception as e:
        print(f"  [ERR] {path.name}: {type(e).__name__}: {e}")
        return None
    if df.empty:
        return None
    date_val = df["date"].iloc[0]
    if isinstance(date_val, bytes):
        date_val = date_val.decode()
    elif hasattr(date_val, "strftime"):
        date_val = str(date_val)[:10]
    nan_count = df[factor_cols].isna().sum()
    total = len(df)
    return {
        "date": date_val,
        "n_rows": total,
        "nan_count": nan_count.to_dict(),
        "min": df[factor_cols].min(skipna=True).to_dict(),
        "max": df[factor_cols].max(skipna=True).to_dict(),
    }


def main():
    t0 = time.time()
    print("Phase A: 商业因子 catalog 盘点")
    print("=" * 70)
    print(f"数据源: {DATA}")

    # === 1. 收集所有文件 ===
    all_files: list[tuple[str, Path, int]] = []
    for year_dir in sorted(DATA.iterdir()):
        if not year_dir.is_dir() or year_dir.name in {"temp"}:
            continue
        files = sorted(year_dir.glob("factors_*.parquet"))
        if not files:
            continue
        # 只取一个 schema 代表文件确定 cols
        rep = files[0]
        try:
            pf = pq.ParquetFile(rep, memory_map=True)
            cols = [n for n in pf.schema_arrow.names if n not in {"date", "symbol"}]
        except Exception as e:
            print(f"  [SKIP] {year_dir.name}: {e}")
            continue
        # 同年所有文件共享 schema (假设) - 不一致会单独处理
        for f in files:
            all_files.append((year_dir.name, f, len(cols)))
        print(f"{year_dir.name}: {len(files)} 文件, schema={len(cols)} 因子")

    if not all_files:
        print("[FAIL] 没找到文件")
        return

    n_total_files = len(all_files)
    print(f"\n总文件数: {n_total_files}")
    print("开始扫描 (流式, 每文件只读 date + 因子列):")

    # === 2. 流式扫描 ===
    # 累积每个因子的全局统计
    stats: dict[str, dict] = {}
    dates_seen: set[str] = set()
    file_count_by_year: dict[str, int] = {}

    last_report = time.time()
    for idx, (year, path, _n_cols_expected) in enumerate(all_files):
        # 检查 schema 一致性
        try:
            pf = pq.ParquetFile(path, memory_map=True)
            cols = [n for n in pf.schema_arrow.names if n not in {"date", "symbol"}]
        except Exception:
            continue
        if not cols:
            continue
        row = scan_one_file(path, cols)
        if row is None:
            continue
        date_val = row["date"]
        dates_seen.add(date_val)
        file_count_by_year[year] = file_count_by_year.get(year, 0) + 1

        # 更新每个因子的累计统计
        n_rows = row["n_rows"]
        for col in cols:
            if col not in stats:
                stats[col] = {
                    "n_files": 0,
                    "total_cells": 0,
                    "nan_cells": 0,
                    "first_date": date_val,
                    "last_date": date_val,
                    "value_min": np.inf,
                    "value_max": -np.inf,
                }
            s = stats[col]
            s["n_files"] += 1
            s["total_cells"] += n_rows
            s["nan_cells"] += int(row["nan_count"].get(col, n_rows))
            s["first_date"] = min(s["first_date"], date_val)
            s["last_date"] = max(s["last_date"], date_val)
            vmin = row["min"].get(col)
            vmax = row["max"].get(col)
            try:
                if pd.notna(vmin):
                    s["value_min"] = min(s["value_min"], float(vmin))
            except (TypeError, ValueError):
                pass
            try:
                if pd.notna(vmax):
                    s["value_max"] = max(s["value_max"], float(vmax))
            except (TypeError, ValueError):
                pass

        if time.time() - last_report > 30 or idx == len(all_files) - 1:
            print(
                f"  [{idx + 1}/{n_total_files}] {path.name} 因子={len(stats)} 用时={time.time() - t0:.0f}s"
            )
            last_report = time.time()

    print(
        f"\n扫描完成: {n_total_files} 文件, {len(dates_seen)} 唯一日期, {len(stats)} 因子"
    )
    print(f"用时: {time.time() - t0:.1f}s")

    # === 3. 整理 catalog ===
    rows = []
    for name, s in stats.items():
        coverage = s["n_files"] / max(n_total_files, 1)
        nan_ratio = s["nan_cells"] / max(s["total_cells"], 1)
        vmin = s["value_min"] if s["value_min"] != np.inf else None
        vmax = s["value_max"] if s["value_max"] != -np.inf else None
        rows.append(
            {
                "factor": name,
                "n_files": s["n_files"],
                "coverage": round(coverage, 4),
                "total_cells": s["total_cells"],
                "nan_cells": s["nan_cells"],
                "nan_ratio": round(nan_ratio, 4),
                "first_date": s["first_date"],
                "last_date": s["last_date"],
                "value_min": vmin,
                "value_max": vmax,
            }
        )
    catalog = pd.DataFrame(rows).sort_values("factor")
    catalog.to_csv(OUT / "catalog.csv", index=False)
    print(f"\n[OK] catalog.csv: {len(catalog)} 行")

    # === 4. 交叉对照 FactorCache ===
    print("\n对照本地 FactorCache...")
    try:
        local_cache = FactorCache()
        local_avail = set(local_cache.list_available("2024-01-01", "2026-07-01"))
    except Exception as e:
        print(f"  [WARN] FactorCache 列表加载失败: {e}")
        local_avail = set()

    catalog["in_local_cache"] = catalog["factor"].isin(local_avail)
    n_commercial_only = (~catalog["in_local_cache"]).sum()
    n_shared = catalog["in_local_cache"].sum()
    print(f"  商业独有: {n_commercial_only}")
    print(f"  本地共有: {n_shared}")

    # 重新导出 (含 in_local_cache)
    catalog.to_csv(OUT / "catalog.csv", index=False)

    # === 5. 因子分类 ===
    def classify(name: str) -> str:
        nl = name.lower()
        if name.startswith("alpha101_"):
            return "alpha101"
        if name.startswith("alpha191_"):
            return "alpha191"
        if any(k in nl for k in ("alpha", "momentum", "mom_", "reversal", "price_")):
            return "momentum"
        if any(
            k in nl
            for k in (
                "volume",
                "vol_",
                "amount",
                "turnover",
                "vwap",
                "obv",
                "mfi",
                "cmf",
                "force",
            )
        ):
            return "volume_flow"
        if any(
            k in nl
            for k in (
                "rsi",
                "macd",
                "ema",
                "ma_",
                "bbic",
                "boll",
                "atr",
                "adx",
                "cci",
                "kdj",
                "wr_",
                "willr",
                "roc",
                "trix",
                "aroon",
                "bear",
                "bull",
                "tema",
                "kama",
            )
        ):
            return "technical"
        if any(
            k in nl
            for k in ("pb_", "pe_", "ps_", "pcf_", "dividend", "pbratio", "peratio")
        ):
            return "valuation"
        if any(
            k in nl
            for k in (
                "bps",
                "roe",
                "roa",
                "roic",
                "margin",
                "profit",
                "eps",
                "sue",
                "bps",
                "ocf",
                "cash_",
                "debt_",
                "current_",
                "quick_",
                "asset_",
                "leverage",
                "equity",
                "accrual",
                "f_score",
                "m_score",
                "altman",
                "rfscore",
                "yoy_",
            )
        ):
            return "fundamental"
        if any(
            k in nl
            for k in (
                "score",
                "combined",
                "zscore",
                "future_return",
                "vwma",
                "tvar",
                "tvstd",
                "tvma_",
            )
        ):
            return "composite"
        if any(
            k in nl for k in ("vstd", "vosc", "vroc", "vdiff", "vdea", "vmacd", "vema")
        ):
            return "volume_tech"
        if name in {
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "vwap",
            "is_limit",
            "date",
            "symbol",
        }:
            return "market_ohlcv"
        return "other"

    catalog["category"] = catalog["factor"].apply(classify)
    catalog.to_csv(OUT / "catalog.csv", index=False)

    # === 6. JSON 输出 ===
    json_rows = catalog.to_dict(orient="records")
    (OUT / "catalog.json").write_text(
        json.dumps(json_rows, default=str, ensure_ascii=False)
    )
    print(f"[OK] catalog.json: {len(json_rows)} 因子")

    # === 7. Summary Markdown ===
    summary_lines = [
        "# Commercial Factors Catalog — 健康度盘点",
        "",
        f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**数据源**: `{DATA.relative_to(ROOT)}`",
        f"**总因子数**: {len(catalog)}",
        f"**总文件数**: {n_total_files} ({sum(file_count_by_year.values())} 已扫描)",
        f"**时间窗口**: {min(dates_seen)} ~ {max(dates_seen)} ({len(dates_seen)} 个唯一日期)",
        f"**本地共有**: {n_shared} / 商业独有: {n_commercial_only}",
        "",
        "## 1. 各年份文件分布",
        "",
        "| 年份 | 文件数 | schema 列数 |",
        "|---|---|---|",
    ]
    for year_dir in sorted(DATA.iterdir()):
        if not year_dir.is_dir() or year_dir.name in {"temp"}:
            continue
        files = sorted(year_dir.glob("factors_*.parquet"))
        if not files:
            continue
        try:
            pf = pq.ParquetFile(files[0], memory_map=True)
            ncols = len(pf.schema_arrow.names)
        except Exception:
            ncols = 0
        summary_lines.append(f"| {year_dir.name} | {len(files)} | {ncols} |")
    summary_lines.append("")

    # 分类统计
    summary_lines += [
        "## 2. 因子类别分布",
        "",
        "| 类别 | 数量 | 平均 coverage | 平均 NaN ratio |",
        "|---|---|---|---|",
    ]
    for cat, grp in catalog.groupby("category"):
        summary_lines.append(
            f"| {cat} | {len(grp)} | {grp['coverage'].mean():.3f} | {grp['nan_ratio'].mean():.3f} |"
        )
    summary_lines.append("")

    # 健康度桶
    high = catalog[catalog["coverage"] >= 0.5]
    mid = catalog[(catalog["coverage"] >= 0.1) & (catalog["coverage"] < 0.5)]
    low = catalog[catalog["coverage"] < 0.1]
    summary_lines += [
        "## 3. 覆盖度分布",
        "",
        f"- **高覆盖 (cov≥0.5)**: {len(high)} 因子",
        f"- **中覆盖 (0.1≤cov<0.5)**: {len(mid)} 因子",
        f"- **低覆盖 (cov<0.1)**: {len(low)} 因子",
        "",
        "## 4. Top 30 高覆盖因子",
        "",
        "| 因子 | 类别 | coverage | nan_ratio | first | last |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in catalog.sort_values("coverage", ascending=False).head(30).iterrows():
        summary_lines.append(
            f"| `{r['factor']}` | {r['category']} | {r['coverage']:.3f} | {r['nan_ratio']:.3f} | {r['first_date']} | {r['last_date']} |"
        )
    summary_lines.append("")

    # 商业独有 vs 共有
    summary_lines += [
        "## 5. 商业独有 vs 本地共有",
        "",
        f"本地 FactorCache 注册因子: {len(local_avail)}",
        f"- **商业独有 (factors_all 中,本地没有)**: {n_commercial_only}",
        f"- **本地共有 (同名本地)**: {n_shared}",
        "",
        "### 5.1 商业独有 Top 30 (按 coverage)",
        "",
        "| 因子 | 类别 | coverage |",
        "|---|---|---|",
    ]
    only = (
        catalog[~catalog["in_local_cache"]]
        .sort_values("coverage", ascending=False)
        .head(30)
    )
    for _, r in only.iterrows():
        summary_lines.append(
            f"| `{r['factor']}` | {r['category']} | {r['coverage']:.3f} |"
        )
    summary_lines.append("")

    # 全部商业独有列表 (用于 Phase B)
    summary_lines += [
        "## 6. 全部商业独有因子列表",
        "",
        f"共 {n_commercial_only} 个,以 alphabet 顺序:",
        "",
    ]
    only_names = sorted(catalog[~catalog["in_local_cache"]]["factor"].tolist())
    summary_lines.append("```")
    for n in only_names:
        summary_lines.append(n)
    summary_lines.append("```")
    summary_lines.append("")

    # 高覆盖且商业独有的因子 (Phase B 优先目标)
    summary_lines += [
        "## 7. 商业独有高覆盖因子 (cov≥0.3)",
        "",
        "Phase B 分析时优先测试这批因子:",
        "",
    ]
    priority = catalog[
        (~catalog["in_local_cache"]) & (catalog["coverage"] >= 0.3)
    ].sort_values("coverage", ascending=False)
    if len(priority):
        summary_lines.append(f"共 {len(priority)} 个,清单:")
        summary_lines.append("")
        summary_lines.append("```")
        for n in priority["factor"].tolist():
            summary_lines.append(n)
        summary_lines.append("```")
    else:
        summary_lines.append("(无满足 cov≥0.3 的商业独有因子)")
    summary_lines.append("")

    (OUT / "CATALOG_SUMMARY.md").write_text("\n".join(summary_lines))
    print("[OK] CATALOG_SUMMARY.md")

    print(f"\n总耗时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
