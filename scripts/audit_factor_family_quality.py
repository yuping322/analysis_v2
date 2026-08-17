"""审计因子质量：扫描实际数据列，分类到家族，检查空值/常数/异常."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import FACTOR_CACHE_DIR
from analysis_v2.evaluation.statistics.scoring.family_map import (
    FAMILY_DECAY_SPEED,
    FAMILY_MAP,
    classify_column,
)

DECAY = FAMILY_DECAY_SPEED
FAMILY_ORDER = [
    "basics",
    "emotion",
    "growth",
    "momentum",
    "pershare",
    "quality",
    "risk",
    "style",
    "technical",
]

print("=== 一. 家族映射统计 ===")
total_fm = sum(len(v) for v in FAMILY_MAP.values())
print(f"family_map.json 定义因子: {total_fm}")
for fam in FAMILY_ORDER:
    print(
        f"  {fam:12s} {len(FAMILY_MAP.get(fam, [])):3d}  (衰减={DECAY.get(fam, '?'):>6s})"
    )

# ── 扫描实际数据列 ──────────────────────────────────────────
factor_dir = FACTOR_CACHE_DIR

dates = sorted(
    [d for d in (factor_dir / "2026").iterdir() if d.is_dir() and d.name[0].isdigit()]
)

# 找有完整数据的日期
rich_dates = [d for d in dates if len(list(d.glob("factors_*.parquet"))) >= 10]
sample_dates = (
    rich_dates[-60:] if len(rich_dates) >= 60 else (rich_dates or dates[-60:])
)
print(
    f"\n=== 二. 数据扫描: {len(sample_dates)} 天 ({sample_dates[0].name} ~ {sample_dates[-1].name}) ==="
)

# 构建所有实际列名 -> 来源文件映射
all_actual_cols: dict[
    str, set[str]
] = {}  # col -> set of parquet filenames containing it
for dt in sample_dates:
    for f in dt.glob("*.parquet"):
        try:
            schema = pq.read_schema(f)
        except Exception:
            continue
        for c in schema:
            if c.name not in ("symbol", "date"):
                all_actual_cols.setdefault(c.name, set()).add(f.name)

print(f"实际列名总数: {len(all_actual_cols)}")

# ── 分家族统计实际列 ────────────────────────────────────────
actual_by_family: dict[str, list[str]] = {f: [] for f in FAMILY_ORDER}
uncategorized: list[str] = []
for col in sorted(all_actual_cols):
    fam = classify_column(col)
    if fam in actual_by_family:
        actual_by_family[fam].append(col)
    else:
        uncategorized.append(col)

print("\n=== 三. 按家族分类的实际列 ===")
for fam in FAMILY_ORDER:
    cols = actual_by_family[fam]
    fm_count = len(FAMILY_MAP.get(fam, []))
    actual_count = len(cols)
    print(
        f"  {fam:12s} family_map={fm_count:3d}  实际={actual_count:3d}  差={actual_count - fm_count:+3d}"
    )
if uncategorized:
    print(f"  未分类: {len(uncategorized)}")

# ── 交叉分析: family_map 中有多少能在实际列中找到？ ────────
actual_cols_lower = {c.lower(): c for c in all_actual_cols}


def fuzzy_find(fm_name: str) -> str | None:
    """尝试多种匹配策略找 family_map 名称对应的实际列名."""
    low = fm_name.lower()
    # 1. 精确匹配
    if low in actual_cols_lower:
        return actual_cols_lower[low]
    # 2. 去下划线匹配
    flat = low.replace("_", "")
    for ac, ac_raw in actual_cols_lower.items():
        if ac.replace("_", "") == flat:
            return ac_raw
    # 3. talib_ 前缀匹配
    if not low.startswith("talib_"):
        for ac, ac_raw in actual_cols_lower.items():
            if ac == f"talib_{low}" or ac == low.replace("talib_", ""):
                return ac_raw
    return None


cross: list[dict] = []
for fam in FAMILY_ORDER:
    for fac in FAMILY_MAP.get(fam, []):
        match = fuzzy_find(fac)
        cross.append(
            {
                "family": fam,
                "fm_name": fac,
                "actual": match or "",
                "found": match is not None,
            }
        )

df_cross = pd.DataFrame(cross)
found = df_cross[df_cross["found"]]
not_found = df_cross[~df_cross["found"]]

print("\n=== 四. 命名交叉匹配 ===")
print(
    f"family_map 因子可在实际数据中找到: {len(found)}/{len(df_cross)} ({len(not_found)} 未找到)"
)
for fam in FAMILY_ORDER:
    sub = df_cross[df_cross["family"] == fam]
    f = sub["found"].sum()
    print(f"  {fam:12s}: {int(f):3d}/{len(sub):3d} 找到 ({len(sub) - int(f)} 未找到)")

if len(not_found) > 0:
    print(f"\n未找到的 family_map 因子 ({len(not_found)}):")
    for fam in FAMILY_ORDER:
        nf = not_found[not_found["family"] == fam]
        if len(nf) > 0:
            print(f"  [{fam}] " + ", ".join(nf["fm_name"].tolist()))

# ── 质量扫描: 只有 family_map 中能匹配到的因子 ────────────
print(f"\n=== 五. 质量扫描 ({len(found)} 匹配因子 × {len(sample_dates)} 天) ===")

factor_actual_map: dict[str, str] = {}  # fm_name -> actual_name
for _, r in found.iterrows():
    factor_actual_map[r["fm_name"]] = r["actual"]

quality_records: list[dict] = []
for dt in sample_dates:
    dr = {"date": dt.name}
    for f in dt.glob("*.parquet"):
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        for c in df.columns:
            if c not in ("symbol", "date"):
                dr[c] = df[c]
    quality_records.append(dr)

results: list[dict] = []
for fam in FAMILY_ORDER:
    factors = [r for r in found.to_dict("records") if r["family"] == fam]
    for r_ in factors:
        fm = r_["fm_name"]
        ac = r_["actual"]
        exists_dates = 0
        null_rates: list[float] = []
        const_dates = 0
        max_abs_vals: list[float] = []
        row_counts: list[int] = []

        for dr in quality_records:
            col = dr.get(ac)
            if col is None:
                continue
            exists_dates += 1
            n_total = len(col)
            row_counts.append(n_total)
            n_null = col.isna().sum()
            null_rates.append(n_null / n_total if n_total > 0 else 1.0)
            non_null = col.dropna()
            if len(non_null) <= 1 or non_null.nunique() <= 1:
                const_dates += 1
            if len(non_null) > 0 and non_null.dtype.kind in "fiu":
                good = non_null.replace([np.inf, -np.inf], np.nan).dropna()
                if len(good) > 0:
                    max_abs_vals.append(good.abs().max())

        avg_null = float(np.mean(null_rates)) * 100 if null_rates else 100.0
        const_pct = const_dates / exists_dates * 100 if exists_dates else 100.0
        avg_rows = int(np.mean(row_counts)) if row_counts else 0
        max_abs = float(np.nanmax(max_abs_vals)) if max_abs_vals else None

        flags: list[str] = []
        if avg_null > 80:
            flags.append("HIGH_NULL")
        elif avg_null > 30:
            flags.append("MED_NULL")
        if const_pct > 50:
            flags.append("CONSTANT")
        if max_abs is not None and max_abs > 1e12:
            flags.append(f"EXTREME({max_abs:.2e})")

        results.append(
            {
                "family": fam,
                "fm_name": fm,
                "actual": ac,
                "exists_dates": exists_dates,
                "avg_null_pct": round(avg_null, 1),
                "const_pct": round(const_pct, 1),
                "avg_coverage": avg_rows,
                "max_abs": max_abs,
                "flag": "|".join(flags) if flags else "OK",
            }
        )

df_qual = pd.DataFrame(results)

summary_rows: list[dict] = []
for fam in FAMILY_ORDER:
    sub = df_qual[df_qual["family"] == fam]
    if len(sub) == 0:
        continue
    ok = (sub["flag"] == "OK").sum()
    high_null = (sub["flag"].str.contains("HIGH_NULL")).sum()
    med_null = (sub["flag"].str.contains("MED_NULL")).sum()
    const = (sub["flag"].str.contains("CONSTANT")).sum()
    avg_n = sub["avg_null_pct"].mean()
    summary_rows.append(
        {
            "family": fam,
            "fm_total": len(FAMILY_MAP.get(fam, [])),
            "found": len(sub),
            "ok": ok,
            "high_null": high_null,
            "med_null": med_null,
            "constant": const,
            "avg_null_pct": f"{avg_n:.1f}%",
        }
    )

print(
    f"\n{'家族':>12s} {'定义':>4s} {'找到':>4s} {'OK':>4s} {'高空':>4s} {'中空':>4s} {'常数':>4s} {'平均空%':>7s}"
)
print("-" * 52)
for s in summary_rows:
    print(
        f"{s['family']:>12s} {s['fm_total']:4d} {s['found']:4d} {s['ok']:4d} "
        f"{s['high_null']:4d} {s['med_null']:4d} {s['constant']:4d} {s['avg_null_pct']:>7s}"
    )

ok_factors = df_qual[df_qual["flag"] == "OK"]
flagged = df_qual[df_qual["flag"] != "OK"].sort_values(["family", "fm_name"])

print(f"\n=== 六. OK 因子 ({len(ok_factors)}) ===")
for _, r in ok_factors.iterrows():
    print(
        f"  [{r['family'][:8]:>8s}] {r['fm_name']:40s} → {r['actual']:35s} null={r['avg_null_pct']:5.1f}%"
    )

print(f"\n=== 七. 问题因子 ({len(flagged)}) ===")
for _, r in flagged.iterrows():
    print(
        f"  [{r['family'][:8]:>8s}] {r['fm_name']:40s} null={r['avg_null_pct']:5.1f}% const={r['const_pct']:5.1f}% {r['flag']}"
    )

# ── 保存 ────────────────────────────────────────────────────
out_dir = FACTOR_CACHE_DIR / "temp" / "audit"
out_dir.mkdir(parents=True, exist_ok=True)
csv_path = out_dir / "factor_family_quality.csv"
df_qual.to_csv(csv_path, index=False)


def _native(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


out = {
    "summary": [
        {
            "family": s["family"],
            "fm_total": _native(s["fm_total"]),
            "found": _native(s["found"]),
            "ok": _native(s["ok"]),
            "missing": _native(s["fm_total"] - s["found"]),
            "high_null": _native(s["high_null"]),
            "med_null": _native(s["med_null"]),
            "constant": _native(s["constant"]),
            "avg_null_pct": str(s["avg_null_pct"]),
        }
        for s in summary_rows
    ],
    "ok_factors": ok_factors[
        ["family", "fm_name", "actual", "avg_null_pct", "const_pct"]
    ]
    .astype(str)
    .to_dict("records"),
    "bad_factors": flagged[
        ["family", "fm_name", "actual", "avg_null_pct", "const_pct", "flag"]
    ]
    .astype(str)
    .to_dict("records"),
    "unmatched_from_family_map": not_found[["family", "fm_name"]]
    .astype(str)
    .to_dict("records"),
}
json_path = out_dir / "factor_family_quality.json"
with open(json_path, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"\n结果: {csv_path}")
print(f"JSON: {json_path}")
