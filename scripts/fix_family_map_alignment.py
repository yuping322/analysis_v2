"""修复 family_map.json：仅重命名 389 因子，不新增自动分类列."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from analysis_v2.core.config import FAMILY_MAP_PATH, FACTOR_CACHE_DIR
from analysis_v2.evaluation.statistics.family_map import (
    FAMILY_MAP as OLD_FAMILY_MAP,
    FAMILY_DECAY_SPEED,
)

SYSTEM_PATH = str(Path(__file__).resolve().parent.parent)
import sys
sys.path.insert(0, SYSTEM_PATH)

FAMILY_ORDER = ["basics", "emotion", "growth", "momentum", "pershare", "quality", "risk", "style", "technical"]
DECAY = FAMILY_DECAY_SPEED

# 1. 扫描 parquet 实际列
factor_dir = FACTOR_CACHE_DIR
dates = sorted([d for d in (factor_dir / "2026").iterdir() if d.is_dir() and d.name[0].isdigit()])
latest_dates = [d for d in dates if len(list(d.glob("factors_*.parquet"))) >= 10] or dates[-60:]

actual_cols: dict[str, set[str]] = {}
for dt in latest_dates[-20:]:
    for f in dt.glob("*.parquet"):
        try:
            schema = pq.read_schema(f)
        except Exception:
            continue
        for c in schema:
            if c.name not in ("symbol", "date"):
                actual_cols.setdefault(c.name, set()).add(f.name)

actual_lower_map = {c.lower().replace("_", ""): c for c in actual_cols}

# 2. 建别名索引（从 FactorRegistry）
aliases_map: dict[str, str] = {}
try:
    from analysis_v2.factors.registry import FactorRegistry
    for meta in FactorRegistry.list_factors():
        canon = meta.get("name", "").lower()
        aliases_map[canon.replace("_", "")] = meta.get("name", "")
        for alias in meta.get("aliases", []):
            aliases_map[alias.lower().replace("_", "")] = meta.get("name", "")
except Exception:
    pass

def resolve(fm_name: str) -> str | None:
    key = fm_name.lower().replace("_", "")
    # 直接匹配
    if key in actual_lower_map:
        return actual_lower_map[key]
    # 通过 alias
    if key in aliases_map:
        c = aliases_map[key].lower().replace("_", "")
        if c in actual_lower_map:
            return actual_lower_map[c]
    # a_ 前缀
    if not key.startswith("a"):
        ak = f"a{key}"
        if ak in actual_lower_map:
            return actual_lower_map[ak]
    # talib_ 前缀
    if not key.startswith("talib"):
        tk = f"talib{key}"
        if tk in actual_lower_map:
            return actual_lower_map[tk]
    if key.startswith("talib"):
        nk = key[5:]
        if nk in actual_lower_map:
            return actual_lower_map[nk]
    # raw_ 前缀
    if not key.startswith("raw"):
        rk = f"raw{key}"
        if rk in actual_lower_map:
            return actual_lower_map[rk]
    return None

# 3. 解析所有旧名
results: list[dict] = []
for fam in FAMILY_ORDER:
    for fm_name in OLD_FAMILY_MAP.get(fam, []):
        actual = resolve(fm_name)
        if actual:
            results.append(dict(family=fam, fm_name=fm_name, actual=actual, status="ok"))
        else:
            # 分类
            kw = fm_name.lower()
            ttm_or_rate = any(kw.endswith(s) for s in ["_ttm", "_yoy", "_qoq", "_annual", "_rate"])
            is_financial = ttm_or_rate and any(
                k in kw for k in ["profit", "revenue", "expense", "asset", "liability",
                                  "debt", "cash", "turnover", "ratio", "growth", "dividend",
                                  "pc_ratio", "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
                                  "earnings", "equity", "roe", "roa", "roic", "peg"]
            )
            not_computed = fm_name.upper() in {
                "ACCA", "DEGM", "DEGM_8Y", "DSRI", "GMI", "LVGI", "MLEV", "SGAI", "SGI", "ROAEBITTTM"
            }
            if not_computed:
                status, note = "not_computed", "质量评分因子，未在 pipeline 中实现"
            elif is_financial:
                status, note = "financial_data", f"财务指标({kw.rsplit('_',1)[-1]})，无日频 parquet"
            elif any(p in kw for p in ["kdj", "macd_histogram", "arron"]):
                status, note = "renamed", "pipeline 中已用其他列名"
            elif any(k in kw for k in ["aroon_", "adx_", "north_"]):
                status, note = "renamed", "pipeline 中已用其他列名"
            else:
                status, note = "not_found", "parquet 中无对应列"

            results.append(dict(family=fam, fm_name=fm_name, actual=None, status=status, note=note))

# 4. 统计
stats = Counter(r["status"] for r in results)
print("=== 解析统计 ===")
for s, n in stats.most_common():
    print(f"  {s:20s} {n:4d}")

for fam in FAMILY_ORDER:
    sub = [r for r in results if r["family"] == fam]
    ok = sum(1 for r in sub if r["status"] == "ok")
    print(f"  {fam:12s}: {len(sub):3d} 总 → {ok:3d} OK")

# 5. 构建新映射（只保留 OK 的）
# 同时追加 parquet 中对应的质量好因子（从旧 family_map 解析成功的外）
new_map: dict[str, list[str]] = {f: [] for f in FAMILY_ORDER}
pending_list: list[dict] = []
migration_log: list[dict] = []

for r in results:
    fam = r["family"]
    if r["status"] == "ok":
        new_map[fam].append(r["actual"])
        if r["actual"].lower().replace("_", "") != r["fm_name"].lower().replace("_", ""):
            migration_log.append({
                "family": fam,
                "old_name": r["fm_name"],
                "new_name": r["actual"],
            })
    else:
        pending_list.append({
            "family": fam,
            "old_name": r["fm_name"],
            "status": r["status"],
            "note": r.get("note", ""),
        })

# 去重
new_map = {fam: list(dict.fromkeys(new_map[fam])) for fam in FAMILY_ORDER}

print(f"\n=== 修正后 family_map ===")
for fam in FAMILY_ORDER:
    print(f"  {fam:12s} {len(new_map[fam]):3d} (原 {len(OLD_FAMILY_MAP.get(fam, [])):3d})")

total = sum(len(v) for v in new_map.values())
print(f"总计: {total} 因子")

# 6. 写出
backup_path = FAMILY_MAP_PATH.with_suffix(".json.bak2")
shutil.copy2(str(FAMILY_MAP_PATH), str(backup_path))

output = {
    "FAMILY_MAP": {fam: sorted(new_map[fam]) for fam in FAMILY_ORDER},
    "FAMILY_DECAY_SPEED": DECAY,
    "_meta": {
        "generated_by": "scripts/fix_family_map_alignment.py",
        "total_factors": total,
        "old_total": 389,
        "resolution_stats": dict(stats),
        "family_counts": {fam: len(new_map[fam]) for fam in FAMILY_ORDER},
    },
    "_pending": [p for p in pending_list],
    "_migration": migration_log,
}

with open(str(FAMILY_MAP_PATH), "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n写入: {FAMILY_MAP_PATH}")

# 7. 报告
print(f"\n=== 命名变更 ({len(migration_log)}) ===")
for m in migration_log:
    print(f"  [{m['family'][:8]:>8s}] {m['old_name']:40s} → {m['new_name']}")

print(f"\n=== 待处理 ({len(pending_list)}) ===")
for p in pending_list:
    print(f"  [{p['family'][:8]:>8s}] {p['old_name']:40s} [{p['status']:15s}] {p['note']}")

print("\nDONE")