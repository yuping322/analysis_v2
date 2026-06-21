"""全量因子评估协调器 — 发现因子、分组、启动并行评估"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.factors import FactorRegistry

N_GROUPS = 10
GROUP_DIR = Path("/tmp/eval_groups")
GROUP_DIR.mkdir(parents=True, exist_ok=True)

# 1. 发现所有因子
FactorRegistry.list_factors()  # triggers full lazy load
all_factors = FactorRegistry.list_factors()
print(f"Total registered factors: {len(all_factors)}")

# 2. 获取因子元信息（类别）
factor_meta = {}
for f in all_factors:
    try:
        meta = FactorRegistry.get_meta(f)
        factor_meta[f] = meta
    except Exception:
        factor_meta[f] = {"category": "unknown", "cross_sectional": False}

# 3. 按类别分组，然后交错分配（确保每个组有各类因子）
from collections import defaultdict

cats = defaultdict(list)
for f in all_factors:
    cat = factor_meta[f].get("category", "unknown")
    cats[cat].append(f)

groups = [[] for _ in range(N_GROUPS)]
# 按类别数量从大到小排序
for cat, factors in sorted(cats.items(), key=lambda x: -len(x[1])):
    for i, f in enumerate(factors):
        groups[i % N_GROUPS].append(f)

# 4. 保存分组
for i, g in enumerate(groups):
    path = GROUP_DIR / f"group_{i}.json"
    with open(path, "w") as f:
        json.dump({"group": i, "factors": g, "n": len(g)}, f, ensure_ascii=False)
    print(f"Group {i}: {len(g)} factors -> {path}")

print(f"\nSaved {N_GROUPS} group files to {GROUP_DIR}")

# 5. 输出各组的类别分布
for i, g in enumerate(groups):
    cat_count = defaultdict(int)
    for f in g:
        cat_count[factor_meta[f].get("category", "unknown")] += 1
    print(f"\nGroup {i} distribution:")
    for cat, cnt in sorted(cat_count.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {cnt}")
