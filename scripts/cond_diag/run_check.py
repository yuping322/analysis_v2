"""cond_diag: 全量因子数据诊断 + 短期运行测试

Step 1: 数据盘点
  - 列出全部 1281 因子与类别
  - 按类别统计数据覆盖率
  - 识别全NaN/低覆盖因子

Step 2: 短期运行测试
  - 从各大类别抽样 1-2 因子
  - 运行条件 IC 扫描，检查能否通过
  - 记录成功/失败原因
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 220)

from slicers import build_all_slicers

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"

results = {}
t_start = time.time()

# =========================================================================
# Step 1: 全量因子类别覆盖率盘点
# =========================================================================
print("=" * 80)
print("STEP 1: 全量因子数据盘点")
print("=" * 80)

all_available = set(cache.list_available(start, end))
print(f"总可用因子数: {len(all_available)}")
results["total_available"] = len(all_available)

# 按类别分组并采样检查覆盖率
factor_cats = {}
for f in sorted(all_available):
    # 提取前缀类别
    parts = f.split("_")
    if len(parts) >= 3 and parts[0] in (
        "yoy",
        "prod",
        "defense",
        "gs",
        "dt",
        "corr",
        "talib",
    ):
        cat = "_".join(parts[:2])
    elif len(parts) >= 2 and parts[0] in (
        "emac",
        "mac",
        "boll",
        "cci",
        "aroon",
        "atr",
        "cr",
        "bb",
        "mom",
    ):
        cat = parts[0]
    elif len(parts) >= 2:
        cat = "_".join(parts[:2])
    else:
        cat = parts[0]
    factor_cats.setdefault(cat, set()).add(f)

print(f"\n因子类别分布 ({len(factor_cats)} 类):")
cat_counts = []
for cat, flist in sorted(factor_cats.items(), key=lambda x: -len(x[1])):
    cat_counts.append((cat, len(flist)))
    print(f"  {cat:<30s}: {len(flist):>4d}")
results["category_count"] = dict(cat_counts)

# 采样测试：各大类取 1-2 因子检查数据覆盖率
print("\n\n分类数据覆盖率抽样:")
sample_coverage = {}
# 选取各大类的前 2 个因子
sampled_factors = []
for cat, flist in sorted(factor_cats.items(), key=lambda x: -len(x[1])):
    for f in sorted(flist)[:2]:
        sampled_factors.append(f)

sampled_factors = sorted(set(sampled_factors))

for f in sampled_factors:
    try:
        panel = cache.get(f, start, end)
        if panel is None:
            print(f"  [NONE] {f:<35s}: None")
            sample_coverage[f] = "NONE"
            continue
        if isinstance(panel, dict):
            key = list(panel.keys())[0]
            df = panel[key]
        else:
            df = panel
        if isinstance(df, pd.DataFrame) and not df.empty:
            if df.index.nlevels == 2:
                try:
                    df = df.unstack()
                except:
                    pass
            total = df.size
            nonna = df.notna().sum().sum()
            ratio = nonna / max(total, 1)
            shape_str = f"{df.shape[0]}×{df.shape[1]}"
            print(f"  [{ratio * 100:5.1f}%] {f:<35s}: {shape_str}")
            sample_coverage[f] = ratio
        else:
            print(f"  [EMPTY] {f:<35s}: empty")
            sample_coverage[f] = "EMPTY"
    except Exception as e:
        print(f"  [ERR]   {f:<35s}: {type(e).__name__}: {str(e)[:60]}")
        sample_coverage[f] = f"ERR:{str(e)[:40]}"

results["sample_coverage"] = sample_coverage

# 识别 1281 中哪些跑过了 v1/v2
v1_factors = set(
    pd.read_csv(ROOT / "scripts/cond_ic/output/robust_score_v1.csv")["factor"]
)
v2_factors = set(
    pd.read_csv(ROOT / "scripts/cond_ic/output/robust_score_v2_full.csv")["factor"]
)
not_run = all_available - v1_factors - v2_factors
print(f"\n\n已跑 (v1): {len(v1_factors)}  已跑 (v2): {len(v2_factors)}")
print(f"从未测试: {len(not_run)}/{len(all_available)}")
results["v1_count"] = len(v1_factors)
results["v2_count"] = len(v2_factors)
results["never_tested"] = len(not_run)

# 列出未测试的主要类别
untested_cats = {}
for f in sorted(not_run):
    parts = f.split("_")
    cat = parts[0] if len(parts) >= 1 else f
    if len(parts) >= 3 and parts[0] in (
        "yoy",
        "prod",
        "defense",
        "gs",
        "dt",
        "corr",
        "talib",
    ):
        cat = "_".join(parts[:2])
    elif len(parts) >= 2 and parts[0] in ("emac", "mac", "boll", "cci", "aroon", "atr"):
        cat = parts[0]
    untested_cats.setdefault(cat, []).append(f)

print("\n未测试因子类别分布:")
for cat, flist in sorted(untested_cats.items(), key=lambda x: -len(x[1]))[:20]:
    sample = flist[:3]
    print(f"  {cat:<30s}: {len(flist):>4d}  例: {sample}")
results["untested_categories"] = {
    cat: len(flist)
    for cat, flist in sorted(untested_cats.items(), key=lambda x: -len(x[1]))[:30]
}

# =========================================================================
# Step 2: 全量因子可用性分析
# =========================================================================
print("\n\n" + "=" * 80)
print("STEP 2: 因子类别数据质量全景")
print("=" * 80)

# 用 factor_availability API
try:
    avail_report = cache.list_available(end=end)
    # 计算按前缀的覆盖率
    prefix_stats = {}
    for f in avail_report:
        prefix = f.split("_")[0] if "_" in f else f
        prefix_stats.setdefault(prefix, {"total": 0, "available": 0})
        prefix_stats[prefix]["total"] += 1
        prefix_stats[prefix]["available"] += 1
    for prefix, stats in sorted(prefix_stats.items(), key=lambda x: -x[1]["total"])[
        :30
    ]:
        print(f"  {prefix:<20s}: {stats['total']:>4d} factors available")
except Exception as e:
    print(f"[ERR] factor_availability: {e}")

# =========================================================================
# Step 3: 短期运行测试 — 从 6 大类别抽样
# =========================================================================
print("\n\n" + "=" * 80)
print("STEP 3: 短期条件IC运行测试")
print("=" * 80)

# 选择不同类别的代表性因子，覆盖已跑/未跑
test_factors = [
    # v1 已跑 (验证可复现)
    "cr_20",
    "bear_power",
    "dt_strength",
    "boll_pct_b",
    # v2 已跑 (但不在 v1)
    "volume_1m",
    "bsp",
    "cci_88",
    "adosc",
    # 未测试 — 基础量价
    "price_1w",
    "price_3m",
    "close_location_value",
    "vosc",
    # 未测试 — 财务类 (如果有数据)
    "pb_ratio",
    "market_cap",
    "pe_ratio",
    # 未测试 — 其他类别
    "cross_asset_momentum",
    "cycle_phase",
    # v2 的 prod/defense 系列
    "prod_close_std",
    "prod_amt_std",
]

# 过滤至实际可用
test_factors = [f for f in test_factors if f in all_available]
print(f"测试因子 ({len(test_factors)}): {test_factors}")

# 构建切片器
slicers = build_all_slicers(start, end)
slicer_names = [n for n, s in slicers.items() if s is not None]
print(f"切片器 ({len(slicer_names)}): {slicer_names[:8]}...")

# 加载行情 close 用于收益率
ohlcv = cache.load_market_panel(start, end)
close = ohlcv.get("close", pd.DataFrame())
returns = close.pct_change().shift(-1) if not close.empty else pd.DataFrame()

# 预计算切片掩码
slicer_masks = {}
for sname, slicer in slicers.items():
    if slicer is None:
        continue
    from slicers import CategoricalSlicer

    if isinstance(slicer, CategoricalSlicer):
        masks = slicer.slice_panel(reference_panel=close)
        slicer_masks[sname] = masks
        print(f"  {sname}: {len(masks)} slices")
    else:
        masks = slicer.slice_panel()
        slicer_masks[sname] = masks

# 对每个因子做 IC 扫描
perf_records = []
for f in test_factors:
    t0 = time.time()
    try:
        # 获取全局 IC
        panel = cache.get(f, start, end)
        if panel is None:
            print(f"  {f:<35s}: [FAIL] None")
            perf_records.append(
                {"factor": f, "status": "NONE", "time": time.time() - t0}
            )
            continue
        if isinstance(panel, dict):
            k = list(panel.keys())[0]
            panel = panel[k]
        if isinstance(panel, pd.DataFrame) and panel.index.nlevels == 2:
            panel = panel.unstack()
        if panel.empty:
            print(f"  {f:<35s}: [FAIL] empty")
            perf_records.append(
                {"factor": f, "status": "EMPTY", "time": time.time() - t0}
            )
            continue

        # 全局 IC
        from explorer import compute_ic_series_on_mask, summarize_ic

        ic_arr, nd = compute_ic_series_on_mask(panel, returns, None)
        summary = summarize_ic(ic_arr)

        print(
            f"  {f:<35s}: IC={summary['mean']:.4f} IR={summary['ir']:.2f} n={summary['n']} [{time.time() - t0:.1f}s]"
        )
        perf_records.append(
            {
                "factor": f,
                "status": "OK",
                "time": time.time() - t0,
                "ic": summary["mean"],
                "ir": summary["ir"],
                "n_dates": summary["n"],
            }
        )
    except Exception as e:
        print(
            f"  {f:<35s}: [ERR] {type(e).__name__}: {str(e)[:60]} [{time.time() - t0:.1f}s]"
        )
        perf_records.append(
            {"factor": f, "status": f"ERR:{type(e).__name__}", "time": time.time() - t0}
        )

results["short_run"] = perf_records
elapsed = time.time() - t_start
print(f"\n总耗时: {elapsed:.0f}s")

# =========================================================================
# 输出报告
# =========================================================================
out_dir = ROOT / "scripts/cond_diag" / "output"
out_dir.mkdir(exist_ok=True)

report = []
report.append("# 因子条件 IC 诊断报告\n")
report.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M')}")
report.append(f"**数据窗口**: {start} ~ {end}")
report.append(f"**总可用因子**: {len(all_available)}")
report.append(
    f"**已跑(v1)**: {len(v1_factors)}  **已跑(v2)**: {len(v2_factors)}  **从未测试**: {len(not_run)}\n"
)

report.append("## 因子类别分布\n")
report.append("| 类别 | 数量 |")
report.append("|---|---|")
for cat, cnt in cat_counts[:30]:
    report.append(f"| {cat} | {cnt} |")

report.append("\n## 短期测试结果\n")
report.append("| 因子 | 状态 | IC | IR | 天数 | 耗时(s) |")
report.append("|---|---|---|---|---|---|")
for r in perf_records:
    status = r["status"]
    ic = f"{r.get('ic', 'N/A'):.4f}" if "ic" in r else "N/A"
    ir = f"{r.get('ir', 'N/A'):.2f}" if "ir" in r else "N/A"
    nd = str(r.get("n_dates", "N/A"))
    t = f"{r['time']:.1f}"
    report.append(f"| {r['factor']} | {status} | {ic} | {ir} | {nd} | {t} |")

report.append("\n## 未测试因子概览\n")
report.append("| 类别 | 数量 | 示例 |")
report.append("|---|---|---|")
for cat, flist in sorted(untested_cats.items(), key=lambda x: -len(x[1]))[:20]:
    report.append(f"| {cat} | {len(flist)} | {', '.join(flist[:3])} |")

Path(out_dir / "diagnosis_report.md").write_text("\n".join(report))

# 保存详细数据
pd.DataFrame(perf_records).to_csv(out_dir / "short_run_results.csv", index=False)

print(f"\n报告已保存: {out_dir / 'diagnosis_report.md'}")
print(f"详细数据: {out_dir / 'short_run_results.csv'}")
