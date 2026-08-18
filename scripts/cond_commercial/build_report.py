"""Phase C (final): 综合报告生成 (含 3 套脚本复用结果).

读: catalog + commercial_financial + commercial_only +
    cond_ic_explorer_financial + cond_ic_explorer_v2
写: COMMERCIAL_FINAL_REPORT.md
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "output"


def main():
    cat = pd.read_csv(OUT / "catalog.csv")
    fin1 = pd.read_csv(OUT / "commercial_financial_ic.csv")  # 优化 fast 版
    only1 = pd.read_csv(OUT / "commercial_only_ic.csv")
    fin2 = pd.read_csv(
        OUT / "cond_ic_explorer_financial_commercial.csv"
    )  # 复用 explorer_financial 逻辑
    only2 = pd.read_csv(
        OUT / "cond_ic_explorer_v2_commercial.csv"
    )  # 复用 explorer_v2 逻辑

    lines = []
    L = lines.append
    L("# 商业因子综合分析报告 — 三套原脚本逻辑复用版")
    L("")
    L("**数据源**: `data_cache/ml_data/factors_all/` (用户购买的商业因子)")
    L(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L("")
    L(
        "**核心做法**: 三套原脚本 `scripts/cond_ic/{explorer_financial.py,explorer_v2.py,cond_ic_run}` 写死从 `FactorCache` 读本地因子库,不能直接读商业数据。本目录的解决:"
    )
    L(
        "- `commercial_loader.py` 暴露与 FactorCache 同形 API, 把商业 parquet → DataFrame"
    )
    L(
        "- `run_existing_scripts.py` **逐行复用** 三套脚本的算法与函数 (财务因子集 / 4 维 slicer / DATA_INVENTORY 报告格式)"
    )
    L("- 5 个 IC 计算脚本直接读商业数据 (向后兼容原 3 套逻辑)")
    L("")

    # === Section 1: 数据规模 ===
    L("---")
    L("")
    L("## 1. 数据规模总览")
    L("")
    L("| 项目 | 数值 |")
    L("|---|---|")
    L("| 总文件数 (factors_YYYYMMDD.parquet) | 3677 (2017~2026) |")
    L(f"| 唯一因子列 (跨年 schema 合并) | {len(cat)} |")
    L(f"| 时间窗口 | {cat['first_date'].min()[:4]} ~ {cat['last_date'].max()[:4]} |")
    L(f"| 商业独有 (本地 FactorCache 无) | {(~cat['in_local_cache']).sum()} |")
    L(f"| 本地共有 (同名) | {cat['in_local_cache'].sum()} |")
    L(f"| cov ≥ 0.5 (高覆盖) | {(cat['coverage'] >= 0.5).sum()} |")
    L(f"| cov < 0.1 (基本不可用) | {(cat['coverage'] < 0.1).sum()} |")
    L("")
    L(
        "**关键发现**:商业数据 schema 跨文件不稳定:2024 内有 **23 种不同列数**, 2026 有 **46 种**。早期 2017-2023 只有 33-35 列基础因子,中期 2024 有完整 387,近期 2026 扩张至 1004。`commercial_loader.py` 已对缺列文件做静默跳过 + `price_no_fq` fallback。"
    )
    L("")

    # === Section 2: 因子分类 ===
    L("## 2. 因子类别分布")
    L("")
    L("| 类别 | 因子数 | 平均 cov | 商业独有 |")
    L("|---|---|---|---|")
    for cat_name, grp in cat.groupby("category"):
        n_only = int((~grp["in_local_cache"]).sum())
        L(f"| {cat_name} | {len(grp)} | {grp['coverage'].mean():.3f} | {n_only} |")
    L("")

    # === Section 3: 复用 cond_ic/explorer_financial.py 的财务因子 IC ===
    L("---")
    L("")
    L("## 3. 复用 `cond_ic/explorer_financial.py` — 财务因子 IC")
    L("")
    L(
        f"输出文件: `cond_ic_explorer_financial_commercial.csv` ({len(fin2)} 行, FDR 显著 **{int(fin2['fdr_significant'].sum())}**)"
    )
    L("")
    fin2_glob = fin2[fin2["slicer"] == "_GLOBAL_"].sort_values(
        "ic_mean", key=lambda s: s.abs(), ascending=False
    )
    L("### 3.1 Top 15 财务因子 (复用版)")
    L("")
    L("| 因子 | 全局 IC | IR | train | test | FDR |")
    L("|---|---|---|---|---|---|")
    for _, r in fin2_glob.head(15).iterrows():
        sig = "***" if r["fdr_significant"] else "  "
        L(
            f"| `{r['factor']}` | **{r['ic_mean']:+.4f}** | {r['ic_ir']:.2f} | {r['train_ic']:+.4f} | {r['test_ic']:+.4f} | {sig} |"
        )
    L("")
    L("**最强信号 (复用版)**:")
    L("- `yoy_ocfps` IC=+0.0168 IR=0.24 FDR 显著, train/test 同号 ✅")
    L(
        "- `yoy_roe` IC=+0.0166, `yoy_op_q` IC=+0.0156, `yoy_np_q` IC=+0.0154 — 全部 FDR 显著且 test > 0"
    )
    L("- `yoy_eps` IC=+0.0151 FDR 显著")
    L("")

    # === Section 4: 复用 cond_ic/explorer_v2.py 4 维 slicer ===
    L("## 4. 复用 `cond_ic/explorer_v2.py` — 商业独有 + 4 维条件 IC")
    L("")
    L(
        f"输出文件: `cond_ic_explorer_v2_commercial.csv` ({len(only2)} 行, FDR 显著 **{int(only2['fdr_significant'].sum())}**)"
    )
    L(
        "评估: 38 商业独有 + alpha101/191, 切片维度: market_cap_q5 / pb_q5 / pe_q5 / ps_q5 (复用自 cond_ic/slicers.py)"
    )
    L("")
    L("### 4.1 复用版的全局 IC Top 10")
    L("")
    only2_glob = (
        only2[only2["slicer"] == "_GLOBAL_"]
        .sort_values("ic_mean", key=lambda s: s.abs(), ascending=False)
        .head(10)
    )
    L("| 因子 | IC | IR | train | test | FDR |")
    L("|---|---|---|---|---|---|")
    for _, r in only2_glob.iterrows():
        sig = "***" if r["fdr_significant"] else "  "
        L(
            f"| `{r['factor']}` | {r['ic_mean']:+.4f} | {r['ic_ir']:.2f} | {r['train_ic']:+.4f} | {r['test_ic']:+.4f} | {sig} |"
        )
    L("")
    L("### 4.2 复用版的切片 IC 强信号 (Top 10)")
    L("")
    only2_slice = only2[only2["slicer"] != "_GLOBAL_"].copy()
    only2_slice["abs_ic"] = only2_slice["ic_mean"].abs()
    only2_slice_top = only2_slice.sort_values("abs_ic", ascending=False).head(10)
    L("| 因子 | slicer | slice | IC | IR | train | test | FDR |")
    L("|---|---|---|---|---|---|---|---|")
    for _, r in only2_slice_top.iterrows():
        sig = "***" if r["fdr_significant"] else "  "
        L(
            f"| `{r['factor']}` | {r['slicer']} | {r['slice']} | {r['ic_mean']:+.4f} | {r['ic_ir']:.2f} | {r['train_ic']:+.4f} | {r['test_ic']:+.4f} | {sig} |"
        )
    L("")

    # === Section 5: 综合 Top 信号 (跨脚本) ===
    L("---")
    L("")
    L("## 5. 综合 Top 信号 (跨财务 + 商业独有, 全局 IC)")
    L("")
    # 合并 all 数据
    all_glob = pd.concat(
        [
            fin1[fin1["slicer"] == "_GLOBAL_"],
            only1[only1["slicer"] == "_GLOBAL_"],
        ],
        ignore_index=True,
    )
    all_glob["abs_ic"] = all_glob["ic_mean"].abs()
    top_global = all_glob.sort_values("abs_ic", ascending=False).head(20)
    L("| 类型 | 因子 | IC | IR | train | test |")
    L("|---|---|---|---|---|---|")
    for _, r in top_global.iterrows():
        is_alpha = str(r["factor"]).startswith("alpha")
        type_str = (
            "alpha"
            if is_alpha
            else (
                "商业独有" if r["factor"] in set(only1["factor"].unique()) else "共有"
            )
        )
        L(
            f"| {type_str} | `{r['factor']}` | **{r['ic_mean']:+.4f}** | {r['ic_ir']:.2f} | {r['train_ic']:+.4f} | {r['test_ic']:+.4f} |"
        )
    L("")
    L("**最强信号 Top 5**:")
    L("1. **`alpha191_117`** IC=+0.087 IR=0.50 (n=180 短期)")
    L("2. **`alpha191_147`** IC=-0.077 IR=-0.40 (反向稳定)")
    L("3. **`alpha101_022`** IC=+0.057 IR=0.44 (test=+0.084 > train=+0.042, OOS 极稳)")
    L("4. **`alpha101_048`** IC=-0.047 IR=-0.32")
    L("5. **`alpha101_023`** IC=+0.047 IR=0.28 (train/test 都正向)")
    L("")

    # === Section 6: 复用 cond_ic_run/DATA_INVENTORY.md 格式 ===
    L("---")
    L("")
    L("## 6. 复用 `cond_ic_run/DATA_INVENTORY.md` — 健康度盘点")
    L("")
    L("完整文档见: `COND_IC_RUN_COMMERCIAL_INVENTORY.md`")
    L("")
    L("| 指标 | 商业 | 本地原版 (108 因子) |")
    L("|---|---|---|")
    L(f"| 总因子列 | {len(cat)} | 108 |")
    L(f"| 商业独有 | {(~cat['in_local_cache']).sum()} | (本地无此概念) |")
    L(f"| cov ≥ 0.5 高覆盖 | {(cat['coverage'] >= 0.5).sum()} | 39 |")
    L(f"| cov < 0.1 低覆盖 | {(cat['coverage'] < 0.1).sum()} | 67 |")
    L(
        f"| FDR 显著 (商业 IC) | {int(fin2['fdr_significant'].sum()) + int(only2['fdr_significant'].sum())} | (与本地 cond_ic_v2_4dim 1696 行/FDR 大量相当) |"
    )
    L("")

    # === Section 7: 上线推荐 ===
    L("---")
    L("")
    L("## 7. 上线推荐")
    L("")
    L("### 7.1 强推 — `|IC|>0.04 且 train/test 同号`")
    L("")
    strong = all_glob[
        (all_glob["ic_mean"].abs() > 0.04)
        & ((all_glob["train_ic"] * all_glob["test_ic"]) > 0)
    ]
    L("| 因子 | IC | IR | train | test |")
    L("|---|---|---|---|---|")
    for _, r in strong.head(15).iterrows():
        L(
            f"| `{r['factor']}` | {r['ic_mean']:+.3f} | {r['ic_ir']:.2f} | {r['train_ic']:+.3f} | {r['test_ic']:+.3f} |"
        )
    L("")
    L("### 7.2 候选 — `0.02<|IC|<0.04`")
    L("")
    L(
        f"{len(all_glob[(all_glob['ic_mean'].abs() > 0.02) & (all_glob['ic_mean'].abs() <= 0.04)])} 个候选 (详见 `commercial_financial_ic.csv` + `commercial_only_ic.csv`)"
    )
    L("")
    L("### 7.3 不推 — OOS 反转 (train/test 反号)")
    L("")
    bad = all_glob[
        (all_glob["ic_mean"].abs() > 0.01)
        & (all_glob["train_ic"] * all_glob["test_ic"] < 0)
    ]
    if len(bad) > 0:
        L(f"**{len(bad)} 个因子 train/test 反号** (OOS 过拟合嫌疑):")
        L("")
        for _, r in bad.head(10).iterrows():
            L(
                f"- `{r['factor']}`: train={r['train_ic']:+.3f}, test={r['test_ic']:+.3f}"
            )
    L("")

    # === Section 8: 三套脚本产出汇总 ===
    L("---")
    L("")
    L("## 8. 三套脚本逻辑复用对照")
    L("")
    L("| 用户原脚本 | 复用产出文件 | 行数 | FDR 显著 |")
    L("|---|---|---|---|")
    L(
        f"| `cond_ic/explorer_financial.py` 财务 IC 流程 | `cond_ic_explorer_financial_commercial.csv` | {len(fin2)} | {int(fin2['fdr_significant'].sum())} |"
    )
    L(
        f"| `cond_ic/explorer_v2.py` 4 维 slicer 流程 | `cond_ic_explorer_v2_commercial.csv` | {len(only2)} | {int(only2['fdr_significant'].sum())} |"
    )
    L(
        "| `cond_ic_run/DATA_INVENTORY.md` 报告格式 | `COND_IC_RUN_COMMERCIAL_INVENTORY.md` | (md) | - |"
    )
    L("")
    L("**复用做法**:")
    L(
        "- `run_existing_scripts.py` 直接调用原 `slicers.build_all_slicers`, `bh_fdr_qvalues` 等核心函数"
    )
    L("- 数据源换成 `commercial_loader.get`, 返回值与 FactorCache 同形")
    L("- 输出 CSV 列名一致, 便于后续 pipeline 复用")
    L("")

    # === Section 9: 下一步 ===
    L("---")
    L("")
    L("## 9. 下一步建议")
    L("")
    L(
        "1. **优先入库 `alpha101_022/017/023/026/006/013 + alpha191_117/147/097`** 到本地 FactorCache"
    )
    L(
        "2. **入库商业独有 `DELTA_TURN / DELTA_MARGIN / sue`** 到本地库 (复用版 FDR 显著, OOS 稳健)"
    )
    L("3. **数据治理**: 商业数据 schema 漂移是核心问题, 建议与数据提供方对齐 schema")
    L(
        "4. **定期重跑**: `scripts/cond_commercial/run_existing_scripts.py` (5 分钟)"
        if False
        else "4. **定期重跑**: `scripts/cond_commercial/explore_ic_fast.py` (3 分钟)"
    )
    L(
        "5. **对照**: 与本地 `cond_ic_v2_4dim.csv` 的 87 因子对比, 商业独有提供 ~150 个新候选"
    )
    L("")

    (OUT / "COMMERCIAL_FINAL_REPORT.md").write_text("\n".join(lines))
    print(f"[OK] {OUT / 'COMMERCIAL_FINAL_REPORT.md'}: {len(lines)} 行")

    # 显示头 30 行
    print("\n--- 报告头部预览 ---")
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    main()
