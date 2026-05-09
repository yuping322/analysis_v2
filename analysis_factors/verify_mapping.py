#!/usr/bin/env python3
"""验证单日因子映射 — 对比商业源和我方同名因子的值

用法:
    python3 analysis_factors/verify_mapping.py 2024-06-04
"""
import sys

import numpy as np
import pandas as pd
from factor_mapping import ALL_MAPPINGS, FactorMapping


def load_data(date_str: str):
    """加载同日商业源和我方数据"""
    date_file = date_str.replace("-", "")
    year = date_str[:4]

    comm_path = f"data_cache/ml_data/factors/{year}/factors_{date_file}.csv"
    our_path = f"data_cache/factors/{year}/{date_str}/factors.parquet"

    # 自动找最近日期
    import os
    if not os.path.exists(comm_path):
        # 找最近的
        comm_dir = f"data_cache/ml_data/factors/{year}/"
        files = sorted(os.listdir(comm_dir))
        print(f"商业数据源无 {date_str}, 可用日期: {files[0][8:16]}~{files[-1][8:16]}")
        return None, None, None

    comm = pd.read_csv(comm_path)
    comm["symbol"] = comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")

    our = pd.read_parquet(our_path)

    common_stocks = set(comm["symbol"]) & set(our["symbol"])
    print(f"日期: {date_str}")
    print(f"商业源: {comm.shape[0]} 股, {comm.shape[1]} 列")
    print(f"我  方: {our.shape[0]} 股, {our.shape[1]} 列")
    print(f"共同股: {len(common_stocks)}")

    return comm, our, common_stocks


def compare_factor(comm: pd.DataFrame, our: pd.DataFrame,
                   common_stocks: set, mapping: FactorMapping):
    """对比单个因子"""
    if mapping.our_name is None or mapping.match_type != "exact":
        return None

    cc = mapping.comm_name
    oc = mapping.our_name

    if cc not in comm.columns or oc not in our.columns:
        return {"factor": cc, "status": "missing_column"}

    comm_sub = comm[comm["symbol"].isin(common_stocks)][["symbol", cc]].copy()
    comm_sub.columns = ["symbol", "comm_val"]
    our_sub = our[our["symbol"].isin(common_stocks)][["symbol", oc]].copy()
    our_sub.columns = ["symbol", "our_val"]

    merged = comm_sub.merge(our_sub, on="symbol", how="inner")
    valid = merged.dropna()

    if len(valid) < 3:
        return {"factor": cc, "status": "too_few_valid", "n": len(valid)}

    cvals = valid["comm_val"].values.astype(float)
    ovals = valid["our_val"].values.astype(float)

    abs_diff = np.abs(cvals - ovals)
    denom = np.maximum(np.abs(cvals), np.abs(ovals))
    rel_diff = np.where(denom > 1e-10, abs_diff / denom, abs_diff)

    exact = (abs_diff < 1e-8) | (np.isclose(cvals, ovals, rtol=1e-6))
    near = (~exact) & (rel_diff < 0.01)

    return {
        "factor": cc,
        "our_factor": oc,
        "n": len(valid),
        "exact": exact.sum(),
        "near": near.sum(),
        "diff": (~(exact | near)).sum(),
        "exact_pct": exact.sum() / len(valid),
        "mean_ad": abs_diff.mean(),
        "mean_rd": rel_diff.mean(),
        "comm_mean": cvals.mean(),
        "our_mean": ovals.mean(),
    }


def main():
    date_str = sys.argv[1] if len(sys.argv) > 1 else "2024-06-04"
    comm, our, common = load_data(date_str)
    if comm is None:
        return

    results = []
    for m in ALL_MAPPINGS:
        if m.match_type == "exact":
            r = compare_factor(comm, our, common, m)
            if r:
                results.append(r)

    print(f"\n{'='*80}")
    print(f"  因子值对比 ({len(results)} 个直接映射因子)")
    print(f"{'='*80}\n")
    print(f"{'因子':<30s} {'N':>5s} {'精确':>6s} {'相近':>5s} {'差异':>5s} {'精确%':>6s} {'商源均值':>11s} {'我方均值':>11s} {'|diff|':>8s}")
    print("-" * 95)

    sorted_results = sorted(results, key=lambda x: x["exact_pct"], reverse=True)
    for r in sorted_results:
        print(f"{r['factor']:<30s} {r['n']:>5d} {r['exact']:>6d} {r['near']:>5d} {r['diff']:>5d} {r['exact_pct']:>5.1%} {r['comm_mean']:>11.4f} {r['our_mean']:>11.4f} {r['mean_ad']:>8.4f}")

    total = sum(r["n"] for r in results)
    t_exact = sum(r["exact"] for r in results)
    t_near = sum(r["near"] for r in results)
    t_diff = sum(r["diff"] for r in results)

    print(f"\n总计: {total} 数据点, 精确 {t_exact} ({t_exact/total*100:.1f}%), 相近 {t_near} ({t_near/total*100:.1f}%), 差异 {t_diff} ({t_diff/total*100:.1f}%)")

    # 差异因子列表
    bad = [r for r in sorted_results if r["exact_pct"] < 0.5]
    if bad:
        print(f"\n⚠ 差异 >50% 的因子 ({len(bad)}):")
        for r in bad:
            print(f"  {r['factor']:<30s} 精确率={r['exact_pct']:.1%}, 均值差={r['mean_ad']:.4f}, 商源={r['comm_mean']:.4f}, 我方={r['our_mean']:.4f}")


if __name__ == "__main__":
    main()
