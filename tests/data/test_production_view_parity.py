"""P5 验收：`View` 读路径跟独立直读物理 parquet 文件做数值对拍。

不是原计划"一个月历史区间 + checksum 完全一致"那种全量 shadow compare
（数据覆盖不够，见 docs/plans/data_v2_migration_plan_20260803.md P5 "完成度
对照"），而是对当前 `data_cache/market_data/` 里已经有的真实数据（不是
`synthetic_fixture`）做逐字段数值对拍。

P6-B1（2026-08-07）：原本跟旧 `StorageDataSource`（`analysis_v2/data/
storage.py`）做字段级对拍的两个测试
（`test_daily_basic_view_matches_legacy_storage_data_source_field_by_field`/
`test_money_flow_view_matches_legacy_storage_data_source_field_by_field`）已
随 storage.py 物理删除而移除——它们验证的"View 与旧栈读出结果一致"这个
问题，在旧栈不存在之后不再可测。View 自身读路径不引入数值改写这一点，
由下面保留的 `test_view_read_matches_independent_parquet_file_read`（绕开
一切抽象层直接读物理文件对拍）继续覆盖。

这些测试碰真实 `data_cache/`，本地没有对应真实数据时自动 skip（不是
失败）——跟 `test_tushare_live_smoke.py` 的 skip 约定一致，不假装离线也能
验证真实数据路径。
"""

from __future__ import annotations

import numpy as np
import pytest


def test_view_read_matches_independent_parquet_file_read():
    """`View`（经 `StoreManager.read()`）读到的数值，跟绕开一切抽象层、
    直接 `pd.read_parquet()` 读物理文件的结果逐列一致——验证 View 自己的
    读路径（symbol 变体归一化、where 过滤、去重、日期索引）不引入任何
    数值改写。"""
    import glob

    import pandas as pd

    from analysis_v2.data import build_production_view

    view = build_production_view()
    checked_any = False
    for table in ("stock_valuation", "daily_basic", "index_valuation", "money_flow"):
        date_dirs = sorted(glob.glob(f"data_cache/market_data/daily/{table}/date=*"))
        coarse_files = sorted(
            f
            for f in glob.glob(f"data_cache/market_data/daily/{table}/*.parquet")
            if not f.endswith(".tmp")
        )
        samples: list[tuple[str, pd.DataFrame]] = []
        if date_dirs:
            for date_dir in date_dirs[-3:]:
                date = date_dir.rsplit("date=", 1)[-1]
                files = glob.glob(f"{date_dir}/*.parquet")
                if files:
                    samples.append(
                        (date, pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
                    )
        elif coarse_files:
            cf_df = pd.read_parquet(coarse_files[-1])
            if not cf_df.empty and "date" in cf_df.columns:
                cf_df["_d"] = pd.to_datetime(cf_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                for date in sorted(cf_df["_d"].dropna().unique())[-3:]:
                    samples.append(
                        (date, cf_df[cf_df["_d"] == date].drop(columns=["_d"]).reset_index(drop=True))
                    )
        for date, raw in samples:
            if (
                raw.empty
                or raw.get("_source", pd.Series(dtype=str))
                .eq("synthetic_fixture")
                .all()
            ):
                continue
            via_manager = view.manager.read(table, where={"date": date})
            common_cols = [c for c in raw.columns if c in via_manager.columns]
            if not common_cols:
                continue
            sort_col = common_cols[0]
            raw_sorted = raw[common_cols].sort_values(sort_col).reset_index(drop=True)
            mgr_sorted = (
                via_manager[common_cols].sort_values(sort_col).reset_index(drop=True)
            )
            assert len(raw_sorted) == len(mgr_sorted), (
                f"{table}/{date}: 原始文件 {len(raw_sorted)} 行，"
                f"manager.read() {len(mgr_sorted)} 行"
            )
            for col in common_cols:
                if raw_sorted[col].dtype.kind in "fc":
                    diff = np.abs(
                        np.nan_to_num(
                            raw_sorted[col].to_numpy() - mgr_sorted[col].to_numpy(),
                            nan=0.0,
                        )
                    )
                    assert diff.max() < 1e-9, f"{table}/{date}.{col}: 数值不一致"
            checked_any = True

    if not checked_any:
        pytest.skip("data_cache/market_data 里没有可用的真实数据分区")
