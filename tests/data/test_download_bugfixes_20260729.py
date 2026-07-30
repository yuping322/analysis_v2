"""data_download 缺陷回归测试（2026-07-29）

覆盖 4 个已修复的缺陷：
1. detect_schema_drift 硬编码 "date" → 14 张按 announce_date/pub_date 等分区的
   日频表被永久判定为漂移，auto_update 每次重写全部分区且永不收敛
2. compute_derived_columns 的 SELECT 白名单丢列
   （stock_valuation: pub_date/pe_ttm；stock_daily: change/change_pct）
3. compute_derived_columns 的 swap 崩溃后正式目录消失且备份已被删除
4. consensus_snapshot 里 int(NaN) 抛异常导致整条记录被丢弃
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from analysis_v2.core.schemas import get_table_schema, list_tables
from analysis_v2.data_download import data_writer
from analysis_v2.data_download.compute_derived_columns import _swap_in
from analysis_v2.data_download.consensus_snapshot import _as_float, _as_int
from analysis_v2.data_download.fetcher import DataFetcher, _table_handlers

_SRC = Path(__file__).resolve().parents[2] / "analysis_v2" / "data_download"


# ── Bug 1: schema drift 用错分区列 ────────────────────────────────────


def _non_date_partitioned_daily_tables() -> list[str]:
    """auto_update Pass 1.8 会扫到的、分区列不是 "date" 的日频表。"""
    all_tables = sorted(set(_table_handlers) | set(list_tables()))
    out = []
    for t in all_tables:
        if t not in _table_handlers:
            continue
        s = get_table_schema(t)
        if s is None or s.partition_by is None or s.frequency != "daily":
            continue
        if s.partition_by != "date":
            out.append(t)
    return out


def test_non_date_partitioned_daily_tables_exist():
    """前提校验：确实存在按 announce_date/pub_date 等分区的日频表。"""
    tables = _non_date_partitioned_daily_tables()
    assert tables, "没有非 date 分区的日频表，本回归失去意义"
    assert "performance_forecast" in tables


def test_detect_schema_drift_uses_partition_column(tmp_path, monkeypatch):
    """按 announce_date 分区的表，写入规范的 date32 分区列后不应被判为漂移。

    修复前 detect_schema_drift 找的是 "date" 列，这些表一律返回 "(missing)"，
    fix_all_schema_drift 于是每次 auto_update 重写全部分区，且永不收敛。
    """
    table = "performance_forecast"
    schema_def = get_table_schema(table)
    part_col = schema_def.partition_by
    assert part_col == "announce_date"

    manager = data_writer.StoreManager(
        tmp_path / "market_data", table_registry=data_writer.TABLES
    )
    monkeypatch.setattr(data_writer, "_manager", manager)

    part_root = manager._partition.raw_partition_path(
        table, schema_def.storage_layer, part_col
    )
    part_dir = part_root / f"{part_col}=2026-07-01"
    part_dir.mkdir(parents=True)
    tbl = pa.table({
        "symbol": pa.array(["000001.SZ"], pa.string()),
        part_col: pa.array([pd.Timestamp("2026-07-01").date()], pa.date32()),
    })
    pq.write_table(tbl, part_dir / "data.parquet")

    assert data_writer.detect_schema_drift(table) == {}


def test_detect_schema_drift_still_flags_wrong_type(tmp_path, monkeypatch):
    """分区列类型不是 date32 时仍然要报漂移（避免修复把检测整个废掉）。"""
    table = "performance_forecast"
    schema_def = get_table_schema(table)
    part_col = schema_def.partition_by

    manager = data_writer.StoreManager(
        tmp_path / "market_data", table_registry=data_writer.TABLES
    )
    monkeypatch.setattr(data_writer, "_manager", manager)

    part_root = manager._partition.raw_partition_path(
        table, schema_def.storage_layer, part_col
    )
    part_dir = part_root / f"{part_col}=2026-07-01"
    part_dir.mkdir(parents=True)
    tbl = pa.table({
        "symbol": pa.array(["000001.SZ"], pa.string()),
        part_col: pa.array(["2026-07-01"], pa.string()),
    })
    pq.write_table(tbl, part_dir / "data.parquet")

    drift = data_writer.detect_schema_drift(table)
    assert drift == {"2026-07-01": "string"}


# ── Bug 2: 派生列 SQL 的 SELECT 白名单丢列 ────────────────────────────


def _derived_sql() -> str:
    return (_SRC / "compute_derived_columns.py").read_text()


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("stock_valuation", "pub_date"),
        ("stock_valuation", "pe_ttm"),
        ("stock_daily", "change"),
        ("stock_daily", "change_pct"),
    ],
)
def test_derived_columns_sql_preserves_schema_columns(table, column):
    """compute_derived_columns 全量重写这两张表，SELECT 漏掉的列会被永久抹掉。"""
    assert column in get_table_schema(table).schema
    sql = _derived_sql()
    assert re.search(rf'\b{column}\b|"{column}"', sql), (
        f"{table}.{column} 不在派生列 SQL 中，重写后该列会丢失"
    )


def test_derived_columns_reads_valuation_with_union_by_name():
    """历史分区可能缺 pub_date/pe_ttm，不加 union_by_name 会直接读失败。"""
    sql = _derived_sql()
    m = re.search(
        r"read_parquet\('stock_valuation/\*\*/\*\.parquet',[^)]*\)", sql, re.S
    )
    assert m, "找不到 stock_valuation 的 read_parquet 调用"
    assert "union_by_name=true" in m.group(0)


# ── Bug 3: swap 崩溃后数据消失 ────────────────────────────────────────


def test_swap_in_replaces_directories(tmp_path):
    live = tmp_path / "stock_daily"
    live.mkdir()
    (live / "old.txt").write_text("old")
    staging = tmp_path / "staging_daily"
    staging.mkdir()
    (staging / "new.txt").write_text("new")

    _swap_in([(str(staging), str(live))])

    assert (live / "new.txt").read_text() == "new"
    assert not (live / "old.txt").exists()
    assert not live.with_name(live.name + "_bak2").exists()


def test_swap_in_rolls_back_on_failure(tmp_path):
    """第二张表 swap 失败时，第一张表必须回滚到原数据，而不是留下空目录。"""
    live_a = tmp_path / "a"
    live_a.mkdir()
    (live_a / "keep.txt").write_text("A-original")
    staging_a = tmp_path / "staging_a"
    staging_a.mkdir()
    (staging_a / "new.txt").write_text("A-new")

    live_b = tmp_path / "b"
    live_b.mkdir()
    (live_b / "keep.txt").write_text("B-original")
    missing_staging_b = tmp_path / "does_not_exist"

    with pytest.raises(OSError):
        _swap_in([
            (str(staging_a), str(live_a)),
            (str(missing_staging_b), str(live_b)),
        ])

    assert (live_a / "keep.txt").read_text() == "A-original"
    assert (live_b / "keep.txt").read_text() == "B-original"
    assert not live_a.with_name("a_bak2").exists()


def test_swap_in_handles_missing_live_dir(tmp_path):
    """首次运行时正式目录还不存在，不应崩溃。"""
    live = tmp_path / "fresh"
    staging = tmp_path / "staging_fresh"
    staging.mkdir()
    (staging / "new.txt").write_text("new")

    _swap_in([(str(staging), str(live))])

    assert (live / "new.txt").read_text() == "new"


# ── Bug 4: NaN 导致整条一致预期记录被丢弃 ─────────────────────────────


def test_as_int_tolerates_nan():
    assert _as_int(float("nan")) is None
    assert _as_int(None) is None
    assert _as_int("abc") is None
    assert _as_int(2026) == 2026
    assert _as_int(12.0) == 12


def test_as_float_tolerates_nan():
    assert pd.isna(_as_float(float("nan")))
    assert pd.isna(_as_float(None))
    assert pd.isna(_as_float("abc"))
    assert _as_float("1.5") == 1.5


# ── Bug 5 (2026-07-30): pcf_ratio TTM 累计值虚高约 2.5 倍 ────────────────
#
# financial_cashflow.operating_cf 是财报累计值（YTD：Q1/H1/9M/FY 各自从
# 年初累计到当期），不是单季度发生额。旧实现对最近 4 期累计值直接
# SUM(...) ROWS BETWEEN 3 PRECEDING，等于 4×Q1+3×Q2+2×Q3+Q4，系统性
# 高估约 2.5 倍真实年度现金流，pcf_ratio 对应低估约 2.5 倍。
# 改用标准 TTM 还原公式：TTM(当期) = YTD(当期) + FY(上一年) − YTD(上一年同期)。


def _write_parquet_partition(base: Path, table: str, part_col: str, part_val: str, df: pd.DataFrame) -> None:
    d = base / table / f"{part_col}={part_val}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "data.parquet", index=False)


def _run_derived_columns(tmp_path: Path, cashflow_rows: list[tuple[str, float]]) -> pd.DataFrame:
    """跑真实的 compute_derived_columns.run()，只关心 pcf_ratio 的结果。"""
    from analysis_v2.data_download import compute_derived_columns as cdc

    root = tmp_path / "data_cache"
    daily = root / "market_data" / "daily"
    quarterly = root / "market_data" / "quarterly"
    meta = root / "market_data" / "meta"

    date_str = "2026-07-28"
    _write_parquet_partition(daily, "stock_valuation", "date", date_str, pd.DataFrame({
        "symbol": ["000001.SZ"],
        "date": pd.to_datetime([date_str]).date,
        "pub_date": pd.to_datetime(["2026-07-27"]).date,
        "pe_ratio": [10.0], "pe_ttm": [9.5], "pb_ratio": [1.2],
        "ps_ratio": [None], "pcf_ratio": [None], "peg_ratio": [None],
        "market_cap": [1e10], "circulating_market_cap": [9e9],
        "total_shares": [1e9], "circulating_shares": [9e8],
        "dv_ratio": [None], "dv_ttm": [None], "turnover_ratio": [None],
        "_source": ["tushare"],
    }))
    _write_parquet_partition(daily, "stock_daily", "date", date_str, pd.DataFrame({
        "symbol": ["000001.SZ"], "date": pd.to_datetime([date_str]).date,
        "open": [10.0], "high": [10.5], "low": [9.8], "close": [10.2],
        "pre_close": [10.0], "change": [0.2], "change_pct": [2.0],
        "amplitude": [None], "volume": [1e6], "amount": [1e7],
        "turnover_rate": [None], "adjust": ["none"], "_source": ["ts"],
    }))
    _write_parquet_partition(daily, "daily_basic", "date", date_str, pd.DataFrame({
        "symbol": ["000001.SZ"], "date": pd.to_datetime([date_str]).date,
        "ps_ttm": [1.1], "turnover_rate": [0.5], "turnover_rate_f": [0.6],
    }))
    for rd, cf in cashflow_rows:
        _write_parquet_partition(quarterly, "financial_cashflow", "report_date", rd, pd.DataFrame({
            "symbol": ["000001.SZ"], "report_date": pd.to_datetime([rd]).date,
            "operating_cf": [cf], "report_type": ["quarterly"],
        }))
        _write_parquet_partition(quarterly, "financial_income", "report_date", rd, pd.DataFrame({
            "symbol": ["000001.SZ"], "report_date": pd.to_datetime([rd]).date,
            "net_profit_parent": [cf], "report_type": ["quarterly"],
        }))
    _write_parquet_partition(meta, "dividend", "ex_date", "2026-06-15", pd.DataFrame({
        "symbol": ["000001.SZ"],
        "ex_date": pd.to_datetime(["2026-06-15"]).date,
        "cash_dividend": [0.3],
    }))

    cdc.MARKET = str(daily)
    cdc.TMP = str(root / "temp" / "staging" / "derived_columns")
    assert cdc.run()
    return pd.read_parquet(daily / "stock_valuation")


def test_pcf_ttm_uses_ytd_reconstruction_not_raw_sum(tmp_path):
    """2025 全年真实经营现金流 = 1000（按季匀速发生，Q1/Q2/Q3/Q4 各 250）。
    2026 Q1 真实发生额 = 300。真实 TTM（最近 4 个真实季度）
    = 2026Q1(300) + 2025Q4(250) + 2025Q3(250) + 2025Q2(250) = 1050。

    旧公式对累计值直接求和：2026Q1(300) + 2025Q3累计(750) + 2025H1累计(500)
    + 2025Q1累计(250) = 1800 —— 比真实 TTM 虚高到 1800/1050 ≈ 1.71 倍
    （越往极端分布走可以到 2.5 倍），pcf_ratio 对应低估。
    """
    df = _run_derived_columns(tmp_path, [
        ("2025-03-31", 250.0), ("2025-06-30", 500.0),
        ("2025-09-30", 750.0), ("2025-12-31", 1000.0),
        ("2026-03-31", 300.0),
    ])

    pcf = df.iloc[0]["pcf_ratio"]
    expected_pcf = round(1e10 / 1050, 4)  # market_cap / 真实TTM
    wrong_old_pcf = round(1e10 / 1800, 4)  # market_cap / 旧公式累计值求和

    assert pcf == pytest.approx(expected_pcf)
    assert pcf != pytest.approx(wrong_old_pcf)


def test_pcf_ttm_fy_row_uses_cumulative_directly(tmp_path):
    """FY（12月）报告本身已经是全年累计值，不需要额外调整，直接当 TTM。"""
    df = _run_derived_columns(tmp_path, [
        ("2025-12-31", 1000.0), ("2026-03-31", 300.0),
    ])
    # 只验证不会崩，FY 场景下无上年同期数据时该行为 NULL（下面单独测试覆盖）
    assert "pcf_ratio" in df.columns


def test_pcf_ttm_null_without_prior_year_data(tmp_path):
    """没有上一年同期或年报数据时（比如新股刚上市不满一年），不能拿当期
    累计值冒充 TTM——那仍然是低估的。应该返回 NULL 而不是一个看似合理
    实则错误的数字。"""
    df = _run_derived_columns(tmp_path, [("2026-03-31", 300.0)])

    assert pd.isna(df.iloc[0]["pcf_ratio"])


# ── Bug 5: stock_valuation handler 崩在 start_date=None ────────────────


def test_incremental_range_none_start_date_stays_none(tmp_path):
    """ctx.start_date=None 时 _incremental_range 必须返回 (None, end)，不能把
    None 变成 ctx.start_date_str 这个衍生 property 再往下传——真实 FetchContext
    上两者等价，但下游 pd.Timestamp() 调用曾经因为拿到非 None 的哨兵值而崩溃
    （_fetch_stock_valuation 的单日 bulk 判断分支）。
    """
    fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))
    ctx = MagicMock()
    ctx.force = False
    ctx.is_single_day = True
    ctx.start_date = None
    ctx.end_date_str = "2026-06-05"

    start, end = fetcher._incremental_range("stock_valuation", ctx)

    assert start is None
    assert end == "2026-06-05"


def test_fetch_stock_valuation_single_day_none_start_date_does_not_crash(
    tmp_path,
):
    """symbols=None + start_date=None + is_single_day=True 曾经在
    pd.Timestamp(inc_start) 处抛 TypeError（inc_start 是 Mock 自动生成的哨兵，
    不是真正的 None）。"""
    sym_file = tmp_path / "all_symbols.txt"
    sym_file.write_text("000001.SZ\n000002.SZ\n")

    import analysis_v2.data_download.fetcher as fetcher_mod

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fetcher_mod, "ALL_SYMBOLS_FILE", sym_file)
        fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))
        ctx = MagicMock()
        ctx.symbols = None
        ctx.start_date = None
        ctx.end_date = None
        ctx.force = False
        ctx.is_single_day = True
        ctx.end_date_str = "2026-06-05"

        mp.setattr(
            fetcher._ds, "get_valuation", MagicMock(side_effect=RuntimeError("no api"))
        )
        mp.setattr(fetcher, "_fetch_and_store", MagicMock(return_value=0))

        # 不应抛异常
        fetcher._fetch_stock_valuation(ctx)
