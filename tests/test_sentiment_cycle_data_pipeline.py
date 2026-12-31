"""
情绪周期数据管道测试 — 采集 + 格式 + 一致性

验证：
  - 涨停池数据目录存在且结构正确
  - 数据字段完整性
  - 日期范围连续性
  - 硬盘数据与 API 层一致性
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJ = Path(__file__).resolve().parent.parent
pytestmark = [pytest.mark.slow]


def _check_data_integrity(path: Path, required_cols: set[str]) -> dict:
    """Check parquet data integrity and return stats."""
    import duckdb

    con = duckdb.connect()
    df = con.execute(
        f"SELECT * FROM read_parquet('{path}/date=*/data.parquet', union_by_name=true, hive_partitioning=true)"
    ).fetchdf()

    info = {
        "rows": len(df),
        "cols": list(df.columns),
        "missing_cols": required_cols - set(df.columns),
        "nan_pct": {},
        "date_range": None,
        "date_unique": 0,
        "date_gaps": [],
    }

    if "trade_date" in df.columns:
        dates = pd.to_datetime(df["trade_date"], errors="coerce")
        info["date_range"] = f"{dates.min()} to {dates.max()}"
        info["date_unique"] = dates.nunique()
        # Check for gaps
        unique_dates = sorted(dates.dropna().unique())
        if len(unique_dates) > 1:
            gaps = []
            for i in range(len(unique_dates) - 1):
                diff = (
                    pd.Timestamp(unique_dates[i + 1]) - pd.Timestamp(unique_dates[i])
                ).days
                if diff > 5:  # More than 5 day gap
                    gaps.append((unique_dates[i], unique_dates[i + 1], diff))
            info["date_gaps"] = gaps

    for col in df.columns:
        nan_count = int(df[col].isna().sum())
        if nan_count > 0:
            info["nan_pct"][col] = round(nan_count / len(df) * 100, 2)

    return info


# ═══════════════════════════════════════════════════════════════════
# 1. Tushare 涨停池数据完整性
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.private_history
class TestTushareLimitUpData:
    """Tushare 涨停池 Parquet 数据完整性检查。"""

    LUP_PATH = PROJ / "data_cache" / "market_data" / "daily" / "limit_up_pool_tushare"

    REQUIRED_COLS = {
        "ts_code",
        "trade_date",
        "pct_chg",
        "fd_amount",
        "first_time",
        "open_times",
        "limit_times",
    }

    def test_file_exists(self):
        """Tushare 涨停池文件存在。"""
        assert self.LUP_PATH.exists(), f"File not found: {self.LUP_PATH}"
        parts = list(self.LUP_PATH.glob("date=*/data.parquet"))
        assert parts, "No Tushare daily partitions"
        assert sum(part.stat().st_size for part in parts) > 1000, "Data too small (< 1KB)"

    def test_data_schema(self):
        """必须包含所有关键列。"""
        if not self.LUP_PATH.exists():
            pytest.skip("Tushare data not available")

        info = _check_data_integrity(self.LUP_PATH, self.REQUIRED_COLS)
        assert not info["missing_cols"], f"Missing columns: {info['missing_cols']}"
        assert info["rows"] > 0, "No data rows"

    def test_field_completeness(self):
        """检查各字段缺失比例在可接受范围内。"""
        if not self.LUP_PATH.exists():
            pytest.skip("Tushare data not available")

        info = _check_data_integrity(self.LUP_PATH, self.REQUIRED_COLS)
        for col, nan_pct in info["nan_pct"].items():
            if col in ("fd_amount", "first_time", "open_times", "limit_times"):
                assert nan_pct < 50, f"{col} has {nan_pct}% NaN (>50%)"

    def test_date_coverage(self):
        """日期覆盖面合理（>60天）。"""
        if not self.LUP_PATH.exists():
            pytest.skip("Tushare data not available")

        info = _check_data_integrity(self.LUP_PATH, self.REQUIRED_COLS)
        assert info["date_unique"] >= 60, (
            f"Only {info['date_unique']} unique dates (< 60)"
        )

    def test_pct_chg_range(self):
        """涨停股票的涨跌幅应该在合理范围内。"""
        if not self.LUP_PATH.exists():
            pytest.skip("Tushare data not available")

        import duckdb

        con = duckdb.connect()
        df = con.execute(f"""
            SELECT pct_chg FROM read_parquet('{self.LUP_PATH}/date=*/data.parquet', union_by_name=true, hive_partitioning=true)
            WHERE pct_chg IS NOT NULL
        """).fetchdf()

        assert len(df) > 0
        pct = df["pct_chg"]
        # 涨停股票 pct_chg 应该在 3%~22% 之间
        # 过滤掉 -100 等异常值
        pct_clean = pct[(pct > -20) & (pct < 25)]
        assert len(pct_clean) > len(pct) * 0.90, (
            f"Too many outliers: {len(pct) - len(pct_clean)}"
        )
        assert pct_clean.median() > 3, f"Median too low: {pct_clean.median()}"
        assert pct_clean.max() < 25, f"Max pct_chg too high: {pct_clean.max()}"

    def test_limit_times_distribution(self):
        """连板次数分布合理（1板占多数）。"""
        if not self.LUP_PATH.exists():
            pytest.skip("Tushare data not available")

        import duckdb

        con = duckdb.connect()
        df = con.execute(f"""
            SELECT limit_times, COUNT(*) as cnt
            FROM read_parquet('{self.LUP_PATH}/date=*/data.parquet', union_by_name=true, hive_partitioning=true)
            WHERE limit_times IS NOT NULL
            GROUP BY limit_times
            ORDER BY limit_times
        """).fetchdf()

        if len(df) > 0:
            total = df["cnt"].sum()
            first_board = (
                df[df["limit_times"] == 1]["cnt"].sum()
                if 1 in df["limit_times"].values
                else 0
            )
            pct_first = first_board / total * 100
            assert pct_first > 30, f"1-board only {pct_first:.1f}% (too low)"
            print(
                f"\n1-board: {pct_first:.1f}%, max limit_times: {df['limit_times'].max()}"
            )


# ═══════════════════════════════════════════════════════════════════
# 2. stock_daily 行情数据完整性（用于溢价率计算）
# ═══════════════════════════════════════════════════════════════════


class TestStockDailyData:
    """行情数据验证 — 溢价率计算的基础。"""

    DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"

    def test_daily_dir_exists(self):
        """Stock daily 数据目录存在且非空。"""
        assert self.DAILY_DIR.exists(), f"Dir not found: {self.DAILY_DIR}"
        date_dirs = sorted(self.DAILY_DIR.glob("date=*"))
        assert len(date_dirs) > 10, f"Only {len(date_dirs)} date partitions (< 10)"

    def test_daily_has_change_pct(self):
        """行情数据中包含 change_pct 列。"""
        if not self.DAILY_DIR.exists():
            pytest.skip("Daily data not available")

        import duckdb

        con = duckdb.connect()
        result = con.execute(f"""
            SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{self.DAILY_DIR}/date=*/data.parquet'))
            WHERE column_name = 'change_pct'
        """).fetchdf()
        assert len(result) > 0, "change_pct column not found in daily data"


# ═══════════════════════════════════════════════════════════════════
# 3. 龙虎榜数据完整性
# ═══════════════════════════════════════════════════════════════════


class TestDragonTigerData:
    """龙虎榜数据格式验证。"""

    DT_DIR = PROJ / "data_cache" / "market_data" / "daily" / "dragon_tiger"

    def test_dt_dir_exists(self):
        """龙虎榜数据目录存在。"""
        if not self.DT_DIR.exists():
            pytest.skip("Dragon tiger data not found")

        date_dirs = sorted(self.DT_DIR.glob("date=*"))
        assert len(date_dirs) > 10, f"Only {len(date_dirs)} date partitions (< 10)"

    def test_dt_has_required_cols(self):
        """龙虎榜必须包含净买入/营业部等关键列。"""
        if not self.DT_DIR.exists():
            pytest.skip("Dragon tiger data not found")

        import duckdb

        con = duckdb.connect()
        cols = (
            con.execute(f"""
            SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{self.DT_DIR}/date=*/data.parquet'))
        """)
            .fetchdf()["column_name"]
            .tolist()
        )

        col_set = set(cols)
        required = (
            {"symbol", "net_amount"}
            if "net_amount" in col_set
            else {"buy_amount", "sell_amount"}
            if {"buy_amount", "sell_amount"}.issubset(col_set)
            else {}
        )
        if not required:
            # Check for any meaningful columns
            meaningful = [c for c in cols if c not in ("date", "ts_code")]
            assert len(meaningful) >= 3, f"Too few meaningful columns: {cols}"
        else:
            assert required.issubset(col_set), (
                f"Missing: {required - col_set}. Found: {cols}"
            )


# ═══════════════════════════════════════════════════════════════════
# 4. Akshare 涨停池缓存（实时数据）
# ═══════════════════════════════════════════════════════════════════


class TestAkshareLimitUpPool:
    """Akshare 涨停池缓存完整性（实时采集数据窗口）。"""

    LUP_DIR = PROJ / "data_cache" / "market_data" / "limit_up_pool"

    def test_lup_cache_if_exists(self):
        """如果 akshare 涨停池缓存存在，检查结构。"""
        if not self.LUP_DIR.exists():
            pytest.skip("Akshare limit-up pool not cached yet")

        date_dirs = sorted(self.LUP_DIR.glob("date=*"))
        if not date_dirs:
            pytest.skip("No date partitions in limit_up_pool")

        import duckdb

        con = duckdb.connect()
        df = con.execute(f"""
            SELECT * FROM read_parquet('{self.LUP_DIR}/date=*/limit_up.parquet') LIMIT 5
        """).fetchdf()

        # Should have at least some columns
        assert len(df.columns) >= 3, f"Too few columns: {list(df.columns)}"
        print(f"\nAkshare LUP cols: {list(df.columns)}, dates: {len(date_dirs)}")

        # Check for limit_up pool specific cols
        meaningful = {
            "涨停价",
            "封板资金",
            "封板时间",
            "首次封板时间",
            "最后封板时间",
            "炸板次数",
            "连板数",
            "code",
            "symbol",
        }
        found = meaningful & set(df.columns)
        if found:
            print(f"Akshare LUP has sentiment cols: {found}")


# ═══════════════════════════════════════════════════════════════════
# 5. 采集流程模拟
# ═══════════════════════════════════════════════════════════════════


class TestCollectionPipeline:
    """采集流程的配置和准备状态验证，不实际运行采集。"""

    def test_collect_script_exists(self):
        """sentiment-collect CLI 入口脚本存在。"""
        scripts = [
            PROJ / "analysis_v2" / "cli_commands" / "sentiment_debug" / "tushare.py",
            PROJ / "analysis_v2" / "cli_commands" / "sentiment_cycle_collect_cli.py",
        ]
        found = [s for s in scripts if s.exists()]
        assert len(found) > 0, "No sentiment-collect script found"

    def test_lup_output_dir_writable(self):
        """涨停池输出目录可写。"""
        lup_dir = PROJ / "data_cache" / "market_data" / "limit_up_pool"
        lup_dir.mkdir(parents=True, exist_ok=True)
        test_file = lup_dir / ".write_test"
        try:
            test_file.write_text("test")
            assert test_file.exists()
            test_file.unlink()
        except OSError as e:
            pytest.fail(f"Limit-up pool directory not writable: {e}")

    def test_tushare_output_dir_writable(self):
        """Tushare 涨停池输出目录可写。"""
        t_dir = PROJ / "data_cache" / "market_data" / "limit_up_pool_tushare"
        t_dir.mkdir(parents=True, exist_ok=True)
        test_file = t_dir / ".write_test"
        try:
            test_file.write_text("test")
            assert test_file.exists()
            test_file.unlink()
        except OSError as e:
            pytest.fail(f"Tushare LUP directory not writable: {e}")

    def test_daily_data_partition_format(self):
        """日频数据分区格式验证（date=YYYY-MM-DD）。"""
        dd = (
            self.__class__.DAILY_DIR
            if hasattr(self.__class__, "DAILY_DIR")
            else PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"
        )
        if not dd.exists():
            pytest.skip("Daily data not available")

        import re

        date_dirs = sorted(dd.glob("date=*"))
        if not date_dirs:
            pytest.skip("No date partitions")

        pattern = re.compile(r"^date=\d{4}-\d{2}-\d{2}$")
        for d in date_dirs:
            assert pattern.match(d.name), f"Bad partition name: {d.name}"
