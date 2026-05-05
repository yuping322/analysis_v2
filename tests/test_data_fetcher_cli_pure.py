import argparse


def _make_parser():
    parser = argparse.ArgumentParser(description="数据采集器 — Router → Parquet")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD（单日模式）")
    parser.add_argument("--start", type=str, help="开始日期 YYYY-MM-DD（范围模式）")
    parser.add_argument("--end", type=str, help="结束日期 YYYY-MM-DD（范围模式）")
    parser.add_argument("--backfill", action="store_true", help="全量回填模式")
    parser.add_argument("--years", type=int, default=5, help="回填年数（默认5年）")
    parser.add_argument("--table", type=str, help="只处理指定表")
    parser.add_argument("--force", action="store_true", help="强制刷新（忽略缓存）")
    parser.add_argument("--symbols", type=str, nargs="*", help="股票代码列表，默认全市场")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    return parser


def test_date_single():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--date", "2026-04-28"])
    assert args.date == "2026-04-28"
    assert args.backfill is False


def test_backfill_default_years():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--backfill"])
    assert args.backfill is True
    assert args.years == 5


def test_backfill_custom_years():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--backfill", "--years", "3"])
    assert args.years == 3


def test_force():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--force"])
    assert args.force is True


def test_date_force_verbose():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--date", "2026-04-28", "--force", "--verbose"])
    assert args.date == "2026-04-28"
    assert args.force is True
    assert args.verbose is True


def test_table():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--table", "stock_daily"])
    assert args.table == "stock_daily"


def test_start_end():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--start", "2026-04-01", "--end", "2026-04-15"])
    assert args.start == "2026-04-01"
    assert args.end == "2026-04-15"


def test_symbols():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--symbols", "000001.SZ", "000002.SZ"])
    assert args.symbols == ["000001.SZ", "000002.SZ"]


def test_no_args_defaults():
    import argparse

    parser = _make_parser()
    args = parser.parse_args([])
    assert args.date is None
    assert args.start is None
    assert args.end is None
    assert args.backfill is False
    assert args.years == 5
    assert args.table is None
    assert args.force is False
    assert args.symbols is None
    assert args.verbose is False


def test_start_no_end():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--start", "2026-04-01"])
    assert args.start == "2026-04-01"
    assert args.end is None


def test_end_no_start():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--end", "2026-04-15"])
    assert args.end == "2026-04-15"
    assert args.start is None


def test_date_and_backfill():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--date", "2026-04-28", "--backfill"])
    assert args.date == "2026-04-28"
    assert args.backfill is True


def test_years_without_backfill():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--years", "7"])
    assert args.years == 7
    assert args.backfill is False


def test_table_without_mode():
    import argparse

    parser = _make_parser()
    args = parser.parse_args(["--table", "stock_daily"])
    assert args.table == "stock_daily"
    assert args.date is None
    assert args.backfill is False
