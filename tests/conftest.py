"""共享 pytest fixtures。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

_REPO_ROOT = Path(__file__).resolve().parent.parent

# 需要最小样本数据的表 -> 其 parquet 目录（相对 data_cache/）。
# 与 scripts/make_test_data_cache.py 的 _TARGET_TABLES 保持一致。
_FIXTURE_TABLES = {
    "stock_daily": "market_data/daily/stock_daily",
    "stock_valuation": "market_data/daily/stock_valuation",
    "money_flow": "market_data/daily/money_flow",
}


def _table_has_data(cache_root: Path, rel_dir: str) -> bool:
    """该表目录下是否已有任何 parquet。"""
    table_dir = cache_root / rel_dir
    if not table_dir.is_dir():
        return False
    return any(table_dir.rglob("*.parquet"))


@pytest.fixture(scope="session")
def _factor_registry_baseline():
    """全量加载一次 FactorRegistry，把结果固定成本次 session 的规范基线。

    只在第一个用到本 fixture 的测试的 setup 阶段跑一次。
    """
    from analysis_v2.factors.base import FactorRegistry

    FactorRegistry._ensure_loaded()
    return FactorRegistry.snapshot()


@pytest.fixture(autouse=True)
def _isolate_factor_registry(_factor_registry_baseline):
    """防止 FactorRegistry 全局状态跨测试污染。

    FactorRegistry.clear() 是不可逆的（见 factors/base.py::snapshot()
    docstring）：调用过 clear() 的测试会让本进程余生的 FactorRegistry
    永久残缺（全量套件里从 2723 掉到 1389 张就是这么来的）。

    这里不是"记录本测试开始前的状态再还原"（那样会把 session 内第一次
    完整加载之前跑的测试所看到的"未加载"状态也当成基线，反而把后面
    测试的完整注册表冲掉）——而是不管哪个测试先跑，都统一还原到
    _factor_registry_baseline 那份全量加载好的规范快照。测试前后都还原，
    防止某个测试中途改了注册表却让同一个测试后半段跑在脏状态上，也防止
    上一个测试因为异常没跑完 teardown 而漏还原。
    """
    from analysis_v2.factors.base import FactorRegistry

    FactorRegistry.restore(_factor_registry_baseline)
    yield
    FactorRegistry.restore(_factor_registry_baseline)


@pytest.fixture(scope="session", autouse=True)
def ensure_minimal_data_cache():
    """确保 data_cache/ 下有测试所需的最小行情样本。

    29 个测试文件直接读 ``data_cache/`` 里的 parquet；全新 clone（CI、新机器、
    沙箱）没有这些数据，它们要么 skip、要么在收集阶段就报
    ``IO Error: No files found that match the pattern ...`` 而拖垮整个套件。

    数据由 ``scripts/make_test_data_cache.py`` 按 ``schemas`` 的权威
    schema 生成，固定随机种子，因此可复现。

    **安全约束——绝不覆盖已有数据**：只为"一个 parquet 都没有"的表生成。
    真实缓存可能有数百万行，误覆盖是灾难性的，因此这里宁可什么都不做，
    也不碰任何已存在的分区。已有真实数据的开发机上，本 fixture 是空操作。

    需要跳过（例如想在真实数据上跑）时设 ``ANALYSIS_SKIP_TEST_FIXTURE=1``。
    """
    if os.environ.get("ANALYSIS_SKIP_TEST_FIXTURE") == "1":
        return

    cache_root = _REPO_ROOT / "data_cache"
    missing = [
        name
        for name, rel in _FIXTURE_TABLES.items()
        if not _table_has_data(cache_root, rel)
    ]
    if not missing:
        return

    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    try:
        from make_test_data_cache import generate
    except ImportError:  # 生成器不可用时不要让整个测试会话失败
        return

    # generate() 内部对每张表都是"建目录 + 写分区"，对已有数据的表会重写，
    # 因此只在全部目标表都缺失时才整体生成；部分缺失时逐表补齐。
    only_missing = {k: v for k, v in _FIXTURE_TABLES.items() if k in missing}
    # n_days=560：窗口结束日现在跟随今天，560 个交易日可回溯到约两年前
    # （与此前写死 end=2025-12-31 / n_days=400 的起点相当），既覆盖
    # 依赖 2024-2025 区间的老测试，也覆盖请求"近 N 天"的新测试。
    generate(cache_root, n_symbols=15, n_days=560, tables=tuple(only_missing))


def make_synthetic_daily(
    n_dates: int = 200,
    n_symbols: int = 30,
    seed: int = 42,
    drift: float = 0.0005,
    vol: float = 0.02,
) -> pd.DataFrame:
    """构造长表 DataFrame (date, symbol, close, high, low, ...)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-12-31", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rows = []
    for sym in symbols:
        sym_drift = drift + (hash(sym) % 100) * 1e-5
        sym_vol = vol * (0.8 + (hash(sym + "v") % 50) * 0.01)
        price = 10.0
        sym_rng = np.random.default_rng(rng.integers(0, 2**31))
        for d in dates:
            ret = sym_rng.normal(sym_drift, sym_vol)
            price *= np.exp(ret)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": price * (1 + sym_rng.normal(0, 0.005)),
                    "high": price * (1 + abs(sym_rng.normal(0, 0.01))),
                    "low": price * (1 - abs(sym_rng.normal(0, 0.01))),
                    "close": price,
                    "volume": sym_rng.integers(1_000_000, 50_000_000),
                    "amount": price * sym_rng.integers(1_000_000, 50_000_000),
                    "turnover_rate": abs(sym_rng.normal(0.02, 0.01)),
                }
            )
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture
def synthetic_daily():
    return make_synthetic_daily(n_dates=200, n_symbols=30, seed=42)


@pytest.fixture
def synthetic_with_financial():
    df = make_synthetic_daily(n_dates=200, n_symbols=20, seed=42)
    rng = np.random.default_rng(123)
    roe_map = {f"S{i:04d}": rng.normal(0.1, 0.05) for i in range(20)}
    gpm_map = {f"S{i:04d}": rng.normal(0.3, 0.1) for i in range(20)}
    df["roe_ttm"] = df["symbol"].map(roe_map).astype(float)
    df["gross_profit_margin"] = df["symbol"].map(gpm_map).astype(float)
    return df


@pytest.fixture(scope="session")
def _etf_gate_market(tmp_path_factory):
    """Isolated daily inputs for the 2024 ETF gate tests, including the PE warmup."""
    root = tmp_path_factory.mktemp("etf_gate_market")
    dates = pd.bdate_range("2024-01-01", "2024-12-31")
    step = np.arange(len(dates))
    cycle = np.sin(step / 14)
    panels = {
        "index_daily": pd.DataFrame(
            {
                "date": dates.repeat(2),
                "index_code": np.tile(["000300.SH", "000852.SH"], len(dates)),
                "close": np.column_stack(
                    (3200 + 150 * cycle, 5000 - 250 * cycle)
                ).ravel(),
            }
        ),
        "index_valuation": pd.DataFrame(
            {
                "date": dates,
                "index_code": "000300.SH",
                "pe": 12 + 2 * cycle,
            }
        ),
        "north_money": pd.DataFrame({"date": dates, "north_net_inflow": 1e7 * cycle}),
        "currency_exchange_rate": pd.DataFrame(
            {"date": dates, "usd_cny": 7 + 0.2 * cycle}
        ),
    }
    for table, panel in panels.items():
        dest = root / "daily" / table
        dest.mkdir(parents=True)
        panel.assign(_source="synthetic_fixture").to_parquet(
            dest / "2024.parquet", index=False
        )
    return root


@pytest.fixture
def etf_gate_market(_etf_gate_market, monkeypatch):
    from analysis_v2.factors.etf_timing import _data_loader

    monkeypatch.setattr(_data_loader, "_module_cache_root", lambda: _etf_gate_market)
