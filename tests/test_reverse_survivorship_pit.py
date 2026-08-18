"""N3 回归测试：reverse-survivorship (build_mktcap_pit) 锁住关键性质.

来源: docs/research/beta_alpha_next_steps_20260722.md §1 N3
依赖: scripts/debug/eval_jincang_strict.py::build_mktcap_pit

锁住以下不变量 (任何破坏都让本轮 PIT 严谨化结论失效):

  1. 月度 universe 大小 == top_n (size 不变, 不多不少)
  2. n_symbols >= min_coverage 才是合法 snapshot 日 (避开 partial-backfill)
  3. universe 随月变化 (严格逆掉幸存者偏差; 不能 12 个月都是同一组)
  4. bottom_n 区间正确 (top_n+1 .. top_n+bottom_n)
  5. 返回值的 PIT 性质: 不读未来月份的数据
  6. 实现关键不变量: 用 circulating_market_cap 排序 + min_coverage 检查存在

mock 数据通过 chdir(tmp_path) + 真造 hive 分区 parquet 实现:
  build_mktcap_pit 内的 SQL 路径 'data_cache/market_data/daily/stock_valuation/**/*.parquet'
  是相对路径, 用 chdir 即可重定向, 不需 monkeypatch SQL.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "debug"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_jincang_strict import build_mktcap_pit  # type: ignore


# ── helpers ──────────────────────────────────────────────────────────────


def _write_hive_partition(
    tmp_path: Path,
    df: pd.DataFrame,
    table_name: str = "stock_valuation",
) -> Path:
    """把 df 按 date 列写成 hive 分区: data_cache/market_data/daily/<table>/date=YYYY-MM-DD/data.parquet.

    build_mktcap_pit 用的 SQL: read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',
                                              union_by_name=true, hive_partitioning=true)
    需要 date 是 DATE 类型, hive_partitioning 才能把 date=YYYY-MM-DD 解析为分区列.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    base = tmp_path / "data_cache" / "market_data" / "daily" / table_name
    base.mkdir(parents=True, exist_ok=True)
    for d, sub in df.groupby("date"):
        sub = sub.drop(columns=["date"])
        # hive 分区目录
        pdir = base / f"date={d}"
        pdir.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(pdir / "data.parquet", index=False)
    return base


def _make_stock_valuation(
    dates: list[str],
    n_per_date: int,
    circ_mv_range: tuple[float, float] = (1e9, 5e11),
    seed: int = 0,
    cap_ranked: bool = False,
) -> pd.DataFrame:
    """造 stock_valuation 表 (date, symbol, circulating_market_cap).

    cap_ranked=True 时, S001..S{n} 严格按 cap 降序 (S0 最大), 便于断言 top-N 集合.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for d in dates:
        for i in range(n_per_date):
            rows.append(
                {
                    "date": d,
                    "symbol": f"S{i:05d}.SZ",
                    "circulating_market_cap": float(rng.uniform(*circ_mv_range)),
                }
            )
    df = pd.DataFrame(rows)
    if cap_ranked:
        df = df.sort_values("symbol").reset_index(drop=True)
        # S0 最大, S(n-1) 最小
        df["circulating_market_cap"] = np.arange(n_per_date, 0, -1) * 1e9
    return df


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """chdir 到 tmp_path, 让 build_mktcap_pit 内的相对路径落到 tmp_path."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ── test 1: 月度 universe 大小 == top_n (合法月) ────────────────────────


def test_build_mktcap_pit_top_n_size(workdir: Path):
    """每月返回的 universe 大小严格 == top_n (合法月)."""
    df = _make_stock_valuation(
        dates=["2024-01-31", "2024-02-29", "2024-03-31"],
        n_per_date=1500,
        seed=42,
    )
    _write_hive_partition(workdir, df)

    conn = duckdb.connect()
    pit = build_mktcap_pit(
        conn,
        start="2024-01-01",
        end="2024-03-31",
        top_n=200,
        min_coverage=1000,
    )
    conn.close()

    assert len(pit) == 3, f"应返回 3 个月, 实际 {len(pit)}: {sorted(pit.keys())}"
    for d, syms in pit.items():
        assert len(syms) == 200, f"{d}: universe size {len(syms)} != top_n=200"
        assert all(isinstance(s, str) for s in syms)


# ── test 2: n_symbols < min_coverage 的月被跳过 ──────────────────────────


def test_build_mktcap_pit_partial_backfill_skipped(workdir: Path):
    """partial-backfill 月 (n_symbols < min_coverage) 应被跳过, 不能混进 PIT."""
    df = pd.concat(
        [
            _make_stock_valuation(["2024-01-31"], 1500, seed=1),
            _make_stock_valuation(["2024-02-29"], 300, seed=2),  # partial backfill
            _make_stock_valuation(["2024-03-31"], 1500, seed=3),
        ],
        ignore_index=True,
    )
    _write_hive_partition(workdir, df)

    conn = duckdb.connect()
    pit = build_mktcap_pit(
        conn,
        start="2024-01-01",
        end="2024-03-31",
        top_n=200,
        min_coverage=1000,
    )
    conn.close()

    assert len(pit) == 2, (
        f"partial 月应被跳过, 实际 {len(pit)} 月: {sorted(pit.keys())}"
    )
    assert "2024-01-31" in pit
    assert "2024-03-31" in pit
    assert "2024-02-29" not in pit, "partial-backfill 月 (n=300 < 1000) 必须跳过"


# ── test 3: universe 随月变化 (严格逆幸存者偏差) ─────────────────────────


def test_build_mktcap_pit_universe_changes_over_time(workdir: Path):
    """universe 应随月变化——不同月份的 top-N 集合不能完全相同 (Jaccard < 0.95)."""
    rng = np.random.default_rng(7)
    base_caps = [float(rng.uniform(1e9, 5e11)) for _ in range(1500)]
    rows = []
    for d in ["2024-01-31", "2024-02-29", "2024-03-31"]:
        # 每月随机置换 cap 排名 → top-200 集合不同
        perm = rng.permutation(1500)
        for i in range(1500):
            rows.append(
                {
                    "date": d,
                    "symbol": f"S{i:05d}.SZ",
                    "circulating_market_cap": base_caps[perm[i]],
                }
            )
    df = pd.DataFrame(rows)
    _write_hive_partition(workdir, df)

    conn = duckdb.connect()
    pit = build_mktcap_pit(
        conn,
        start="2024-01-01",
        end="2024-03-31",
        top_n=200,
        min_coverage=1000,
    )
    conn.close()

    assert len(pit) == 3
    s1, s2, s3 = pit["2024-01-31"], pit["2024-02-29"], pit["2024-03-31"]
    assert s1 != s2, "1月与2月 top-200 完全相同 → 幸存者偏差未逆掉"
    assert s2 != s3
    assert s1 != s3
    j12 = len(s1 & s2) / len(s1 | s2)
    j13 = len(s1 & s3) / len(s1 | s3)
    j23 = len(s2 & s3) / len(s2 | s3)
    assert j12 < 0.95, f"1-2月 Jaccard={j12:.3f} 过高, universe 没在变"
    assert j13 < 0.95
    assert j23 < 0.95


# ── test 4: bottom_n 区间 (top_n+1 .. top_n+bottom_n) ───────────────────


def test_build_mktcap_pit_bottom_n_interval(workdir: Path):
    """bottom_n != None 时, 应返回 [top_n+1, top_n+bottom_n] 区间的股票, 与 top_n 不重叠."""
    df = _make_stock_valuation(["2024-01-31"], 1500, seed=99, cap_ranked=True)
    _write_hive_partition(workdir, df)

    conn = duckdb.connect()
    pit = build_mktcap_pit(
        conn,
        start="2024-01-01",
        end="2024-03-31",
        top_n=200,
        bottom_n=300,  # 区间 [201, 500]
        min_coverage=1000,
    )
    conn.close()

    assert len(pit) == 1
    d = next(iter(pit.keys()))
    syms = pit[d]
    assert len(syms) == 300, f"bottom_n 区间应返回 300 只, 实际 {len(syms)}"
    top200 = {f"S{i:05d}.SZ" for i in range(200)}  # 已 cap_ranked, S0..S199 是 top-200
    assert len(syms & top200) == 0, "bottom_n 区间不应与 top_n 重叠"


# ── test 5: 不读未来月份 (PIT 性质) ─────────────────────────────────────


def test_build_mktcap_pit_no_lookahead(workdir: Path):
    """end=2024-01-31 时, 不应读到 2024-02-29 的数据."""
    df = pd.concat(
        [
            _make_stock_valuation(["2024-01-31"], 1500, seed=11),
            _make_stock_valuation(["2024-02-29"], 1500, seed=12),  # 在 end 之外
        ],
        ignore_index=True,
    )
    # 把 2 月的 cap 放大 100x — 如果 build_mktcap_pit 读未来, 1 月 universe 会受影响
    df.loc[df["date"] == "2024-02-29", "circulating_market_cap"] *= 100.0
    _write_hive_partition(workdir, df)

    conn = duckdb.connect()
    pit = build_mktcap_pit(
        conn,
        start="2024-01-01",
        end="2024-01-31",  # 只到 1 月
        top_n=200,
        min_coverage=1000,
    )
    conn.close()

    assert len(pit) == 1, f"应只有 1 个月: {sorted(pit.keys())}"
    assert "2024-01-31" in pit
    assert "2024-02-29" not in pit
    assert len(pit["2024-01-31"]) == 200


# ── test 6: 实现不变量 (circulating_market_cap + min_coverage 必须存在) ──


def test_build_mktcap_pit_implementation_invariants():
    """防实现退化: 必须用 circulating_market_cap 排序 + 必须有 min_coverage 门."""
    src = Path(_SCRIPTS_DIR / "eval_jincang_strict.py").read_text(encoding="utf-8")
    func_block = src[src.index("def build_mktcap_pit") :]
    # 关键模式必须存在
    assert "circulating_market_cap" in func_block, (
        "build_mktcap_pit 必须用 circulating_market_cap 排序 (不是 total_mv)"
    )
    assert "min_coverage" in func_block, (
        "min_coverage 检查必须存在 (避开 partial-backfill 月)"
    )
    # 防止退化: 不应回退到 total_mv (total_mv 可能与 circulating_market_cap 不同)
    # 允许出现在注释里, 但函数体内的 SQL 排序列必须是 circulating_market_cap
    assert "total_mv" not in func_block, "不应使用 total_mv 作为 PIT 排序键"
