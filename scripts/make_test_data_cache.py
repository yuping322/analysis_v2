#!/usr/bin/env python3
"""生成一份最小的、确定性的 data_cache 样本，供测试/本地冒烟使用。

背景
----
仓库里有 29 个测试文件依赖 `data_cache/` 下的真实 parquet 数据。全新 clone
的环境（CI、新同事、沙箱）没有这些数据，这些测试要么 skip、要么直接报
`IO Error: No files found that match the pattern
"data_cache/market_data/daily/stock_daily/date=*/*.parquet"`。

这导致「四条评估路径端到端是否一致」「api 改走 FactorCache 后行为是否等价」
这类关键验证根本无法自动化——而它们正是核心链路收敛（见
docs/design/core_pipeline_convergence_plan_20260728.md）的前置条件。

本脚本按 `analysis_v2.schemas` 里的**权威 schema** 生成小样本数据，
列名/类型/分区方式全部从 schema 注册表读取，不硬编码——schema 变了，
生成的数据自动跟着变，不会悄悄漂移。

数据是确定性的（固定随机种子），因此同一次提交下反复生成的结果逐字节一致，
可用作回归比对的基准。价格走的是几何随机游走，保证正价、无除零。

用法
----
    # 默认写到 data_cache/（注意：该目录在 .gitignore 中）
    uv run python scripts/make_test_data_cache.py

    # 写到别处（推荐：不污染真实缓存目录）
    uv run python scripts/make_test_data_cache.py --out /tmp/test_data_cache

    # 调整规模
    uv run python scripts/make_test_data_cache.py --n-symbols 20 --n-days 120

注意
----
本脚本只**生成**数据，不改动任何生产配置。要让测试真正读到它，还需要二选一：
  1. 生成到项目根的 `data_cache/`（默认行为），让硬编码相对路径的测试直接命中；
  2. 给 `core/config.py` 的 `CACHE_DIR` 增加环境变量覆盖，再由 conftest 注入。
两者的取舍见上述设计文档 §0.2。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.schemas.base import TABLES

# 用固定种子保证可复现；换种子等于换一份基准数据，应视为破坏性变更
SEED = 20260728

# 生成的表：名字必须存在于 schema 注册表中。
# 这份清单来自"测试里实际 glob 过的 data_cache 路径"，而非拍脑袋——
# 用 `grep -rhoE "data_cache/market_data/[a-z]+/[a-z_]+" tests/` 可复核。
_TARGET_TABLES = (
    "stock_daily",
    "stock_valuation",
    "money_flow",
)


def _make_symbols(n: int) -> list[str]:
    """构造形如 000001.SZ / 600000.SH 的代码，深市/沪市各半。"""
    out: list[str] = []
    for i in range(n):
        if i % 2 == 0:
            out.append(f"{i // 2:06d}.SZ")
        else:
            out.append(f"{600000 + i // 2:06d}.SH")
    return out


def _geometric_walk(
    rng: np.random.Generator, n_days: int, start: float = 10.0
) -> np.ndarray:
    """几何随机游走，保证价格恒为正（避免除零 / 负价导致的伪 bug）。"""
    log_ret = rng.normal(0.0003, 0.02, size=n_days)
    return start * np.exp(np.cumsum(log_ret))


def _build_stock_daily(
    symbols: list[str], dates: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    """生成日线数据。

    ``stock_daily`` 的主键是 ``[symbol, date, adjust]``——同一天同一只票会有
    多条复权口径的记录。这里三种口径都生成（none / qfq / hfq），因为：
      * ``FactorCache.load_market_panel`` 有 "none > qfq > hfq" 的三复权去重逻辑，
        只给一种口径就测不到这段分支；
      * 部分测试直接按 ``WHERE adjust IN ('none','hfq')`` 过滤（例如
        tests/test_point_in_time_invariance.py），只写 qfq 会让它们查到 0 行。
    未复权(none)取基准价，qfq/hfq 用固定比例缩放模拟复权因子，保持确定性。
    """
    adjust_factors = {"none": 1.0, "qfq": 0.92, "hfq": 1.15}
    rows = []
    for sym in symbols:
        base_close = _geometric_walk(rng, len(dates), start=float(rng.uniform(5, 50)))
        volume = rng.integers(1_000_000, 50_000_000, len(dates)).astype(float)
        intraday = np.abs(rng.normal(0, 0.01, len(dates)))
        turnover = np.abs(rng.normal(2.0, 1.0, len(dates)))
        open_frac = rng.random(len(dates))

        for adjust, factor in adjust_factors.items():
            close = base_close * factor
            pre_close = np.concatenate([[close[0]], close[:-1]])
            change = close - pre_close
            # schema 语义：change_pct 是百分比，消费方 /100 得小数
            change_pct = (
                np.divide(
                    change, pre_close, out=np.zeros_like(change), where=pre_close != 0
                )
                * 100.0
            )
            high = close * (1 + intraday)
            low = close * (1 - intraday)
            open_ = low + (high - low) * open_frac
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "symbol": sym,
                        "date": d.date(),
                        "open": open_[i],
                        "high": high[i],
                        "low": low[i],
                        "close": close[i],
                        "pre_close": pre_close[i],
                        "change": change[i],
                        "change_pct": change_pct[i],
                        "amplitude": (high[i] - low[i]) / pre_close[i] * 100.0,
                        "volume": volume[i],
                        "amount": close[i] * volume[i],
                        "turnover_rate": float(turnover[i]),
                        "adjust": adjust,
                        "_source": "synthetic_fixture",
                    }
                )
    return pd.DataFrame(rows)


def _build_stock_valuation(
    symbols: list[str], dates: pd.DatetimeIndex, rng: np.random.Generator
) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        pe = np.abs(rng.normal(20, 8, len(dates)))
        pb = np.abs(rng.normal(2.5, 1.0, len(dates)))
        mc = np.abs(rng.normal(5e10, 2e10, len(dates)))
        for i, d in enumerate(dates):
            rows.append(
                {
                    "symbol": sym,
                    "date": d.date(),
                    "pub_date": d.date(),
                    "pe_ratio": pe[i],
                    "pe_ttm": pe[i] * 0.98,
                    "pb_ratio": pb[i],
                    "ps_ratio": abs(float(rng.normal(3, 1))),
                    "pcf_ratio": abs(float(rng.normal(12, 4))),
                    "peg_ratio": abs(float(rng.normal(1.2, 0.5))),
                    "market_cap": mc[i],
                    "circulating_market_cap": mc[i] * 0.7,
                    "total_shares": mc[i] / max(pe[i], 1e-6),
                    "circulating_shares": mc[i] * 0.7 / max(pe[i], 1e-6),
                    "dv_ratio": abs(float(rng.normal(1.5, 0.6))),
                    "dv_ttm": abs(float(rng.normal(1.4, 0.6))),
                    "turnover_ratio": abs(float(rng.normal(2.0, 1.0))),
                    "_source": "synthetic_fixture",
                }
            )
    return pd.DataFrame(rows)


def _build_generic(
    symbols: list[str],
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    table_name: str,
) -> pd.DataFrame:
    """按 schema 泛型生成一张表。

    没有手写 builder 的表走这里：逐列按 schema 声明的类型填充合理的合成值
    （float 走正态、string 填占位、date 用分区日期）。这样新增一张需要的表
    只要它在 schema 注册表里就能直接生成，不必再写一份专用 builder。
    """
    table = TABLES.get(table_name)
    rows = []
    for sym in symbols:
        for d in dates:
            row: dict[str, object] = {}
            for col, typ in table.schema.items():
                if col == "symbol":
                    row[col] = sym
                elif col in ("date", "pub_date", "fetch_date"):
                    row[col] = d.date()
                elif col == "_source":
                    row[col] = "synthetic_fixture"
                elif typ.startswith("float"):
                    row[col] = float(rng.normal(100, 30))
                elif typ.startswith("int"):
                    row[col] = int(rng.integers(1, 1_000_000))
                else:
                    row[col] = f"{col}_v"
            rows.append(row)
    return pd.DataFrame(rows)


_BUILDERS = {
    "stock_daily": _build_stock_daily,
    "stock_valuation": _build_stock_valuation,
}


def _conform_to_schema(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """按 schema 注册表校正列集合与顺序，缺列补 NA、多列报错。

    这一步是刻意的：如果 schema 新增了字段而本脚本没跟上，生成的数据会
    缺列——与其让下游测试拿到一份"看起来对但少了一列"的数据，不如在这里
    显式补 NA 并让列顺序与 schema 严格一致，避免静默漂移。
    """
    table = TABLES.get(table_name)
    if table is None:
        msg = f"表 {table_name!r} 不在 schema 注册表中"
        raise KeyError(msg)
    expected = list(table.schema.keys())
    extra = set(df.columns) - set(expected)
    if extra:
        msg = f"{table_name}: 生成了 schema 之外的列 {sorted(extra)}"
        raise ValueError(msg)
    for col in expected:
        if col not in df.columns:
            df[col] = pd.NA
    return df[expected]


def generate(
    out_root: Path,
    n_symbols: int,
    n_days: int,
    tables: tuple[str, ...] = _TARGET_TABLES,
    end: str | None = None,
) -> dict[str, int]:
    """生成样本数据，返回 {表名: 写出的分区数}。

    Args:
        out_root: 输出根目录（相当于 data_cache/）。
        n_symbols: 股票数量。
        n_days: 交易日数量。
        tables: 要生成哪些表，默认全部。调用方（如 conftest）可只传缺失的表，
            避免重写已有数据。
        end: 数据窗口的结束日（含），默认**今天**。此前这里写死
            "2025-12-31"，随时间推移会与测试请求的"近 N 天"窗口脱节——例如
            2026 年跑测试时，请求 2026-06 的数据在样本里根本不存在，表现为
            一批"Empty DataFrame / len()==0"的失败。默认跟随今天可消除这种
            过期；需要逐字节可复现时显式传 end（CLI 为 --end）。

    注意：本函数会**覆盖**所指定表已存在的同名分区文件。调用方若需保护
    已有数据，应自行先检查、只传真正缺失的表。
    """
    rng = np.random.default_rng(SEED)
    symbols = _make_symbols(n_symbols)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(end=end_ts, periods=n_days)

    written: dict[str, int] = {}
    for table_name in tables:
        table = TABLES.get(table_name)
        if table is None:
            msg = f"表 {table_name!r} 不在 schema 注册表中"
            raise KeyError(msg)

        builder = _BUILDERS.get(table_name)
        if builder is not None:
            df = builder(symbols, dates, rng)
        else:
            df = _build_generic(symbols, dates, rng, table_name)
        df = _conform_to_schema(df, table_name)

        # 按 schema 声明的分区键落盘（stock_daily / stock_valuation 均为 date）
        base = out_root / "market_data" / table.storage_layer / table_name
        n_parts = 0
        for date_val, part in df.groupby("date", sort=True):
            part_dir = base / f"date={date_val}"
            part_dir.mkdir(parents=True, exist_ok=True)
            part.to_parquet(part_dir / "data.parquet", index=False)
            n_parts += 1
        written[table_name] = n_parts
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="生成最小的确定性 data_cache 测试样本")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data_cache"),
        help="输出根目录（默认 data_cache/，注意该目录在 .gitignore 中）",
    )
    parser.add_argument("--n-symbols", type=int, default=12, help="股票数量")
    parser.add_argument("--n-days", type=int, default=560, help="交易日数量")
    parser.add_argument(
        "--end",
        default=None,
        help="窗口结束日（含），默认今天。传固定日期可获得逐字节可复现的样本。",
    )
    args = parser.parse_args()

    written = generate(args.out, args.n_symbols, args.n_days, end=args.end)
    total_rows = args.n_symbols * args.n_days
    print(f"输出目录: {args.out.resolve()}")
    for table, n_parts in written.items():
        print(f"  {table}: {n_parts} 个日期分区, 约 {total_rows} 行")
    print(f"随机种子: {SEED}（固定，保证可复现）")


if __name__ == "__main__":
    main()
