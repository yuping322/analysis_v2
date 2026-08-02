"""Daily ST/退市 PIT snapshot backfill.

对应 `docs/research/industry_rotation_research/15_gate1_decision.md §2.4` 中期任务:
  "立项 PIT 历史重建 (3 个月, 估 1-2 周工程) → 重建后重跑 M3 → G4 重判"

目的:
  把 STFilter (analysis_v2/factors/exclusion/st_filter.py) 的 PIT 数据从
  3 份 snapshot (2026-05-08/11/12) 扩展到连续工作日 partition, 解开 v3 M3 主策略
  ST 过滤在历史区间 silently 空集的卡点.

输出:
  data_cache/market_data/meta/st_history/date=YYYY-MM-DD/data.parquet
  schema: {date: date32, symbol: string, is_st: bool, _source: string}

数据源优先级 (按用户后续拍板顺序填入):
  1. akshare `stock_zh_a_spot_em()` (实时, 全 A 快照, 含 ST 标志列)
     — 免费无 token; 仅"今天"; 历史区间无覆盖
  2. tushare `pro.stock_basic(list_status='D,L')` (退市 + ST)
     — 需要 token; 退市清单全量; ST 标志粒度按当前
  3. 东方财富 archive / Wind / Choice (付费, 完整历史)
     — 需要付费; 唯一能给 2014-2024 完整 ST/退市历史的源

每日 cron 跑一次 (akshare 路径); 历史区间需要用户在 wind_choice 路径拍板后
另写 backfill 脚本, 不在本文件职责范围.

用法:
  uv run python -m scripts.research.st_history_backfill --date 2026-07-31
  uv run python -m scripts.research.st_history_backfill                 # today
  uv run python -m scripts.research.st_history_backfill --dry-run      # probe only
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("st_history_backfill")

DEFAULT_ROOT = MARKET_DATA_DIR / "meta" / "st_history"
SHANGHAI_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _fetch_st_symbols_akshare() -> pd.DataFrame:
    """Fetch today's ST/退市 list from akshare.

    Returns DataFrame with columns [symbol, is_st, name].
    Raises RuntimeError on network failure (caller decides).
    """
    import akshare as ak  # noqa: PLC0415 (延迟 import, 避免无 token 环境 import 失败)

    raw = ak.stock_zh_a_spot_em()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["symbol", "is_st", "name"])

    code_col = next((c for c in ("代码", "code", "symbol") if c in raw.columns), None)
    name_col = next((c for c in ("名称", "name") if c in raw.columns), None)
    if code_col is None:
        raise RuntimeError(
            f"akshare stock_zh_a_spot_em missing code column; got {list(raw.columns)[:5]}"
        )

    out = pd.DataFrame()
    out["symbol"] = raw[code_col].astype(str).str.zfill(6)
    # 名称含 ST / *ST / 退 关键字 → is_st=True
    if name_col is not None:
        out["name"] = raw[name_col].astype(str)
        out["is_st"] = out["name"].str.contains(
            r"(?:ST|\*ST|退)", case=False, regex=True, na=False
        )
    else:
        out["name"] = ""
        out["is_st"] = False
    return out[out["is_st"]][["symbol", "is_st", "name"]].reset_index(drop=True)


def _write_partition(date: str, frame: pd.DataFrame) -> Path:
    """Write date-partitioned parquet with explicit schema (防漂移)."""
    out_dir = DEFAULT_ROOT / f"date={date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "data.parquet"

    frame = frame.copy()
    frame["date"] = pd.to_datetime([date] * len(frame)).dt.date
    frame["_source"] = "akshare"

    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    schema = pa.schema(
        [
            pa.field("date", pa.date32()),
            pa.field("symbol", pa.string()),
            pa.field("is_st", pa.bool_()),
            pa.field("name", pa.string()),
            pa.field("_source", pa.string()),
        ]
    )
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    pq.write_table(table, out_file)
    return out_file


def backfill_today(*, dry_run: bool = False, force: bool = False) -> dict[str, object]:
    """Fetch today's ST list and write today's partition.

    Returns summary dict with rows, output path, source.
    """
    today = datetime.now(SHANGHAI_TZ).date().isoformat()
    out_file = DEFAULT_ROOT / f"date={today}" / "data.parquet"

    if out_file.exists() and not force and not dry_run:
        return {
            "date": today,
            "rows": 0,
            "skipped": True,
            "reason": "partition exists; use --force to overwrite",
            "output": str(out_file),
        }

    try:
        frame = _fetch_st_symbols_akshare()
    except Exception as exc:
        logger.warning("akshare fetch failed: %s", exc)
        return {
            "date": today,
            "rows": 0,
            "skipped": True,
            "reason": f"akshare fetch failed: {exc}",
            "output": str(out_file),
        }

    if dry_run:
        return {
            "date": today,
            "rows": len(frame),
            "skipped": False,
            "dry_run": True,
            "sample_symbols": frame["symbol"].head(10).tolist(),
            "output": str(out_file),
        }

    written = _write_partition(today, frame)
    logger.info("wrote %d ST rows to %s", len(frame), written)
    return {
        "date": today,
        "rows": len(frame),
        "skipped": False,
        "output": str(written),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ST PIT 每日 partition 回填 (akshare)")
    parser.add_argument(
        "--date",
        default=datetime.now(SHANGHAI_TZ).date().isoformat(),
        help="目标日期 (默认今天, CST)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    summary = backfill_today(dry_run=args.dry_run, force=args.force)
    summary["git_sha"] = _git_sha()
    summary["command"] = "st_history_backfill.py"

    if args.json:
        import json
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"ST PIT backfill: {summary['rows']} rows, output={summary['output']}")
        if summary.get("reason"):
            print(f"  reason: {summary['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
