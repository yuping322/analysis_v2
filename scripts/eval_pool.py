"""驱动脚本：按指定 pool（指数/聚类/概念）评估因子。

用法:
    uv run python scripts/eval_pool.py --pool HS300 --start 2026-02-01 --end 2026-06-04
    uv run python scripts/eval_pool.py --pool K8_C0 --symbols 000001.SZ,000002.SZ --start ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True, help="Pool/concept name")
    p.add_argument("--start", default="2026-02-01")
    p.add_argument("--end", default="2026-06-04")
    p.add_argument(
        "--symbols-file",
        default=None,
        help="JSON 列表文件，覆盖 pool_name 默认池",
    )
    p.add_argument("--factors", default=None, help="逗号分隔因子名（默认全部）")
    p.add_argument("--output", required=True, help="输出 CSV 路径")
    p.add_argument("--periods", default="1,5,10,20")
    p.add_argument("--limit", type=int, default=0, help="限制因子数 (0=全部)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from analysis_v2.cli_commands.factor.eval_by_index import evaluate_index

    symbol_list = None
    if args.symbols_file and Path(args.symbols_file).exists():
        symbol_list = json.loads(Path(args.symbols_file).read_text())
        print(f"[{args.pool}] 使用自定义股票池: {len(symbol_list)} 只")

    factor_names = None
    if args.factors:
        factor_names = [f.strip() for f in args.factors.split(",")]
        if args.limit:
            factor_names = factor_names[: args.limit]
    periods = [int(x) for x in args.periods.split(",")]

    t0 = time.time()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = evaluate_index(
        pool_name=args.pool,
        start_date=args.start,
        end_date=args.end,
        factor_names=factor_names,
        output_dir=out_path.parent,
        periods=periods,
        symbol_list=symbol_list,
    )

    elapsed = time.time() - t0
    if df.empty:
        print(f"[{args.pool}] 无结果 (elapsed={elapsed:.1f}s)")
        return 1

    df.to_csv(out_path, index=False)
    print(
        f"[{args.pool}] 完成: {len(df)} 因子, top by total_score = {df['total_score'].max():.1f} "
        f"(elapsed={elapsed:.1f}s) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
