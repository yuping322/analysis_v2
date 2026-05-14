"""
下载 NewsNow 新闻数据到本地缓存

Usage:
    python -m scripts.download_newsnow_cache --sources finance --limit 50
    python -m scripts.download_newsnow_cache --sources all --limit 100
    python -m scripts.download_newsnow_cache --sources tech,china --limit 30
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.data.newsnow_adapter import create_newsnow_data_source
from analysis_v2.core.config import CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

NEWS_CACHE_DIR = CACHE_DIR / "news"


def download_sources(
    ds,
    source_ids: list[str],
    limit: int,
    output_dir: Path,
) -> dict[str, int]:
    """下载指定新闻源的数据"""
    results = {}

    for sid in source_ids:
        logger.info(f"下载 {sid}...")
        try:
            news = ds.get_news_data(sid, limit=limit)
            if not news.empty:
                # 保存到本地
                output_path = output_dir / f"{sid}.parquet"
                news.to_parquet(output_path, index=False)
                results[sid] = len(news)
                logger.info(f"  ✓ {sid}: {len(news)} 条 -> {output_path.name}")
            else:
                results[sid] = 0
                logger.warning(f"  ✗ {sid}: 无数据")
        except Exception as e:
            results[sid] = -1
            logger.error(f"  ✗ {sid}: {e}")

    return results


def save_metadata(
    output_dir: Path,
    results: dict[str, int],
    source_ids: list[str],
    download_time: str,
) -> None:
    """保存下载元数据"""
    metadata = {
        "download_time": download_time,
        "total_sources": len(source_ids),
        "sources_with_data": sum(1 for v in results.values() if v > 0),
        "sources_empty": sum(1 for v in results.values() if v == 0),
        "sources_error": sum(1 for v in results.values() if v < 0),
        "results": results,
    }
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    logger.info(f"元数据已保存: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="下载 NewsNow 新闻数据到本地缓存")
    parser.add_argument(
        "--sources",
        type=str,
        default="all",
        help="新闻源类别: all, finance, tech, china, world, 或逗号分隔的源ID列表",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="每个源最多下载的新闻条数 (默认: 50)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录 (默认: data_cache/news)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://newsnow.busiyi.world",
        help="NewsNow API URL",
    )

    args = parser.parse_args()

    # 确保输出目录存在
    output_dir = Path(args.output) if args.output else NEWS_CACHE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建数据源
    ds = create_newsnow_data_source(args.base_url)

    # 健康检查
    logger.info(f"检查服务可用性: {args.base_url}")
    if not ds.is_available():
        logger.error("服务不可用!")
        sys.exit(1)
    logger.info("✓ 服务可用")

    # 获取所有源
    all_sources = ds.get_news_sources()
    logger.info(f"共 {len(all_sources)} 个新闻源")

    # 确定要下载的源
    if args.sources.lower() == "all":
        target_sources = all_sources["source_id"].tolist()
    elif args.sources.lower() in ["finance", "tech", "china", "world"]:
        filtered = all_sources[all_sources["column"] == args.sources.lower()]
        target_sources = filtered["source_id"].tolist()
        logger.info(f"分类 '{args.sources}' 有 {len(target_sources)} 个源")
    else:
        # 逗号分隔的源ID列表
        target_sources = [s.strip() for s in args.sources.split(",")]

    logger.info(f"将下载 {len(target_sources)} 个新闻源，每源最多 {args.limit} 条")
    logger.info(f"输出目录: {output_dir}")

    # 下载数据
    download_time = datetime.now().isoformat()
    results = download_sources(ds, target_sources, args.limit, output_dir)

    # 保存元数据
    save_metadata(output_dir, results, target_sources, download_time)

    # 总结
    success = sum(1 for v in results.values() if v > 0)
    empty = sum(1 for v in results.values() if v == 0)
    error = sum(1 for v in results.values() if v < 0)
    total = sum(max(0, v) for v in results.values())

    logger.info("=" * 50)
    logger.info(f"下载完成!")
    logger.info(f"  成功: {success} 个源")
    logger.info(f"  空数据: {empty} 个源")
    logger.info(f"  错误: {error} 个源")
    logger.info(f"  总计: {total} 条新闻")


if __name__ == "__main__":
    main()