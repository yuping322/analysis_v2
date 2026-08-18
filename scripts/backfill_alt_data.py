"""
离线数据补齐脚本

执行顺序：
  1. 互动易全量拉取（先沪深 300，验证效果后扩到全市场）
  2. 公告回填近 3 年
  3. 发送通知

用法:
  python3 scripts/backfill_alt_data.py --mode all          # 全部
  python3 scripts/backfill_alt_data.py --mode interactive   # 仅互动易(沪深300)
  python3 scripts/backfill_alt_data.py --mode interactive --full-market  # 互动易(全市场)
  python3 scripts/backfill_alt_data.py --mode announcement  # 仅公告(近3年)
"""

from __future__ import annotations

import argparse
import logging
import time

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.store import StoreManager
from analysis_v2.data.context import DataSourceContext
from analysis_v2.data_download.normalizers import DataNormalizer
from analysis_v2.schemas import TABLES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("backfill")

# 沪深 300 (2026年7月)
HS300_POOL = [
    "000001.SZ",
    "000002.SZ",
    "000063.SZ",
    "000066.SZ",
    "000069.SZ",
    "000100.SZ",
    "000157.SZ",
    "000166.SZ",
    "000301.SZ",
    "000333.SZ",
    "000425.SZ",
    "000538.SZ",
    "000568.SZ",
    "000596.SZ",
    "000617.SZ",
    "000625.SZ",
    "000651.SZ",
    "000661.SZ",
    "000708.SZ",
    "000725.SZ",
    "000733.SZ",
    "000768.SZ",
    "000776.SZ",
    "000786.SZ",
    "000792.SZ",
    "000800.SZ",
    "000858.SZ",
    "000876.SZ",
    "000895.SZ",
    "000938.SZ",
    "000963.SZ",
    "000975.SZ",
    "000977.SZ",
    "000983.SZ",
    "001979.SZ",
    "002007.SZ",
    "002027.SZ",
    "002049.SZ",
    "002050.SZ",
    "002129.SZ",
    "002142.SZ",
    "002179.SZ",
    "002180.SZ",
    "002185.SZ",
    "002202.SZ",
    "002230.SZ",
    "002236.SZ",
    "002241.SZ",
    "002252.SZ",
    "002271.SZ",
    "002304.SZ",
    "002311.SZ",
    "002352.SZ",
    "002371.SZ",
    "002410.SZ",
    "002415.SZ",
    "002422.SZ",
    "002459.SZ",
    "002460.SZ",
    "002463.SZ",
    "002466.SZ",
    "002475.SZ",
    "002493.SZ",
    "002555.SZ",
    "002568.SZ",
    "002594.SZ",
    "002601.SZ",
    "002602.SZ",
    "002607.SZ",
    "002625.SZ",
    "002648.SZ",
    "002709.SZ",
    "002714.SZ",
    "002736.SZ",
    "002812.SZ",
    "002821.SZ",
    "002841.SZ",
    "002916.SZ",
    "002920.SZ",
    "002938.SZ",
    "002945.SZ",
    "003816.SZ",
    "300003.SZ",
    "300014.SZ",
    "300015.SZ",
    "300017.SZ",
    "300033.SZ",
    "300059.SZ",
    "300122.SZ",
    "300124.SZ",
    "300142.SZ",
    "300274.SZ",
    "300308.SZ",
    "300316.SZ",
    "300408.SZ",
    "300413.SZ",
    "300433.SZ",
    "300450.SZ",
    "300454.SZ",
    "300498.SZ",
    "300502.SZ",
    "300504.SZ",
    "300529.SZ",
    "300628.SZ",
    "300661.SZ",
    "300669.SZ",
    "300676.SZ",
    "300679.SZ",
    "300699.SZ",
    "300724.SZ",
    "300741.SZ",
    "300750.SZ",
    "300751.SZ",
    "300759.SZ",
    "300760.SZ",
    "300763.SZ",
    "300782.SZ",
    "300832.SZ",
    "300896.SZ",
    "300957.SZ",
    "300979.SZ",
    "600000.SH",
    "600004.SH",
    "600009.SH",
    "600010.SH",
    "600011.SH",
    "600015.SH",
    "600016.SH",
    "600019.SH",
    "600028.SH",
    "600029.SH",
    "600030.SH",
    "600031.SH",
    "600036.SH",
    "600048.SH",
    "600050.SH",
    "600061.SH",
    "600085.SH",
    "600089.SH",
    "600104.SH",
    "600111.SH",
    "600115.SH",
    "600150.SH",
    "600188.SH",
    "600196.SH",
    "600219.SH",
    "600233.SH",
    "600276.SH",
    "600309.SH",
    "600332.SH",
    "600340.SH",
    "600346.SH",
    "600362.SH",
    "600406.SH",
    "600436.SH",
    "600438.SH",
    "600482.SH",
    "600487.SH",
    "600489.SH",
    "600519.SH",
    "600522.SH",
    "600547.SH",
    "600570.SH",
    "600584.SH",
    "600585.SH",
    "600588.SH",
    "600600.SH",
    "600660.SH",
    "600674.SH",
    "600690.SH",
    "600703.SH",
    "600733.SH",
    "600741.SH",
    "600745.SH",
    "600754.SH",
    "600760.SH",
    "600763.SH",
    "600795.SH",
    "600809.SH",
    "600837.SH",
    "600845.SH",
    "600887.SH",
    "600893.SH",
    "600900.SH",
    "600905.SH",
    "600918.SH",
    "600919.SH",
    "600926.SH",
    "600941.SH",
    "600958.SH",
    "600989.SH",
    "600999.SH",
    "601006.SH",
    "601009.SH",
    "601012.SH",
    "601016.SH",
    "601021.SH",
    "601066.SH",
    "601088.SH",
    "601100.SH",
    "601111.SH",
    "601117.SH",
    "601127.SH",
    "601136.SH",
    "601138.SH",
    "601162.SH",
    "601166.SH",
    "601168.SH",
    "601169.SH",
    "601186.SH",
    "601211.SH",
    "601225.SH",
    "601229.SH",
    "601236.SH",
    "601238.SH",
    "601288.SH",
    "601318.SH",
    "601319.SH",
    "601328.SH",
    "601336.SH",
    "601360.SH",
    "601377.SH",
    "601390.SH",
    "601398.SH",
    "601555.SH",
    "601600.SH",
    "601601.SH",
    "601607.SH",
    "601615.SH",
    "601618.SH",
    "601628.SH",
    "601633.SH",
    "601658.SH",
    "601668.SH",
    "601669.SH",
    "601688.SH",
    "601689.SH",
    "601698.SH",
    "601728.SH",
    "601766.SH",
    "601788.SH",
    "601800.SH",
    "601816.SH",
    "601818.SH",
    "601825.SH",
    "601838.SH",
    "601857.SH",
    "601865.SH",
    "601868.SH",
    "601872.SH",
    "601878.SH",
    "601881.SH",
    "601888.SH",
    "601889.SH",
    "601899.SH",
    "601901.SH",
    "601916.SH",
    "601919.SH",
    "601939.SH",
    "601985.SH",
    "601988.SH",
    "601989.SH",
    "601990.SH",
    "601995.SH",
    "603019.SH",
    "603087.SH",
    "603185.SH",
    "603195.SH",
    "603220.SH",
    "603259.SH",
    "603260.SH",
    "603288.SH",
    "603290.SH",
    "603296.SH",
    "603369.SH",
    "603392.SH",
    "603393.SH",
    "603486.SH",
    "603501.SH",
    "603517.SH",
    "603589.SH",
    "603596.SH",
    "603605.SH",
    "603606.SH",
    "603658.SH",
    "603659.SH",
    "603688.SH",
    "603699.SH",
    "603799.SH",
    "603833.SH",
    "603899.SH",
    "603986.SH",
    "688036.SH",
    "688041.SH",
    "688063.SH",
    "688111.SH",
    "688126.SH",
    "688169.SH",
    "688185.SH",
    "688187.SH",
    "688223.SH",
    "688256.SH",
    "688271.SH",
    "688296.SH",
    "688303.SH",
    "688331.SH",
    "688347.SH",
    "688363.SH",
    "688390.SH",
    "688396.SH",
    "688408.SH",
    "688425.SH",
    "688472.SH",
    "688506.SH",
    "688525.SH",
    "688561.SH",
    "688568.SH",
    "688599.SH",
    "688617.SH",
    "688639.SH",
    "688728.SH",
    "688819.SH",
    "688981.SH",
]


def backfill_interactive_qa(symbols: list[str], limit: int = 500) -> dict:
    """拉取互动易数据并写入缓存"""
    ds = DataSourceContext.get_data_source()
    store = StoreManager(CACHE_DIR / "market_data", table_registry=TABLES)
    normalizer = DataNormalizer()

    total = 0
    errors = 0
    skipped = 0
    t0 = time.time()

    for i, sym in enumerate(symbols):
        try:
            qa = ds.get_interactive_qa(symbol=sym, limit=limit)
            if qa is None or qa.empty:
                skipped += 1
            else:
                normalized = normalizer.normalize("interactive_qa", qa)
                store.upsert_write("interactive_qa", normalized)
                total += len(normalized)
            elapsed = time.time() - t0
            speed = (i + 1) / elapsed * 3600 if elapsed > 0 else 0
            if (i + 1) % 20 == 0 or i == len(symbols) - 1:
                logger.info(
                    "[%d/%d] 已写入 %d 行, 失败 %d, 跳过 %d, 进度 %.1f%% (%.0f 只/小时)",
                    i + 1,
                    len(symbols),
                    total,
                    errors,
                    skipped,
                    (i + 1) / len(symbols) * 100,
                    speed,
                )
        except Exception as e:
            errors += 1
            if errors >= 5 and (i + 1) / len(symbols) < 0.1:
                logger.error("连续 %d 次失败, 终止: %s", errors, e)
                break

    cost = time.time() - t0
    return {
        "total_rows": total,
        "errors": errors,
        "skipped": skipped,
        "cost_seconds": round(cost, 1),
    }


# P6-B1（2026-08-07）：backfill_announcement()（用 data_download/fetcher.py::
# DataFetcher.backfill() 回填 stock_announcement）已随 fetcher.py 物理删除
# 而移除，连同 CLI 的 "announcement"/"all" 模式一并去掉——公告表回填现走
# `analysis-v2 data sync`。


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="补齐互动易离线数据")
    parser.add_argument("--mode", choices=["interactive"], default="interactive")
    parser.add_argument(
        "--full-market", action="store_true", help="互动易全市场(默认仅沪深300)"
    )
    args = parser.parse_args()

    pool = HS300_POOL if not args.full_market else None
    label = "沪深300" if not args.full_market else "全市场"
    logger.info("开始拉取互动易(%s, %d 只)...", label, len(pool or []))
    # 先检查数据源是否可用
    ds = DataSourceContext.get_data_source()
    test = ds.get_interactive_qa(symbol="000001.SZ", limit=1)
    if test is None or test.empty:
        logger.warning("互动易数据源暂时不可用, 跳过")
    else:
        result = backfill_interactive_qa(pool or [])
        logger.info("互动易完成: %s", result)

    logger.info("全部完成")
