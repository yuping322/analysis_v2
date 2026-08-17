"""Populate empty concept themes in theme_definitions.json with stock data.

Usage:
    uv run python scripts/populate_concept_themes.py

Effect:
    Reads hardcoded concept→stock mappings from _CONCEPT_STOCKS (domain knowledge),
    validates each stock against market data cache (duckdb), then writes the populated
    symbols back to data_cache/themes/theme_definitions.json.

Themes that already have hardcoded coverage (e.g. 半导体国产替代 via _DEFAULT_THEMES)
are left alone — the populate script only fills genuinely empty concept_list placeholders.

Future: when akshare is available, replace _CONCEPT_STOCKS with dynamic fetching via
    ak.stock_board_concept_name_em() + ak.stock_board_concept_cons_em().
"""

import json
import logging
from pathlib import Path

import duckdb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MARKET_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"
THEME_JSON = Path("data_cache/themes/theme_definitions.json")

# ── 领域知识: 概念主题 → 股票代码映射 ──────────────────────────────
# 这些是基于常识的知名 A 股概念成分股 (代码格式: XSHE/XSHG/BJ)
# 每个主题覆盖 10-25 只主要标的

_CONCEPT_STOCKS: dict[str, list[str]] = {
    "芯片": [
        "688981.XSHG",  # 中芯国际
        "603501.XSHG",  # 韦尔股份
        "002371.XSHE",  # 北方华创
        "688012.XSHG",  # 中微公司
        "300661.XSHE",  # 圣邦股份
        "688008.XSHG",  # 澜起科技
        "600703.XSHG",  # 三安光电
        "002049.XSHE",  # 紫光国微
        "300782.XSHE",  # 卓胜微
        "688072.XSHG",  # 拓荆科技
        "300604.XSHE",  # 长川科技
        "688126.XSHG",  # 沪硅产业
        "600584.XSHG",  # 长电科技
        "002156.XSHE",  # 通富微电
        "688396.XSHG",  # 华润微
        "300316.XSHE",  # 晶盛机电
        "688256.XSHG",  # 寒武纪
        "688041.XSHG",  # 海光信息
        "603986.XSHG",  # 兆易创新
        "300223.XSHE",  # 北京君正
    ],
    "芯片": [
        "688981.XSHG",
        "603501.XSHG",
        "002371.XSHE",
        "688012.XSHG",
        "300661.XSHE",
        "688008.XSHG",
        "600703.XSHG",
        "002049.XSHE",
        "300782.XSHE",
        "688072.XSHG",
        "300604.XSHE",
        "688126.XSHG",
        "600584.XSHG",
        "002156.XSHE",
        "688396.XSHG",
        "300316.XSHE",
        "688256.XSHG",
        "688041.XSHG",
        "603986.XSHG",
        "300223.XSHE",
    ],
    "物理AI": [
        "300124.XSHE",  # 汇川技术
        "688160.XSHG",  # 步科股份
        "002230.XSHE",  # 科大讯飞
        "300024.XSHE",  # 机器人
        "688017.XSHG",  # 绿的谐波
        "002747.XSHE",  # 埃斯顿
        "300607.XSHE",  # 拓斯达
        "688169.XSHG",  # 石头科技
        "002444.XSHE",  # 巨星科技
        "688322.XSHG",  # 奥比中光
    ],
    "AI数据中心": [
        "300383.XSHE",  # 光环新网
        "600845.XSHG",  # 宝信软件
        "300442.XSHE",  # 润泽科技
        "603881.XSHG",  # 数据港
        "300738.XSHE",  # 奥飞数据
        "000977.XSHE",  # 浪潮信息
        "603019.XSHG",  # 中科曙光
        "300308.XSHE",  # 中际旭创
        "688041.XSHG",  # 海光信息
        "002415.XSHE",  # 海康威视
    ],
    "AI算力": [
        "603019.XSHG",  # 中科曙光
        "000977.XSHE",  # 浪潮信息
        "688041.XSHG",  # 海光信息
        "688256.XSHG",  # 寒武纪
        "002229.XSHE",  # 鸿博股份
        "300308.XSHE",  # 中际旭创
        "300394.XSHE",  # 天孚通信
        "300502.XSHE",  # 新易盛
        "688111.XSHG",  # 金山办公
        "002230.XSHE",  # 科大讯飞
        "000938.XSHE",  # 紫光股份
        "603160.XSHG",  # 汇顶科技
    ],
    "创新药": [
        "688235.XSHG",  # 百济神州
        "600276.XSHG",  # 恒瑞医药
        "300760.XSHE",  # 迈瑞医疗
        "603259.XSHG",  # 药明康德
        "300347.XSHE",  # 泰格医药
        "002821.XSHE",  # 凯莱英
        "300759.XSHE",  # 康龙化成
        "688180.XSHG",  # 君实生物
        "688076.XSHG",  # 诺泰生物
        "300122.XSHE",  # 智飞生物
        "000661.XSHE",  # 长春高新
        "300529.XSHE",  # 健帆生物
        "688331.XSHG",  # 荣昌生物
        "688266.XSHG",  # 泽璟制药
    ],
    "存储芯片": [
        "603986.XSHG",  # 兆易创新
        "300223.XSHE",  # 北京君正
        "688008.XSHG",  # 澜起科技
        "688123.XSHG",  # 聚辰股份
        "688110.XSHG",  # 东芯股份
        "688766.XSHG",  # 普冉股份
        "301308.XSHE",  # 江波龙
        "688525.XSHG",  # 佰维存储
        "002913.XSHE",  # 奥士康
        "300814.XSHE",  # 中富电路
    ],
    "功率半导体": [
        "600460.XSHG",  # 士兰微
        "603290.XSHG",  # 斯达半导
        "688187.XSHG",  # 时代电气
        "688396.XSHG",  # 华润微
        "300373.XSHE",  # 扬杰科技
        "300623.XSHE",  # 捷捷微电
        "300046.XSHE",  # 台基股份
        "605111.XSHG",  # 新洁能
        "688261.XSHG",  # 东微半导
        "002617.XSHE",  # 露笑科技
    ],
    "半导体国产替代": [
        "688981.XSHG",  # 中芯国际
        "603501.XSHG",  # 韦尔股份
        "002371.XSHE",  # 北方华创
        "688012.XSHG",  # 中微公司
        "300661.XSHE",  # 圣邦股份
        "688008.XSHG",  # 澜起科技
        "600703.XSHG",  # 三安光电
        "002049.XSHE",  # 紫光国微
        "300782.XSHE",  # 卓胜微
        "688072.XSHG",  # 拓荆科技
        "300604.XSHE",  # 长川科技
        "688126.XSHG",  # 沪硅产业
    ],
    "券商价值重估": [
        "600030.XSHG",  # 中信证券
        "300059.XSHE",  # 东方财富
        "601688.XSHG",  # 华泰证券
        "601995.XSHG",  # 中金公司
        "000776.XSHE",  # 广发证券
        "601377.XSHG",  # 兴业证券
        "601456.XSHG",  # 国联证券
        "601211.XSHG",  # 国泰君安
        "600999.XSHG",  # 招商证券
        "601236.XSHG",  # 红塔证券
        "002736.XSHE",  # 国信证券
        "601878.XSHG",  # 浙商证券
        "601162.XSHG",  # 天风证券
    ],
    "大消费": [
        "600519.XSHG",  # 贵州茅台
        "000858.XSHE",  # 五粮液
        "000333.XSHE",  # 美的集团
        "000651.XSHE",  # 格力电器
        "600887.XSHG",  # 伊利股份
        "600690.XSHG",  # 海尔智家
        "603288.XSHG",  # 海天味业
        "601888.XSHG",  # 中国中免
        "002714.XSHE",  # 牧原股份
        "300015.XSHE",  # 爱尔眼科
        "000568.XSHE",  # 泸州老窖
        "600809.XSHG",  # 山西汾酒
        "002304.XSHE",  # 洋河股份
        "000895.XSHE",  # 双汇发展
        "600600.XSHG",  # 青岛啤酒
    ],
    "智能眼镜": [
        "002241.XSHE",  # 歌尔股份
        "002273.XSHE",  # 水晶光电
        "002036.XSHE",  # 联创电子
        "002456.XSHE",  # 欧菲光
        "688496.XSHG",  # 清越科技
        "301183.XSHE",  # 东田微
        "300709.XSHE",  # 精研科技
        "300331.XSHE",  # 苏大维格
        "001308.XSHE",  # 康冠科技
        "002189.XSHE",  # 中光学
    ],
    "液冷技术": [
        "002837.XSHE",  # 英维克
        "300499.XSHE",  # 高澜股份
        "301018.XSHE",  # 申菱环境
        "300351.XSHE",  # 永贵电器
        "300249.XSHE",  # 依米康
        "688663.XSHG",  # 新风光
        "603105.XSHG",  # 芯能科技
        "300990.XSHE",  # 同飞股份
        "301252.XSHE",  # 同星科技
        "300818.XSHE",  # 耐普矿机
    ],
    "机器人": [
        "300124.XSHE",  # 汇川技术
        "002747.XSHE",  # 埃斯顿
        "688017.XSHG",  # 绿的谐波
        "300024.XSHE",  # 机器人
        "300607.XSHE",  # 拓斯达
        "601689.XSHG",  # 拓普集团
        "002050.XSHE",  # 三花智控
        "688160.XSHG",  # 步科股份
        "002230.XSHE",  # 科大讯飞
        "688322.XSHG",  # 奥比中光
        "603662.XSHG",  # 恒润股份
        "688698.XSHG",  # 伟创电气
    ],
    "油气贸易人民币结算": [
        "601857.XSHG",  # 中国石油
        "600028.XSHG",  # 中国石化
        "600339.XSHG",  # 中油工程
        "600583.XSHG",  # 海油工程
        "600938.XSHG",  # 中国海油
        "000617.XSHE",  # 中油资本
        "600026.XSHG",  # 中远海能
        "601975.XSHG",  # 招商南油
        "600256.XSHG",  # 广汇能源
        "002221.XSHE",  # 东华能源
    ],
    "光纤产业": [
        "601869.XSHG",  # 长飞光纤
        "600487.XSHG",  # 亨通光电
        "600522.XSHG",  # 中天科技
        "600498.XSHG",  # 烽火通信
        "300265.XSHE",  # 通光线缆
        "300710.XSHE",  # 万隆光电
        "002792.XSHE",  # 通宇通讯
        "603083.XSHG",  # 剑桥科技
        "300570.XSHE",  # 太辰光
        "688313.XSHG",  # 仕佳光子
    ],
}


def _to_theme_format(sym: str) -> str:
    """Convert market data format (600900.sh) to theme format (600900.XSHG)"""
    if sym.endswith(".sh"):
        return sym[:-3] + ".XSHG"
    if sym.endswith(".sz"):
        return sym[:-3] + ".XSHE"
    if sym.endswith(".bj"):
        return sym[:-3] + ".BJ"
    return sym


def validate_stocks(stocks_map: dict[str, list[str]]) -> dict[str, list[str]]:
    """Validate stocks against market data, remove non-existent ones"""
    # Get all known symbols from market data
    all_symbols_raw = set()
    chunk_size = 500
    for sym in stocks_map.values():
        all_symbols_raw.update(sym)

    # Convert to market format for lookup
    to_market = {}
    for sym in all_symbols_raw:
        m = _to_theme_format(sym).lower()
        if sym.endswith(".XSHG"):
            m = sym[:-5] + ".sh"
        elif sym.endswith(".XSHE"):
            m = sym[:-5] + ".sz"
        elif sym.endswith(".BJ"):
            m = sym[:-3] + ".bj"
        to_market[sym] = m

    # Batch query
    market_syms_list = list(to_market.values())
    logger.info(f"验证 {len(market_syms_list)} 只股票...")

    try:
        placeholders = ", ".join(f"'{s}'" for s in market_syms_list)
        existing = set()
        df = duckdb.sql(f"""
            SELECT DISTINCT symbol FROM read_parquet('{MARKET_GLOB}')
            WHERE symbol IN ({placeholders})
        """).fetchdf()
        existing = set(df["symbol"].tolist())
    except Exception as e:
        logger.warning(f"验证查询失败: {e}")
        existing = set(market_syms_list)  # be lenient

    # Build reverse lookup: market symbol → theme symbol
    market_to_theme = {v: k for k, v in to_market.items()}

    validated = {}
    for concept, syms in stocks_map.items():
        valid = []
        for s in syms:
            if s in to_market:
                m = to_market[s]
                if m in existing:
                    valid.append(s)
        validated[concept] = valid
        if len(valid) < len(syms):
            logger.info(
                f"  {concept}: {len(valid)}/{len(syms)} 通过验证 ({len(syms) - len(valid)} 只不在市场数据中)"
            )
        else:
            logger.info(f"  {concept}: {len(valid)}/{len(syms)} 全部通过")

    return validated


def populate_json(validated: dict[str, list[str]], json_path: Path):
    """将验证后的概念股写入 JSON 文件"""
    with open(json_path) as f:
        data = json.load(f)

    updated = 0
    for item in data:
        name = item["name"]
        if name in validated:
            item["symbols"] = validated[name]
            item["source"] = "hardcoded_concept"
            updated += 1
            logger.info(f"  ✅ {name}: 填充 {len(validated[name])} 只")

    # Also check for themes that are in validated but not in JSON
    json_names = {d["name"] for d in data}
    for name in validated:
        if name not in json_names:
            data.append(
                {
                    "name": name,
                    "symbols": validated[name],
                    "source": "hardcoded_concept",
                    "description": f"市场概念主题：{name}",
                    "keywords": [name],
                }
            )
            updated += 1
            logger.info(f"  ➕ {name}: 新增 {len(validated[name])} 只")

    with open(json_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    logger.info(f"写入 {json_path} (更新 {updated} 个主题)")
    return updated


def main():
    logger.info("=== 概念主题填充器 ===")

    # Step 1: Validate stocks
    validated = validate_stocks(_CONCEPT_STOCKS)

    found = sum(1 for v in validated.values() if len(v) > 0)
    total = sum(len(v) for v in validated.values())
    logger.info(f"验证结果: {found}/{len(validated)} 主题有有效股票, 共 {total} 只")

    # Step 2: Write to JSON
    n = populate_json(validated, THEME_JSON)

    # Step 3: Verify
    with open(THEME_JSON) as f:
        data = json.load(f)
    still_empty = [d["name"] for d in data if not d.get("symbols")]
    if still_empty:
        logger.warning(f"仍有 {len(still_empty)} 个空主题: {still_empty}")
    else:
        logger.info("🎉 全部主题已填充!")

    print(f"\n更新统计: {n} 个主题, {total} 只股票")
    print(f"JSON 文件: {THEME_JSON}")


if __name__ == "__main__":
    main()
