"""
数据值对比测试 - 跨数据源实际数据差异分析

对比不同数据源对同一接口返回的实际数据值差异。
包含三部分：
1. 静态分析：从 adapter 源码提取各数据源的数据特征
2. 运行时对比：从多个数据源 fetch 同一接口并比较数值差异
3. 数据质量评分：按业务重要性和数据覆盖率评估

用法:
    cd /Users/fengzhi/Downloads/git2/analysis_v2
    python3 test_data_value_comparison.py
"""

import sys
import types as pytypes
import importlib.util
import importlib
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

# ============================================================================
# 模块加载 - importlib 绕过 __init__.py，但保留外部真实库
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent  # 指向项目根目录
BASE = str(PROJECT_ROOT / "analysis_v2")

def load_mod(name, path):
    """加载内部模块，外部依赖走正常 import"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    parts = name.rsplit('.', 1)
    if len(parts) > 1:
        parent = sys.modules.get(parts[0])
        if parent:
            setattr(parent, parts[1], mod)
    spec.loader.exec_module(mod)
    return mod

# 创建 analysis_v2 为 package
pkg = pytypes.ModuleType('analysis_v2')
pkg.__path__ = [BASE]
sys.modules['analysis_v2'] = pkg

# 只加载内部模块（不 stub 任何外部库）
load_mod('analysis_v2.core.config', f'{BASE}/core/config.py')
load_mod('analysis_v2.core.types', f'{BASE}/core/types.py')
load_mod('analysis_v2.core.utils', f'{BASE}/core/utils.py')

# cache 模块可能有 duckdb 依赖，按需加载
try:
    load_mod('analysis_v2.core.cache', f'{BASE}/core/cache/__init__.py')
    load_mod('analysis_v2.core.cache.store', f'{BASE}/core/cache/store.py')
    load_mod('analysis_v2.core.cache.memory', f'{BASE}/core/cache/memory.py')
    load_mod('analysis_v2.core.cache.manager', f'{BASE}/core/cache/manager.py')
except Exception:
    pass  # 缓存非必须

load_mod('analysis_v2.core.field_mapping', f'{BASE}/core/field_mapping.py')
load_mod('analysis_v2.data.abstract_data_source', f'{BASE}/data/abstract_data_source.py')
load_mod('analysis_v2.data.mock_adapter', f'{BASE}/data/mock_adapter.py')

# ============================================================================
# 加载数据源 adapter
# ============================================================================

AVAILABLE_SOURCES = {}
AVAILABLE_SOURCES["mock"] = sys.modules['analysis_v2.data.mock_adapter'].MockDataSource

ADAPTER_MAP = [
    ("akshare",     "akshare_adapter.py",       "AKShareDataSource"),
    ("eastmoney",   "eastmoney_adapter.py",     "EastMoneyDataSource"),
    ("baostock",    "baostock_adapter.py",      "BaoStockDataSource"),
    ("tushare",     "tushare_adapter.py",       "TushareDataSource"),
    ("efinance",    "efinance_adapter.py",      "EFinanceDataSource"),
    ("lixinger",    "lixinger_adapter.py",      "LixingerDataSource"),
    ("jk2bt",       "jk2bt_data_adapter.py",    "Jk2btDataAdapter"),
    ("tickflow",    "tickflow_adapter.py",      "TickFlowDataSource"),
]

for source_name, adapter_file, class_name in ADAPTER_MAP:
    try:
        mod = load_mod(f'analysis_v2.data.{source_name}', f'{BASE}/data/{adapter_file}')
        cls = getattr(mod, class_name)
        # 检查未实现的抽象方法
        abstract_methods = set()
        for attr in dir(cls):
            method = getattr(cls, attr, None)
            if getattr(method, '__isabstractmethod__', False):
                abstract_methods.add(attr)
        if abstract_methods:
            def _make_noop(m):
                def noop(self, *args, **kwargs):
                    return pd.DataFrame()
                noop.__isabstractmethod__ = False
                return m, noop
            concrete_cls = type(class_name + 'Concrete', (cls,), dict(_make_noop(m) for m in abstract_methods))
            AVAILABLE_SOURCES[source_name] = concrete_cls
            print(f"  ⚠️ {source_name:12s} -> {class_name} (部分抽象方法已自动填充)")
        else:
            AVAILABLE_SOURCES[source_name] = cls
            print(f"  ✅ {source_name:12s} -> {class_name}")
    except ImportError as e:
        missing = str(e).split("'")[1] if "'" in str(e) else str(e)[:50]
        print(f"  ⏭️ {source_name:12s} -> 跳过 (缺少: {missing})")
    except Exception as e:
        print(f"  ⏭️ {source_name:12s} -> 跳过 ({type(e).__name__}: {e})")

print(f"\n已加载 {len(AVAILABLE_SOURCES)} 个数据源: {', '.join(AVAILABLE_SOURCES.keys())}")


# ============================================================================
# 接口业务重要性分级
# ============================================================================

INTERFACE_PRIORITY = {
    # Tier 1: 核心行情 - 几乎所有策略都用
    "get_stock_daily":        {"tier": 1, "name": "日线行情",       "importance": "核心"},
    "get_index_daily":        {"tier": 1, "name": "指数行情",       "importance": "核心"},
    "get_valuation":          {"tier": 1, "name": "估值数据",       "importance": "核心"},
    # Tier 2: 财务与基本面
    "get_finance_indicators": {"tier": 2, "name": "财务指标",       "importance": "重要"},
    "get_trading_calendar":   {"tier": 2, "name": "交易日历",       "importance": "重要"},
    # Tier 3: 资金与宏观
    "get_north_money":        {"tier": 3, "name": "北向资金",       "importance": "一般"},
    "get_money_flow":         {"tier": 3, "name": "资金流向",       "importance": "一般"},
    "get_bond_yield":         {"tier": 3, "name": "国债收益率",     "importance": "一般"},
}

# 排序：先按 tier 升序，同 tier 按接口名
SORTED_INTERFACES = sorted(
    INTERFACE_PRIORITY.keys(),
    key=lambda x: (INTERFACE_PRIORITY[x]["tier"], x)
)

TEST_SYMBOL = "000001"
TEST_INDEX = "000300"
TEST_START = "2024-01-01"
TEST_END = "2024-06-30"
TEST_COUNT = 10


# ============================================================================
# 数据获取与对比
# ============================================================================

@dataclass
class SourceData:
    source: str
    interface: str
    rows: int = 0
    cols: int = 0
    columns: List[str] = field(default_factory=list)
    first_row: Dict = field(default_factory=dict)
    last_row: Dict = field(default_factory=dict)
    sample_rows: List[Dict] = field(default_factory=list)  # 前3行完整数据
    numeric_stats: Dict[str, Dict] = field(default_factory=dict)
    date_range: Tuple = ("", "")
    error: str = ""
    status: str = "ok"


def fetch_data(source_name: str, source, interface: str, call_fn) -> SourceData:
    sd = SourceData(source=source_name, interface=interface)
    try:
        data = call_fn(source)

        if isinstance(data, pd.DataFrame):
            sd.rows = len(data)
            sd.cols = len(data.columns)
            sd.columns = list(data.columns)
            if len(data) > 0:
                sd.first_row = {k: str(v)[:30] for k, v in data.iloc[0].to_dict().items()}
                sd.last_row = {k: str(v)[:30] for k, v in data.iloc[-1].to_dict().items()}

                # 完整前3行（截断过长值）
                for i in range(min(3, len(data))):
                    sd.sample_rows.append({
                        k: str(v)[:40] for k, v in data.iloc[i].to_dict().items()
                    })

                numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
                for col in numeric_cols:
                    sd.numeric_stats[col] = {
                        "min": float(data[col].min()) if not data[col].isna().all() else None,
                        "max": float(data[col].max()) if not data[col].isna().all() else None,
                        "mean": float(data[col].mean()) if not data[col].isna().all() else None,
                        "std": float(data[col].std()) if not data[col].isna().all() else None,
                        "null_count": int(data[col].isna().sum()),
                    }

                if isinstance(data.index, pd.DatetimeIndex):
                    sd.date_range = (str(data.index[0])[:10], str(data.index[-1])[:10])
                elif "date" in data.columns:
                    sd.date_range = (str(data["date"].iloc[0])[:10], str(data["date"].iloc[-1])[:10])

            if len(data) == 0:
                sd.status = "empty"

        elif isinstance(data, dict):
            sd.rows = len(data)
            sd.columns = list(data.keys())
            if data:
                first_key = list(data.keys())[0]
                inner = data[first_key]
                if isinstance(inner, pd.DataFrame):
                    sd.rows = len(inner)
                    sd.cols = len(inner.columns)
                    sd.columns = list(inner.columns)
                    if len(inner) > 0:
                        sd.first_row = {k: str(v)[:30] for k, v in inner.iloc[0].to_dict().items()}
                        sd.last_row = {k: str(v)[:30] for k, v in inner.iloc[-1].to_dict().items()}
                        for i in range(min(3, len(inner))):
                            sd.sample_rows.append({
                                k: str(v)[:40] for k, v in inner.iloc[i].to_dict().items()
                            })
                    if len(inner) == 0:
                        sd.status = "empty"

        elif isinstance(data, pd.DatetimeIndex):
            sd.rows = len(data)
            sd.columns = ["date"]
            if len(data) > 0:
                sd.date_range = (str(data[0])[:10], str(data[-1])[:10])
                sd.first_row = {"first": str(data[0])}
                sd.last_row = {"last": str(data[-1])}
            else:
                sd.status = "empty"

    except NotImplementedError as e:
        sd.status = "not_impl"
        sd.error = str(e)[:100]
    except Exception as e:
        sd.status = "error"
        sd.error = f"{type(e).__name__}: {e}"[:100]

    return sd


def compare_ohlcv(datas: List[SourceData]) -> Dict:
    if len(datas) < 2:
        return {"status": "need_more_sources"}

    ohlcv_cols = ["open", "high", "low", "close", "volume", "amount"]
    results = {}

    for col in ohlcv_cols:
        col_data = []
        for sd in datas:
            if col in sd.numeric_stats:
                stats = sd.numeric_stats[col]
                col_data.append({
                    "source": sd.source,
                    "mean": stats["mean"],
                    "min": stats["min"],
                    "max": stats["max"],
                    "std": stats["std"],
                })

        if len(col_data) >= 2:
            means = [d["mean"] for d in col_data if d["mean"] is not None]
            if means:
                max_diff = max(means) - min(means)
                avg_mean = np.mean(means)
                max_pct_diff = (max_diff / avg_mean * 100) if avg_mean != 0 else 0
                results[col] = {
                    "values": col_data,
                    "max_abs_diff": max_diff,
                    "max_pct_diff": max_pct_diff,
                    "consistent": max_pct_diff < 1.0,
                }

    return results


def compare_valuation(datas: List[SourceData]) -> Dict:
    if len(datas) < 2:
        return {"status": "need_more_sources"}

    val_cols = ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap"]
    results = {}

    for col in val_cols:
        col_data = []
        for sd in datas:
            if col in sd.numeric_stats:
                stats = sd.numeric_stats[col]
                col_data.append({
                    "source": sd.source,
                    "mean": stats["mean"],
                    "min": stats["min"],
                    "max": stats["max"],
                })

        if len(col_data) >= 2:
            means = [d["mean"] for d in col_data if d["mean"] is not None]
            if means:
                max_diff = max(means) - min(means)
                avg_mean = np.mean(means)
                max_pct_diff = (max_diff / avg_mean * 100) if avg_mean != 0 else 0
                results[col] = {
                    "values": col_data,
                    "max_abs_diff": max_diff,
                    "max_pct_diff": max_pct_diff,
                }

    return results


# ============================================================================
# 静态分析
# ============================================================================

SOURCE_PROFILES = {
    "akshare": {
        "description": "开源数据聚合，对接东方财富/新浪/腾讯/同花顺/巨潮",
        "backend": "akshare Python 库",
        "data_sources": {
            "get_stock_daily": "新浪 API (主) + 腾讯 API (备)",
            "get_index_daily": "腾讯 API (stock_zh_index_daily_tx)",
            "get_stock_minute": "腾讯 API (stock_zh_a_minute)",
            "get_valuation": "东方财富 (stock_value_em)",
            "get_financial": "东方财富 (stock_financial_report_sina)",
            "get_north_money": "东方财富 (stock_hsgt_north_net_flow_in_em)",
            "get_money_flow": "东方财富 (stock_individual_fund_flow)",
            "get_bond_yield": "英为财情 (bond_zh_us_rate)",
        },
        "volume_unit": "股 (新浪) / 推算 (腾讯, amount/close)",
        "amount_unit": "元 (新浪) / 万元*10000 (腾讯)",
        "pe_unit": "TTM 市盈率 (东方财富)",
        "known_issues": [
            "腾讯API无volume字段，需通过 amount/close 推算",
            "腾讯API的amount单位是万元，需*10000转元",
        ],
    },
    "eastmoney": {
        "description": "东方财富官方数据接口",
        "backend": "curl_cffi (模拟浏览器请求)",
        "data_sources": {
            "get_stock_daily": "东方财富行情中心 (push2his.eastmoney.com)",
            "get_index_daily": "东方财富指数行情",
            "get_money_flow": "东方财富资金流向",
        },
        "volume_unit": "手 (需要*100转股)",
        "amount_unit": "元",
        "known_issues": [
            "volume单位是手(1手=100股)，adapter内部已转换",
        ],
    },
    "baostock": {
        "description": "BaoStock 开源证券数据",
        "backend": "baostock Python 库",
        "data_sources": {
            "get_stock_daily": "BaoStock daily K线",
            "get_index_daily": "BaoStock 指数K线",
            "get_financial": "BaoStock 财务数据",
        },
        "volume_unit": "股",
        "amount_unit": "元 (close*volume 推算)",
        "known_issues": [
            "amount 需要手动计算: close * volume",
        ],
    },
    "tushare": {
        "description": "Tushare Pro 接口 (需token)",
        "backend": "tushare Python 库",
        "data_sources": {
            "get_stock_daily": "Tushare daily",
            "get_valuation": "Tushare daily_basic",
            "get_financial": "Tushare income/balance/cashflow",
        },
        "volume_unit": "手 (需要*100转股)",
        "amount_unit": "千元 (需要*1000转元)",
        "known_issues": [
            "vol单位是手，amount单位是千元",
        ],
    },
    "efinance": {
        "description": "eFinance 轻量级行情接口",
        "backend": "efinance Python 库",
        "data_sources": {
            "get_stock_daily": "eFinance stock_zh_a_hist",
        },
        "volume_unit": "手 (需要*100转股)",
        "amount_unit": "元",
        "known_issues": [
            "仅支持基础OHLCV数据",
        ],
    },
    "lixinger": {
        "description": "理杏仁商业数据接口 (需token)",
        "backend": "requests (理杏仁API)",
        "data_sources": {
            "get_stock_daily": "理杏仁行情API",
            "get_valuation": "理杏仁估值API",
            "get_financial": "理杏仁财务API",
        },
        "volume_unit": "股",
        "amount_unit": "元",
        "known_issues": [
            "商业数据源，数据质量高但需付费",
        ],
    },
    "jk2bt": {
        "description": "JK2BT 商业数据接口 (需API key)",
        "backend": "jk2bt Python SDK",
        "data_sources": {
            "get_stock_daily": "JK2BT 行情接口",
            "get_financial": "JK2BT 财务数据",
        },
        "volume_unit": "股",
        "amount_unit": "元",
        "known_issues": [
            "get_valuation 为抽象方法，测试中自动填充空实现",
        ],
    },
    "tickflow": {
        "description": "TickFlow 数据接口 (需API key)",
        "backend": "tickflow Python SDK + requests",
        "data_sources": {
            "get_stock_daily": "TickFlow 行情API",
        },
        "volume_unit": "股",
        "amount_unit": "元",
        "known_issues": [
            "仅支持基础行情数据 (OHLCV)",
            "不支持北向资金、国债收益率、资金流向等宏观接口",
        ],
    },
}


# ============================================================================
# 报告生成
# ============================================================================

def generate_report(runtime_results: Dict[str, Dict[str, SourceData]], loaded_sources: List[str]):
    lines = []
    lines.append("=" * 90)
    lines.append("  数据值对比测试报告 - 跨数据源实际数据差异")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  测试标的: {TEST_SYMBOL} (股票) / {TEST_INDEX} (指数) / {TEST_START} ~ {TEST_END}")
    lines.append("=" * 90)

    # === Part 1: 数据源静态分析 ===
    lines.append("\n\n" + "=" * 90)
    lines.append(f"  Part 1: 数据源静态特征分析 (共 {len(SOURCE_PROFILES)} 个数据源)")
    lines.append("=" * 90)
    lines.append(f"\n  本次已加载: {', '.join(loaded_sources)}")

    for source_name, profile in SOURCE_PROFILES.items():
        loaded_mark = "✅" if source_name in loaded_sources else "❌"
        lines.append(f"\n  {'─'*60}")
        lines.append(f"  数据源: {source_name} [{loaded_mark}]")
        lines.append(f"  {'─'*60}")
        lines.append(f"  描述: {profile['description']}")
        lines.append(f"  底层库: {profile['backend']}")

        ds = profile.get("data_sources", {})
        if ds:
            lines.append(f"\n  核心接口数据源:")
            for iface, src in sorted(ds.items()):
                lines.append(f"    {iface:25s} <- {src}")

        lines.append(f"\n  已知数据特征:")
        for key in ["volume_unit", "amount_unit", "pe_unit"]:
            if key in profile:
                label = {"volume_unit": "成交量单位", "amount_unit": "成交额单位", "pe_unit": "市盈率类型"}.get(key, key)
                lines.append(f"    {label}: {profile[key]}")

        if profile.get("known_issues"):
            lines.append(f"\n  已知问题:")
            for issue in profile["known_issues"]:
                lines.append(f"    ⚠ {issue}")

    # === Part 2: 整体覆盖率统计 ===
    lines.append("\n\n" + "=" * 90)
    lines.append("  Part 2: 数据源覆盖率概览")
    lines.append("=" * 90)

    total_interfaces = len(SORTED_INTERFACES)
    total_sources = len(loaded_sources)

    # 计算每个源的成功率
    lines.append(f"\n  {'数据源':<12} {'核心(3)':>8} {'重要(2)':>8} {'一般(3)':>8} {'总计':>6} {'成功率':>8}")
    lines.append(f"  {'-'*56}")

    for source_name in loaded_sources:
        tier_ok = {1: 0, 2: 0, 3: 0}
        tier_total = {1: 3, 2: 2, 3: 3}
        total_ok = 0

        for iface in SORTED_INTERFACES:
            info = INTERFACE_PRIORITY[iface]
            tier = info["tier"]
            if iface in runtime_results and source_name in runtime_results[iface]:
                sd = runtime_results[iface][source_name]
                if sd.status == "ok":
                    tier_ok[tier] += 1
                    total_ok += 1

        pct = f"{total_ok/total_interfaces*100:.0f}%"
        lines.append(f"  {source_name:<12} {tier_ok[1]:>4}/{tier_total[1]:<3} {tier_ok[2]:>4}/{tier_total[2]:<3} {tier_ok[3]:>4}/{tier_total[3]:<3} {total_ok:>3}/{total_interfaces:<2} {pct:>8}")

    # 计算每个接口的成功率
    lines.append(f"\n  {'接口':<20} {'重要性':>6} {'成功数':>6} {'覆盖率':>8}")
    lines.append(f"  {'-'*44}")
    for iface in SORTED_INTERFACES:
        info = INTERFACE_PRIORITY[iface]
        ok_count = sum(
            1 for sd in runtime_results.get(iface, {}).values()
            if sd.status == "ok"
        )
        pct = f"{ok_count/(len(loaded_sources))*100:.0f}%"
        lines.append(f"  {info['name']:<18} {info['importance']:>6} {ok_count:>3}/{len(loaded_sources):<2} {pct:>8}")

    # === Part 3: 按业务重要性分层的运行时对比 ===
    lines.append("\n\n" + "=" * 90)
    lines.append("  Part 3: 运行时数据值对比 (按业务重要性排序)")
    lines.append("=" * 90)

    current_tier = 0
    for iface in SORTED_INTERFACES:
        info = INTERFACE_PRIORITY[iface]
        if info["tier"] != current_tier:
            current_tier = info["tier"]
            tier_name = {1: "Tier 1: 核心行情", 2: "Tier 2: 财务与基本面", 3: "Tier 3: 资金与宏观"}.get(current_tier, "")
            lines.append(f"\n\n{'#'*80}")
            lines.append(f"  {tier_name}")
            lines.append(f"{'#'*80}")

        source_datas = runtime_results.get(iface, {})
        active = [sd for sd in source_datas.values() if sd.status in ("ok", "empty")]
        errors = [sd for sd in source_datas.values() if sd.status == "error"]

        lines.append(f"\n{'='*80}")
        lines.append(f"  接口: {iface} ({info['name']})")
        lines.append(f"{'='*80}")

        # 汇总表格
        lines.append(f"\n  {'数据源':<12} {'行数':>6} {'列数':>6} {'日期范围':>22} {'状态':<10}")
        lines.append(f"  {'-'*60}")
        for sd in active:
            date_str = f"{sd.date_range[0]} ~ {sd.date_range[1]}" if sd.date_range[0] else "N/A"
            lines.append(f"  {sd.source:<12} {sd.rows:>6} {sd.cols:>6} {date_str:>22} {sd.status:<10}")
        for sd in errors:
            lines.append(f"  {sd.source:<12} {'ERR':>6} {'':>6} {sd.error[:20]:>22} {sd.status:<10}")

        # OHLCV 数值对比
        if len(active) >= 2:
            ohlcv_result = compare_ohlcv(active)
            if ohlcv_result and ohlcv_result.get("status") != "need_more_sources":
                lines.append(f"\n  OHLCV 数值对比:")
                header = f"  {'列名':<12}"
                for sd in active:
                    header += f" {sd.source:>14}"
                header += f" {'最大差异%':>12} {'一致性':>8}"
                lines.append(header)
                lines.append(f"  {'-'*(12 + 15*len(active) + 20)}")

                for col, info in ohlcv_result.items():
                    means = []
                    for sd in active:
                        if col in sd.numeric_stats and sd.numeric_stats[col]["mean"] is not None:
                            means.append(f"{sd.numeric_stats[col]['mean']:>14.2f}")
                        else:
                            means.append(f"{'N/A':>14}")

                    pct = f"{info['max_pct_diff']:>11.1f}%"
                    consistent = "✅" if info["consistent"] else "❌"
                    lines.append(f"  {col:<12} {' '.join(means)} {pct:>12} {consistent:>8}")

            # 估值对比
            val_result = compare_valuation(active)
            if val_result and val_result.get("status") != "need_more_sources":
                lines.append(f"\n  估值数值对比:")
                header = f"  {'指标':<15}"
                for sd in active:
                    header += f" {sd.source:>14}"
                header += f" {'最大差异%':>12}"
                lines.append(header)
                lines.append(f"  {'-'*(15 + 15*len(active) + 12)}")

                for col, info in val_result.items():
                    means = []
                    for sd in active:
                        if col in sd.numeric_stats and sd.numeric_stats[col]["mean"] is not None:
                            means.append(f"{sd.numeric_stats[col]['mean']:>14.2f}")
                        else:
                            means.append(f"{'N/A':>14}")

                    pct = f"{info['max_pct_diff']:>11.1f}%"
                    lines.append(f"  {col:<15} {' '.join(means)} {pct:>12}")

        # 完整样本数据（前3行）
        ok_sources = [sd for sd in active if sd.status == "ok" and sd.sample_rows]
        if ok_sources:
            lines.append(f"\n  示例数据 (前3行):")
            for sd in ok_sources:
                lines.append(f"\n    [{sd.source}]")
                for i, row in enumerate(sd.sample_rows):
                    items = [f"{k}={v}" for k, v in row.items()]
                    # 每行最多显示3个字段，超过换行
                    if len(items) > 5:
                        line1 = ", ".join(items[:5])
                        line2 = "   " + ", ".join(items[5:])
                        lines.append(f"    行{i+1}: {line1}")
                        lines.append(f"           {line2}")
                    else:
                        lines.append(f"    行{i+1}: {', '.join(items)}")

    # === Part 4: 已知数据差异总结 ===
    lines.append("\n\n" + "=" * 90)
    lines.append("  Part 4: 跨数据源已知数据差异总结")
    lines.append("=" * 90)

    differences = [
        {"interface": "get_stock_daily (日线行情)", "difference": "成交量(volume)单位不同",
         "detail": "akshare/lixinger: 股 | eastmoney/efinance: 手(已*100转换) | tushare: 手(已*100转换) | baostock: 股\n  结论: 各adapter已做单位统一，最终应一致"},
        {"interface": "get_stock_daily (日线行情)", "difference": "成交额(amount)单位不同",
         "detail": "akshare(新浪): 元 | akshare(腾讯): 万元→*10000 | tushare: 千元→*1000 | baostock: close*volume推算\n  结论: 各adapter已做单位统一，但推算方式不同可能有舍入误差"},
        {"interface": "get_stock_daily (日线行情)", "difference": "复权方式可能不同",
         "detail": "默认 qfq (前复权)，各源复权计算可能有微小差异。预期差异: <0.1%"},
        {"interface": "get_valuation (估值)", "difference": "市盈率计算口径不同",
         "detail": "akshare(东财): PE_TTM | baostock: PE_TTM | tushare: PE_TTM | lixinger: PE_TTM/PE_LYR可选\n  结论: 口径一致时数据应非常接近"},
        {"interface": "get_valuation (估值)", "difference": "市值计算基准不同",
         "detail": "总市值 = 股价 * 总股本。不同源的总股本可能有细微差异（是否包含限售股）。预期差异: <0.5%"},
        {"interface": "get_financial (财务)", "difference": "财务数据发布日期 vs 报告期",
         "detail": "akshare(东财): 发布日期 | baostock: 报告期 | tushare: 发布日期 | lixinger: 报告期\n  结论: 同一报告期在不同源的index日期可能不同"},
        {"interface": "get_north_money (北向资金)", "difference": "统计口径不同",
         "detail": "东财/lixinger: 沪深股通合计净流入。预期差异: 通常一致，偶有更新差异"},
        {"interface": "get_bond_yield (国债收益率)", "difference": "收益率数据源不同",
         "detail": "akshare: 英为财情 | lixinger: 理杏仁自有数据。预期差异: 细微差异"},
        {"interface": "get_money_flow (资金流向)", "difference": "大中小单划分标准不同",
         "detail": "东财: >100万超大单, >20万大单, >4万中单, <4万小单。结论: 净流入总额一致，分类可能不同"},
    ]

    for i, diff in enumerate(differences, 1):
        lines.append(f"\n  {i}. [{diff['interface']}]")
        lines.append(f"     差异: {diff['difference']}")
        for line in diff["detail"].split("\n"):
            lines.append(f"     {line.strip()}")

    # === Part 5: 结论与建议 ===
    lines.append("\n\n" + "=" * 90)
    lines.append("  Part 5: 结论与建议")
    lines.append("=" * 90)

    lines.append("""
  1. 单位统一性:
     各 adapter 已对 volume/amount 等单位做了统一转换，理论上
     同一股票同一日期在同一复权方式下，OHLCV 数据应基本一致。

  2. 预期差异范围:
     - OHLCV 价格: <0.01% (正常舍入误差)
     - volume/amount: <0.1% (单位转换舍入)
     - 估值指标 (PE/PB): <1% (计算口径差异)
     - 财务数据: 可能完全不同 (报告期 vs 发布日)
     - 北向资金: 通常一致，偶有更新差异

  3. 需要关注的差异:
     - 复权因子: 不同源的除权除息日记录可能不同
     - 财务数据: 发布日期 vs 报告期导致 index 不同
     - 资金流向: 大中小单分类标准不同
     - 指数成分: 更新频率不同导致成分股列表可能不同

  4. 建议:
     - 对关键接口 (OHLCV, valuation) 建立定期回归测试
     - 当数据差异超过阈值时触发告警
     - 在 router 中优先使用数据质量更高的源
     - 对财务数据统一使用报告期而非发布日期作为 index
""")

    return "\n".join(lines)


# ============================================================================
# 主函数
# ============================================================================

def main():
    interface_tests = [
        ("get_stock_daily", lambda ds: ds.get_stock_daily(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)),
        ("get_valuation", lambda ds: ds.get_valuation(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)),
        ("get_index_daily", lambda ds: ds.get_index_daily(TEST_INDEX, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)),
        ("get_finance_indicators", lambda ds: ds.get_finance_indicators(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)),
        ("get_north_money", lambda ds: ds.get_north_money(start_date=TEST_START, end_date=TEST_END)),
        ("get_bond_yield", lambda ds: ds.get_bond_yield(start_date=TEST_START, end_date=TEST_END)),
        ("get_money_flow", lambda ds: ds.get_money_flow(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)),
        ("get_trading_calendar", lambda ds: ds.get_trading_calendar(start_date=TEST_START, end_date=TEST_END)),
    ]

    runtime_results: Dict[str, Dict[str, SourceData]] = {}
    loaded_sources = list(AVAILABLE_SOURCES.keys())

    for iface_name, call_fn in interface_tests:
        runtime_results[iface_name] = {}
        for source_name, source_cls in AVAILABLE_SOURCES.items():
            try:
                source = source_cls()
                sd = fetch_data(source_name, source, iface_name, call_fn)
                runtime_results[iface_name][source_name] = sd
                icon = {"ok": "✅", "empty": "❓", "error": "✖️", "not_impl": "—"}.get(sd.status, "?")
                print(f"  {icon} {source_name:12s} {iface_name:25s} rows={sd.rows:>6} cols={sd.cols:>3} status={sd.status}")
            except Exception as e:
                print(f"  ✖️ {source_name:12s} {iface_name:25s} ERROR: {e}")
                runtime_results[iface_name][source_name] = SourceData(
                    source=source_name, interface=iface_name,
                    status="error", error=str(e)[:100]
                )

    report = generate_report(runtime_results, loaded_sources)
    print("\n")
    print(report)

    output_path = str(PROJECT_ROOT / "data_value_comparison_report.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存到: {output_path}")


if __name__ == "__main__":
    main()
