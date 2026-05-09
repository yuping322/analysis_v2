#!/usr/bin/env python3
"""数据质量验证脚本

执行跨数据源财务数据质量验证，对比 AKShare、BaoStock、EastMoney 三大数据源
在 income、balance、cashflow 三张报表上的覆盖率与一致性。

用法:
    python scripts/data/verify_data_quality.py --symbols 90 --output report.json
    python scripts/data/verify_data_quality.py --symbols 30 --tolerance 0.05
    python scripts/data/verify_data_quality.py --symbols 90 --tables income balance
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Set

import pandas as pd

# ── 项目路径设置 ──────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

# 禁用代理（避免数据源访问问题）
for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("verify_data_quality")

# ── 数据源适配器 ───────────────────────────────────────────────────────────────
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.baostock_adapter import BaoStockDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

# ── 常量 ──────────────────────────────────────────────────────────────────────
TABLES = ["income", "balance", "cashflow"]
TABLE_LABELS = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}

# 关键字段定义（用于跨源比对）
KEY_FIELDS = {
    "income": [
        "total_revenue", "operating_revenue", "net_profit", "net_profit_parent",
        "total_profit", "operating_profit", "eps",
    ],
    "balance": [
        "total_assets", "total_liabilities", "total_equity",
        "current_assets", "current_liabilities", "cash_equivalents",
    ],
    "cashflow": [
        "operating_cf", "investing_cf", "financing_cf", "net_increase_cash",
    ],
}

# 全部可用字段（用于覆盖率统计）
ALL_FIELDS = {
    "income": [
        "total_revenue", "operating_revenue", "total_operating_cost", "operating_cost",
        "sale_expense", "admin_expense", "financial_expense", "research_expense",
        "operating_profit", "total_profit", "income_tax_expense",
        "net_profit", "net_profit_parent", "adjusted_net_profit", "minority_interest",
        "eps", "diluted_eps", "asset_impairment_loss", "invest_income",
        "non_operating_income", "non_operating_expense",
        "interest_expense", "interest_income", "fair_value_change_income",
    ],
    "balance": [
        "total_assets", "total_current_assets", "total_non_current_assets",
        "total_liabilities", "total_current_liabilities", "total_non_current_liabilities",
        "total_equity", "equity_parent", "current_assets", "current_liabilities",
        "cash_equivalents", "notes_receivable", "accounts_receivable", "inventory",
        "prepayments", "fixed_assets", "construction_in_progress", "intangible_assets",
        "long_term_debt", "short_term_loan", "bonds_payable", "total_shares",
        "capital_reserve", "surplus_reserve", "undistributed_profit",
    ],
    "cashflow": [
        "operating_cf", "investing_cf", "financing_cf",
        "goods_service_cash", "net_increase_cash",
        "employee_cash", "tax_cash",
    ],
}

# ── 数据类 ─────────────────────────────────────────────────────────────────────
@dataclass
class SourceResult:
    """单个数据源对单只股票单个报表的获取结果"""
    source: str
    symbol: str
    table: str
    success: bool
    row_count: int = 0
    available_fields: List[str] = field(default_factory=list)
    error: Optional[str] = None
    data: Optional[pd.DataFrame] = field(default_factory=list, repr=False)


@dataclass
class FieldComparison:
    """跨源字段比对结果"""
    field: str
    sources: List[str]  # 提供该字段的数据源
    values: Dict[str, float]  # source -> value
    agreement: float  # 0.0-1.0, 在容差范围内一致的比例
    max_diff_pct: float  # 最大差异百分比
    within_tolerance: bool


@dataclass
class SymbolResult:
    """单只股票完整验证结果"""
    symbol: str
    market_cap: Optional[float]
    market_cap_source: Optional[str]
    results: Dict[str, Dict[str, SourceResult]] = field(default_factory=dict)  # table -> source -> result
    comparisons: Dict[str, List[FieldComparison]] = field(default_factory=dict)  # table -> comparisons


@dataclass
class VerificationReport:
    """完整验证报告"""
    timestamp: str
    total_symbols: int
    sampled_symbols: int
    tolerance: float
    sources: List[str]
    tables: List[str]
    coverage: Dict[str, Dict[str, float]] = field(default_factory=dict)  # table -> source -> coverage%
    field_agreement: Dict[str, Dict[str, float]] = field(default_factory=dict)  # table -> field -> agreement%
    cross_source_agreement: Dict[str, Dict[str, float]] = field(default_factory=dict)  # table -> source_pair -> agreement%
    symbol_results: List[Dict] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


# ── 数据源管理器 ───────────────────────────────────────────────────────────────
class DataSourceManager:
    """统一管理三个数据源的创建与可用性检查"""

    def __init__(self):
        self.sources: Dict[str, Any] = {}
        self._init_sources()

    def _init_sources(self):
        """初始化所有数据源"""
        source_classes = {
            "AKShare": AKShareDataSource,
            "BaoStock": BaoStockDataSource,
            "EastMoney": EastMoneyDataSource,
        }

        for name, cls in source_classes.items():
            try:
                instance = cls()
                self.sources[name] = instance
                logger.info("  初始化数据源: %s ... OK", name)
            except Exception as e:
                logger.warning("  初始化数据源: %s ... FAILED: %s", name, e)

    def get(self, name: str) -> Optional[Any]:
        return self.sources.get(name)

    def available_sources(self) -> List[str]:
        """返回可用数据源列表"""
        return [name for name, ds in self.sources.items()
                if hasattr(ds, 'is_available') and ds.is_available()]

    def fetch_financial(
        self,
        source_name: str,
        symbol: str,
        table: str,
        period: str = "quarterly",
    ) -> SourceResult:
        """从指定数据源获取财务报表"""
        result = SourceResult(
            source=source_name,
            symbol=symbol,
            table=table,
            success=False,
        )

        ds = self.get(source_name)
        if ds is None:
            result.error = f"数据源 {source_name} 不可用"
            return result

        try:
            start = time.time()
            df = ds.get_financial(symbol, table, period)
            elapsed = time.time() - start

            if df is None or df.empty:
                result.error = "返回空数据"
                return result

            # 获取可用字段（标准化后的列名）
            standard_fields = [c for c in ALL_FIELDS.get(table, []) if c in df.columns]
            # 也检查原始列名
            all_cols = set(df.columns)
            raw_fields = [c for c in all_cols if c not in (
                "date", "index", "symbol", "SECUCODE", "SECURITY_CODE",
                "SECURITY_NAME_ABBR", "ORG_CODE", "ORG_TYPE", "REPORT_TYPE",
                "REPORT_DATE_NAME", "SECURITY_TYPE_CODE", "NOTICE_DATE",
                "UPDATE_DATE", "CURRENCY", "OPINION_TYPE", "OSOPINION_TYPE",
                "LISTING_STATE", "REPORT_DATE", "statDate", "pubDate",
            )]

            result.success = True
            result.row_count = len(df)
            result.available_fields = standard_fields if standard_fields else raw_fields
            result.data = df
            logger.debug(
                "  [%s] %s %s: %d rows, %d fields (%.1fs)",
                source_name, symbol, table, len(df), len(result.available_fields), elapsed
            )
        except Exception as e:
            result.error = f"{type(e).__name__}: {e}"
            logger.debug("  [%s] %s %s FAILED: %s", source_name, symbol, table, e)

        return result


# ── 符号采样器 ────────────────────────────────────────────────────────────────
class SymbolSampler:
    """按市值分层采样"""

    def __init__(self, dsm: DataSourceManager):
        self.dsm = dsm

    def get_market_cap(self, symbol: str) -> Optional[float]:
        """获取股票市值（优先从 EastMoney 获取）"""
        for source_name in ["EastMoney", "AKShare"]:
            ds = self.dsm.get(source_name)
            if ds is None:
                continue
            try:
                df = ds.get_valuation(symbol)
                if df is not None and not df.empty and "market_cap" in df.columns:
                    latest = df["market_cap"].dropna()
                    if not latest.empty:
                        return float(latest.iloc[-1])
            except Exception:
                continue
        return None

    def sample_stratified(
        self,
        candidate_symbols: List[str],
        target_n: int = 90,
    ) -> List[tuple]:
        """按市值分层采样

        Args:
            candidate_symbols: 候选符号列表
            target_n: 目标采样数量

        Returns:
            List[(symbol, market_cap)] 按市值降序排列
        """
        logger.info("正在获取候选符号市值信息（最多采样 %d 个）...", min(len(candidate_symbols), 200))
        symbol_caps: List[tuple] = []

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {
                pool.submit(self.get_market_cap, sym): sym
                for sym in candidate_symbols[:200]  # 最多检查200个
            }
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    cap = future.result()
                    if cap is not None and cap > 0:
                        symbol_caps.append((sym, cap))
                except Exception:
                    continue

        if not symbol_caps:
            logger.warning("无法获取市值信息，使用随机采样")
            import random
            sampled = random.sample(candidate_symbols, min(target_n, len(candidate_symbols)))
            return [(s, None) for s in sampled]

        # 按市值排序
        symbol_caps.sort(key=lambda x: x[1], reverse=True)

        # 分层采样：大盘/中盘/小盘 各1/3
        n = len(symbol_caps)
        third = n // 3

        large = symbol_caps[:third] if third > 0 else symbol_caps[:max(1, n//2)]
        mid = symbol_caps[third:2*third] if third > 0 else []
        small = symbol_caps[2*third:] if third > 0 else []

        samples_per_bucket = max(1, target_n // 3)
        import random
        random.seed(42)

        sampled = []
        for bucket_name, bucket in [("大盘", large), ("中盘", mid), ("小盘", small)]:
            if len(bucket) >= samples_per_bucket:
                chosen = random.sample(bucket, samples_per_bucket)
            else:
                chosen = bucket
            sampled.extend(chosen)
            logger.info("  %s: 候选%d, 采样%d", bucket_name, len(bucket), len(chosen))

        random.shuffle(sampled)
        logger.info("  总计采样: %d 只股票", len(sampled))
        return sampled


# ── 数据比对器 ─────────────────────────────────────────────────────────────────
class DataComparator:
    """跨源数据比对"""

    def __init__(self, tolerance: float = 0.05):
        self.tolerance = tolerance  # 5% 默认容差

    def compare_fields(
        self,
        results: Dict[str, SourceResult],
        table: str,
    ) -> List[FieldComparison]:
        """比对多个数据源在同个报表上的公共字段"""
        comparisons = []

        # 收集各源提供的字段
        source_fields: Dict[str, Set[str]] = {}
        source_data: Dict[str, pd.DataFrame] = {}

        for source_name, result in results.items():
            if not result.success or result.data is None:
                continue
            # 只保留ALL_FIELDS中定义的字段
            valid_fields = [f for f in result.available_fields if f in ALL_FIELDS.get(table, [])]
            source_fields[source_name] = set(valid_fields)
            source_data[source_name] = result.data

        if len(source_fields) < 2:
            return comparisons  # 需要至少2个源才能比对

        # 找到公共字段
        common_fields = set.intersection(*source_fields.values())
        if not common_fields:
            return comparisons

        key_fields = [f for f in KEY_FIELDS.get(table, []) if f in common_fields]
        if not key_fields:
            key_fields = list(common_fields)[:10]  # 最多取10个

        for field in key_fields:
            values: Dict[str, float] = {}
            sources_with_value = []

            for source_name, df in source_data.items():
                if field not in df.columns:
                    continue
                # 取最新一期非空值
                series = df[field].dropna()
                if series.empty:
                    continue
                val = float(series.iloc[-1])
                if val != 0:  # 避免除零
                    values[source_name] = val
                    sources_with_value.append(source_name)

            if len(values) < 2:
                continue

            # 计算一致性
            value_list = list(values.values())
            max_val = max(value_list)
            min_val = min(value_list)

            if max_val == 0:
                continue

            max_diff_pct = abs(max_val - min_val) / abs(max_val)

            # 计算在容差范围内一致的比例
            agree_count = 0
            total_pairs = 0
            sources_list = list(values.keys())
            for i in range(len(sources_list)):
                for j in range(i + 1, len(sources_list)):
                    total_pairs += 1
                    v1, v2 = values[sources_list[i]], values[sources_list[j]]
                    if max(abs(v1), abs(v2)) == 0:
                        continue
                    diff_pct = abs(v1 - v2) / max(abs(v1), abs(v2))
                    if diff_pct <= self.tolerance:
                        agree_count += 1

            agreement = agree_count / total_pairs if total_pairs > 0 else 0.0

            comparisons.append(FieldComparison(
                field=field,
                sources=sources_with_value,
                values=values,
                agreement=agreement,
                max_diff_pct=max_diff_pct * 100,  # 转为百分比
                within_tolerance=max_diff_pct <= self.tolerance,
            ))

        return comparisons

    def compute_coverage(
        self,
        results: Dict[str, SourceResult],
        table: str,
    ) -> Dict[str, float]:
        """计算各源对指定报表的字段覆盖率"""
        coverage = {}
        total_fields = set(ALL_FIELDS.get(table, []))

        for source_name, result in results.items():
            if not result.success:
                coverage[source_name] = 0.0
                continue

            available = set(result.available_fields)
            covered = total_fields & available
            coverage[source_name] = 100.0 * len(covered) / len(total_fields) if total_fields else 0.0

        return coverage


# ── 验证器 ─────────────────────────────────────────────────────────────────────
class DataQualityVerifier:
    """数据质量验证主流程"""

    def __init__(
        self,
        tolerance: float = 0.05,
        sources: Optional[List[str]] = None,
        tables: Optional[List[str]] = None,
    ):
        self.tolerance = tolerance
        self.tables = tables or TABLES
        self.dsm = DataSourceManager()
        self.sampler = SymbolSampler(self.dsm)
        self.comparator = DataComparator(tolerance)
        self.sources = sources or self.dsm.available_sources()
        logger.info("可用数据源: %s", self.sources)

    def get_candidate_symbols(self) -> List[str]:
        """获取候选符号列表"""
        # 尝试从缓存文件读取
        candidate_file = BASE / "data_cache" / "ml_data" / "factors" / "commercial_symbols.txt"
        if candidate_file.exists():
            with open(candidate_file) as f:
                symbols = [l.strip() for l in f if l.strip()]
                if symbols:
                    return symbols

        # 备选：从数据源获取A股列表
        logger.info("从 EastMoney 获取A股列表作为候选...")
        ds = self.dsm.get("EastMoney") or self.dsm.get("AKShare")
        if ds:
            try:
                df = ds.get_market_shot() if hasattr(ds, 'get_market_spot') else pd.DataFrame()
                # fallback 方案
            except Exception:
                pass

        # 硬编码候选列表（常见大蓝筹）
        fallback = [
            "600519.SH", "600036.SH", "601318.SH", "600276.SH", "601888.SH",
            "600030.SH", "601166.SH", "600016.SH", "601328.SH", "601398.SH",
            "600000.SH", "601012.SH", "600585.SH", "601088.SH", "601601.SH",
            "600050.SH", "601628.SH", "600028.SH", "600887.SH", "601766.SH",
            "601186.SH", "601390.SH", "601211.SH", "601288.SH", "601668.SH",
            "600690.SH", "600104.SH", "600031.SH", "601766.SH", "601319.SH",
            "000001.SZ", "000002.SZ", "000333.SZ", "000651.SZ", "000858.SZ",
            "002001.SZ", "002594.SZ", "002230.SZ", "002415.SZ", "002714.SZ",
            "300750.SZ", "300059.SZ", "300760.SZ", "300122.SZ", "300015.SZ",
        ]
        return [s.replace(".", "") for s in fallback]  # 去掉交易所后缀

    def run(self, target_symbols: int = 90) -> VerificationReport:
        """执行完整验证"""
        t0 = time.time()
        logger.info("=" * 60)
        logger.info("开始数据质量验证 (目标%d只股票)", target_symbols)
        logger.info("=" * 60)

        # 1. 采样符号
        candidates = self.get_candidate_symbols()
        sampled = self.sampler.sample_stratified(candidates, target_n=target_symbols)
        sampled_symbols = [s[0] for s in sampled]

        # 2. 并行获取所有数据
        logger.info("正在从 %d 个数据源获取财务数据...", len(self.sources))
        all_results: Dict[str, SymbolResult] = {}

        for symbol, mkt_cap in sampled:
            symbol_result = SymbolResult(
                symbol=symbol,
                market_cap=mkt_cap,
                market_cap_source="EastMoney" if mkt_cap else None,
                results={},
                comparisons={},
            )

            for table in self.tables:
                symbol_result.results[table] = {}
                table_results: Dict[str, SourceResult] = {}

                # 并行从各源获取
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = {
                        pool.submit(self.dsm.fetch_financial, src, symbol, table): src
                        for src in self.sources
                    }
                    for future in as_completed(futures):
                        src = futures[future]
                        try:
                            result = future.result()
                            symbol_result.results[table][src] = result
                            table_results[src] = result
                        except Exception as e:
                            logger.error("  %s.%s.%s fetch error: %s", symbol, table, src, e)

                # 比对与覆盖率计算
                symbol_result.comparisons[table] = self.comparator.compare_fields(
                    symbol_result.results[table], table
                )

            all_results[symbol] = symbol_result

        elapsed = time.time() - t0

        # 3. 汇总报告
        report = self._build_report(all_results, sampled_symbols, elapsed)
        return report

    def _build_report(
        self,
        all_results: Dict[str, SymbolResult],
        sampled_symbols: List[str],
        elapsed: float,
    ) -> VerificationReport:
        """构建验证报告"""
        report = VerificationReport(
            timestamp=datetime.now().isoformat(),
            total_symbols=len(sampled_symbols),
            sampled_symbols=len(all_results),
            tolerance=self.tolerance,
            sources=self.sources,
            tables=self.tables,
        )

        # 汇总各表的覆盖率与一致性
        for table in self.tables:
            report.coverage[table] = {}
            report.field_agreement[table] = {}
            report.cross_source_agreement[table] = {}

            # 各源覆盖率
            source_coverage: Dict[str, List[float]] = {s: [] for s in self.sources}

            # 字段一致性
            field_agree_rates: Dict[str, List[float]] = {}

            # 源对一致性
            source_pairs: Dict[str, List[float]] = {}

            for symbol, sr in all_results.items():
                if table not in sr.results:
                    continue

                # 覆盖率
                cov = self.comparator.compute_coverage(sr.results[table], table)
                for src, rate in cov.items():
                    source_coverage[src].append(rate)

                # 字段比对
                for comp in sr.comparisons.get(table, []):
                    if comp.field not in field_agree_rates:
                        field_agree_rates[comp.field] = []
                    field_agree_rates[comp.field].append(comp.agreement)

                    # 源对一致性
                    for i, src1 in enumerate(comp.sources):
                        for src2 in comp.sources[i+1:]:
                            pair_key = f"{src1}|{src2}"
                            if pair_key not in source_pairs:
                                source_pairs[pair_key] = []
                            # 重新计算该源对的一致性
                            if len(comp.values) >= 2:
                                v1 = comp.values.get(src1)
                                v2 = comp.values.get(src2)
                                if v1 and v2 and max(abs(v1), abs(v2)) != 0:
                                    diff = abs(v1 - v2) / max(abs(v1), abs(v2))
                                    source_pairs[pair_key].append(1.0 if diff <= self.tolerance else 0.0)

            # 平均覆盖率
            for src in self.sources:
                rates = source_coverage.get(src, [])
                report.coverage[table][src] = round(sum(rates) / len(rates), 1) if rates else 0.0

            # 平均字段一致性
            for field, rates in field_agree_rates.items():
                report.field_agreement[table][field] = round(
                    sum(rates) / len(rates) * 100, 1
                ) if rates else 0.0

            # 源对一致性
            for pair, rates in source_pairs.items():
                report.cross_source_agreement[table][pair] = round(
                    sum(rates) / len(rates) * 100, 1
                ) if rates else 0.0

        # 符号级结果
        for symbol, sr in all_results.items():
            sym_dict = {
                "symbol": symbol,
                "market_cap": sr.market_cap,
                "tables": {},
            }
            for table in self.tables:
                table_data = {
                    "sources": {},
                }
                for src, result in sr.results.get(table, {}).items():
                    table_data["sources"][src] = {
                        "success": result.success,
                        "row_count": result.row_count,
                        "available_fields": result.available_fields[:20] if result.available_fields else [],  # 限制字段数
                        "error": result.error,
                    }
                # 添加字段比对
                comparisons = []
                for comp in sr.comparisons.get(table, []):
                    comparisons.append({
                        "field": comp.field,
                        "sources": comp.sources,
                        "agreement": round(comp.agreement * 100, 1),
                        "max_diff_pct": round(comp.max_diff_pct, 2),
                        "within_tolerance": comp.within_tolerance,
                        "values": {k: round(v, 2) for k, v in comp.values.items()},
                    })
                table_data["comparisons"] = comparisons
                sym_dict["tables"][table] = table_data

            report.symbol_results.append(sym_dict)

        # 汇总统计
        total_fields_compared = sum(
            len(sr.comparisons.get(t, []))
            for sr in all_results.values()
            for t in self.tables
        )
        fields_within_tol = sum(
            1 for sr in all_results.values()
            for t in self.tables
            for comp in sr.comparisons.get(t, [])
            if comp.within_tolerance
        )

        report.summary = {
            "elapsed_seconds": round(elapsed, 1),
            "total_comparisons": total_fields_compared,
            "within_tolerance_count": fields_within_tol,
            "overall_agreement_pct": round(
                100.0 * fields_within_tol / total_fields_compared
                if total_fields_compared > 0 else 0.0, 1
            ),
        }

        return report


# ── 报告输出 ──────────────────────────────────────────────────────────────────
def print_report(report: VerificationReport):
    """打印报告到控制台"""
    print("\n" + "=" * 70)
    print("  数据质量验证报告")
    print("=" * 70)
    print(f"  时间: {report.timestamp}")
    print(f"  采样: {report.sampled_symbols}/{report.total_symbols} 只股票")
    print(f"  容差: {report.tolerance * 100:.0f}%")
    print(f"  数据源: {', '.join(report.sources)}")
    print(f"  报表类型: {', '.join(report.tables)}")
    print("-" * 70)

    # 覆盖率
    print("\n  【字段覆盖率】")
    header = f"  {'报表':<12}" + "".join(f"{s:>12}" for s in report.sources)
    print(header)
    print("  " + "-" * (12 + 12 * len(report.sources)))
    for table in report.tables:
        cov_row = f"  {TABLE_LABELS.get(table, table):<12}"
        for src in report.sources:
            cov_row += f"{report.coverage.get(table, {}).get(src, 0.0):>11.1f}%"
        print(cov_row)

    # 字段一致性
    print("\n  【关键字段一致性】(within 5%)")
    for table in report.tables:
        agreements = report.field_agreement.get(table, {})
        if not agreements:
            continue
        print(f"\n  {TABLE_LABELS.get(table, table)}:")
        sorted_fields = sorted(agreements.items(), key=lambda x: x[1], reverse=True)
        for field, rate in sorted_fields[:8]:  # 最多显示8个字段
            bar = "#" * int(rate / 10) + "." * (10 - int(rate / 10))
            status = "✓" if rate >= 80 else "✗"
            print(f"    {field:<30} [{bar}] {rate:5.1f}% {status}")

    # 跨源一致性
    print("\n  【跨源一致性矩阵】(within 5%)")
    for table in report.tables:
        pairs = report.cross_source_agreement.get(table, {})
        if not pairs:
            continue
        print(f"\n  {TABLE_LABELS.get(table, table)}:")
        for pair, rate in sorted(pairs.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(rate / 10) + "." * (10 - int(rate / 10))
            status = "✓" if rate >= 80 else "✗"
            print(f"    {pair:<25} [{bar}] {rate:5.1f}% {status}")

    # 汇总
    print("\n" + "-" * 70)
    s = report.summary
    print(f"  总计比对: {s.get('total_comparisons', 0)} 个字段")
    print(f"  容差内:   {s.get('within_tolerance_count', 0)} 个字段")
    print(f"  一致率:   {s.get('overall_agreement_pct', 0.0):.1f}%")
    print(f"  耗时:     {s.get('elapsed_seconds', 0):.1f}秒")
    print("=" * 70 + "\n")


def save_report(report: VerificationReport, output_path: str):
    """保存报告到JSON文件"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 转换 dataclass 为 dict（处理 DataFrame等不可序列化对象）
    report_dict = {
        "timestamp": report.timestamp,
        "total_symbols": report.total_symbols,
        "sampled_symbols": report.sampled_symbols,
        "tolerance": report.tolerance,
        "sources": report.sources,
        "tables": report.tables,
        "coverage": report.coverage,
        "field_agreement": report.field_agreement,
        "cross_source_agreement": report.cross_source_agreement,
        "symbol_results": report.symbol_results,
        "summary": report.summary,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    logger.info("报告已保存至: %s", output_path)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="数据质量验证：跨源财务数据比对",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/data/verify_data_quality.py --symbols 90 --output report.json
  python scripts/data/verify_data_quality.py --symbols 30 --tolerance 0.05
  python scripts/data/verify_data_quality.py --symbols 90 --tables income balance
        """,
    )
    parser.add_argument(
        "--symbols", "-n",
        type=int,
        default=90,
        help="采样股票数量 (默认: 90)",
    )
    parser.add_argument(
        "--tolerance", "-t",
        type=float,
        default=0.05,
        help="比对容差，默认 0.05 (5%%)",
    )
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=["income", "balance", "cashflow"],
        default=["income", "balance", "cashflow"],
        help="要验证的报表类型 (默认: income balance cashflow)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="输出JSON报告路径 (可选)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="输出详细日志",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    verifier = DataQualityVerifier(
        tolerance=args.tolerance,
        tables=args.tables,
    )

    report = verifier.run(target_symbols=args.symbols)
    print_report(report)

    if args.output:
        save_report(report, args.output)

    # 返回码：一致率 >= 80% 为成功
    if report.summary.get("overall_agreement_pct", 0) >= 80:
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
