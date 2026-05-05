#!/usr/bin/env python
"""API契约与类型安全审计"""

import inspect
import logging
from pathlib import Path
from typing import get_type_hints, Optional, Type

# Add repo root to path
repo_root = Path(__file__).parent.parent.parent
import sys
sys.path.insert(0, str(repo_root))

from analysis_v2.data.abstract_data_source import AbstractDataSource

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def import_adapter(module_name: str, class_name: str) -> Optional[Type]:
    """Import adapter class, handling missing dependencies gracefully"""
    try:
        module = __import__(f"analysis_v2.data.{module_name}", fromlist=[class_name])
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        logger.warning(f"Could not import {class_name}: {e}")
        return None


def audit_data_source_contract():
    """Audit data source implementations against AbstractDataSource"""
    logger.info("=" * 80)
    logger.info("数据来源契约审计")
    logger.info("=" * 80)

    # Get all abstract methods
    abstract_methods = set()
    for name, member in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
        if getattr(member, '__isabstractmethod__', False):
            abstract_methods.add(name)

    logger.info(f"抽象基类定义了 {len(abstract_methods)} 个抽象方法")

    # Adapter definitions: (display_name, module_name, class_name)
    adapter_defs = [
        ("BigQuantDataSource", "bigquant_data_adapter", "BigQuantDataSource"),
        ("JoinQuantDataSource", "joinquant_adapter", "JoinQuantDataSource"),
        ("JoinQuantCLIAdapter", "joinquant_cli_adapter", "JoinQuantCLIAdapter"),
        ("RiceQuantDataSource", "ricequant_adapter", "RiceQuantDataSource"),
        ("AKShareDataSource", "akshare_adapter", "AKShareDataSource"),
        ("TushareDataSource", "tushare_adapter", "TushareDataSource"),
        ("THSQuantDataSource", "thsquant_adapter", "THSQuantDataSource"),
        ("MockAdapter", "mock_adapter", "MockAdapter"),
        ("BaoStockDataSource", "baostock_adapter", "BaoStockDataSource"),
        ("EastMoneyDataSource", "eastmoney_adapter", "EastMoneyDataSource"),
        ("EFinanceDataSource", "efinance_adapter", "EFinanceDataSource"),
        ("LixingerDataSource", "lixinger_adapter", "LixingerDataSource"),
        ("TickflowDataSource", "tickflow_adapter", "TickflowDataSource"),
        ("Jk2btDataAdapter", "jk2bt_data_adapter", "Jk2btDataAdapter"),
    ]

    results = []

    for display_name, module_name, class_name in adapter_defs:
        adapter_cls = import_adapter(module_name, class_name)
        if adapter_cls is None:
            results.append({
                "adapter": display_name,
                "status": "skipped (import failed)",
                "total_methods": len(abstract_methods),
                "implemented": 0,
                "missing": 0,
                "missing_methods": [],
                "signature_mismatches": []
            })
            continue

        logger.info("\n" + "-" * 80)
        logger.info(f"检查适配器: {display_name}")
        logger.info("-" * 80)

        # Get implemented methods
        implemented = set()
        missing = set()
        signature_mismatches = []

        for method_name in abstract_methods:
            if hasattr(adapter_cls, method_name):
                implemented.add(method_name)
                # Check method signature
                abstract_sig = inspect.signature(getattr(AbstractDataSource, method_name))
                impl_sig = inspect.signature(getattr(adapter_cls, method_name))
                if str(abstract_sig) != str(impl_sig):
                    signature_mismatches.append({
                        "method": method_name,
                        "abstract": str(abstract_sig),
                        "implemented": str(impl_sig)
                    })
            else:
                missing.add(method_name)

        logger.info(f"已实现: {len(implemented)}/{len(abstract_methods)} 个方法")
        if missing:
            logger.warning(f"缺失: {sorted(list(missing))}")
        if signature_mismatches:
            logger.warning(f"签名不匹配: {len(signature_mismatches)}")
            for mismatch in signature_mismatches:
                logger.warning(f"  - {mismatch['method']}")
                logger.warning(f"    抽象: {mismatch['abstract']}")
                logger.warning(f"    实现: {mismatch['implemented']}")

        results.append({
            "adapter": display_name,
            "status": "checked",
            "total_methods": len(abstract_methods),
            "implemented": len(implemented),
            "missing": len(missing),
            "missing_methods": sorted(list(missing)),
            "signature_mismatches": signature_mismatches
        })

    return results


def audit_cache_interface():
    """Audit cache interface"""
    logger.info("\n" + "=" * 80)
    logger.info("缓存接口审计")
    logger.info("=" * 80)

    try:
        from analysis_v2.core.cache.manager import FactorCacheManager
        from analysis_v2.core.cache.store import FactorStore

        # Check FactorCacheManager methods
        mgr_methods = [name for name, _ in inspect.getmembers(FactorCacheManager, predicate=inspect.isfunction) if not name.startswith('_')]
        logger.info(f"FactorCacheManager 公开方法: {sorted(mgr_methods)}")

        # Check FactorStore methods
        store_methods = [name for name, _ in inspect.getmembers(FactorStore, predicate=inspect.isfunction) if not name.startswith('_')]
        logger.info(f"FactorStore 公开方法: {sorted(store_methods)}")

        # Check delegation
        logger.info("\n检查方法委托...")
        delegated = []
        for method_name in ["read", "read_range", "write_temp", "write", "get_date_dir", "delete", "close"]:
            if hasattr(FactorCacheManager, method_name):
                delegated.append(method_name)
        logger.info(f"FactorCacheManager 委托给 FactorStore 的方法: {sorted(delegated)}")

        return {
            "status": "checked",
            "manager_methods": mgr_methods,
            "store_methods": store_methods,
            "delegated_methods": delegated
        }
    except ImportError as e:
        logger.warning(f"Cache audit skipped: {e}")
        return {"status": "skipped (import failed)"}


def audit_return_types():
    """Audit return type consistency"""
    logger.info("\n" + "=" * 80)
    logger.info("返回类型一致性审计")
    logger.info("=" * 80)

    # Check AbstractDataSource method return types
    return_types = []
    for name, member in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
        if getattr(member, '__isabstractmethod__', False):
            try:
                hints = get_type_hints(member)
                return_hint = hints.get('return', 'Any')
                return_types.append({
                    "method": name,
                    "return_type": str(return_hint)
                })
            except Exception as e:
                logger.warning(f"Could not get type hints for {name}: {e}")

    logger.info(f"抽象基类返回类型:")
    for rt in sorted(return_types, key=lambda x: x['method']):
        logger.info(f"  {rt['method']} -> {rt['return_type']}")

    return return_types


def main():
    """Run all audits"""
    data_source_results = audit_data_source_contract()
    cache_results = audit_cache_interface()
    return_type_results = audit_return_types()

    # Generate report
    report_path = repo_root / "docs" / f"api-contract-audit-2026-05-02-0520.md"
    report_path.parent.mkdir(exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# API契约与类型安全审计报告\n\n")
        f.write(f"> 生成时间: 2026-05-02 05:20\n\n")

        f.write("## 1. 数据来源契约审计\n\n")
        for result in data_source_results:
            f.write(f"### {result['adapter']}\n\n")
            if result['status'] != 'checked':
                f.write(f"- 状态: {result['status']}\n\n")
                continue
            f.write(f"- 总方法数: {result['total_methods']}\n")
            f.write(f"- 已实现: {result['implemented']}\n")
            f.write(f"- 缺失: {result['missing']}\n")
            if result['missing_methods']:
                f.write(f"  - 缺失方法: {', '.join(result['missing_methods'])}\n")
            if result['signature_mismatches']:
                f.write(f"- 签名不匹配: {len(result['signature_mismatches'])}\n")
            f.write("\n")

        f.write("## 2. 缓存接口审计\n\n")
        if cache_results['status'] != 'checked':
            f.write(f"- 状态: {cache_results['status']}\n\n")
        else:
            f.write(f"- FactorCacheManager 公开方法: {', '.join(sorted(cache_results['manager_methods']))}\n\n")
            f.write(f"- FactorStore 公开方法: {', '.join(sorted(cache_results['store_methods']))}\n\n")
            f.write(f"- 委托方法: {', '.join(sorted(cache_results['delegated_methods']))}\n\n")

        f.write("## 3. 返回类型一致性\n\n")
        for rt in sorted(return_type_results, key=lambda x: x['method']):
            f.write(f"- `{rt['method']}` -> `{rt['return_type']}`\n")

    logger.info(f"\n报告已生成: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
