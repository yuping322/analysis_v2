"""数据源优先级验证脚本

扫描所有 adapter 的实际实现（REAL vs STUB），
验证 router 中 _METHOD_PRIORITY 和 _DEFAULT_PRIORITY 的配置是否合理。
"""

import ast
import inspect
import logging
from typing import Dict, List, Tuple

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# 1. 静态扫描 adapter 方法实现
# =============================================================================

ADAPTER_MODULES = {
    "eastmoney": "analysis_v2.data.eastmoney_adapter",
    "akshare": "analysis_v2.data.akshare_adapter",
    "lixinger": "analysis_v2.data.lixinger_adapter",
    "tushare": "analysis_v2.data.tushare_adapter",
    "efinance": "analysis_v2.data.efinance_adapter",
}


def classify_methods(adapter_name: str, module_path: str) -> Dict[str, str]:
    """扫描 adapter 中所有 get_ 方法，返回 {method_name: "REAL"|"STUB"}"""
    try:
        module = __import__(module_path, fromlist=[""])
        adapter_class = None
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and "DataSource" in name:
                adapter_class = obj
                break

        if adapter_class is None:
            return {}

        results = {}
        for method_name in dir(adapter_class):
            if not method_name.startswith("get_"):
                continue
            method = getattr(adapter_class, method_name)
            source = inspect.getsource(method)
            lines = [l.strip() for l in source.strip().split("\n")]
            # Strip docstring lines
            non_doc_lines = []
            in_docstring = False
            for line in lines:
                if '"""' in line or "'''" in line:
                    if in_docstring:
                        in_docstring = False
                        continue
                    else:
                        in_docstring = True
                        # Single-line docstring
                        if line.count('"""') == 2 or line.count("'''") == 2:
                            in_docstring = False
                        continue
                if not in_docstring and line:
                    non_doc_lines.append(line)

            body = " ".join(non_doc_lines)
            # Check for early return patterns in actual code
            if "return pd.DataFrame()" in body or "return []" in body or "return {}" in body:
                # Check if this is the ONLY return statement (pure STUB)
                return_count = body.count("return ")
                if return_count <= 2:  # 1-2 returns suggests STUB
                    results[method_name] = "STUB"
                else:
                    results[method_name] = "REAL"
            elif "raise NotImplementedError" in body:
                results[method_name] = "STUB"
            else:
                results[method_name] = "REAL"
        return results
    except Exception as e:
        logger.warning(f"Failed to scan {adapter_name}: {e}")
        return {}


def scan_all_adapters() -> Dict[str, Dict[str, str]]:
    """扫描所有 adapter，返回 {adapter_name: {method_name: status}}"""
    return {name: classify_methods(name, path) for name, path in ADAPTER_MODULES.items()}


# =============================================================================
# 2. 验证优先级配置
# =============================================================================

def validate_priority(implementations: Dict[str, Dict[str, str]], method_priority: Dict[str, List[str]], default_priority: Dict[str, List[str]]):
    """验证优先级：排第一的源必须有 REAL 实现"""
    issues = []
    warnings = []

    for method_name, sources in method_priority.items():
        if not sources:
            continue  # 空列表表示所有源都是 STUB，这是预期的

        first_source = sources[0]
        impl_status = implementations.get(first_source, {}).get(method_name, "MISSING")

        if impl_status == "STUB":
            issues.append(f"  {method_name}: 首选源 '{first_source}' 是 STUB!")
            # 打印该方法的完整实现情况
            impl_list = []
            for src in sources:
                status = implementations.get(src, {}).get(method_name, "MISSING")
                impl_list.append(f"{src}={status}")
            logger.info(f"    实现情况: {', '.join(impl_list)}")

        elif impl_status == "MISSING":
            warnings.append(f"  {method_name}: 首选源 '{first_source}' 未实现此方法")

    return issues, warnings


# =============================================================================
# 3. 生成建议
# =============================================================================

def generate_corrected_priority(implementations: Dict[str, Dict[str, str]], current_priority: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """根据实际实现生成建议的优先级"""
    all_sources = list(implementations.keys())
    corrected = {}

    for method_name, sources in current_priority.items():
        if not sources:
            corrected[method_name] = []
            continue

        # 按优先级排序，只保留有 REAL 实现的源
        real_sources = []
        for src in sources:
            status = implementations.get(src, {}).get(method_name, "MISSING")
            if status == "REAL":
                real_sources.append(src)

        if not real_sources:
            # 所有源都是 STUB
            corrected[method_name] = []
        else:
            # 保持原有相对顺序，只保留 REAL 源
            corrected[method_name] = real_sources

    return corrected


def print_summary(implementations: Dict[str, Dict[str, str]]):
    """打印各 adapter 实现统计"""
    print("\n" + "=" * 80)
    print("各 Adapter 实现统计")
    print("=" * 80)
    for adapter, methods in sorted(implementations.items()):
        real_count = sum(1 for s in methods.values() if s == "REAL")
        stub_count = sum(1 for s in methods.values() if s == "STUB")
        print(f"  {adapter:15s}: {real_count:3d} REAL, {stub_count:3d} STUB")


def print_recommendation_table(implementations: Dict[str, Dict[str, str]], current_priority: Dict[str, List[str]], corrected: Dict[str, List[str]]):
    """打印推荐优先级对比表"""
    print("\n" + "=" * 80)
    print("优先级对比 (当前 -> 建议)")
    print("=" * 80)
    for method_name in sorted(current_priority.keys()):
        curr = current_priority[method_name]
        corr = corrected.get(method_name, [])

        if not curr and not corr:
            continue

        # 检查是否有变化
        curr_str = ", ".join(curr[:3]) + ("..." if len(curr) > 3 else "") if curr else "(empty)"
        corr_str = ", ".join(corr[:3]) + ("..." if len(corr) > 3 else "") if corr else "(empty)"

        changed = curr != corr
        flag = " ***" if changed else ""
        print(f"  {method_name:35s}: {curr_str:45s} -> {corr_str}{flag}")


# =============================================================================
# 4. 实时数据验证（可选）
# =============================================================================

def test_live_data():
    """测试优先级路由逻辑是否正确（不依赖网络）"""
    print("\n" + "=" * 80)
    print("优先级路由逻辑验证")
    print("=" * 80)

    from analysis_v2.data.router import AutoDataSource, _METHOD_PRIORITY

    ds = AutoDataSource()

    # 验证：对于每个有非空优先级的方法，第一个源必须有该方法
    checked = 0
    ok = 0
    skipped = 0

    for method_name, sources in _METHOD_PRIORITY.items():
        if not sources:
            skipped += 1
            continue

        first = sources[0]
        source = ds._sources.get(first)
        if source is None:
            print(f"  SKIP {method_name}: 首选源 '{first}' 未初始化")
            continue

        has_method = hasattr(source, method_name) and callable(getattr(source, method_name, None))
        if has_method:
            ok += 1
        else:
            print(f"  FAIL {method_name}: 首选源 '{first}' 缺少此方法")

        checked += 1

    print(f"\n  检查了 {checked} 个方法，{ok} 个通过，{skipped} 个跳过（空优先级）")


# =============================================================================
# 主入口
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("数据源优先级验证")
    print("=" * 80)

    # 1. 扫描实现
    print("\n扫描各 adapter 实现情况...")
    implementations = scan_all_adapters()
    print_summary(implementations)

    # 2. 加载优先级配置
    from analysis_v2.data.router import _METHOD_PRIORITY, _DEFAULT_PRIORITY

    # 3. 验证
    print("\n验证 _METHOD_PRIORITY 配置...")
    issues, warnings = validate_priority(implementations, _METHOD_PRIORITY, _DEFAULT_PRIORITY)

    if issues:
        print(f"\n发现 {len(issues)} 个问题:")
        for issue in issues:
            print(issue)
    else:
        print("\n_METHOD_PRIORITY 配置正确，首选源均有 REAL 实现。")

    if warnings:
        print(f"\n{len(warnings)} 个警告:")
        for w in warnings:
            print(w)

    # 4. 生成建议
    corrected = generate_corrected_priority(implementations, _METHOD_PRIORITY)
    print_recommendation_table(implementations, _METHOD_PRIORITY, corrected)

    # 5. 实时验证
    try:
        test_live_data()
    except Exception as e:
        logger.warning(f"实时验证失败: {e}")
