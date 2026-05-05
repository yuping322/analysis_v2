#!/usr/bin/env python3
"""检查所有数据源实现类是否符合 AbstractDataSource 接口契约"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import sys
import importlib
import inspect
from typing import Dict, List, Tuple, Any
from abc import ABC

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis_v2.data.abstract_data_source import AbstractDataSource


def get_adapter_files() -> List[str]:
    """获取所有数据源适配器文件"""
    data_dir = os.path.join(os.path.dirname(__file__), 'analysis_v2', 'data')
    adapter_files = []
    for filename in os.listdir(data_dir):
        if filename.endswith('_adapter.py') and filename != 'abstract_data_source.py':
            adapter_files.append(filename)
    return adapter_files


def get_abstract_methods() -> Dict[str, inspect.Signature]:
    """获取 AbstractDataSource 定义的所有抽象方法"""
    abstract_methods = {}
    for name, member in inspect.getmembers(AbstractDataSource):
        if inspect.isfunction(member) and getattr(member, '__isabstractmethod__', False):
            sig = inspect.signature(member)
            abstract_methods[name] = sig
    return abstract_methods


def check_class_implements_interface(
    cls: type,
    abstract_methods: Dict[str, inspect.Signature]
) -> Tuple[List[str], List[str], List[str]]:
    """
    检查一个类是否实现了所有抽象方法

    Returns:
        (missing_methods, signature_mismatches, extra_methods)
    """
    missing_methods = []
    signature_mismatches = []
    extra_methods = []

    # 获取该类定义的所有方法
    class_methods = {}
    for name, member in inspect.getmembers(cls):
        if inspect.isfunction(member) or inspect.ismethod(member):
            if not name.startswith('_'):  # 只看公共方法
                class_methods[name] = member

    # 检查是否有缺失的方法
    for method_name in abstract_methods:
        if method_name not in class_methods:
            missing_methods.append(method_name)

    # 检查方法签名是否匹配
    for method_name, abstract_sig in abstract_methods.items():
        if method_name in class_methods:
            try:
                impl_sig = inspect.signature(class_methods[method_name])
                # 检查参数数量和类型（简化版检查）
                abstract_params = list(abstract_sig.parameters.keys())
                impl_params = list(impl_sig.parameters.keys())

                # 允许实现有额外的参数（只要有默认值）
                # 但必须包含所有抽象方法的参数
                if not all(p in impl_params for p in abstract_params):
                    signature_mismatches.append(
                        f"{method_name}: 参数不匹配 - 抽象方法有 {abstract_params}, 实现有 {impl_params}"
                    )
            except Exception as e:
                signature_mismatches.append(f"{method_name}: 无法获取签名 - {e}")

    # 检查是否有额外的方法（可选，不强制）
    for method_name in class_methods:
        if method_name not in abstract_methods:
            extra_methods.append(method_name)

    return missing_methods, signature_mismatches, extra_methods


def main():
    print("=" * 80)
    print("数据源契约一致性检查")
    print("=" * 80)

    # 获取抽象方法
    abstract_methods = get_abstract_methods()
    print(f"\nAbstractDataSource 定义了 {len(abstract_methods)} 个抽象方法:")
    for name in sorted(abstract_methods.keys()):
        print(f"  - {name}")

    # 获取适配器文件
    adapter_files = get_adapter_files()
    print(f"\n发现 {len(adapter_files)} 个数据源适配器:")
    for filename in adapter_files:
        print(f"  - {filename}")

    # 检查每个适配器
    results = {}
    for filename in adapter_files:
        module_name = filename[:-3]  # 去掉 .py
        full_module_name = f"analysis_v2.data.{module_name}"

        try:
            module = importlib.import_module(full_module_name)

            # 查找继承自 AbstractDataSource 的类
            adapter_class = None
            for name, member in inspect.getmembers(module):
                if (inspect.isclass(member) and
                    issubclass(member, AbstractDataSource) and
                    member != AbstractDataSource):
                    adapter_class = member
                    break

            if adapter_class:
                print(f"\n--- 检查 {adapter_class.__name__} ---")
                missing, mismatches, extra = check_class_implements_interface(
                    adapter_class, abstract_methods
                )

                if missing:
                    print(f"  ❌ 缺失 {len(missing)} 个方法:")
                    for m in missing:
                        print(f"     - {m}")

                if mismatches:
                    print(f"  ⚠️  {len(mismatches)} 个签名不匹配:")
                    for m in mismatches:
                        print(f"     - {m}")

                if extra:
                    print(f"  ℹ️  {len(extra)} 个额外方法（非问题）:")
                    for m in extra[:5]:  # 只显示前5个
                        print(f"     - {m}")
                    if len(extra) > 5:
                        print(f"     ... 还有 {len(extra) - 5} 个")

                if not missing and not mismatches:
                    print(f"  ✅ 通过")

                results[adapter_class.__name__] = {
                    'missing': missing,
                    'mismatches': mismatches,
                    'extra': extra,
                    'pass': not missing and not mismatches
                }
            else:
                print(f"\n⚠️ {filename} 中没有找到继承自 AbstractDataSource 的类")

        except Exception as e:
            print(f"\n❌ 无法检查 {filename}: {e}")
            import traceback
            traceback.print_exc()

    # 汇总
    print("\n" + "=" * 80)
    print("检查汇总")
    print("=" * 80)

    total = len(results)
    passed = sum(1 for r in results.values() if r['pass'])
    failed = total - passed

    print(f"\n总适配器: {total}")
    print(f"通过: {passed}")
    print(f"失败: {failed}")

    if failed > 0:
        print("\n失败的适配器:")
        for name, result in results.items():
            if not result['pass']:
                print(f"  - {name}: {len(result['missing'])} 缺失, {len(result['mismatches'])} 不匹配")
        sys.exit(1)
    else:
        print("\n✅ 所有适配器均符合接口契约！")
        sys.exit(0)


if __name__ == '__main__':
    main()
