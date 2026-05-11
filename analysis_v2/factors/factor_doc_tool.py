#!/usr/bin/env python3
"""
因子详情生成与管理工具
"""

import ast
from pathlib import Path

FACTORS_DIR = Path(__file__).parent


def parse_file(file_path: Path) -> tuple[str | None, list[dict]]:
    """
    解析一个因子文件，提取模块文档字符串和所有因子信息

    Returns:
        (module_docstring, [factor_info_dict, ...])
    """
    with open(file_path, encoding="utf-8") as f:
        content = f.read()

    tree = ast.parse(content)

    # 获取模块文档字符串
    module_docstring = ast.get_docstring(tree)

    factors = []

    # 遍历 AST 查找 Factor 类定义
    for node in ast.walk(tree):
        # 查找使用 FactorRegistry.register 装饰器的类
        if isinstance(node, ast.ClassDef):
            # 检查是否有 FactorBase 作为父类
            has_factor_base = False
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == "FactorBase":
                    has_factor_base = True
                    break

            # 检查装饰器
            is_registered = False
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call):
                    if hasattr(decorator.func, "id"):
                        if decorator.func.id == "register":
                            is_registered = True
                            break
                    elif (
                        isinstance(decorator.func, ast.Attribute)
                        and decorator.func.attr == "register"
                    ):
                        is_registered = True
                        break
                elif (
                    isinstance(decorator, ast.Attribute)
                    and decorator.attr == "register"
                ):
                    is_registered = True
                    break

            if not (has_factor_base or is_registered):
                continue

            # 提取类属性
            factor_info = {
                "class_name": node.name,
                "name": "",
                "category": "",
                "description": "",
                "detail": "",
                "has_detail": False,
                "line_no": node.lineno,
            }

            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            if target.id == "name" and isinstance(
                                item.value, ast.Constant
                            ):
                                factor_info["name"] = item.value.value
                            elif target.id == "category" and isinstance(
                                item.value, ast.Constant
                            ):
                                factor_info["category"] = item.value.value
                            elif target.id == "description" and isinstance(
                                item.value, ast.Constant
                            ):
                                factor_info["description"] = item.value.value
                            elif target.id == "detail":
                                factor_info["has_detail"] = True
                                if isinstance(item.value, ast.Constant):
                                    factor_info["detail"] = item.value.value
                                elif isinstance(item.value, ast.Tuple):
                                    # 处理多行字符串元组拼接
                                    parts = []
                                    for val in item.value.elts:
                                        if isinstance(val, ast.Constant):
                                            parts.append(val.value)
                                    factor_info["detail"] = "".join(parts)

            factors.append(factor_info)

    return module_docstring, factors


def generate_detail_draft(factor: dict, file_path: Path) -> str:
    """
    为一个因子生成 detail 草稿
    """
    name = factor["name"]
    desc = factor["description"]
    category = factor["category"]

    # 根据因子名称和描述智能生成
    data_source = "OHLCV"
    method = f"基于价格/成交量等数据计算{desc}"
    meaning = f"用于捕捉{desc}效应"
    interpretation = "因子值的含义需结合具体使用场景解读"
    missing = "数据缺失时返回空 Series"
    usage = f"适用于{category}类策略，建议与其他因子组合使用"

    # 尝试读取文件内容，看 compute 方法获取更多信息
    try:
        with open(file_path, encoding="utf-8") as f:
            content = f.read()

        # 简单模式匹配推断数据源
        if "get_stock_daily" in content:
            data_source = "日线行情(OHLCV)"
        elif "get_financial_indicator" in content or "financial" in name.lower():
            data_source = "财务指标"
        elif "valuation" in name.lower() or "market_cap" in content:
            data_source = "估值数据"
        elif "turnover" in name.lower() or "volume" in name.lower():
            data_source = "成交量/换手率"
        elif "dividend" in name.lower():
            data_source = "分红数据"
        elif "shareholder" in name.lower():
            data_source = "股东户数数据"

    except Exception:
        pass

    # 针对技术指标特殊处理
    if "ma" in name.lower() or "MA" in name:
        method = f"计算移动平均线（{name}）"
        meaning = "用于判断趋势方向和支撑阻力位"
        interpretation = "价格在均线上方为强势，下方为弱势"
    elif "ema" in name.lower() or "EMA" in name:
        method = f"计算指数移动平均线（{name}）"
        meaning = "对近期价格变化更敏感，用于追踪短期趋势"
    elif "macd" in name.lower() or "MACD" in name:
        method = "计算MACD指标（DIF、DEA、柱状图）"
        meaning = "用于识别趋势转折和动量变化"
        interpretation = "DIF上穿DEA为金叉（看多），下穿为死叉（看空）"
    elif "rsi" in name.lower() or "RSI" in name:
        method = "计算相对强弱指标（RSI）"
        meaning = "用于判断超买超卖状态"
        interpretation = "RSI&gt;70超买，&lt;30超卖"
    elif "boll" in name.lower() or "BOLL" in name:
        method = "计算布林带（上轨、中轨、下轨）"
        meaning = "用于衡量价格波动范围和相对位置"
        interpretation = "价格突破上轨可能超买，跌破下轨可能超卖"
    elif "atr" in name.lower() or "ATR" in name:
        method = "计算平均真实波幅（ATR）"
        meaning = "用于衡量市场波动性"
        interpretation = "ATR越大，波动越剧烈"
    elif "roc" in name.lower() or "ROC" in name:
        method = "计算变动速率指标"
        meaning = "用于衡量价格变化的速度和动量"
        interpretation = "正值为上升动量，负值为下降动量"
    elif "bias" in name.lower() or "BIAS" in name:
        method = "计算乖离率"
        meaning = "用于衡量价格与均线的偏离程度"
        interpretation = "正乖离过大可能回调，负乖离过大可能反弹"
    elif "momentum" in name.lower() or "MOM" in name:
        method = "计算动量指标"
        meaning = "用于捕捉价格延续性效应"
        interpretation = "高动量通常意味着趋势延续"
    elif "turnover" in name.lower():
        method = "计算换手率（滚动平均）"
        meaning = "用于衡量股票流动性和交易活跃度"
        interpretation = "高换手率常伴随高波动和动量效应"
    elif "vol" in name.lower() or "volume" in name.lower():
        data_source = "成交量数据"
        method = "基于成交量计算"
        meaning = "用于分析量价关系"
    elif "dividend" in name.lower() or "yield" in name.lower():
        data_source = "分红与市值数据"
        meaning = "用于衡量股息回报水平"
        interpretation = "高股息率通常对应价值风格"
    elif "shareholder" in name.lower():
        meaning = "用于分析筹码集中程度"
        interpretation = "股东户数减少常被解读为利好（筹码集中）"

    # 生成 detail
    detail = (
        f"数据来源：从 self.data_source 获取 {data_source} 数据\n"
        f"构造/计算方法：{method}\n"
        f"经济含义：{meaning}\n"
        f"符号处理/解读：{interpretation}\n"
        f"缺失处理：{missing}\n"
        f"使用场景/局限：{usage}\n"
    )

    return detail


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="因子详情管理工具")
    parser.add_argument("files", nargs="*", help="要处理的文件")
    parser.add_argument("--list", "-l", action="store_true", help="列出所有因子信息")
    parser.add_argument(
        "--generate", "-g", action="store_true", help="生成 detail 草稿"
    )

    args = parser.parse_args()

    if not args.files:
        # 默认处理所有 .py 文件
        py_files = sorted(FACTORS_DIR.glob("*.py"))
        # 过滤掉非因子文件
        exclude_files = {
            "base.py",
            "factory.py",
            "pipeline.py",
            "batch_compute.py",
            "preprocess.py",
            "processors.py",
            "constants.py",
            "task_plan.py",
            "factor_doc_tool.py",
        }
        args.files = [
            f
            for f in py_files
            if f.name not in exclude_files and not f.name.startswith("run_")
        ]
    else:
        args.files = [
            Path(f) if Path(f).is_absolute() else FACTORS_DIR / f for f in args.files
        ]

    if args.list:
        print("=" * 120)
        print(
            f"{'文件':&lt;30} {'因子名':&lt;30} {'类别':&lt;15} {'有detail?':&lt;10} {'描述'}"
        )
        print("=" * 120)

        total = 0
        with_detail = 0

        for file_path in args.files:
            if not file_path.exists():
                continue
            try:
                module_doc, factors = parse_file(file_path)
                for factor in factors:
                    total += 1
                    if factor["has_detail"]:
                        with_detail += 1
                    print(
                        f"{file_path.name:&lt;30} "
                        f"{factor['name']:&lt;30} "
                        f"{factor['category']:&lt;15} "
                        f"{'✓' if factor['has_detail'] else '✗':&lt;10} "
                        f"{factor['description'][:50]}..."
                    )
            except Exception as e:
                print(f"Error parsing {file_path}: {e}")

        print("=" * 120)
        print(
            f"总计: {total} 个因子, 已有 detail: {with_detail} 个, 待添加: {total - with_detail} 个"
        )

    elif args.generate:
        print("开始生成 detail 草稿...")
        for file_path in args.files:
            if not file_path.exists():
                continue
            try:
                module_doc, factors = parse_file(file_path)
                needs_update = [f for f in factors if not f["has_detail"] and f["name"]]
                if needs_update:
                    print(f"\n{file_path.name}: 需更新 {len(needs_update)} 个因子")
                    for factor in needs_update:
                        print(f"  - {factor['name']}: {factor['description']}")
                        # 这里只是展示，实际修改文件会在后续agent中完成
            except Exception as e:
                print(f"Error processing {file_path}: {e}")


if __name__ == "__main__":
    main()
