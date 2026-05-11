"""
简单的因子统计脚本
"""

import os
import re
from os.path import join

FACTORS_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    files_to_check = [
        "events.py",
        "technical.py",
        "momentum.py",
        "style_value.py",
        "style_growth.py",
        "style_quality.py",
        "volume.py",
        "volume_extended.py",
        "volatility_extended.py",
        "financials.py",
        "risk.py",
        "analyst.py",
        "technical_talib.py",
        "intraday.py",
        "intraday_pattern.py",
        "intraday_price_volume.py",
        "intraday_volatility.py",
        "intraday_autocorr.py",
        "intraday_distribution.py",
        "money_flow.py",
        "sentiment.py",
        "northbound.py",
        "news_sentiment_factor.py",
        "qlib_factors.py",
        "qlib_alpha.py",
        "gs_quant_factors.py",
        "champion_factors.py",
        "ai_gen_factors.py",
        "barra.py",
        "industry.py",
        "macro.py",
        "price_position.py",
        "candlestick.py",
        "signal_factors.py",
        "return_derived.py",
        "trend_efficiency.py",
        "compound.py",
        "custom.py",
    ]

    total_factors = 0
    factors_with_detail = 0
    file_stats = {}

    print("=" * 120)
    print(
        "%-30s %-30s %-15s %-10s %s" % ("文件", "因子名", "类别", "有detail?", "描述")
    )
    print("=" * 120)

    for filename in files_to_check:
        filepath = join(FACTORS_DIR, filename)
        if not os.path.exists(filepath):
            continue

        with open(filepath, encoding="utf-8") as f:
            content = f.read()

        # 统计这个文件
        file_factors = 0
        file_detail = 0

        # 查找所有 class 定义
        class_pattern = re.compile(
            r"class\s+(\w+Factor)\s*\([^)]*\):\s*"
            r"(?:\"\"\"[\s\S]*?\"\"\"|\'\'\'[\s\S]*?\'\'\')?\s*"
            r'(name\s*=\s*[\'"]([^\'"]+)[\'"])?\s*'
            r'(category\s*=\s*[\'"]([^\'"]+)[\'"])?\s*'
            r'(description\s*=\s*[\'"]([^\'"]+)[\'"])?\s*'
            r"(detail\s*=)?",
            re.MULTILINE,
        )

        # 简单的逐行扫描更可靠
        lines = content.split("\n")
        i = 0
        current_factor = None

        while i < len(lines):
            line = lines[i]

            # 检查是否是 Factor 类定义
            if re.match(r"^@FactorRegistry\.register", line) or re.match(
                r"^class\s+\w+.*Factor", line
            ):
                # 收集这个类的信息
                factor_name = ""
                category = ""
                description = ""
                has_detail = False

                # 向前找装饰器获取名称（如果有）
                j = i
                while j >= 0 and j > i - 10:
                    dec_line = lines[j]
                    m = re.search(
                        r'@FactorRegistry\.register\s*\(\s*[\'"]([^\'"]+)[\'"]',
                        dec_line,
                    )
                    if m:
                        factor_name = m.group(1)
                        break
                    j -= 1

                # 向后扫描类的属性
                j = i
                while j < len(lines) and j < i + 50:
                    attr_line = lines[j]

                    if not factor_name:
                        m = re.search(r'^\s*name\s*=\s*[\'"]([^\'"]+)[\'"]', attr_line)
                        if m:
                            factor_name = m.group(1)

                    if not category:
                        m = re.search(
                            r'^\s*category\s*=\s*[\'"]([^\'"]+)[\'"]', attr_line
                        )
                        if m:
                            category = m.group(1)

                    if not description:
                        m = re.search(
                            r'^\s*description\s*=\s*[\'"]([^\'"]+)[\'"]', attr_line
                        )
                        if m:
                            description = m.group(1)

                    if re.search(r"^\s*detail\s*=", attr_line):
                        has_detail = True

                    # 遇到下一个类或装饰器就停止
                    if j > i + 5 and (
                        re.match(r"^class\s+", attr_line) or re.match(r"^@", attr_line)
                    ):
                        break

                    j += 1

                if factor_name:
                    total_factors += 1
                    file_factors += 1
                    if has_detail:
                        factors_with_detail += 1
                        file_detail += 1

                    print(
                        "%-30s %-30s %-15s %-10s %s"
                        % (
                            filename,
                            factor_name,
                            category,
                            "✓" if has_detail else "✗",
                            (description[:50] + "...")
                            if len(description) > 50
                            else description,
                        )
                    )

                # 跳到类结束位置
                i = j

            i += 1

        if file_factors > 0:
            file_stats[filename] = (file_factors, file_detail)

    print("=" * 120)
    print(
        "总计: %d 个因子, 已有 detail: %d 个, 待添加: %d 个"
        % (total_factors, factors_with_detail, total_factors - factors_with_detail)
    )
    print("\n按文件统计:")
    for filename, (total, has_detail) in sorted(file_stats.items()):
        print("  %-30s: %3d 个因子, %3d 个已有 detail" % (filename, total, has_detail))


if __name__ == "__main__":
    main()
