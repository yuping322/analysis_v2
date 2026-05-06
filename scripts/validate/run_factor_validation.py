
"""
因子验证脚本 - 轻量级版本
只验证因子注册和基本结构，不依赖外部数据源
"""
import sys
import os
import random
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PRIORITY_P0 = "P0"
PRIORITY_P1 = "P1"
PRIORITY_P2 = "P2"


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info("Factor Validation Starting...")

    all_issues = []
    validation_results = []
    registry = None
    all_factors = []
    categories = []

    # First, test if we can import the factor system
    try:
        from analysis_v2.factors import FactorRegistry, FactorBase
        registry = FactorRegistry
        logger.info("FactorRegistry imported successfully")
    except Exception as e:
        logger.error(f"Failed to import FactorRegistry: {e}")
        all_issues.append({
            "priority": PRIORITY_P0,
            "type": "import_error",
            "factor": "N/A",
            "msg": f"Import failed: {str(e)}"
        })

    if registry is not None:
        # Trigger factor registration by trying to list them
        try:
            # Try listing to get all registered factors
            # Note: This might not list any if imports not triggered
            categories = registry.list_categories()
            logger.info(f"list_categories() returned {len(categories)} categories")

            # Let's try to manually importing factor modules to trigger registration
            try:
                from analysis_v2.factors import technical
                from analysis_v2.factors import style_value
                from analysis_v2.factors import financials
                logger.info("Factor modules imported")
            except Exception as e:
                logger.warning(f"Some factor modules failed to import: {e}")
                all_issues.append({
                    "priority": PRIORITY_P1,
                    "type": "module_import_warning",
                    "factor": "N/A",
                    "msg": f"Module import issue: {str(e)}"
                })

            categories = registry.list_categories()
            all_factors = registry.list_factors()
            logger.info(f"After import, found {len(all_factors)} factors in {len(categories)} categories")

        except Exception as e:
            logger.error(f"Error listing factors: {e}")
            all_issues.append({
                "priority": PRIORITY_P0,
                "type": "list_error",
                "factor": "N/A",
                "msg": f"Failed to list factors: {str(e)}"
            })

        # Sample factors to check
        random.seed(42)
        if len(all_factors) &gt; 0:
            if len(all_factors) &lt;= 20:
                sampled = all_factors
            else:
                sampled = random.sample(all_factors, 20)

            # Check each sampled factor
            for factor_name in sampled:
                logger.info(f"Checking factor: {factor_name}")
                factor_issues = []

                try:
                    factor = registry.get(factor_name)
                    category = getattr(factor, 'category', 'unknown')
                    description = getattr(factor, 'description', '')

                    # Basic checks
                    if not hasattr(factor, 'compute'):
                        factor_issues.append({
                            "priority": PRIORITY_P1,
                            "type": "missing_compute",
                            "msg": "Factor missing compute() method"
                        })

                    if not hasattr(factor, 'name'):
                        factor_issues.append({
                            "priority": PRIORITY_P2,
                            "type": "missing_name",
                            "msg": "Factor missing name attribute"
                        })

                    for issue in factor_issues:
                        issue['factor'] = factor_name
                        issue['category'] = category
                        issue['description'] = description
                        all_issues.append(issue)

                    validation_results.append({
                        "factor": factor_name,
                        "category": category,
                        "description": description,
                        "p0": sum(1 for i in factor_issues if i.get('priority') == PRIORITY_P0),
                        "p1": sum(1 for i in factor_issues if i.get('priority') == PRIORITY_P1),
                        "p2": sum(1 for i in factor_issues if i.get('priority') == PRIORITY_P2),
                        "total": len(factor_issues),
                        "exists": True
                    })

                except Exception as e:
                    issue = {
                        "priority": PRIORITY_P0,
                        "type": "load_error",
                        "factor": factor_name,
                        "msg": f"Failed to load factor: {str(e)}"
                    }
                    all_issues.append(issue)
                    validation_results.append({
                        "factor": factor_name,
                        "category": "unknown",
                        "description": "",
                        "p0": 1,
                        "p1": 0,
                        "p2": 0,
                        "total": 1,
                        "exists": False
                    })
        else:
            logger.warning("No factors found in registry")
            all_issues.append({
                "priority": PRIORITY_P2,
                "type": "no_factors",
                "factor": "N/A",
                "msg": "No factors registered"
            })

    # Generate report
    report_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "docs",
        f"factor_validation_{timestamp}.md"
    )
    os.makedirs(os.path.dirname(report_file), exist_ok=True)

    with open(report_file, "w") as f:
        f.write("# Factor Validation Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Overview\n\n")
        f.write(f"- Total factors found: {len(all_factors)}\n")
        f.write(f"- Categories found: {len(categories)}\n")
        if categories:
            f.write(f"  Categories: {', '.join(categories)}\n")
        f.write(f"- Sampled for validation: {len(validation_results)}\n\n")

        if validation_results:
            f.write("## Validation Results\n\n")
            f.write("| Factor | Category | P0 | P1 | P2 | Total | Status |\n")
            f.write("|--------|----------|----|----|----|-------|--------|\n")
            for r in validation_results:
                status = "OK" if r.get("total") == 0 else "Issues"
                f.write(f"| {r['factor']} | {r['category']} | {r['p0']} | {r['p1']} | {r['p2']} | {r['total']} | {status} |\n")
            f.write("\n")

        if all_issues:
            f.write("## Issues Found\n\n")
            for p in [PRIORITY_P0, PRIORITY_P1, PRIORITY_P2]:
                p_issues = [i for i in all_issues if i.get('priority') == p]
                if p_issues:
                    f.write(f"### {p} - {'Critical' if p == PRIORITY_P0 else 'Important' if p == PRIORITY_P1 else 'Minor'}}\n\n")
                    for i in p_issues:
                        f.write(f"- {i.get('factor', 'N/A')}: {i.get('type')} - {i.get('msg')}\n")
                    f.write("\n")
        else:
            f.write("## Issues Found\n\n")
            f.write("No issues found.\n\n")

        if all_factors:
            f.write("## All Registered Factors\n\n")
            for cat_factors = {}
            for factor_name in all_factors:
                try:
                    factor = registry.get(factor_name)
                    cat = getattr(factor, 'category', 'unknown')
                    if cat not in cat_factors:
                        cat_factors[cat] = []
                    cat_factors[cat].append(factor_name)
                except:
                    pass

            for cat in sorted(cat_factors.keys()):
                    f.write(f"### {cat}\n")
                    for factor_name in sorted(cat_factors[cat]):
                        f.write(f"- {factor_name}\n")
                    f.write("\n")

    logger.info(f"Report saved to: {report_file}")

    total_p0 = sum(1 for i in all_issues if i.get('priority') == PRIORITY_P0)
    logger.info(f"Validation complete. P0 issues: {total_p0}")

    print(f"\nReport available at: {report_file}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", f"factor_validation_{timestamp}.md")
        os.makedirs(os.path.dirname(report_file), exist_ok=True)
        with open(report_file, "w") as f:
            f.write("# Factor Validation Report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"Fatal Error: {str(e)}\n")
        print(f"Report saved to: {report_file}")
        sys.exit(1)
