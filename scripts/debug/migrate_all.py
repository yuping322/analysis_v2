"""完成 financials.py 所有因子迁移。
运行: python3 scripts/debug/migrate_all.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FACTORS_PATH = Path("analysis_v2/factors/financials.py")


def find_cls_block(source: str, reg_key: str) -> tuple[int, int, str] | None:
    """Find (class_start, class_end, class_name) for given registration key."""
    # Try multi-line format first: @FactorRegistry.register(\n  "key"
    patterns = [
        f'@FactorRegistry.register(\n    "{reg_key}"',
        f'@FactorRegistry.register(\n    "{reg_key}',
        f'@FactorRegistry.register("{reg_key}"',
    ]
    idx = -1
    for p in patterns:
        i = source.find(p)
        if i >= 0:
            idx = i
            break
    if idx < 0:
        return None
    
    # Find the class declaration after the registration
    rest = source[idx:]
    cls_match = re.search(r'\nclass (\w+)\(', rest)
    if not cls_match:
        return None
    
    cls_start = idx + cls_match.start() + 1
    name = cls_match.group(1)
    
    # Find end: next @FactorRegistry.register or \nclass (not in string)
    rest2 = source[cls_start:]
    next_reg = rest2.find('@FactorRegistry.register("')
    next_reg2 = rest2.find("@FactorRegistry.register('")
    next_cls = rest2.find('\nclass ')
    
    ends = []
    if next_reg > 0: ends.append(next_reg)
    if next_reg2 > 0: ends.append(next_reg2)
    if next_cls > 0: ends.append(next_cls)
    if not ends:
        return None
    
    cls_end = cls_start + min(ends)
    # Trim trailing whitespace
    while cls_end > cls_start and source[cls_end-1] in '\n\r ':
        cls_end -= 1
    
    return cls_start, cls_end, name


def replace_cls(source: str, reg_key: str, new_text: str) -> str:
    block = find_cls_block(source, reg_key)
    if block is None:
        print(f"  NOT FOUND: {reg_key}")
        return source
    start, end, name = block
    print(f"  OK: {name} ({reg_key})")
    return source[:start] + new_text + source[end:]


def main():
    source = FACTORS_PATH.read_text()
    
    # === TEMPLATE MIGRATIONS ===
    # Each: (reg_key, new_prefix_lines)
    # new_prefix must include class declaration + ClassVars + name + category
    # detail, description will be preserved from original
    
    migrated = 0
    
    migrations = [
        # TTM Income → FinancialIncomeCubeTTM
        ('operating_revenue_ttm', 'class OperatingRevenueTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "operating_revenue"\n'),
        ('net_profit_ttm', 'class NetProfitTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "net_profit"\n'),
        ('administration_expense_ttm', 'class AdministrationExpenseTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "admin_expense"\n'),
        ('operating_cost_ttm', 'class OperatingCostTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "operating_cost"\n'),
        ('operating_profit_ttm', 'class OperatingProfitTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "operating_profit"\n'),
        ('sale_expense_ttm', 'class SaleExpenseTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "sale_expense"\n'),
        ('financial_expense_ttm', 'class FinancialExpenseTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "financial_expense"\n'),
        ('total_operating_cost_ttm', 'class TotalOperatingCostTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "total_operating_cost"\n'),
        ('total_operating_revenue_ttm', 'class TotalOperatingRevenueTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "total_revenue"\n'),
        ('total_profit_ttm', 'class TotalProfitTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "total_profit"\n'),
        ('value_change_profit_ttm', 'class ValueChangeProfitTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "fair_value_change_income"\n'),
        ('asset_impairment_loss_ttm', 'class AssetImpairmentLossTTMFactor(FinancialIncomeCubeTTM):\n    _income_suffix = "asset_impairment_loss"\n'),
        
        # CF TTM → FinancialCashflowCubeTTM
        ('goods_sale_and_service_render_cash_ttm', 'class GoodsSaleCashTTMFactor(FinancialCashflowCubeTTM):\n    _cf_suffix = "goods_sale_cash"\n'),
        ('net_finance_cash_flow_ttm', 'class NetFinanceCashFlowTTMFactor(FinancialCashflowCubeTTM):\n    _cf_suffix = "financing_cash_flow"\n'),
        ('net_invest_cash_flow_ttm', 'class NetInvestCashFlowTTMFactor(FinancialCashflowCubeTTM):\n    _cf_suffix = "investing_cash_flow"\n'),
        ('net_operate_cash_flow_ttm', 'class NetOperateCashFlowTTMFactor(FinancialCashflowCubeTTM):\n    _cf_suffix = "operating_cash_flow"\n'),
        
        # Passthrough
        ('OperateNetIncome', 'class OperateNetIncomeFactor(FinancialCubePassthroughFactor):\n    _financial_field = "income_operate_net_income"\n'),
        ('adjusted_profit', 'class AdjustedProfitFactor(FinancialCubePassthroughFactor):\n    _financial_field = "income_adjusted_net_profit"\n'),
        
        # Dual Fallback TTM
        ('np_parent_company_owners_ttm', 'class NpParentCompanyOwnersTTMFactor(FinancialIncomeCubeTTMDualFallback):\n    _suffix_primary = "net_profit_parent"\n    _suffix_fallback = "net_profit"\n'),
        
        # PerShare
        ('capital_reserve_fund_per_share', 'class CapitalReserveFundPerShareFactor(FinancialCubePassthroughPerShareFactor):\n    _financial_field = "capital_reserve_fund"\n'),
        ('retained_profit_per_share', 'class RetainedProfitPerShareFactor(FinancialCubePassthroughPerShareFactor):\n    _financial_field = "retained_profit"\n'),
        ('surplus_reserve_fund_per_share', 'class SurplusReserveFundPerShareFactor(FinancialCubePassthroughPerShareFactor):\n    _financial_field = "surplus_reserve_fund"\n'),
        ('total_operating_revenue_per_share', 'class TotalOperatingRevenuePerShareFactor(FinancialCubePassthroughPerShareFactor):\n    _financial_field = "income_total_revenue"\n'),
        ('operating_profit_per_share', 'class OperatingProfitPerShareFactor(FinancialCubePassthroughPerShareFactor):\n    _financial_field = "income_operating_profit"\n'),
        ('operating_revenue_per_share', 'class OperatingRevenuePerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):\n    _primary_field = "income_operating_revenue"\n    _fallback_field = "income_total_revenue"\n'),
        
        # PerShare Dual Fallback
        ('adjusted_profit_per_share', 'class AdjustedProfitPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):\n    _primary_field = "income_adjusted_net_profit"\n    _fallback_field = "income_net_profit"\n'),
        ('cash_and_equivalents_per_share', 'class CashAndEquivalentsPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):\n    _primary_field = "cash_equivalents"\n    _fallback_field = "monetary_fund"\n'),
        ('net_asset_per_share', 'class NetAssetPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):\n    _primary_field = "equity_parent"\n    _fallback_field = "total_equity"\n'),
        ('net_assets_per_share', 'class NetAssetsPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):\n    _primary_field = "net_assets_per_share"\n    _fallback_field = "total_equity"\n    _primary_is_ratio = True\n'),
        
        # TTM PerShare Dual Fallback
        ('eps_ttm', 'class EPSTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):\n    _field_primary = "income_net_profit_parent"\n    _field_fallback = "income_net_profit"\n'),
        ('operating_revenue_per_share_ttm', 'class OperatingRevenuePerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):\n    _field_primary = "income_operating_revenue"\n    _field_fallback = "income_total_revenue"\n'),
        ('total_operating_revenue_per_share_ttm', 'class TotalOperatingRevenuePerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):\n    _field_primary = "income_total_revenue"\n    _field_fallback = "income_operating_revenue"\n'),
        ('cashflow_per_share_ttm', 'class CashflowPerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):\n    _field_primary = "cf_net_increase_cash"\n    _field_fallback = "cf_operating_cash_flow"\n'),
        
        # TTM PerShare
        ('operating_profit_per_share_ttm', 'class OperatingProfitPerShareTTMFactor(FinancialIncomeCubeTTMPerShareFactor):\n    _income_suffix = "operating_profit"\n'),
        
        # YoY
        ('inc_net_profit_yoy', 'class IncNetProfitYOYFactor(FinancialCubeYoYGrowthFactor):\n    _financial_field = "income_net_profit"\n'),
        ('inc_op_profit_yoy', 'class IncOpProfitYOYFactor(FinancialCubeYoYGrowthFactor):\n    _financial_field = "income_operating_profit"\n'),
        ('inc_revenue_yoy', 'class IncRevenueYOYFactor(FinancialCubeYoYGrowthFactor):\n    _financial_field = "income_operating_revenue"\n'),
        
        # YoY Dual Fallback
        ('inc_total_revenue_yoy', 'class IncTotalRevenueYOYFactor(FinancialIncomeCubeYoYGrowthDualFallback):\n    _growth_suffix_primary = "total_revenue"\n    _growth_suffix_fallback = "operating_revenue"\n'),
        
        # PanelYield
        ('net_profit_margin_q', 'class NetProfitRatioFactor(FinancialCubePanelYieldFactor):\n    _num_field = "income_net_profit"\n    _den_field = "income_total_revenue"\n    _multiply_100 = True\n'),
        
        # ROA/ROE TTM
        ('roa_ttm', 'class ROATTMFactor(FinancialCubeTTMOverBalanceAvgFactor):\n    _income_suffix = "net_profit"\n    _balance_field = "total_assets"\n'),
        ('roa_ebit_ttm', 'class ROAEBITTTMFactor(FinancialCubeTTMOverBalanceAvgFactor):\n    _income_suffix = "operating_profit"\n    _balance_field = "total_assets"\n'),
    ]
    
    for reg_key, new_prefix in migrations:
        source = replace_cls(source, reg_key, new_prefix)
    
    print(f"\nTemplate migrations done")
    
    # Write and check
    FACTORS_PATH.write_text(source)
    
    try:
        ast.parse(source)
        print("Syntax: OK")
    except SyntaxError as e:
        print(f"Syntax error: {e}")
        sys.exit(1)
    
    classes = re.findall(r'class (\w+)\(([^)]+)\):', source)
    fb = sum(1 for _, p in classes if p.strip() == 'FactorBase')
    done = len(classes) - fb
    print(f"\n=== {done}/{len(classes)} migrated ===")
    if fb:
        for n, p in classes:
            if p.strip() == 'FactorBase':
                print(f"  REMAINS: {n}")


if __name__ == "__main__":
    main()
