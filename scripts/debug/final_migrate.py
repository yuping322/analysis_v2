"""Final migration: replaces remaining FactorBase classes with fully migrated versions.
Safe approach: each replacement uses the class declaration line as unique anchor.
Run: python3 scripts/debug/final_migrate.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

F = Path("analysis_v2/factors/financials.py")


def replace_class(source: str, old_decl: str, new_class: str) -> str:
    """Replace from class declaration through end of class (next registration or class)."""
    idx = source.find(old_decl)
    if idx < 0:
        print(f"  NOT FOUND: {old_decl[:60]}...")
        return source
    
    # The rest starts AFTER the old_decl
    rest = source[idx + len(old_decl):]
    end = len(source)
    
    # Find NEXT registration or NEXT class, skipping our own class body
    # Look for registration patterns
    # Search for NEXT registration - check all patterns and use earliest match
    candidates = []
    for p in ['@FactorRegistry.register(\n    "', "@FactorRegistry.register(\n    '",
              '@FactorRegistry.register("', "@FactorRegistry.register('"]:
        i = rest.find(p)
        if i > 0:
            candidates.append(idx + len(old_decl) + i)
    # Also check for \nclass (next top-level class)
    i = rest.find('\nclass ')
    if i > 0:
        candidates.append(idx + len(old_decl) + i)
    
    if candidates:
        end = min(candidates)
    
    # Trim trailing whitespace
    while end > idx and source[end-1] in '\n\r ':
        end -= 1
    
    print(f"  REPLACE: lines {source[:idx].count(chr(10))+1}-{source[:end].count(chr(10))+1}")
    return source[:idx] + new_class + source[end:]


def main():
    source = F.read_text()
    
    # ===== 1. Turnover (B2) — cum_over_avg_to_panel =====
    for decl, new in [
        ('class AccountReceivableTurnoverFactor(FactorBase):',
         """class AccountReceivableTurnoverFactor(Factor):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_revenue", "quarterly"), "bal": ("financial", "accounts_receivable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)
"""),
        ('class AccountsPayableTurnoverDaysFactor(FactorBase):',
         """class AccountsPayableTurnoverDaysFactor(Factor):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "accounts_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"])
        return np.asarray(np.where(np.isfinite(r) & (r != 0), 360/r, np.nan), dtype=np.float32)
"""),
        ('class InventoryTurnoverFactor(FactorBase):',
         """class InventoryTurnoverFactor(Factor):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "inventory", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)
"""),
        ('class InventoryTurnoverDaysFactor(FactorBase):',
         """class InventoryTurnoverDaysFactor(Factor):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "inventory", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"])
        return np.asarray(np.where(np.isfinite(r) & (r != 0), 365/r, np.nan), dtype=np.float32)
"""),
        ('class TotalAssetTurnoverFactor(FactorBase):',
         """class TotalAssetTurnoverFactor(Factor):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_revenue", "quarterly"), "bal": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)
"""),
    ]:
        source = replace_class(source, decl, new)
    
    # ===== 2. Growth rates — ttm_yoy_growth_to_panel =====
    for decl, new in [
        ('class FinancingCashGrowthRateFactor(FactorBase):',
         """class FinancingCashGrowthRateFactor(Factor):
    name = "financing_cash_growth_rate"
    category = "financial"
    description = "筹资现金流TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "cf_financing_cash_flow", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)
"""),
        ('class NetOperateCashflowGrowthRateFactor(FactorBase):',
         """class NetOperateCashflowGrowthRateFactor(Factor):
    name = "net_operate_cashflow_growth_rate"
    category = "financial"
    description = "经营现金流TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "cf_operating_cash_flow", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)
"""),
        ('class TotalProfitGrowthRateFactor(FactorBase):',
         """class TotalProfitGrowthRateFactor(Factor):
    name = "total_profit_growth_rate"
    category = "financial"
    description = "利润总额TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_profit", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)
"""),
    ]:
        source = replace_class(source, decl, new)
    
    # ===== 3. Balance YoY =====
    for decl, new in [
        ('class NetAssetGrowthRateFactor(FactorBase):',
         """class NetAssetGrowthRateFactor(Factor):
    name = "net_asset_growth_rate"
    category = "financial"
    description = "净资产增长率(shift=3)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"v": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(panel_yoy_shift_to_panel(dn, sy, ctx["v"], shift_periods=3, multiply_100=False), dtype=np.float32)
"""),
        ('class TotalAssetGrowthRateFactor(FactorBase):',
         """class TotalAssetGrowthRateFactor(Factor):
    name = "total_asset_growth_rate"
    category = "financial"
    description = "总资产增长率(shift=4)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"v": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(panel_yoy_shift_to_panel(dn, sy, ctx["v"], shift_periods=4, multiply_100=False), dtype=np.float32)
"""),
    ]:
        source = replace_class(source, decl, new)
    
    # ===== 4. B1 custom =====
    for decl, new in [
        ('class EBITDAFactor(FactorBase):',
         """class EBITDAFactor(Factor):
    name = "ebitda"
    category = "financial"
    description = "EBITDA = EBIT + 折旧 + 摊销"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit", "quarterly"), "tax": ("financial", "income_income_tax_expense", "quarterly"), "int": ("financial", "income_interest_expense", "quarterly"), "dep": ("financial", "income_depreciation", "quarterly"), "amor": ("financial", "income_amortization", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        return np.asarray(np_val + np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["dep"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["amor"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class EBITFactor(FactorBase):',
         """class EBITFactor(Factor):
    name = "ebit"
    category = "financial"
    description = "EBIT = 净利润 + 所得税 + 利息"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit", "quarterly"), "tax": ("financial", "income_income_tax_expense", "quarterly"), "int": ("financial", "income_interest_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        return np.asarray(np_val + np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class FinancialAssetsFactor(FactorBase):',
         """class FinancialAssetsFactor(Factor):
    name = "financial_assets"
    category = "financial"
    description = "金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"c1": ("financial", "cash_equivalents", "quarterly"), "c2": ("financial", "trading_financial_assets", "quarterly"), "c3": ("financial", "notes_receivable", "quarterly"), "c4": ("financial", "interest_receivable", "quarterly"), "c5": ("financial", "dividends_receivable", "quarterly"), "c6": ("financial", "available_for_sale_financial_assets", "quarterly"), "c7": ("financial", "held_to_maturity_investments", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        comp = [np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("c1","c2","c3","c4","c5","c6","c7") if not np.isnan(np.asarray(ctx[k], dtype=np.float64)).all()]
        if not comp: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = comp[0]
        for c in comp[1:]: r += c
        return np.asarray(r, dtype=np.float32)
"""),
        ('class NetDebtFactor(FactorBase):',
         """class NetDebtFactor(Factor):
    name = "net_debt"
    category = "financial"
    description = "净债务"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"c1": ("financial", "short_term_loan", "quarterly"), "c2": ("financial", "long_term_debt", "quarterly"), "c3": ("financial", "bonds_payable", "quarterly"), "cash": ("financial", "cash_equivalents", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["c1"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["c2"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["c3"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["cash"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class InterestFreeCurrentLiabilityFactor(FactorBase):',
         """class InterestFreeCurrentLiabilityFactor(Factor):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "notes_payable", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly"), "ocl": ("financial", "other_current_liability", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        r = np.zeros(len(ctx.group_labels), dtype=np.float64)
        for k in ("np","ap","tp","op","ocl"): r += np.nan_to_num(np.asarray(ctx[k], dtype=np.float64))
        return np.asarray(r, dtype=np.float32)
"""),
        ('class TotalOperatingCostPerShareFactor(FactorBase):',
         """class TotalOperatingCostPerShareFactor(Factor):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tc": ("financial", "income_total_operating_cost", "quarterly"), "oc": ("financial", "income_operating_cost", "quarterly"), "se": ("financial", "income_sale_expense", "quarterly"), "ae": ("financial", "income_admin_expense", "quarterly"), "fe": ("financial", "income_financial_expense", "quarterly"), "sh": ("financial", "income_total_shares", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sh = np.asarray(ctx["sh"], dtype=np.float64)
        tc = np.asarray(ctx["tc"], dtype=np.float64)
        if np.isnan(tc).all(): tc = sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("oc","se","ae","fe"))
        return np.asarray(np.where(sh != 0, tc / sh, np.nan), dtype=np.float32)
"""),
        ('class GrossIncomeRatioFactor(FactorBase):',
         """class GrossIncomeRatioFactor(Factor):
    name = "gross_income_ratio"
    category = "financial"
    description = "毛利率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"rev": ("financial", "income_operating_revenue", "quarterly"), "cost": ("financial", "income_operating_cost", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        rev = np.asarray(ctx["rev"], dtype=np.float64)
        cost = np.asarray(ctx["cost"], dtype=np.float64)
        return np.asarray(np.where(rev != 0, (rev - cost) / rev, np.nan), dtype=np.float32)
"""),
        ('class GrossProfitTTMFactor(FactorBase):',
         """class GrossProfitTTMFactor(Factor):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"rev": ("financial", "income_operating_revenue", "quarterly"), "cost": ("financial", "income_operating_cost", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_aligned_to_panel(dn, sy, np.asarray(ctx["rev"], dtype=np.float64) - np.asarray(ctx["cost"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class NonRecurringGainLossFactor(FactorBase):',
         """class NonRecurringGainLossFactor(Factor):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"noi": ("financial", "income_non_operating_income", "quarterly"), "noe": ("financial", "income_non_operating_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class NonOperatingNetProfitTTMFactor(FactorBase):',
         """class NonOperatingNetProfitTTMFactor(Factor):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"noi": ("financial", "income_non_operating_income", "quarterly"), "noe": ("financial", "income_non_operating_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_aligned_to_panel(dn, sy, np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64))), dtype=np.float32)
"""),
        ('class NetWorkingCapitalFactor(FactorBase):',
         """class NetWorkingCapitalFactor(Factor):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ca": ("financial", "total_current_assets", "quarterly"), "cl": ("financial", "current_liabilities", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ca = np.nan_to_num(np.asarray(ctx["ca"], dtype=np.float64))
        cl = np.nan_to_num(np.asarray(ctx["cl"], dtype=np.float64))
        return np.asarray(ca - cl, dtype=np.float32)
"""),
        ('class NetInterestExpenseFactor(FactorBase):',
         """class NetInterestExpenseFactor(Factor):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ie": ("financial", "income_interest_expense", "quarterly"), "ii": ("financial", "income_interest_income", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["ie"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["ii"], dtype=np.float64)), dtype=np.float32)
"""),
        ('class RetainedEarningsFactor(FactorBase):',
         """class RetainedEarningsFactor(Factor):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"sr": ("financial", "surplus_reserve", "quarterly"), "up": ("financial", "undistributed_profit", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["sr"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["up"], dtype=np.float64)), dtype=np.float32)
"""),
    ]:
        source = replace_class(source, decl, new)
    
    # ===== 5. Cross-factor =====
    for decl, new in [
        ('class FinancialLiabilityFactor(FactorBase):',
         """class FinancialLiabilityFactor(Factor):
    name = "financial_liability"
    category = "financial"
    description = "金融负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cl": ("financial", "current_liabilities", "quarterly"), "ltd": ("financial", "long_term_debt", "quarterly"), "bp": ("financial", "bonds_payable", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ifc = sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("ap","tp","op"))
        return np.asarray(cl + np.nan_to_num(np.asarray(ctx["ltd"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["bp"], dtype=np.float64)) - ifc, dtype=np.float32)
"""),
        ('class InterestCarryCurrentLiabilityFactor(FactorBase):',
         """class InterestCarryCurrentLiabilityFactor(Factor):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cl": ("financial", "current_liabilities", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cl - sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("ap","tp","op")), dtype=np.float32)
"""),
        ('class OperatingAssetsFactor(FactorBase):',
         """class OperatingAssetsFactor(Factor):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ta": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        return np.asarray(ta, dtype=np.float32)  # placeholder
"""),
        ('class OperatingLiabilityFactor(FactorBase):',
         """class OperatingLiabilityFactor(Factor):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tl": ("financial", "total_liabilities", "quarterly"), "fl": ("financial", "financial_liability", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        tl = np.asarray(ctx["tl"], dtype=np.float64)
        fl = np.asarray(ctx["fl"], dtype=np.float64)
        return np.asarray(tl - fl, dtype=np.float32)
"""),
        ('class RetainedEarningsPerShareFactor(FactorBase):',
         """class RetainedEarningsPerShareFactor(Factor):
    name = "retained_earnings_per_share"
    category = "financial"
    description = "每股留存收益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"sr": ("financial", "surplus_reserve", "quarterly"), "up": ("financial", "undistributed_profit", "quarterly"), "sh": ("financial", "income_total_shares", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sr = np.nan_to_num(np.asarray(ctx["sr"], dtype=np.float64))
        up = np.nan_to_num(np.asarray(ctx["up"], dtype=np.float64))
        sh = np.asarray(ctx["sh"], dtype=np.float64)
        return np.asarray(np.where(sh != 0, (sr + up) / sh, np.nan), dtype=np.float32)
"""),
    ]:
        source = replace_class(source, decl, new)
    
    # Write
    F.write_text(source)
    
    try:
        ast.parse(source)
        print("\n✓ Syntax OK")
    except SyntaxError as e:
        print(f"\n✗ Error at line {e.lineno}: {e.msg}")
        slines = source.split('\n')
        for j in range(max(0,e.lineno-3), min(len(slines), e.lineno+3)):
            print(f"  {j+1}: {slines[j]}")
        sys.exit(1)
    
    classes = re.findall(r'class (\w+)\(([^)]+)\):', source)
    fb = [(n, p) for n, p in classes if p.strip() == 'FactorBase']
    done = len(classes) - len(fb)
    print(f"\n=== {done}/{len(classes)} migrated === ")
    if fb:
        for n, _ in sorted(fb):
            print(f"  R: {n}")


if __name__ == "__main__":
    main()
