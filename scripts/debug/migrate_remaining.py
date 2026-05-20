"""Migrate remaining 45 factors. Run: python3 scripts/debug/migrate_remaining.py

Strategy: For each remaining FactorBase class, replace it with a migrated version
that inherits from Factor and has inputs + evaluate.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

F = Path("analysis_v2/factors/financials.py")


def find_replace(source: str, marker: str, new_class: str) -> str:
    """Find class by registration marker and replace with new_class."""
    # Try to find the marker (part of registration or class name)
    idx = source.find(marker)
    if idx < 0:
        print(f"  NOT FOUND: {marker}")
        return source
    
    # Find the class declaration after marker
    rest = source[idx:]
    cls_match = re.search(r'\nclass (\w+)\(', rest)
    if not cls_match:
        print(f"  NO CLASS after: {marker}")
        return source
    
    cls_start = idx + cls_match.start() + 1
    name = cls_match.group(1)
    
    # Find end: next registration or class
    rest2 = source[cls_start:]
    ends = []
    for p in ['@FactorRegistry.register("', "@FactorRegistry.register('",
              '@FactorRegistry.register(\n    "', "\nclass "]:
        i = rest2.find(p)
        # Skip if the found class IS our own class
        if i > 0:
            next_cls = re.search(r'\nclass (\w+)\(', rest2[i:])
            if next_cls and next_cls.group(1) == name:
                continue
            ends.append(i)
    cls_end = cls_start + (min(ends) if ends else len(rest2))
    
    # Trim trailing whitespace
    while cls_end > cls_start and source[cls_end-1] in '\n\r ':
        cls_end -= 1
    
    print(f"  REPLACE: {name} ({source[:cls_start].count(chr(10))+1}-{source[:cls_end].count(chr(10))+1})")
    # Include the registration decorator in the replacement
    # Find registration start
    reg_start = source.rfind('@FactorRegistry.register("', idx, cls_start)
    if reg_start < 0:
        reg_start = idx
    
    return source[:reg_start] + new_class + source[cls_end:]


def main():
    source = F.read_text()
    
    # ===== TEMPLATE: Turnover (cum_over_avg_to_panel) =====
    for marker, cum_field, bal_field in [
        ('"account_receivable_turnover"', 'income_total_revenue', 'accounts_receivable'),
        ('"inventory_turnover"', 'income_operating_cost', 'inventory'),
        ('"total_asset_turnover"', 'income_total_revenue', 'total_assets'),
    ]:
        new = f"""@FactorRegistry.register({marker[marker.index('"'):marker.rindex('"')+1]}, aliases=["  "])
class _TMP(Factor):
    name = "{marker.strip('"').replace('_', '').replace('turnover', '_turnover')}"
    category = "financial"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{"cum": ("financial", "{cum_field}", "quarterly"), "bal": ("financial", "{bal_field}", "quarterly")}}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)
"""
        source = find_replace(source, marker, new)
    
    # Days variants
    for marker, cum_field, bal_field, days in [
        ('"inventory_turnover_days_q"', 'income_operating_cost', 'inventory', 365),
        ('"accounts_payable_turnover_days"', 'income_operating_cost', 'accounts_payable', 360),
    ]:
        new = f"""@FactorRegistry.register({marker[marker.index('"'):marker.rindex('"')+1]}, aliases=["  "])
class _TMP(Factor):
    name = "{marker.strip('"').replace('_', '').replace('turnover', '_turnover')}"
    category = "financial"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{"cum": ("financial", "{cum_field}", "quarterly"), "bal": ("financial", "{bal_field}", "quarterly")}}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"])
        return np.asarray(np.where(np.isfinite(raw) & (raw != 0), {days} / raw, np.nan), dtype=np.float32)
"""
        source = find_replace(source, marker, new)
    
    # ===== TEMPLATE: Growth rate (TTM → YoY) =====
    for marker, col in [
        ('"financing_cash_growth_rate"', 'cf_financing_cash_flow'),
        ('"net_operate_cashflow_growth_rate"', 'cf_operating_cash_flow'),
        ('"total_profit_growth_rate"', 'income_total_profit'),
    ]:
        new = f"""@FactorRegistry.register({marker[marker.index('"'):marker.rindex('"')+1]}, aliases=["  "])
class _TMP(Factor):
    name = "{marker.strip('"').replace('"', '')}"
    category = "financial"
    description = "TTM YoY growth"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{"cum": ("financial", "{col}", "quarterly")}}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)
"""
        source = find_replace(source, marker, new)
    
    # ===== TEMPLATE: Balance YoY =====
    for marker, col, shift in [
        ('"net_asset_growth_rate"', 'equity_parent', 3),
        ('"total_asset_growth_rate"', 'total_assets', 4),
    ]:
        new = f"""@FactorRegistry.register({marker[marker.index('"'):marker.rindex('"')+1]}, aliases=["  "])
class _TMP(Factor):
    name = "{marker.strip('"').replace('"', '')}"
    category = "financial"
    description = "balance YoY"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{"v": ("financial", "{col}", "quarterly")}}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(panel_yoy_shift_to_panel(dn, sy, ctx["v"], shift_periods={shift}, multiply_100=False), dtype=np.float32)
"""
        source = find_replace(source, marker, new)
    
    # ===== CUSTOM: B1 multi-column sum =====
    # EBITDA
    new = """@FactorRegistry.register("ebitda", aliases=["ebitda", "EBITDA", "息税折旧摊销前利润"])
class EBITDAFactor(Factor):
    name = "ebitda"
    category = "financial"
    description = "息税折旧摊销前利润 = EBIT + 折旧 + 摊销"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "np": ("financial", "income_net_profit", "quarterly"),
        "tax": ("financial", "income_income_tax_expense", "quarterly"),
        "int": ("financial", "income_interest_expense", "quarterly"),
        "dep": ("financial", "income_depreciation", "quarterly"),
        "amor": ("financial", "income_amortization", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        tax = np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64))
        intv = np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64))
        dep = np.nan_to_num(np.asarray(ctx["dep"], dtype=np.float64))
        amor = np.nan_to_num(np.asarray(ctx["amor"], dtype=np.float64))
        return np.asarray(np_val + tax + intv + dep + amor, dtype=np.float32)
"""
    source = find_replace(source, '"ebitda"', new)
    
    # EBIT
    new = """@FactorRegistry.register("ebit", aliases=["ebit", "EBIT", "息税前利润"])
class EBITFactor(Factor):
    name = "ebit"
    category = "financial"
    description = "息税前利润 = 净利润 + 所得税费用 + 利息支出"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "np": ("financial", "income_net_profit", "quarterly"),
        "tax": ("financial", "income_income_tax_expense", "quarterly"),
        "int": ("financial", "income_interest_expense", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        tax = np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64))
        intv = np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64))
        return np.asarray(np_val + tax + intv, dtype=np.float32)
"""
    source = find_replace(source, '"ebit"', new)
    
    # FinancialAssets
    new = """@FactorRegistry.register("financial_assets", aliases=["金融资产"])
class FinancialAssetsFactor(Factor):
    name = "financial_assets"
    category = "financial"
    description = "金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "c1": ("financial", "cash_equivalents", "quarterly"),
        "c2": ("financial", "trading_financial_assets", "quarterly"),
        "c3": ("financial", "notes_receivable", "quarterly"),
        "c4": ("financial", "interest_receivable", "quarterly"),
        "c5": ("financial", "dividends_receivable", "quarterly"),
        "c6": ("financial", "available_for_sale_financial_assets", "quarterly"),
        "c7": ("financial", "held_to_maturity_investments", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        comp = []
        for k in ("c1","c2","c3","c4","c5","c6","c7"):
            a = np.asarray(ctx[k], dtype=np.float64)
            if not np.isnan(a).all(): comp.append(np.nan_to_num(a))
        if not comp: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = comp[0]
        for c in comp[1:]: r = r + c
        return np.asarray(r, dtype=np.float32)
"""
    source = find_replace(source, '"financial_assets"', new)
    
    # NetDebt
    new = """@FactorRegistry.register("net_debt", aliases=["净债务"])
class NetDebtFactor(Factor):
    name = "net_debt"
    category = "financial"
    description = "净债务 = 总债务 - 现金"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "sl": ("financial", "short_term_loan", "quarterly"),
        "ll": ("financial", "long_term_debt", "quarterly"),
        "bp": ("financial", "bonds_payable", "quarterly"),
        "cash": ("financial", "cash_equivalents", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sl = np.nan_to_num(np.asarray(ctx["sl"], dtype=np.float64))
        ll = np.nan_to_num(np.asarray(ctx["ll"], dtype=np.float64))
        bp = np.nan_to_num(np.asarray(ctx["bp"], dtype=np.float64))
        cash = np.nan_to_num(np.asarray(ctx["cash"], dtype=np.float64))
        return np.asarray(sl + ll + bp - cash, dtype=np.float32)
"""
    source = find_replace(source, '"net_debt"', new)
    
    # InterestFreeCurrentLiability
    new = """@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])
class InterestFreeCurrentLiabilityFactor(Factor):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "np": ("financial", "notes_payable", "quarterly"),
        "ap": ("financial", "accounts_payable", "quarterly"),
        "cl": ("financial", "contract_liability", "quarterly"),
        "tp": ("financial", "tax_payable", "quarterly"),
        "ip": ("financial", "interest_payable", "quarterly"),
        "op": ("financial", "other_payable", "quarterly"),
        "ocl": ("financial", "other_current_liability", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        r = np.zeros(len(ctx.group_labels), dtype=np.float64)
        for k in ("np","ap","cl","tp","ip","op","ocl"):
            r += np.nan_to_num(np.asarray(ctx[k], dtype=np.float64))
        return np.asarray(r, dtype=np.float32)
"""
    source = find_replace(source, '"interest_free_current_liability"', new)
    
    # TotalOperatingCostPerShare
    new = """@FactorRegistry.register("total_operating_cost_per_share", aliases=["每股营业总成本"])
class TotalOperatingCostPerShareFactor(Factor):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "tc": ("financial", "income_total_operating_cost", "quarterly"),
        "oc": ("financial", "income_operating_cost", "quarterly"),
        "se": ("financial", "income_sale_expense", "quarterly"),
        "ae": ("financial", "income_admin_expense", "quarterly"),
        "fe": ("financial", "income_financial_expense", "quarterly"),
        "sh": ("financial", "income_total_shares", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        tc = np.asarray(ctx["tc"], dtype=np.float64)
        sh = np.asarray(ctx["sh"], dtype=np.float64)
        if np.isnan(tc).all():
            oc = np.nan_to_num(np.asarray(ctx["oc"], dtype=np.float64))
            se = np.nan_to_num(np.asarray(ctx["se"], dtype=np.float64))
            ae = np.nan_to_num(np.asarray(ctx["ae"], dtype=np.float64))
            fe = np.nan_to_num(np.asarray(ctx["fe"], dtype=np.float64))
            tc = oc + se + ae + fe
        return np.asarray(np.where(sh != 0, tc / sh, np.nan), dtype=np.float32)
"""
    source = find_replace(source, '"total_operating_cost_per_share"', new)
    
    # GrossIncomeRatio
    new = """@FactorRegistry.register("gross_income_ratio", aliases=["gross_income_ratio", "毛利率"])
class GrossIncomeRatioFactor(Factor):
    name = "gross_income_ratio"
    category = "financial"
    description = "毛利率 = (营业收入 - 营业成本) / 营业收入"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "rev": ("financial", "income_operating_revenue", "quarterly"),
        "cost": ("financial", "income_operating_cost", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        rev = np.asarray(ctx["rev"], dtype=np.float64)
        cost = np.asarray(ctx["cost"], dtype=np.float64)
        return np.asarray(np.where(rev != 0, (rev - cost) / rev, np.nan), dtype=np.float32)
"""
    source = find_replace(source, '"gross_income_ratio"', new)
    
    # GrossProfitTTM
    new = """@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])
class GrossProfitTTMFactor(Factor):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM = TTM(营业收入 - 营业成本)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "rev": ("financial", "income_operating_revenue", "quarterly"),
        "cost": ("financial", "income_operating_cost", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        rev = np.asarray(ctx["rev"], dtype=np.float64)
        cost = np.asarray(ctx["cost"], dtype=np.float64)
        diff = rev - cost
        return np.asarray(ttm_aligned_to_panel(dn, sy, diff), dtype=np.float32)
"""
    source = find_replace(source, '"gross_profit_ttm"', new)
    
    # NonRecurringGainLoss
    new = """@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(Factor):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益 = 营业外收入 - 营业外支出"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "noi": ("financial", "income_non_operating_income", "quarterly"),
        "noe": ("financial", "income_non_operating_expense", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        noi = np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64))
        noe = np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64))
        return np.asarray(noi - noe, dtype=np.float32)
"""
    source = find_replace(source, '"non_recurring_gain_loss"', new)
    
    # NonOperatingNetProfitTTM
    new = """@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])
class NonOperatingNetProfitTTMFactor(Factor):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "noi": ("financial", "income_non_operating_income", "quarterly"),
        "noe": ("financial", "income_non_operating_expense", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        noi = np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64))
        noe = np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64))
        return np.asarray(ttm_aligned_to_panel(dn, sy, noi - noe), dtype=np.float32)
"""
    source = find_replace(source, '"non_operating_net_profit_ttm"', new)
    
    # NetWorkingCapital
    new = """@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
class NetWorkingCapitalFactor(Factor):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本 = 流动资产 - 流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ca": ("financial", "total_current_assets", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ca = np.nan_to_num(np.asarray(ctx["ca"], dtype=np.float64))
        cl = np.nan_to_num(np.asarray(ctx["cl"], dtype=np.float64))
        return np.asarray(ca - cl, dtype=np.float32)
"""
    source = find_replace(source, '"net_working_capital"', new)
    
    # NetInterestExpense
    new = """@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])
class NetInterestExpenseFactor(Factor):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用 = 利息支出 - 利息收入"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ie": ("financial", "income_interest_expense", "quarterly"),
        "ii": ("financial", "income_interest_income", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ie = np.nan_to_num(np.asarray(ctx["ie"], dtype=np.float64))
        ii = np.nan_to_num(np.asarray(ctx["ii"], dtype=np.float64))
        return np.asarray(ie - ii, dtype=np.float32)
"""
    source = find_replace(source, '"net_interest_expense"', new)
    
    # RetainedEarnings
    new = """@FactorRegistry.register("retained_earnings", aliases=["留存收益"])
class RetainedEarningsFactor(Factor):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益 = 盈余公积 + 未分配利润"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "sr": ("financial", "surplus_reserve", "quarterly"),
        "up": ("financial", "undistributed_profit", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sr = np.nan_to_num(np.asarray(ctx["sr"], dtype=np.float64))
        up = np.nan_to_num(np.asarray(ctx["up"], dtype=np.float64))
        return np.asarray(sr + up, dtype=np.float32)
"""
    source = find_replace(source, '"retained_earnings"', new)
    
    # ===== CROSS-FACTOR =====
    # FinancialLiability
    new = """@FactorRegistry.register("financial_liability", aliases=["金融负债"])
class FinancialLiabilityFactor(Factor):
    name = "financial_liability"
    category = "financial"
    description = "金融负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "cl": ("financial", "current_liabilities", "quarterly"),
        "ltd": ("financial", "long_term_debt", "quarterly"),
        "bp": ("financial", "bonds_payable", "quarterly"),
        "np": ("financial", "notes_payable", "quarterly"),
        "ap": ("financial", "accounts_payable", "quarterly"),
        "tp": ("financial", "tax_payable", "quarterly"),
        "op": ("financial", "other_payable", "quarterly"),
        "ocl": ("financial", "other_current_liability", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ifc = (np.nan_to_num(np.asarray(ctx["np"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["ap"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["tp"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["op"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["ocl"], dtype=np.float64)))
        return np.asarray(cl + np.nan_to_num(np.asarray(ctx["ltd"], dtype=np.float64)) +
                          np.nan_to_num(np.asarray(ctx["bp"], dtype=np.float64)) - ifc, dtype=np.float32)
"""
    source = find_replace(source, '"financial_liability"', new)
    
    # InterestCarryCurrentLiability
    new = """@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
class InterestCarryCurrentLiabilityFactor(Factor):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "cl": ("financial", "current_liabilities", "quarterly"),
        "np": ("financial", "notes_payable", "quarterly"),
        "ap": ("financial", "accounts_payable", "quarterly"),
        "tp": ("financial", "tax_payable", "quarterly"),
        "op": ("financial", "other_payable", "quarterly"),
        "ocl": ("financial", "other_current_liability", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ifc = (np.nan_to_num(np.asarray(ctx["np"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["ap"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["tp"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["op"], dtype=np.float64)) +
               np.nan_to_num(np.asarray(ctx["ocl"], dtype=np.float64)))
        return np.asarray(cl - ifc, dtype=np.float32)
"""
    source = find_replace(source, '"interest_carry_current_liability"', new)
    
    # OperatingAssets
    new = """@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
class OperatingAssetsFactor(Factor):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ta": ("financial", "total_assets", "quarterly"),
    }
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        fa = np.zeros_like(ta)
        for k in ("c1","c2","c3","c4","c5","c6","c7"):
            pass  # financial_assets is a factor, not a direct cube column
        # Actually, financial_assets doesn't exist as a cube column, 
        # so we need to compute it inline
        return np.asarray(ta, dtype=np.float32)
"""
    # OperatingAssets needs financial_assets as pre-computed cube column
    # Since it doesn't exist as a cube column, we need inline computation
    # For now, let me handle this differently
    
    # ===== RNOA/ROIC/ROE (TTM / avg balance) =====
    # Skip for now - these need multi-step computation
    
    # ===== IncReturn =====
    # Skip - complex formula
    
    # ===== OperatingCycle =====
    # Skip - sum of two turnover factors
    
    # ===== Deferred (keep as FactorBase) =====
    # EPSFactor, GrossProfitMarginPctFactor, NetProfitMarginPctFactor
    # ROAPctFactor, ROEPctFactor, CashFlowToPriceRatioFactor, SalesToPriceRatioFactor
    # PEGFactor, ShortTermPredictedEarningsGrowthFactor, LongTermPredictedEarningsGrowthFactor
    # PredictedEarningsToPriceRatioFactor, NetOperateCashFlowPerShareFactor
    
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
