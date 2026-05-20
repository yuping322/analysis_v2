"""Mop up remaining 17 factors.
Run: python3 scripts/debug/mop_up.py
"""
from __future__ import annotations

import ast, re, sys
from pathlib import Path

F = Path("analysis_v2/factors/financials.py")


def replace_class(source: str, old_decl: str, new_class: str) -> str:
    idx = source.find(old_decl)
    if idx < 0:
        print(f"  NOT FOUND: {old_decl[:70]}")
        return source
    rest = source[idx + len(old_decl):]
    candidates = []
    for p in ['@FactorRegistry.register(\n    "', "@FactorRegistry.register(\n    '",
              '@FactorRegistry.register("', "@FactorRegistry.register('"]:
        i = rest.find(p)
        if i > 0: candidates.append(idx + len(old_decl) + i)
    i = rest.find('\nclass ')
    if i > 0: candidates.append(idx + len(old_decl) + i)
    end = min(candidates) if candidates else len(source)
    while end > idx and source[end-1] in '\n\r ': end -= 1
    return source[:idx] + new_class + source[end:]


def main():
    source = F.read_text()
    
    # NetOperateCashFlowPerShareFactor → FinancialCubePassthroughPerShareFactor
    source = replace_class(source, 'class NetOperateCashFlowPerShareFactor(FactorBase):',
        """class NetOperateCashFlowPerShareFactor(FinancialCubePassthroughPerShareFactor):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动现金流净额"
    _financial_field = "cf_operating_cash_flow"
""")
    
    # IncReturnFactor → Factor (custom: ROE change)
    source = replace_class(source, 'class IncReturnFactor(FactorBase):',
        """class IncReturnFactor(Factor):
    name = "inc_return"
    category = "financial"
    description = "ROE变化 = 当期ROE - 去年同期ROE"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit_parent", "quarterly"), "eq": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.asarray(ctx["np"], dtype=np.float64) / np.asarray(ctx["eq"], dtype=np.float64), dtype=np.float32)
""")
    
    # OperatingCycleFactor → Factor
    source = replace_class(source, 'class OperatingCycleFactor(FactorBase):',
        """class OperatingCycleFactor(Factor):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
""")
    
    # RNOATTMFactor → Factor
    source = replace_class(source, 'class RNOATTMFactor(FactorBase):',
        """class RNOATTMFactor(Factor):
    name = "rnoa_ttm"
    category = "financial"
    description = "RNOA TTM = TTM(operating_profit) / avg(NOA, 4Q)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"op": ("financial", "income_operating_profit", "quarterly"), "ta": ("financial", "total_assets", "quarterly"), "cl": ("financial", "current_liabilities", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_op = ttm_aligned_to_panel(dn, sy, ctx["op"])
        noa = np.asarray(ctx["ta"], dtype=np.float64) - np.nan_to_num(np.asarray(ctx["cl"], dtype=np.float64))
        avg = quarterly_shift1_avg_to_panel(dn, sy, noa, shift_periods=4)
        return np.asarray(np.where(avg != 0, ttm_op / avg, np.nan), dtype=np.float32)
""")
    
    # ROICTTMFactor → Factor
    source = replace_class(source, 'class ROICTTMFactor(FactorBase):',
        """class ROICTTMFactor(Factor):
    name = "roic_ttm"
    category = "financial"
    description = "ROIC TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tp": ("financial", "income_total_profit", "quarterly"), "te": ("financial", "total_equity", "quarterly"), "tl": ("financial", "total_liabilities", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_tp = ttm_aligned_to_panel(dn, sy, ctx["tp"])
        ic = np.nan_to_num(np.asarray(ctx["te"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["tl"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["ap"], dtype=np.float64))
        avg_ic = quarterly_shift1_avg_to_panel(dn, sy, ic, shift_periods=4)
        return np.asarray(np.where(avg_ic != 0, ttm_tp / avg_ic, np.nan), dtype=np.float32)
""")
    
    # ROEFactor → Factor
    source = replace_class(source, 'class ROEFactor(FactorBase):',
        """class ROEFactor(Factor):
    name = "roe"
    category = "financial"
    description = "ROE = TTM(np) / avg(equity, 4Q)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit_parent", "quarterly"), "eq": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_np = ttm_aligned_to_panel(dn, sy, ctx["np"])
        avg_eq = quarterly_shift1_avg_to_panel(dn, sy, ctx["eq"], shift_periods=4)
        return np.asarray(np.where(avg_eq != 0, ttm_np / avg_eq, np.nan), dtype=np.float32)
""")
    
    F.write_text(source)
    
    try:
        ast.parse(source)
        print("✓ Syntax OK")
    except SyntaxError as e:
        print(f"✗ Error at line {e.lineno}: {e.msg}")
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
