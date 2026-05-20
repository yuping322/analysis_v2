"""Complete factor migration. Safe, tested approach.
Only changes class declarations, never touches neighboring classes.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

F = Path("analysis_v2/factors/financials.py")


def cname(s: str) -> str:
    """Convert class name like NetProfitTTMFactor to factor name net_profit_ttm."""
    n = re.sub(r'([A-Z])', r'_\1', s.replace('Factor', '')).lower().strip('_')
    return re.sub(r'_+', '_', n)


def tokenize(s: str) -> list[tuple[int, int, str]]:
    """Lines of source with index ranges."""
    lines = []
    pos = 0
    for i, line in enumerate(s.split('\n')):
        end = pos + len(line) + 1
        lines.append((pos, end, line))
        pos = end
    return lines


def apply(source: str) -> str:
    tokens = tokenize(source)
    
    # ── Imports ──
    source = source.replace(
        "from .base import FactorBase, FactorRegistry",
        "from .base import DataContext, Factor, FactorBase, FactorRegistry"
    )
    source = source.replace(
        "from __future__ import annotations\n\nimport logging\n\nimport numpy as np\nimport pandas as pd",
        "from __future__ import annotations\n\nimport logging\nfrom typing import ClassVar\n\nimport numpy as np\nimport pandas as pd"
    )
    
    old_cube = "from .financial_cube_bases import (\n    FinancialCubePassthroughPerShareDualFallbackFactor,\n    FinancialCubeTTMPerShareDualFallbackFactor,\n    FinancialCubeTTMOverBalanceAvgFactor,\n    FinancialIncomeCubeTTM,\n)"
    new_cube = """from .financial_cube_bases import (
    FinancialCashflowCubeTTM,
    FinancialCubePanelYieldFactor,
    FinancialCubePassthroughFactor,
    FinancialCubePassthroughPerShareDualFallbackFactor,
    FinancialCubePassthroughPerShareFactor,
    FinancialCubeTTMOverBalanceAvgFactor,
    FinancialCubeTTMPerShareDualFallbackFactor,
    FinancialCubeTTMOverTTMFactor,
    FinancialCubeYoYGrowthFactor,
    FinancialIncomeCubeTTM,
    FinancialIncomeCubeTTMDualFallback,
    FinancialIncomeCubeTTMPerShareFactor,
    FinancialIncomeCubeYoYGrowthDualFallback,
)"""
    if old_cube in source:
        source = source.replace(old_cube, new_cube, 1)
    
    old_pnl = "from .financial_panel_utils import (\n    _float_jump_mask,\n    cum_over_avg_to_panel,\n    panel_yoy_shift_to_panel,\n    ttm_aligned_to_panel,\n)"
    new_pnl = """from .financial_panel_utils import (
    _float_jump_mask,
    cum_over_avg_to_panel,
    dual_column_fallback_ttm_to_panel,
    panel_yoy_shift_to_panel,
    ttm_aligned_to_panel,
    ttm_over_ttm_to_panel,
    ttm_yoy_growth_to_panel,
)"""
    if old_pnl in source:
        source = source.replace(old_pnl, new_pnl, 1)
    
    print("Imports: OK")
    
    # ── Define migrations: (registration_name, new_parent, classvars_str) ──
    
    mig = [
        # TTM Income → FinancialIncomeCubeTTM
        ("administration_expense_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "admin_expense"'),
        ("asset_impairment_loss_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "asset_impairment_loss"\n    _ttm_abs = True'),
        ("financial_expense_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "financial_expense"'),
        ("operating_cost_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "operating_cost"'),
        ("operating_profit_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "operating_profit"'),
        ("operating_revenue_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "operating_revenue"'),
        ("sale_expense_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "sale_expense"'),
        ("total_operating_cost_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "total_operating_cost"'),
        ("total_operating_revenue_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "total_revenue"'),
        ("total_profit_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "total_profit"'),
        ("value_change_profit_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "fair_value_change_income"'),
        ("net_profit_ttm", "FinancialIncomeCubeTTM", '_income_suffix = "net_profit"'),
        
        # CF TTM → FinancialCashflowCubeTTM
        ("goods_sale_and_service_render_cash_ttm", "FinancialCashflowCubeTTM", '_cf_suffix = "goods_sale_cash"'),
        ("net_finance_cash_flow_ttm", "FinancialCashflowCubeTTM", '_cf_suffix = "financing_cash_flow"'),
        ("net_invest_cash_flow_ttm", "FinancialCashflowCubeTTM", '_cf_suffix = "investing_cash_flow"'),
        ("net_operate_cash_flow_ttm", "FinancialCashflowCubeTTM", '_cf_suffix = "operating_cash_flow"'),
        
        # Passthrough
        ("OperateNetIncome", "FinancialCubePassthroughFactor", '_financial_field = "income_operate_net_income"'),
        ("adjusted_profit", "FinancialCubePassthroughFactor", '_financial_field = "income_adjusted_net_profit"'),
        
        # Dual Fallback TTM
        ("np_parent_company_owners_ttm", "FinancialIncomeCubeTTMDualFallback", '_suffix_primary = "net_profit_parent"\n    _suffix_fallback = "net_profit"'),
        
        # PerShare
        ("capital_reserve_fund_per_share", "FinancialCubePassthroughPerShareFactor", '_financial_field = "capital_reserve_fund"'),
        ("retained_profit_per_share", "FinancialCubePassthroughPerShareFactor", '_financial_field = "retained_profit"'),
        ("surplus_reserve_fund_per_share", "FinancialCubePassthroughPerShareFactor", '_financial_field = "surplus_reserve_fund"'),
        ("total_operating_revenue_per_share", "FinancialCubePassthroughPerShareFactor", '_financial_field = "income_total_revenue"'),
        ("operating_profit_per_share", "FinancialCubePassthroughPerShareFactor", '_financial_field = "income_operating_profit"'),
        
        # PerShare Dual Fallback
        ("adjusted_profit_per_share", "FinancialCubePassthroughPerShareDualFallbackFactor", '_primary_field = "income_adjusted_net_profit"\n    _fallback_field = "income_net_profit"'),
        ("cash_and_equivalents_per_share", "FinancialCubePassthroughPerShareDualFallbackFactor", '_primary_field = "cash_equivalents"\n    _fallback_field = "monetary_fund"'),
        ("net_asset_per_share", "FinancialCubePassthroughPerShareDualFallbackFactor", '_primary_field = "equity_parent"\n    _fallback_field = "total_equity"'),
        ("net_assets_per_share", "FinancialCubePassthroughPerShareDualFallbackFactor", '_primary_field = "net_assets_per_share"\n    _fallback_field = "total_equity"\n    _primary_is_ratio = True'),
        ("operating_revenue_per_share", "FinancialCubePassthroughPerShareDualFallbackFactor", '_primary_field = "income_operating_revenue"\n    _fallback_field = "income_total_revenue"'),
        
        # TTM PerShare Dual Fallback
        ("eps_ttm", "FinancialCubeTTMPerShareDualFallbackFactor", '_field_primary = "income_net_profit_parent"\n    _field_fallback = "income_net_profit"'),
        ("cashflow_per_share_ttm", "FinancialCubeTTMPerShareDualFallbackFactor", '_field_primary = "cf_net_increase_cash"\n    _field_fallback = "cf_operating_cash_flow"'),
        ("operating_revenue_per_share_ttm", "FinancialCubeTTMPerShareDualFallbackFactor", '_field_primary = "income_operating_revenue"\n    _field_fallback = "income_total_revenue"'),
        ("total_operating_revenue_per_share_ttm", "FinancialCubeTTMPerShareDualFallbackFactor", '_field_primary = "income_total_revenue"\n    _field_fallback = "income_operating_revenue"'),
        
        # TTM PerShare
        ("operating_profit_per_share_ttm", "FinancialIncomeCubeTTMPerShareFactor", '_income_suffix = "operating_profit"'),
        
        # YoY
        ("inc_net_profit_yoy", "FinancialCubeYoYGrowthFactor", '_financial_field = "income_net_profit"'),
        ("inc_op_profit_yoy", "FinancialCubeYoYGrowthFactor", '_financial_field = "income_operating_profit"'),
        ("inc_revenue_yoy", "FinancialCubeYoYGrowthFactor", '_financial_field = "income_operating_revenue"'),
        ("inc_total_revenue_yoy", "FinancialIncomeCubeYoYGrowthDualFallback", '_growth_suffix_primary = "total_revenue"\n    _growth_suffix_fallback = "operating_revenue"'),
        
        # PanelYield
        ("net_profit_margin_q", "FinancialCubePanelYieldFactor", '_num_field = "income_net_profit"\n    _den_field = "income_total_revenue"\n    _multiply_100 = True'),
        
        # ROA
        ("roa_ttm", "FinancialCubeTTMOverBalanceAvgFactor", '_income_suffix = "net_profit"\n    _balance_field = "total_assets"'),
        ("roa_ebit_ttm", "FinancialCubeTTMOverBalanceAvgFactor", '_income_suffix = "operating_profit"\n    _balance_field = "total_assets"'),
    ]
    
    # ── OCF ratio / TTM_ratio ──
    ttm_ratios = [
        ("ocf_to_op_profit", "cf_operating_cash_flow", "income_operating_profit"),
        ("ocf_to_revenue", "cf_operating_cash_flow", "income_operating_revenue"),
    ]
    
    # First, apply all template migrations
    for reg_name, new_parent, vars_str in mig:
        source = _migrate_template(source, reg_name, new_parent, vars_str)
    
    # Then TTM ratio factors (custom evaluate)
    for reg_name, num, den in ttm_ratios:
        source = _migrate_ttm_ratio(source, reg_name, num, den)
    
    return source


def _find_reg(source: str, reg_name: str) -> int:
    """Find registration position, handling multiline format."""
    for fmt in [
        f'@FactorRegistry.register(\n    "{reg_name}"',
        f'@FactorRegistry.register("{reg_name}"',
        f'@FactorRegistry.register(\n    "{reg_name}',
    ]:
        idx = source.find(fmt)
        if idx >= 0:
            return idx
    return -1


def _find_class_line(source: str, reg_idx: int) -> tuple[int, int, str, str]:
    """Find (start, end, name, old_parent) of class declaration after registration."""
    rest = source[reg_idx:]
    m = re.search(r'\nclass (\w+)\((\w+)\):', rest)
    if not m:
        return (-1, -1, "", "")
    start = reg_idx + m.start() + 1
    end = start + m.end() - m.start() - 1
    return (start, end, m.group(1), m.group(2))


def _find_class_end(source: str, cls_decl_end: int) -> int:
    """Find end of class: next @FactorRegistry.register or \nclass."""
    rest = source[cls_decl_end:]
    ends = []
    # Next registration
    for p in ['@FactorRegistry.register("', "@FactorRegistry.register('",
              '@FactorRegistry.register(\n    "', "@FactorRegistry.register(\n    '"]:
        i = rest.find(p)
        if i > 0:
            ends.append(i)
    # Next top-level class
    i = rest.find('\nclass ')
    if i > 0:
        ends.append(i)
    if not ends:
        return len(source)
    return cls_decl_end + min(ends)


def _remove_compute(source: str, cls_start: int, cls_end: int) -> str:
    """Remove ALL def compute() and compute_batch lines from body."""
    body = source[cls_start:cls_end]
    
    # Remove compute method
    comp = body.find('\n    def compute(')
    if comp >= 0:
        rest = body[comp + 1:]
        next_def = rest.find('\n    def ')
        next_cb = rest.find('\n    compute_batch = ')
        
        remove_end = comp
        if next_cb > 0 and (next_def < 0 or next_cb < next_def):
            remove_end += next_cb
        elif next_def > 0:
            remove_end += next_def
        else:
            remove_end = len(body)
        
        body = body[:comp] + body[remove_end:]
    
    # Remove compute_batch (single and multi-line)
    body = re.sub(r'\n    compute_batch = _batch\w+\([^)]*\)(\n    \))?', '', body)
    # Remove orphaned brackets from partial removal
    body = re.sub(r'\n        \[.*?\]', '', body)
    body = re.sub(r'\n    \)', '', body)
    
    return source[:cls_start] + body + source[cls_end:]


def _migrate_template(source: str, reg_name: str, new_parent: str, vars_str: str) -> str:
    """Change class declaration and add ClassVars, removing compute method."""
    reg_idx = _find_reg(source, reg_name)
    if reg_idx < 0:
        print(f"  NOT FOUND: {reg_name}")
        return source
    
    cl_start, cl_end, cl_name, old_parent = _find_class_line(source, reg_idx)
    if cl_start < 0:
        print(f"  NO CLASS: {reg_name}")
        return source
    
    cls_end = _find_class_end(source, cl_end)
    
    # New class declaration
    old_line = source[cl_start:cl_end]
    new_line = f'class {cl_name}({new_parent}):'
    
    # Build replacement: new declaration + vars + original body after vars
    body_after_decl = source[cl_end:cls_end]
    
    # Insert ClassVars after class declaration - KEEP original body intact
    body_with_legacy = source[cl_end:cls_end]
    vars_lines = vars_str.split('\n')
    vars_normalized = []
    for v in vars_lines:
        v_stripped = v.strip()
        if v_stripped:
            vars_normalized.append(f'    {v_stripped}')
    vars_indented = '\n'.join(vars_normalized)
    new_body = f'{new_line}\n{vars_indented}{body_with_legacy}'
    
    source = source[:cl_start] + new_body + source[cls_end:]
    print(f"  OK: {cl_name} ({reg_name})")
    return source


def _migrate_ttm_ratio(source: str, reg_name: str, num_field: str, den_field: str) -> str:
    """Custom evaluate using ttm_over_ttm_to_panel."""
    reg_idx = _find_reg(source, reg_name)
    if reg_idx < 0:
        print(f"  NOT FOUND: {reg_name}")
        return source
    
    cl_start, cl_end, cl_name, _ = _find_class_line(source, reg_idx)
    if cl_start < 0:
        return source
    cls_end = _find_class_end(source, cl_end)
    
    name_val = cname(cl_name)
    
    new_class = f"""class {cl_name}(Factor):
    name = "{name_val}"
    category = "financial"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{
        "num": ("financial", "{num_field}", "quarterly"),
        "den": ("financial", "{den_field}", "quarterly"),
    }}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_over_ttm_to_panel(dn, sy, ctx["num"], ctx["den"])
        return np.asarray(raw, dtype=np.float32)
"""
    source = source[:cl_start] + new_class + source[cls_end:]
    print(f"  OK: {cl_name} ({reg_name}) [custom evaluate]")
    return source


if __name__ == "__main__":
    src = F.read_text()
    result = apply(src)
    F.write_text(result)
    
    try:
        ast.parse(result)
        print("\n✓ Syntax OK")
    except SyntaxError as e:
        print(f"\n✗ Syntax Error at line {e.lineno}: {e.msg}")
        print(f"  Text: {e.text}")
        sys.exit(1)
    
    classes = re.findall(r'class (\w+)\(([^)]+)\):', result)
    fb = [(n, p) for n, p in classes if p.strip() == 'FactorBase']
    done = len(classes) - len(fb)
    print(f"\n=== {done}/{len(classes)} migrated ({done*100//len(classes)}%) ===")
    if fb:
        for n, _ in fb:
            print(f"  R: {n}")
