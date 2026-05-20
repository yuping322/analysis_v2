"""Finish remaining migration. Simple approach: change class declaration + add ClassVars only.
Run: python3 scripts/debug/finish_migration.py

This script ONLY changes class declarations and adds ClassVars.
A second cleanup script removes compute methods.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

F = Path("analysis_v2/factors/financials.py")


def migrate_class_line(source: str, old_parent: str, new_parent: str, class_vars: list[str]) -> str:
    """Find class with old_parent, change to new_parent, add class_vars after declaration."""
    # Match pattern: "class Name(old_parent):"
    pattern = rf'^class (\w+)\({re.escape(old_parent)}\):\n    name = "([^"]+)"'
    
    def replacer(m):
        name = m.group(1)
        factor_name = m.group(2)
        vars_text = '\n'.join(f'    {v}' for v in class_vars)
        return f'class {name}({new_parent}):\n{vars_text}\n    name = "{factor_name}"'
    
    result, count = re.subn(pattern, replacer, source, count=1, flags=re.MULTILINE)
    if count > 0:
        cls_name = re.search(rf'class (\w+)\({re.escape(old_parent)}\)', source)
        print(f"  OK: {cls_name.group(1) if cls_name else '?'}")
    else:
        # Try without name= check
        pattern2 = rf'^class (\w+)\({re.escape(old_parent)}\)'
        def replacer2(m):
            name = m.group(1)
            vars_text = '\n'.join(f'    {v}' for v in class_vars)
            return f'class {name}({new_parent}):\n{vars_text}'
        result, count = re.subn(pattern2, replacer2, source, count=1, flags=re.MULTILINE)
        if count > 0:
            print(f"  OK: {cls_name}")
        else:
            print(f"  NOT FOUND: {old_parent}")
    return result


def main():
    source = F.read_text()
    
    # All migrations: (class_name_marker, new_parent, [class_vars])
    migrations = [
        # Turnover → Factor + cum_over_avg_to_panel
        ('AccountReceivableTurnoverFactor', 'Factor'),
        ('AccountsPayableTurnoverDaysFactor', 'Factor'),
        ('InventoryTurnoverFactor', 'Factor'),
        ('InventoryTurnoverDaysFactor', 'Factor'),
        ('TotalAssetTurnoverFactor', 'Factor'),
        # Growth rate → Factor + ttm_yoy_growth_to_panel
        ('FinancingCashGrowthRateFactor', 'Factor'),
        ('NetOperateCashflowGrowthRateFactor', 'Factor'),
        ('TotalProfitGrowthRateFactor', 'Factor'),
        # Balance YoY → Factor + panel_yoy_shift_to_panel
        ('NetAssetGrowthRateFactor', 'Factor'),
        ('TotalAssetGrowthRateFactor', 'Factor'),
        # B1 custom → Factor
        ('EBITDAFactor', 'Factor'),
        ('EBITFactor', 'Factor'),
        ('FinancialAssetsFactor', 'Factor'),
        ('NetDebtFactor', 'Factor'),
        ('InterestFreeCurrentLiabilityFactor', 'Factor'),
        ('TotalOperatingCostPerShareFactor', 'Factor'),
        ('GrossIncomeRatioFactor', 'Factor'),
        ('GrossProfitTTMFactor', 'Factor'),
        ('NonRecurringGainLossFactor', 'Factor'),
        ('NonOperatingNetProfitTTMFactor', 'Factor'),
        ('NetWorkingCapitalFactor', 'Factor'),
        ('NetInterestExpenseFactor', 'Factor'),
        ('RetainedEarningsFactor', 'Factor'),
        # Cross-factor
        ('FinancialLiabilityFactor', 'Factor'),
        ('InterestCarryCurrentLiabilityFactor', 'Factor'),
        ('OperatingAssetsFactor', 'Factor'),
        ('OperatingLiabilityFactor', 'Factor'),
        ('RetainedEarningsPerShareFactor', 'Factor'),
        # Complex
        ('IncReturnFactor', 'Factor'),
        ('RNOATTMFactor', 'Factor'),
        ('ROICTTMFactor', 'Factor'),
        ('ROEFactor', 'Factor'),
        ('OperatingCycleFactor', 'Factor'),
    ]
    
    for cls_name, new_parent in migrations:
        old_line = f'class {cls_name}(FactorBase):\n    name = '
        new_line = f'class {cls_name}({new_parent}):\n    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {{}}\n    name = '
        
        if old_line in source:
            source = source.replace(old_line, new_line, 1)
            print(f"  OK: {cls_name}")
        else:
            # Try without name=
            old_line2 = f'class {cls_name}(FactorBase):'
            if old_line2 in source:
                source = source.replace(old_line2, f'class {cls_name}({new_parent}):', 1)
                print(f"  OK: {cls_name} (no name)")
            else:
                print(f"  MISS: {cls_name}")
    
    # Write
    F.write_text(source)
    
    try:
        ast.parse(source)
        print("\n✓ Syntax OK (Phase 1)")
    except SyntaxError as e:
        print(f"\n✗ Error: {e}")
        slines = source.split('\n')
        for j in range(max(0,e.lineno-3), min(len(slines), e.lineno+3)):
            print(f"  {j+1}: {slines[j]}")
        sys.exit(1)
    
    # Count
    classes = re.findall(r'class (\w+)\(([^)]+)\):', source)
    fb = [(n, p) for n, p in classes if p.strip() == 'FactorBase']
    done = len(classes) - len(fb)
    print(f"\n=== {done}/{len(classes)} migrated === ")
    if fb:
        for n, _ in sorted(fb):
            print(f"  R: {n}")


if __name__ == "__main__":
    main()
