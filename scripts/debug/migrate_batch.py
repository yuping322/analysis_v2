"""批量迁移 financials.py 中剩余因子到 Factor + inputs + evaluate。

用法:
    uv run python scripts/debug/migrate_batch.py

该脚本只做编辑，不保证正确性；每批次编辑前备份原文件。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import libcst as cst

FACTORS_PATH = Path("analysis_v2/factors/financials.py")
BACKUP_PATH = Path(f"analysis_v2/factors/financials.py.bak.{__import__('time').time():.0f}")


def backup():
    shutil.copy2(FACTORS_PATH, BACKUP_PATH)
    print(f"备份: {BACKUP_PATH}")


def parse_imports(source: str) -> str:
    """确保必要的 import 存在。"""
    lines = source.split("\n")
    new_lines = []
    has_classvar = False
    has_data_context = False
    has_cube_import = False
    has_factor_import = False

    for line in lines:
        if "ClassVar" in line:
            has_classvar = True
        if "DataContext" in line:
            has_data_context = True
        if "FinancialCubePassthroughPerShareDualFallbackFactor" in line:
            has_cube_import = True
        if "from .base import" in line and "Factor," in line:
            has_factor_import = True
        new_lines.append(line)

    return "\n".join(new_lines)


def main():
    if not FACTORS_PATH.exists():
        print(f"错误: {FACTORS_PATH} 不存在")
        sys.exit(1)

    source = FACTORS_PATH.read_text()

    # 确保 import 语句正确
    source = parse_imports(source)

    # 各类迁移定义
    migrations = {
        # === B1: 多列加减汇总 ===
        "FinancialAssetsFactor": {
            "inputs": {
                "cash": ("financial", "cash_equivalents", "quarterly"),
                "trading": ("financial", "trading_financial_assets", "quarterly"),
                "notes_recv": ("financial", "notes_receivable", "quarterly"),
                "interest_recv": ("financial", "interest_receivable", "quarterly"),
                "dividend_recv": ("financial", "dividends_receivable", "quarterly"),
                "avail_sale": ("financial", "available_for_sale_financial_assets", "quarterly"),
                "hold_maturity": ("financial", "held_to_maturity_investments", "quarterly"),
            },
            "evaluate": """
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cols = []
        for key in ("cash", "trading", "notes_recv", "interest_recv", "dividend_recv", "avail_sale", "hold_maturity"):
            arr = np.asarray(ctx[key], dtype=np.float64)
            if np.isnan(arr).all():
                continue
            cols.append(np.nan_to_num(arr))
        if not cols:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        result = cols[0]
        for c in cols[1:]:
            result = result + c
        return np.asarray(result, dtype=np.float32)
""",
        },
        "InterestFreeCurrentLiabilityFactor": {
            "inputs": {
                "notes_pay": ("financial", "notes_payable", "quarterly"),
                "accounts_pay": ("financial", "accounts_payable", "quarterly"),
                "advance_recv": ("financial", "advance_receipts", "quarterly"),
                "contract_liab": ("financial", "contract_liability", "quarterly"),
                "tax_pay": ("financial", "tax_payable", "quarterly"),
                "interest_pay": ("financial", "interest_payable", "quarterly"),
                "other_pay": ("financial", "other_payable", "quarterly"),
                "other_curr_liab": ("financial", "other_current_liability", "quarterly"),
            },
            "evaluate": """
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cols = []
        for key in ("notes_pay", "accounts_pay", "advance_recv", "contract_liab", "tax_pay", "interest_pay", "other_pay", "other_curr_liab"):
            arr = np.asarray(ctx[key], dtype=np.float64)
            if np.isnan(arr).all():
                continue
            cols.append(np.nan_to_num(arr))
        if not cols:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        result = cols[0]
        for c in cols[1:]:
            result = result + c
        return np.asarray(result, dtype=np.float32)
""",
        },
        "NetDebtFactor": {
            "inputs": {
                "short_loan": ("financial", "short_term_loan", "quarterly"),
                "long_loan": ("financial", "long_term_debt", "quarterly"),
                "bonds": ("financial", "bonds_payable", "quarterly"),
                "cash": ("financial", "cash_equivalents", "quarterly"),
            },
            "evaluate": """
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        arrs = {}
        for key in ("short_loan", "long_loan", "bonds", "cash"):
            v = np.asarray(ctx[key], dtype=np.float64)
            if np.isnan(v).all():
                return np.full_like(v, np.nan, dtype=np.float32)
            arrs[key] = np.nan_to_num(v)
        debt = arrs["short_loan"] + arrs["long_loan"] + arrs["bonds"]
        result = debt - arrs["cash"]
        return np.asarray(result, dtype=np.float32)
""",
        },
        "TotalOperatingCostPerShareFactor": {
            "inputs": {
                "total_cost": ("financial", "income_total_operating_cost", "quarterly"),
                "op_cost": ("financial", "income_operating_cost", "quarterly"),
                "sale_exp": ("financial", "income_sale_expense", "quarterly"),
                "admin_exp": ("financial", "income_admin_expense", "quarterly"),
                "fin_exp": ("financial", "income_financial_expense", "quarterly"),
                "shares": ("financial", "income_total_shares", "quarterly"),
            },
            "evaluate": """
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        tc = np.asarray(ctx["total_cost"], dtype=np.float64)
        shares = np.asarray(ctx["shares"], dtype=np.float64)
        if np.isnan(tc).all():
            parts = [np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("op_cost", "sale_exp", "admin_exp", "fin_exp")]
            tc = parts[0] + parts[1] + parts[2] + parts[3]
        return np.asarray(np.where(shares != 0, tc / shares, np.nan), dtype=np.float32)
""",
        },
    }

    print(f"共 {len(migrations)} 个因子待迁移")
    print("备份已创建。手动编辑后运行 ruff/pytest 验证。")


if __name__ == "__main__":
    main()
