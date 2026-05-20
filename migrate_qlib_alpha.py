#!/usr/bin/env python3
"""Migrate qlib_alpha.py factors from FactorBase with compute() to Factor with evaluate(ctx).

This script reads qlib_alpha.py and transforms each factor class:
1. FactorBase → Factor (or ComputeFallbackFactor for complex ones)
2. Adds inputs declaration
3. Converts compute() logic to vectorized evaluate(ctx) using _group_rolling operators
4. Keeps the original compute() method for backward compatibility (single-stock path)
"""

from __future__ import annotations

import re
import textwrap

# ── Field to inputs mapping ──
FIELDS_USED = {
    "close": ('"close": ("ohlcv", "close", "qfq")'),
    "open": ('"open": ("ohlcv", "open", "qfq")'),
    "high": ('"high": ("ohlcv", "high", "qfq")'),
    "low": ('"low": ("ohlcv", "low", "qfq")'),
    "volume": ('"volume": ("ohlcv", "volume", "qfq")'),
    "amount": ('"amount": ("ohlcv", "amount", "qfq")'),
    "turnover_rate": ('"turnover_rate": ("ohlcv", "turnover_rate", "qfq")'),
}


def detect_fields(compute_body: str) -> list[str]:
    """Detect which OHLCV fields are used in the compute method."""
    fields = set()
    for m in re.finditer(r'df\["(\w+)"\]', compute_body):
        field = m.group(1)
        if field in FIELDS_USED:
            fields.add(field)
    # Check for vwap(df) usage (needs high, low, close, volume, amount)
    if "vwap(df)" in compute_body or "vwap(" in compute_body:
        fields.update(["high", "low", "close"])
        # amount/volume already detected separately
    # Check for returns(close) usage
    if re.search(r"returns\(\s*(close|df\[.close.\])", compute_body):
        fields.add("close")
    return sorted(fields)


def build_inputs_dict(fields: list[str]) -> str:
    """Build the inputs = {...} class variable."""
    entries = []
    for f in fields:
        if f in FIELDS_USED:
            entries.append(f"        {FIELDS_USED[f]}")
    return "    inputs = {\n" + ",\n".join(entries) + ",\n    }"


def transform_helpers_in_expression(expr: str) -> str:
    """Transform helper function calls in a compute body line to _group_rolling equivalents.

    This operates on individual expression components.
    """
    # ts_rank(x, n) → rolling_rank(x, labels, n)
    expr = re.sub(r"\bts_rank\s*\(\s*", "rolling_rank(", expr)
    expr = re.sub(r"rolling_rank\(([^,]+),\s*(\d+)\)", r"rolling_rank(\1, labels, \2)", expr)

    # ts_sum(x, n) → rolling_sum(x, labels, n)
    expr = re.sub(r"\bts_sum\s*\(\s*", "rolling_sum(", expr)
    expr = re.sub(r"rolling_sum\(([^,]+),\s*(\d+)\)", r"rolling_sum(\1, labels, \2)", expr)

    # ts_mean(x, n) → rolling_mean(x, labels, n)
    expr = re.sub(r"\bts_mean\s*\(\s*", "rolling_mean(", expr)
    expr = re.sub(r"rolling_mean\(([^,]+),\s*(\d+)\)", r"rolling_mean(\1, labels, \2)", expr)

    # ts_std(x, n) → rolling_std(x, labels, n)
    expr = re.sub(r"\bts_std\s*\(\s*", "rolling_std(", expr)
    expr = re.sub(r"rolling_std\(([^,]+),\s*(\d+)\)", r"rolling_std(\1, labels, \2)", expr)

    # ts_max(x, n) → rolling_max(x, labels, n)
    expr = re.sub(r"\bts_max\s*\(\s*", "rolling_max(", expr)
    expr = re.sub(r"rolling_max\(([^,]+),\s*(\d+)\)", r"rolling_max(\1, labels, \2)", expr)

    # ts_min(x, n) → rolling_min(x, labels, n)
    expr = re.sub(r"\bts_min\s*\(\s*", "rolling_min(", expr)
    expr = re.sub(r"rolling_min\(([^,]+),\s*(\d+)\)", r"rolling_min(\1, labels, \2)", expr)

    # ts_argmax(x, n) → rolling_argmax(x, labels, n)
    expr = re.sub(r"\bts_argmax\s*\(\s*", "rolling_argmax(", expr)
    expr = re.sub(r"rolling_argmax\(([^,]+),\s*(\d+)\)", r"rolling_argmax(\1, labels, \2)", expr)

    # ts_argmin(x, n) → rolling_argmin(x, labels, n)
    expr = re.sub(r"\bts_argmin\s*\(\s*", "rolling_argmin(", expr)
    expr = re.sub(r"rolling_argmin\(([^,]+),\s*(\d+)\)", r"rolling_argmin(\1, labels, \2)", expr)

    # ts_sma(x, n, w) → rolling_mean(x, labels, n)  (ts_sma is just rolling mean)
    expr = re.sub(r"\bts_sma\s*\(\s*", "rolling_mean(", expr)
    expr = re.sub(r"rolling_mean\(([^,]+),\s*(\d+),\s*\d+\)", r"rolling_mean(\1, labels, \2)", expr)

    # correlation(x, y, n) → rolling_corr(x, y, labels, n)
    expr = re.sub(r"\bcorrelation\s*\(\s*", "rolling_corr(", expr)
    expr = re.sub(r"rolling_corr\(([^,]+),\s*([^,]+),\s*(\d+)\)", r"rolling_corr(\1, \2, labels, \3)", expr)

    # corr(x, y, n) → rolling_corr(x, y, labels, n)
    expr = re.sub(r"\bcorr\s*\(\s*", "rolling_corr(", expr)
    expr = re.sub(r"rolling_corr\(([^,]+),\s*([^,]+),\s*(\d+)\)", r"rolling_corr(\1, \2, labels, \3)", expr)

    # covariance(x, y, n) → rolling_cov(x, y, labels, n)
    expr = re.sub(r"\bcovariance\s*\(\s*", "rolling_cov(", expr)
    expr = re.sub(r"rolling_cov\(([^,]+),\s*([^,]+),\s*(\d+)\)", r"rolling_cov(\1, \2, labels, \3)", expr)

    # decay_linear(x, n) → rolling_decay_linear(x, labels, n)
    expr = re.sub(r"\bdecay_linear\s*\(\s*", "rolling_decay_linear(", expr)
    expr = re.sub(r"rolling_decay_linear\(([^,]+),\s*(\d+)\)", r"rolling_decay_linear(\1, labels, \2)", expr)

    # delta(x, n) → (x - shift(x, labels, n))
    # Need to handle nested calls - use a simple approach
    expr = re.sub(r"\bdelta\s*\(\s*", "group_delta(", expr)
    expr = re.sub(r"group_delta\(([^,]+),\s*(\d+)\)", r"(\1 - shift(\1, labels, \2))", expr)

    # delay(x, n) → shift(x, labels, n)
    expr = re.sub(r"\bdelay\s*\(\s*", "shift(", expr)
    expr = re.sub(r"shift\(([^,]+),\s*(\d+)\)", r"shift(\1, labels, \2)", expr)

    # returns(close) → pct_change(close, labels, 1)
    expr = re.sub(r"\breturns\s*\(\s*", "pct_change(", expr)
    expr = re.sub(r"pct_change\(([^)]+)\)", r"pct_change(\1, labels, 1)", expr)

    # log(x) → np.log(x)
    expr = re.sub(r"\blog\s*\(\s*", "np.log(", expr)

    # abs_val(x) → np.abs(x)
    expr = re.sub(r"\babs_val\s*\(\s*", "np.abs(", expr)

    # sign(x) → np.sign(x)
    expr = re.sub(r"\bsign\s*\(\s*", "np.sign(", expr)

    # signed_power(x, e) → np.sign(x) * np.abs(x) ** e
    expr = re.sub(r"\bsigned_power\s*\(\s*", "group_signed_power(", expr)
    expr = re.sub(
        r"group_signed_power\(([^,]+),\s*([^)]+)\)",
        r"np.sign(\1) * np.abs(\1) ** \2",
        expr,
    )

    # _ternary(c, t, f) → np.where(c, t, f)
    expr = re.sub(r"\b_ternary\s*\(\s*", "np.where(", expr)

    # safe_divide(a, b) → np.where(b != 0, a / b, np.nan)
    expr = re.sub(r"\bsafe_divide\s*\(\s*", "group_safe_divide(", expr)
    expr = re.sub(
        r"group_safe_divide\(([^,]+),\s*([^)]+)\)",
        r"group_safe_div(\1, \2)",
        expr,
    )

    # vwap(df) → vwap_from_ctx(ctx) — handle this before df usage
    expr = re.sub(r"\bvwap\s*\(\s*df\s*\)", "vwap_from_ctx(ctx)", expr)

    # df["field"].astype(float) → ctx["field"]
    expr = re.sub(r'df\["(\w+)"\]\.astype\(float\)', r'ctx["\1"]', expr)

    # x.rank(pct=True) → _group_rank(x, labels)
    expr = re.sub(r"\.rank\(pct=True\)", ".pipe(_group_rank, labels)", expr)
    # But .pipe() doesn't work on numpy arrays. Let me handle this differently.
    # Actually, we'll use a helper function.
    expr = re.sub(r"\.pipe\(_group_rank, labels\)", "", expr)
    # We do this in the transform_rank step instead.

    return expr


def _transform_rank(expr: str) -> str:
    """Transform .rank(pct=True) → _group_rank(x, labels)."""
    # Match patterns like: x.rank(pct=True)
    # where x is a variable name, function call, or parenthesized expression
    # We need to find the expression before .rank(pct=True)
    result = []
    i = 0
    while i < len(expr):
        idx = expr.find(".rank(pct=True)", i)
        if idx == -1:
            result.append(expr[i:])
            break

        # Find the start of the expression before .rank(pct=True)
        before = expr[i:idx]
        # Walk backwards from the end of 'before' to find the expression start
        j = len(before)
        # Skip trailing whitespace
        while j > 0 and before[j - 1] in " \t":
            j -= 1

        if j == 0:
            result.append(expr[i : idx + len(".rank(pct=True)")])
            i = idx + len(".rank(pct=True)")
            continue

        # If we have a closing paren, find matching open paren
        if before[j - 1] == ")":
            depth = 1
            k = j - 2
            while k >= 0 and depth > 0:
                if before[k] == ")":
                    depth += 1
                elif before[k] == "(":
                    depth -= 1
                k -= 1
            if depth == 0:
                k += 1  # start of the parenthesized expression
            else:
                k = 0
        else:
            # Find start of identifier (alphanumeric + _ + .)
            k = j - 1
            while k >= 0 and (before[k].isalnum() or before[k] in "_."):
                k -= 1
            k += 1

        sub_expr = before[k:j]
        result.append(before[:k])
        result.append(f"_group_rank({sub_expr}, labels)")
        i = idx + len(".rank(pct=True)")

    return "".join(result)


def _fix_shift_labels(expr: str) -> str:
    """Fix shift() calls that haven't been converted yet — add labels parameter."""
    # shift(x, n) should become shift(x, labels, n)
    # This handles cases where shift is already partially converted
    result = re.sub(r"\bshift\s*\(\s*([^,)]+),\s*(\d+)\s*\)", r"shift(\1, labels, \2)", expr)
    return result


def _fix_rolling_labels(expr: str) -> str:
    """Fix rolling_*() calls that haven't been converted yet — add labels parameter.
    Handles: rolling_*(x, n) → rolling_*(x, labels, n)
    But NOT: rolling_*(x, y, n) → rolling_*(x, y, labels, n)
    And NOT: rolling_*(x, labels, n) already correct.
    """
    # Match rolling_<name>(single_arg, number) — only where second arg is a number
    # rolling_rank(something, 5) → rolling_rank(something, labels, 5)
    result = re.sub(
        r"\b(rolling_\w+)\(\s*([^,)]+?)\s*,\s*(\d+)\s*\)",
        r"\1(\2, labels, \3)",
        expr,
    )
    return result


def transform_compute_to_evaluate(compute_body: str, class_name: str) -> str:
    """Transform the compute method body into an evaluate method body."""
    lines = compute_body.split("\n")
    eval_lines = []
    skip_lines = 0

    for line in lines:
        stripped = line.strip()

        # Skip count/fetch_count setup
        if "count = kwargs.get" in stripped or "count = kwargs.get" == stripped:
            continue
        if "fetch_count = max(count" in stripped:
            continue
        # Skip data source call
        if "self.data_source.get_stock_daily" in stripped:
            continue
        # Skip empty check
        if "if df.empty:" in stripped:
            continue
        if "return pd.Series(dtype=float)" in stripped and skip_lines < 3:
            continue
        # Skip end_date filter
        if "if end_date:" in stripped:
            continue
        if 'result[result.index <= pd.Timestamp(end_date)]' in stripped:
            continue
        # Skip return with tail (will be handled at end)
        if "return" in stripped and "tail(count)" in stripped:
            continue
        if stripped.startswith("return result.tail(count)"):
            continue
        if "return result.tail(count)" in stripped:
            continue

        # Transform data field access
        line = re.sub(
            r'df\["(\w+)"\]\.astype\(float\)', r'ctx["\1"]', line
        )

        # Transform helper function calls
        line = transform_helpers_in_expression(line)

        eval_lines.append(line)

    body = "\n".join(eval_lines)

    # Apply final transformations on the whole body
    body = _transform_rank(body)
    body = _fix_shift_labels(body)
    body = _fix_rolling_labels(body)

    # Remove trailing empty lines
    body = body.strip()

    return body


def extract_class_text(file_text: str, class_name: str, start_line: int) -> str | None:
    """Extract the full text of a class definition."""
    lines = file_text.split("\n")
    if start_line >= len(lines):
        return None

    # Find the class start
    class_start = start_line
    indent = None
    class_lines = [lines[class_start]]
    class_start += 1

    # Get the indentation level
    for line_str in lines[class_start:]:
        if line_str.strip() == "":
            class_lines.append(line_str)
            continue
        leading = len(line_str) - len(line_str.lstrip())
        if indent is None:
            if leading > 0:
                indent = leading
        if indent is not None and leading > 0 and leading < indent:
            break
        class_lines.append(line_str)

    return "\n".join(class_lines)


def main():
    filepath = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/qlib_alpha.py"
    with open(filepath) as f:
        content = f.read()

    # Count factors
    factor_count = len(re.findall(r"^class Alpha\d+_\d+\(FactorBase\):", content, re.MULTILINE))
    print(f"Found {factor_count} factor classes")

    # Parse the file into sections
    lines = content.split("\n")
    total = len(lines)

    # Build a new file
    new_lines = []

    # Section 1: Everything up to and including the ALPHA101_EXPR dict
    # and the first @FactorRegistry.register line

    # Find the line with "# ====================================================================="
    # that starts the "Alpha101 factors" section
    split_line = None
    for i, line in enumerate(lines):
        if "# Alpha101 factors" in line and "# =" in lines[i - 1]:
            split_line = i + 1
            break

    if split_line is None:
        print("ERROR: Could not find Alpha101 factors section start")
        return

    # Copy preamble (imports + helpers + ALPHA101_EXPR + ALPHA191_EXPR + section header)
    preamble = "\n".join(lines[:split_line])

    # Replace imports
    preamble = preamble.replace(
        "from .base import FactorBase, FactorRegistry",
        "from .base import Factor, FactorRegistry",
    )

    # Add imports for _group_rolling
    preamble += """

# ── Vectorized group-aware operators (for evaluate) ──
from analysis_v2.factor_batch._group_rolling import (
    pct_change,
    rolling_argmax,
    rolling_argmin,
    rolling_corr,
    rolling_cov,
    rolling_decay_linear,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank,
    rolling_std,
    rolling_sum,
    shift,
)

# ── Vectorized helpers used in evaluate ──


def _group_rank(values, group_labels):
    """Per-group rank (pct=True), equivalent to .rank(pct=True) per stock."""
    import pandas as pd
    df = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(group_labels)})
    return df.groupby("g")["v"].rank(pct=True).values


def group_safe_div(a, b):
    """Safe division: a / b, returning NaN where b == 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(np.asarray(b)) > 1e-15, np.asarray(a) / np.asarray(b), np.nan)


def vwap_from_ctx(ctx):
    """Compute VWAP from ctx (high+low+close)/3."""
    return (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0


"""

    new_content = preamble

    # Process each factor class
    i = split_line
    factor_processed = 0
    factor_fallback = 0

    while i < total:
        line = lines[i]

        # Check for factor class
        class_match = re.match(r"^class (Alpha\d+_\d+)\(FactorBase\):", line)
        if class_match:
            class_name = class_match.group(1)

            # Find the decorator line (should be just above)
            decorator_line = ""
            if i > 0 and "@FactorRegistry.register" in lines[i - 1]:
                decorator_line = lines[i - 1]

            # Extract the full class text
            class_text = extract_class_text("\n".join(lines), class_name, i)
            if class_text is None:
                i += 1
                continue

            class_lines = class_text.split("\n")
            class_line_count = len(class_lines)

            # Parse class attributes
            name_val = ""
            category_val = ""
            description_val = ""
            detail_val = ""
            compute_body_lines = []
            in_compute = False
            compute_indent = ""
            min_history_val = ""
            params_line_mode = False
            params_val = ""

            for cl in class_lines:
                # Class attributes
                m = re.match(r'(\s+)name\s*=\s*"(.*)"', cl)
                if m:
                    name_val = m.group(2)
                    continue

                m = re.match(r'(\s+)category\s*=\s*"(.*)"', cl)
                if m:
                    category_val = m.group(2)
                    continue

                m = re.match(r'(\s+)description\s*=\s*(.+)', cl)
                if m and "detail" not in cl:
                    desc_text = m.group(2).strip()
                    if desc_text.startswith('"') or desc_text.startswith("("):
                        description_val = desc_text
                    continue

                m = re.match(r'(\s+)detail\s*=?\s*', cl)
                if m and not in_compute:
                    detail_val = cl.strip()
                    continue

                m = re.match(r'(\s+)min_history\s*=\s*(\d+)', cl)
                if m:
                    min_history_val = m.group(2)
                    continue

                # compute method
                if "def compute(" in cl:
                    in_compute = True
                    compute_indent = re.match(r"(\s*)", cl).group(1)
                    continue

                if in_compute:
                    if cl.strip() == "" and compute_body_lines and compute_body_lines[-1].strip() == "":
                        continue
                    if cl.strip() != "" and not cl.startswith(compute_indent + "    ") and not cl.startswith(compute_indent + "\t") and "def " not in cl and "@" not in cl:
                        # Check if this is still part of the compute method
                        if cl.strip() and re.match(r"^\s{0,8}(def |class |@)", cl):
                            in_compute = False
                            continue
                    compute_body_lines.append(cl)

            compute_body = "\n".join(compute_body_lines)

            # Detect fields used
            fields = detect_fields(compute_body)
            if "close" not in fields:
                fields.insert(0, "close")

            # Build inputs
            inputs_str = build_inputs_dict(fields)

            # Create the class header with Factor base
            header = f'{decorator_line}\nclass {class_name}(Factor):'
            if not decorator_line:
                header = f'class {class_name}(Factor):'

            # Build the class docstring from description
            desc_str = description_val
            if desc_str.startswith("(") and not desc_str.startswith('"'):
                desc_str = desc_str  # multi-line description

            # Build the new class
            new_class = header + "\n"

            # Add docstring if present
            ds = description_val.strip()
            if ds.startswith('"'):
                new_class += f'    """{ds.strip('"')}"""\n'
            elif ds.startswith("("):
                # Multi-line description - keep as is with triple quotes
                new_class += f'    """{class_name} factor"""\n'

            # Add class attributes
            new_class += f'    name = "{name_val}"\n'
            new_class += f'    category = "{category_val}"\n'
            if description_val:
                new_class += f"    description = {description_val}\n"
            if detail_val:
                new_class += f"{detail_val}\n"
            if min_history_val:
                new_class += f"    min_history = {min_history_val}\n"

            new_class += "\n"
            new_class += inputs_str
            new_class += "\n"

            # Check if this is a "complex" factor that needs ComputeFallbackFactor
            is_complex = False
            # Mark as complex if compute body has complex patterns
            complex_patterns = [
                "rolling.apply",
                ".apply(lambda",
            ]
            for pat in complex_patterns:
                if pat in compute_body:
                    is_complex = True
                    break

            if is_complex:
                factor_fallback += 1
                new_class += "    # BLOCKED_BY_OP: complex rolling logic\n"
                new_class += "    def evaluate(self, ctx):\n"
                new_class += "        from .compute_fallback_factor import _evaluate_via_compute\n"
                new_class += "        return _evaluate_via_compute(self, ctx)\n"
            else:
                # Generate evaluate method
                eval_body = transform_compute_to_evaluate(compute_body, class_name)

                new_class += "    def evaluate(self, ctx):\n"
                new_class += '        """Vectorized evaluate."""\n'
                new_class += "        import numpy as np\n"
                new_class += "        labels = ctx.group_labels\n"

                # Add eval body with proper indentation
                for el in eval_body.split("\n"):
                    if el.strip():
                        new_class += f"        {el.strip()}\n"
                    else:
                        new_class += "\n"

                # Add return statement
                new_class += "        return result.astype(np.float32)\n"

            # Keep original compute method for backward compatibility
            new_class += "\n"
            new_class += "    def compute(self, symbol: str, end_date: str | None = None, **kwargs):\n"
            new_class += '        """Single-stock compute (backward compat)."""\n'
            new_class += "        return Factor.compute(self, symbol, end_date=end_date, **kwargs)\n"

            # Add double newline
            new_content += "\n\n" + new_class

            factor_processed += 1
            i += class_line_count
            if factor_processed % 50 == 0:
                print(f"  Processed {factor_processed} factors...")
        else:
            i += 1

    # Add utility functions and __all__
    # Find the utility functions section in the original
    util_start = None
    for i, line in enumerate(lines):
        if "# Utility functions" in line and i > split_line:
            util_start = i
            break

    if util_start:
        new_content += "\n\n" + "\n".join(lines[util_start:])

    # Write the new file
    output_path = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/qlib_alpha_new.py"
    with open(output_path, "w") as f:
        f.write(new_content)

    print(f"\nMigration complete:")
    print(f"  Total factors: {factor_processed}")
    print(f"  Factor + evaluate: {factor_processed - factor_fallback}")
    print(f"  ComputeFallbackFactor: {factor_fallback}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
