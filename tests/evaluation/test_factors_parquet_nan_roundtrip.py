"""Regression test: factors.parquet round-trip must preserve missing factor
values as NaN, not silently convert them to 0.

PackageIO._write_factors_parquet already skips NaN/None cells when writing
(sparse long-format encoding — a missing value simply gets no row). A prior
version of _read_factors_parquet then called ``pivot.fillna(0)`` when
reconstructing the wide panel, turning every legitimately-missing cell into
a real 0.0 — for a factor with partial coverage (delisted stocks, missing
fundamentals on some dates), this silently biases IC / group-return
calculations downstream.
"""

from __future__ import annotations

import math

from analysis_v2.evaluation.protocol.package import PackageIO


def test_read_factors_parquet_preserves_nan(tmp_path):
    factors_data = {
        "f1": {
            "index": ["2022-01-03", "2022-01-04", "2022-01-05"],
            "columns": ["S000", "S001", "S002"],
            "values": [
                [1.0, 2.0, 3.0],
                [4.0, None, 6.0],  # S001 missing on 2022-01-04
                [7.0, 8.0, None],  # S002 missing on 2022-01-05
            ],
        }
    }

    PackageIO._write_factors_parquet(factors_data, tmp_path)
    result = PackageIO._read_factors_parquet(tmp_path / "factors.parquet")

    assert "f1" in result
    values = result["f1"]["values"]
    cols = result["f1"]["columns"]

    s001_idx = cols.index("S001")
    s002_idx = cols.index("S002")

    assert math.isnan(values[1][s001_idx]), (
        "missing value round-tripped as something other than NaN "
        f"(got {values[1][s001_idx]!r}) — fillna(0) regression"
    )
    assert math.isnan(values[2][s002_idx]), (
        "missing value round-tripped as something other than NaN "
        f"(got {values[2][s002_idx]!r}) — fillna(0) regression"
    )
    # Present values must round-trip exactly, not just the missing ones.
    s000_idx = cols.index("S000")
    assert values[0][s000_idx] == 1.0
    assert values[1][s000_idx] == 4.0
    assert values[2][s000_idx] == 7.0
