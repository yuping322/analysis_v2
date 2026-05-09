from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_table(path: str) -> pd.DataFrame:
    # 先按本地路径兼容实现，后续可替换为 OSS SDK
    local_path = Path(path)
    if local_path.suffix == ".parquet":
        return pd.read_parquet(local_path)
    if local_path.suffix == ".csv":
        return pd.read_csv(local_path)
    raise ValueError(f"Unsupported input format: {path}")


def write_table(df: pd.DataFrame, path: str) -> None:
    local_path = Path(path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.suffix == ".parquet":
        df.to_parquet(local_path, index=False)
        return
    if local_path.suffix == ".csv":
        df.to_csv(local_path, index=False)
        return
    raise ValueError(f"Unsupported output format: {path}")
