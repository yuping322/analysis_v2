def _hs300_symbols() -> list[str]:
    """HS300 成分股 (latest snapshot, 上层化 symbol)."""
    from pathlib import Path

    import pandas as pd

    base = Path("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        raise FileNotFoundError(f"index_components snapshot missing: {base}")
    # 找最新一个 date= 分区
    partitions = sorted(
        [p for p in base.glob("date=*") if p.is_dir()], key=lambda p: p.name
    )
    if not partitions:
        raise FileNotFoundError(f"no date= partitions under {base}")
    df = pd.read_parquet(partitions[-1] / "data.parquet")
    if "index_code" not in df.columns:
        raise RuntimeError(f"index_code missing in {partitions[-1]}")
    hs = df[df["index_code"].str.upper() == "000300.SH"]
    if hs.empty:
        msg = "HS300 (000300.SH) not in snapshot"
        raise RuntimeError(msg)
    return sorted(hs["symbol"].astype(str).str.upper().unique().tolist())


def _wide_symbols() -> list[str]:
    """HS300 + ZZ500 合并 (latest snapshot)."""
    from pathlib import Path

    import pandas as pd

    base = Path("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        raise FileNotFoundError(f"index_components snapshot missing: {base}")
    partitions = sorted(
        [p for p in base.glob("date=*") if p.is_dir()], key=lambda p: p.name
    )
    if not partitions:
        raise FileNotFoundError(f"no date= partitions under {base}")
    df = pd.read_parquet(partitions[-1] / "data.parquet")
    keep = df["index_code"].str.upper().isin({"000300.SH", "000905.SH"})
    merged = df[keep]
    return sorted(merged["symbol"].astype(str).str.upper().unique().tolist())


def _csi1000_symbols() -> list[str]:
    """CSI1000 成分股 (latest snapshot, 000852.SH)."""
    from pathlib import Path

    import pandas as pd

    base = Path("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        raise FileNotFoundError(f"index_components snapshot missing: {base}")
    partitions = sorted(
        [p for p in base.glob("date=*") if p.is_dir()], key=lambda p: p.name
    )
    if not partitions:
        raise FileNotFoundError(f"no date= partitions under {base}")
    df = pd.read_parquet(partitions[-1] / "data.parquet")
    keep = df[df["index_code"].str.upper() == "000852.SH"]
    if keep.empty:
        msg = "CSI1000 (000852.SH) not in snapshot"
        raise RuntimeError(msg)
    return sorted(keep["symbol"].astype(str).str.upper().unique().tolist())
