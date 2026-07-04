"""特征存储：管理训练/推理特征的读取、缓存和版本控制。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from analysis_v2.core.store.normalize import normalize_for_storage

logger = logging.getLogger(__name__)


class FeatureStore:
    """简单的本地特征存储，支持 CSV 和 Parquet 格式。

    目录结构：
        {root}/
          {feature_set_name}/
            {trade_date}.parquet   # 按日分区
          metadata.json            # 特征集元信息
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        df: pd.DataFrame,
        feature_set: str,
        trade_date: str | None = None,
        fmt: str = "parquet",
    ) -> Path:
        """保存特征数据。

        参数
        ----
        df : pd.DataFrame
            特征数据框。
        feature_set : str
            特征集名称（子目录名）。
        trade_date : str | None
            若指定，按日期分区保存；否则保存为 all.{fmt}。
        fmt : str
            存储格式："parquet" 或 "csv"。

        返回
        ----
        Path
            保存路径。
        """
        feature_dir = self.root / feature_set
        feature_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{trade_date}.{fmt}" if trade_date else f"all.{fmt}"
        path = feature_dir / filename

        if fmt == "parquet":
            normalize_for_storage(df).to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")

        logger.info("特征已保存：%s（shape=%s）", path, df.shape)
        return path

    def load(
        self,
        feature_set: str,
        trade_date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """加载特征数据。

        参数
        ----
        feature_set : str
            特征集名称。
        trade_date : str | None
            指定单日加载。
        start_date, end_date : str | None
            日期范围过滤（仅在加载全量数据时有效）。

        返回
        ----
        pd.DataFrame
            特征数据框。
        """
        feature_dir = self.root / feature_set
        if not feature_dir.exists():
            raise FileNotFoundError(f"特征集不存在：{feature_dir}")

        if trade_date:
            # 尝试 parquet 和 csv
            for ext in ("parquet", "csv"):
                path = feature_dir / f"{trade_date}.{ext}"
                if path.exists():
                    df = (
                        pd.read_parquet(path) if ext == "parquet" else pd.read_csv(path)
                    )
                    logger.info("加载特征：%s（shape=%s）", path, df.shape)
                    return df
            raise FileNotFoundError(f"找不到 {trade_date} 的特征文件：{feature_dir}")

        # 加载全量（all.parquet 或 all.csv）
        for ext in ("parquet", "csv"):
            path = feature_dir / f"all.{ext}"
            if path.exists():
                df = pd.read_parquet(path) if ext == "parquet" else pd.read_csv(path)
                # 日期过滤
                if "trade_date" in df.columns:
                    df["trade_date"] = pd.to_datetime(df["trade_date"])
                    if start_date:
                        df = df[df["trade_date"] >= pd.Timestamp(start_date)]
                    if end_date:
                        df = df[df["trade_date"] <= pd.Timestamp(end_date)]
                logger.info("加载特征：%s（shape=%s）", path, df.shape)
                return df

        # 尝试按日期分区加载并合并
        files = sorted(feature_dir.glob("*.parquet")) + sorted(
            feature_dir.glob("*.csv")
        )
        if not files:
            raise FileNotFoundError(f"特征集为空：{feature_dir}")

        dfs = []
        for f in files:
            try:
                d = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
                dfs.append(d)
            except Exception as e:
                logger.warning("加载文件失败 %s：%s", f, e)

        if not dfs:
            raise ValueError(f"特征集所有文件加载失败：{feature_dir}")

        df = pd.concat(dfs, ignore_index=True)
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            if start_date:
                df = df[df["trade_date"] >= pd.Timestamp(start_date)]
            if end_date:
                df = df[df["trade_date"] <= pd.Timestamp(end_date)]

        logger.info("合并加载特征：%d 个文件，shape=%s", len(dfs), df.shape)
        return df

    def list_feature_sets(self) -> list[str]:
        """列出所有特征集名称。"""
        return [d.name for d in self.root.iterdir() if d.is_dir()]
