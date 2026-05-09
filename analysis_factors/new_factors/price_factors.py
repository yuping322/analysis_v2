from typing import Optional
import pandas as pd
from analysis_v2.factors.base import FactorBase, FactorRegistry


@FactorRegistry.register("price_no_fq", aliases=["price_no_fq", "不复权收盘价"])
class PriceNoFQFactor(FactorBase):
    name = "price_no_fq"
    category = "technical"
    description = "不复权收盘价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 300)
        fetch_count = max(count + 10, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none",
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        result = df["close"].astype(float)
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            result = result.tail(count)
        return result
