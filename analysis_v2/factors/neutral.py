"""
中性化因子 — 对原始因子进行行业和市值对冲
"""

from typing import Optional, List
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .preprocess import neutralize_series


@FactorRegistry.register("neutralized_factor", aliases=["neutralized", "中性化因子"])
class NeutralizedFactor(FactorBase):
    """中性化因子包装器。
    
    对指定的原始因子在横截面上进行行业(Industry)和市值(Size)中性化处理。
    注意：此计算需要横截面数据，单只股票计算时会自动获取全市场成分股。
    """

    name = "neutralized_factor"
    category = "transformation"
    description = "中性化后的因子 (Residual of: Factor ~ Industry + Size)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        base_factor: str = "roe_ttm",
        index_code: str = "000300.XSHG",
        **kwargs,
    ) -> pd.Series:
        """计算中性化因子值。
        
        由于中性化是横截面操作，单股计算会触发该股所属指数成分股的全量计算。
        """
        target_date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        symbols = self.data_source.get_index_components(index_code, target_date)
        if symbol not in symbols:
            symbols.append(symbol)

        base_factor_obj = FactorRegistry.get(base_factor)
        if not base_factor_obj:
            raise ValueError(f"Base factor not found: {base_factor}")
        
        cross_section = {}
        for s in symbols:
            val = base_factor_obj.compute(s, end_date=target_date, count=60)
            if not val.empty:
                cross_section[s] = val.iloc[-1]
        
        df = pd.DataFrame.from_dict(cross_section, orient='index', columns=['raw_factor'])
        
        for s in symbols:
            size_df = self.data_source.get_valuation(s, end_date=target_date)
            if not size_df.empty:
                df.loc[s, 'size'] = np.log(size_df['market_cap'].iloc[-1])
        
        ind_df = self.data_source.get_industry_classification(symbols)
        if not ind_df.empty:
            df = df.merge(ind_df[['symbol', 'industry']], left_index=True, right_on='symbol', how='left')
            df = df.set_index('symbol')

        df = df.dropna()
        if df.empty:
            return pd.Series(dtype=float)

        industry_dummies = pd.get_dummies(df['industry'], prefix='ind')
        X = pd.concat([df[['size']], industry_dummies], axis=1).astype(float)
        y = df['raw_factor']

        try:
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            model.fit(X, y)
            df['neutralized'] = y - model.predict(X)
        except ImportError:
            if 'industry' in df.columns:
                industry_means = y.groupby(df['industry']).transform('mean')
                df['neutralized'] = y - industry_means
            else:
                df['neutralized'] = y - y.mean()

        if symbol in df.index:
            return pd.Series([df.loc[symbol, 'neutralized']], index=[pd.Timestamp(target_date)])
        
        return pd.Series(dtype=float)
