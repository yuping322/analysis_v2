"""A 股涨跌停判定 —— 纯函数，输入价格序列，输出 limit_up / limit_down 掩码。

2026-08-15 从 `backtesting/execution.py` 下沉到 Layer 1。原因是消费方跨了两层：
回测侧（`backtesting/{engine,sparse_signal}.py`、`integrations/short_alpha.py`）
和评估侧（`evaluation/pool_filters.py`，协议 A1.1 要求"剔除涨跌停当日观测"时
复用同一实现）。放在 backtesting 里，评估层要用就只能反向 import Layer 2，
tach 判为违规；而这段代码本身只依赖 numpy/pandas，没有任何回测语义，
放 Layer 1 两边都能直接依赖，也不必再靠延迟 import 遮掩。

判定阈值按板块区分（主板 10% / 创业板·科创板 20% / ST 5%），
`identify_stock_type` 按代码前缀推导，与涨跌停判定是同一件事，一并搬来。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PRICE_LIMIT_PCT = 0.10
GEM_PRICE_LIMIT_PCT = 0.20
STAR_PRICE_LIMIT_PCT = 0.20
ST_PRICE_LIMIT_PCT = 0.05


def identify_stock_type(codes: list[str]) -> dict[str, float]:
    result = {}
    for c in codes:
        c_str = str(c)
        if c_str.startswith(("300", "301")):
            result[c] = GEM_PRICE_LIMIT_PCT
        elif c_str.startswith(("688", "689")):
            result[c] = STAR_PRICE_LIMIT_PCT
        else:
            result[c] = DEFAULT_PRICE_LIMIT_PCT
    return result


def check_price_limit(
    date_close: pd.Series,
    prev_close: pd.Series,
    limit_pcts: dict[str, float],
) -> tuple[pd.Series, pd.Series]:
    if prev_close.empty:
        return pd.Series(index=date_close.index, dtype=bool), pd.Series(
            index=date_close.index, dtype=bool
        )

    limit_up = pd.Series(index=date_close.index, dtype=bool)
    limit_up[:] = False
    limit_down = pd.Series(index=date_close.index, dtype=bool)
    limit_down[:] = False

    for code in date_close.index:
        code_str = str(code)
        pct = limit_pcts.get(code_str, DEFAULT_PRICE_LIMIT_PCT)
        prev = prev_close.get(code, np.nan)
        if pd.isna(prev) or prev == 0:
            continue
        cur = date_close[code]
        change = (cur - prev) / prev
        if change >= pct - 0.001:
            limit_up[code] = True
        if change <= -pct + 0.001:
            limit_down[code] = True

    return limit_up, limit_down
