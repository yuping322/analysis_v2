# 代码库数值安全审计报告

**审计时间**: 2026-05-01 17:08:52

## 审计摘要

- 扫描文件数: 176
- 发现问题数: 2205

### 问题类型分布

- division: 527
- division_regex: 886
- float_comparison: 648
- math_function: 93
- eq_comparison: 51

## 详细问题列表

### alt_data_pipeline/alignment/frequency_aligner.py

- 第 402 行: Direct division without safe_divide wrapper
- 第 49 行: Potential unsafe division `forward/backward`
- 第 194 行: Potential unsafe division `weekends/holidays`
- 第 402 行: Potential unsafe division `pv / tv`
- 第 446 行: Potential unsafe division `America/New_York`
- 第 456 行: Potential unsafe division `America/Chicago`

### alt_data_pipeline/backtest/validation.py

- 第 39 行: Direct division without safe_divide wrapper
- 第 248 行: Potential float equality comparison, consider using np.isclose
- 第 311 行: Direct division without safe_divide wrapper
- 第 312 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 313 行: Direct division without safe_divide wrapper
- 第 318 行: Direct division without safe_divide wrapper
- 第 323 行: Direct division without safe_divide wrapper
- 第 327 行: Potential float equality comparison, consider using np.isclose
- 第 327 行: Direct division without safe_divide wrapper
- 第 330 行: Direct division without safe_divide wrapper
- 第 331 行: Direct division without safe_divide wrapper
- 第 334 行: Direct division without safe_divide wrapper
- 第 334 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 39 行: Potential unsafe division `trade_size_usd / adv_usd`
- 第 191 行: Potential unsafe division `training/validation`
- 第 311 行: Potential unsafe division `252 / len`
- 第 313 行: Potential unsafe division `annualized_return / volatility`
- 第 323 行: Potential unsafe division `winning_days / len`
- 第 327 行: Potential unsafe division `avg_win / avg_loss`
- 第 330 行: Potential unsafe division `avg_capacity / 100`
- 第 331 行: Potential unsafe division `daily_cost_bps / 10000`

### alt_data_pipeline/cli.py

- 第 67 行: Potential float equality comparison, consider using np.isclose
- 第 90 行: Potential float equality comparison, consider using np.isclose
- 第 131 行: Potential float equality comparison, consider using np.isclose
- 第 136 行: Direct division without safe_divide wrapper
- 第 137 行: Direct division without safe_divide wrapper
- 第 457 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 137 行: Potential unsafe division `.st_size / 1024`

### alt_data_pipeline/config.py

- 第 63 行: Direct division without safe_divide wrapper
- 第 64 行: Direct division without safe_divide wrapper
- 第 64 行: Direct division without safe_divide wrapper
- 第 65 行: Direct division without safe_divide wrapper
- 第 65 行: Direct division without safe_divide wrapper
- 第 66 行: Direct division without safe_divide wrapper
- 第 67 行: Direct division without safe_divide wrapper
- 第 120 行: Direct division without safe_divide wrapper
- 第 76 行: Potential unsafe division `Asia/Shanghai`

### alt_data_pipeline/core/cache/__init__.py

- 第 20 行: Potential unsafe division `data/factor_cache`

### alt_data_pipeline/core/cache/manager.py

- 第 62 行: Direct division without safe_divide wrapper
- 第 109 行: Potential float equality comparison, consider using np.isclose
- 第 157 行: Direct division without safe_divide wrapper
- 第 21 行: Potential unsafe division `data/factor_cache`
- 第 62 行: Potential unsafe division `date_dir / f`

### alt_data_pipeline/core/cache/memory.py

- 第 64 行: Direct division without safe_divide wrapper
- 第 64 行: Potential unsafe division `self._hits / total`

### alt_data_pipeline/core/cache/store.py

- 第 47 行: Potential float equality comparison, consider using np.isclose
- 第 137 行: Direct division without safe_divide wrapper
- 第 137 行: Direct division without safe_divide wrapper
- 第 159 行: Direct division without safe_divide wrapper
- 第 165 行: Direct division without safe_divide wrapper
- 第 200 行: Direct division without safe_divide wrapper
- 第 211 行: Direct division without safe_divide wrapper
- 第 212 行: Direct division without safe_divide wrapper
- 第 244 行: Direct division without safe_divide wrapper
- 第 269 行: Direct division without safe_divide wrapper
- 第 271 行: Direct division without safe_divide wrapper
- 第 285 行: Direct division without safe_divide wrapper
- 第 286 行: Direct division without safe_divide wrapper
- 第 308 行: Direct division without safe_divide wrapper
- 第 326 行: Direct division without safe_divide wrapper
- 第 368 行: Potential float equality comparison, consider using np.isclose
- 第 379 行: Direct division without safe_divide wrapper
- 第 381 行: Direct division without safe_divide wrapper
- 第 405 行: Direct division without safe_divide wrapper
- 第 417 行: Potential float equality comparison, consider using np.isclose
- 第 424 行: Direct division without safe_divide wrapper
- 第 434 行: Direct division without safe_divide wrapper
- 第 450 行: Potential float equality comparison, consider using np.isclose
- 第 475 行: Potential float equality comparison, consider using np.isclose
- 第 536 行: Direct division without safe_divide wrapper
- 第 135 行: Potential unsafe division `base_dir/YYYY`
- 第 137 行: Potential unsafe division `self.base_dir / year`
- 第 159 行: Potential unsafe division `date_dir / f`
- 第 165 行: Potential unsafe division `date_dir / f`
- 第 200 行: Potential unsafe division `date_dir / f`
- 第 211 行: Potential unsafe division `date_dir / f`
- 第 212 行: Potential unsafe division `date_dir / f`
- 第 244 行: Potential unsafe division `date_dir / f`
- 第 271 行: Potential unsafe division `date_dir / f`
- 第 286 行: Potential unsafe division `date_dir / f`
- 第 308 行: Potential unsafe division `date_dir / f`
- 第 379 行: Potential unsafe division `d / f`
- 第 381 行: Potential unsafe division `d / f`

### alt_data_pipeline/core/config.py

- 第 34 行: Potential float equality comparison, consider using np.isclose
- 第 35 行: Potential float equality comparison, consider using np.isclose
- 第 39 行: Potential float equality comparison, consider using np.isclose
- 第 46 行: Direct division without safe_divide wrapper
- 第 47 行: Direct division without safe_divide wrapper
- 第 48 行: Direct division without safe_divide wrapper
- 第 51 行: Direct division without safe_divide wrapper
- 第 54 行: Direct division without safe_divide wrapper
- 第 166 行: Potential float equality comparison, consider using np.isclose
- 第 179 行: Potential float equality comparison, consider using np.isclose
- 第 65 行: Potential unsafe division `Asia/Shanghai`

### alt_data_pipeline/core/field_mapping.py

- 第 56 行: Potential float equality comparison, consider using np.isclose
- 第 60 行: Potential float equality comparison, consider using np.isclose
- 第 126 行: Potential float equality comparison, consider using np.isclose
- 第 128 行: Potential float equality comparison, consider using np.isclose
- 第 129 行: Potential float equality comparison, consider using np.isclose
- 第 130 行: Potential float equality comparison, consider using np.isclose
- 第 130 行: Potential float equality comparison, consider using np.isclose
- 第 1146 行: Potential float equality comparison, consider using np.isclose
- 第 14 行: Potential unsafe division `amount / close`

### alt_data_pipeline/core/interfaces/_shared.py

- 第 96 行: Potential float equality comparison, consider using np.isclose
- 第 103 行: Potential float equality comparison, consider using np.isclose
- 第 141 行: Potential float equality comparison, consider using np.isclose
- 第 328 行: Potential float equality comparison, consider using np.isclose
- 第 95 行: Potential unsafe division `XSHG/XSHE`
- 第 95 行: Potential unsafe division `SH/SZ`
- 第 107 行: Potential unsafe division `0/3`
- 第 107 行: Potential unsafe division `6/8`
- 第 343 行: Potential unsafe division `param/result`
- 第 349 行: Potential unsafe division `count/adjust`

### alt_data_pipeline/core/interfaces/financial/get_financial.py

- 第 29 行: Potential unsafe division `income/balance`
- 第 42 行: Potential unsafe division `quarterly/annual`

### alt_data_pipeline/core/interfaces/market_data/get_index_daily.py

- 第 47 行: Potential unsafe division `start_date/end_date`

### alt_data_pipeline/core/interfaces/market_data/get_industry_classification.py

- 第 39 行: Potential float equality comparison, consider using np.isclose
- 第 42 行: Potential unsafe division `sw_l1/sw_l2`

### alt_data_pipeline/core/interfaces/market_data/get_industry_list.py

- 第 18 行: Potential float equality comparison, consider using np.isclose
- 第 21 行: Potential unsafe division `sw_l1/sw_l2`

### alt_data_pipeline/core/interfaces/market_data/get_stock_daily.py

- 第 36 行: Potential float equality comparison, consider using np.isclose
- 第 39 行: Potential unsafe division `qfq/hfq`
- 第 68 行: Potential unsafe division `start_date/end_date`

### alt_data_pipeline/core/interfaces/market_data/get_stock_daily_batch.py

- 第 45 行: Potential float equality comparison, consider using np.isclose
- 第 105 行: Potential float equality comparison, consider using np.isclose
- 第 75 行: Potential unsafe division `start_date/end_date`

### alt_data_pipeline/core/interfaces/valuation/get_valuation_batch.py

- 第 25 行: Potential float equality comparison, consider using np.isclose
- 第 37 行: Potential float equality comparison, consider using np.isclose
- 第 41 行: Potential float equality comparison, consider using np.isclose
- 第 69 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/core/types.py

- 第 17 行: Potential unsafe division `amount/close`

### alt_data_pipeline/core/utils.py

- 第 32 行: Direct division without safe_divide wrapper
- 第 38 行: Direct division without safe_divide wrapper
- 第 41 行: Potential float equality comparison, consider using np.isclose
- 第 44 行: Direct division without safe_divide wrapper
- 第 228 行: Potential float equality comparison, consider using np.isclose
- 第 232 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 262 行: Potential float equality comparison, consider using np.isclose
- 第 342 行: Potential float equality comparison, consider using np.isclose
- 第 32 行: Potential unsafe division `a / b`
- 第 38 行: Potential unsafe division `a / b`
- 第 44 行: Potential unsafe division `a / b`
- 第 328 行: Potential unsafe division `DataFrame/Series`
- 第 334 行: Potential unsafe division `DataFrame/Series`

### alt_data_pipeline/daily_job/data_loader.py

- 第 147 行: Potential unsafe division `akshare/eastmoney`

### alt_data_pipeline/daily_job/factor_computer.py

- 第 136 行: Potential float equality comparison, consider using np.isclose
- 第 141 行: Potential float equality comparison, consider using np.isclose
- 第 180 行: Potential float equality comparison, consider using np.isclose
- 第 191 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/daily_job/runner.py

- 第 168 行: Potential float equality comparison, consider using np.isclose
- 第 169 行: Potential float equality comparison, consider using np.isclose
- 第 170 行: Potential float equality comparison, consider using np.isclose
- 第 263 行: Potential float equality comparison, consider using np.isclose
- 第 284 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/data/__init__.py

- 第 61 行: Potential float equality comparison, consider using np.isclose
- 第 63 行: Potential float equality comparison, consider using np.isclose
- 第 65 行: Potential float equality comparison, consider using np.isclose
- 第 67 行: Potential float equality comparison, consider using np.isclose
- 第 69 行: Potential float equality comparison, consider using np.isclose
- 第 71 行: Potential float equality comparison, consider using np.isclose
- 第 73 行: Potential float equality comparison, consider using np.isclose
- 第 76 行: Potential float equality comparison, consider using np.isclose
- 第 78 行: Potential float equality comparison, consider using np.isclose
- 第 80 行: Potential float equality comparison, consider using np.isclose
- 第 82 行: Potential float equality comparison, consider using np.isclose
- 第 84 行: Potential float equality comparison, consider using np.isclose
- 第 31 行: Potential unsafe division `jqdatasdk/jqdata`

### alt_data_pipeline/data/abstract_data_source.py

- 第 46 行: Potential unsafe division `start_date/end_date`
- 第 254 行: Potential unsafe division `start_date/end_date`

### alt_data_pipeline/data/akshare_adapter.py

- 第 59 行: Potential float equality comparison, consider using np.isclose
- 第 61 行: Potential float equality comparison, consider using np.isclose
- 第 64 行: Potential float equality comparison, consider using np.isclose
- 第 231 行: Potential float equality comparison, consider using np.isclose
- 第 271 行: Potential float equality comparison, consider using np.isclose
- 第 312 行: Potential float equality comparison, consider using np.isclose
- 第 456 行: Potential float equality comparison, consider using np.isclose
- 第 482 行: Potential float equality comparison, consider using np.isclose
- 第 706 行: Potential float equality comparison, consider using np.isclose
- 第 708 行: Potential float equality comparison, consider using np.isclose
- 第 710 行: Potential float equality comparison, consider using np.isclose
- 第 730 行: Potential float equality comparison, consider using np.isclose
- 第 731 行: Potential float equality comparison, consider using np.isclose
- 第 732 行: Potential float equality comparison, consider using np.isclose
- 第 752 行: Potential float equality comparison, consider using np.isclose
- 第 779 行: Potential float equality comparison, consider using np.isclose
- 第 810 行: Potential float equality comparison, consider using np.isclose
- 第 822 行: Potential float equality comparison, consider using np.isclose
- 第 831 行: Potential float equality comparison, consider using np.isclose
- 第 841 行: Potential float equality comparison, consider using np.isclose
- 第 914 行: Direct division without safe_divide wrapper
- 第 1105 行: Potential float equality comparison, consider using np.isclose
- 第 1774 行: Potential float equality comparison, consider using np.isclose
- 第 1778 行: Potential float equality comparison, consider using np.isclose
- 第 1782 行: Potential float equality comparison, consider using np.isclose
- 第 1786 行: Potential float equality comparison, consider using np.isclose
- 第 1790 行: Potential float equality comparison, consider using np.isclose
- 第 1862 行: Potential float equality comparison, consider using np.isclose
- 第 1864 行: Potential float equality comparison, consider using np.isclose
- 第 1962 行: Potential float equality comparison, consider using np.isclose
- 第 1974 行: Potential float equality comparison, consider using np.isclose
- 第 2008 行: Potential float equality comparison, consider using np.isclose
- 第 2010 行: Potential float equality comparison, consider using np.isclose
- 第 2051 行: Potential float equality comparison, consider using np.isclose
- 第 2053 行: Potential float equality comparison, consider using np.isclose
- 第 2094 行: Potential float equality comparison, consider using np.isclose
- 第 2096 行: Potential float equality comparison, consider using np.isclose
- 第 2118 行: Potential float equality comparison, consider using np.isclose
- 第 2120 行: Potential float equality comparison, consider using np.isclose
- 第 2161 行: Potential float equality comparison, consider using np.isclose
- 第 2163 行: Potential float equality comparison, consider using np.isclose
- 第 2186 行: Potential float equality comparison, consider using np.isclose
- 第 2188 行: Potential float equality comparison, consider using np.isclose
- 第 2693 行: Potential float equality comparison, consider using np.isclose
- 第 2695 行: Potential float equality comparison, consider using np.isclose
- 第 2747 行: Potential float equality comparison, consider using np.isclose
- 第 2749 行: Potential float equality comparison, consider using np.isclose
- 第 2964 行: Potential float equality comparison, consider using np.isclose
- 第 3268 行: Potential float equality comparison, consider using np.isclose
- 第 80 行: Potential unsafe division `amount/close`
- 第 219 行: Potential unsafe division `amount / close`
- 第 220 行: Potential unsafe division `10000 / close`
- 第 220 行: Potential unsafe division `10000 / close`
- 第 380 行: Potential unsafe division `amount / close`
- 第 401 行: Potential unsafe division `amount / close`
- 第 510 行: Potential unsafe division `PE/PB`
- 第 510 行: Potential unsafe division `PS/PCF`
- 第 590 行: Potential unsafe division `PE/PB`
- 第 861 行: Potential unsafe division `ROE/ROA`
- 第 1014 行: Potential unsafe division `000xxx/399xxx`
- 第 1556 行: Potential unsafe division `start_year/end_year`
- 第 1607 行: Potential unsafe division `stock_margin_sse / stock_margin_szse`
- 第 1777 行: Potential unsafe division `O/N`
- 第 1826 行: Potential unsafe division `data.eastmoney.com/stock`
- 第 1827 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1827 行: Potential unsafe division `data/v1`
- 第 1851 行: Potential unsafe division `data.eastmoney.com/stock`
- 第 1852 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1852 行: Potential unsafe division `data/v1`
- 第 1873 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 1874 行: Potential unsafe division `push2ex.eastmoney.com/getTopicZTPool`
- 第 1898 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 1899 行: Potential unsafe division `push2ex.eastmoney.com/getTopicDTPool`
- 第 1916 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 1917 行: Potential unsafe division `push2ex.eastmoney.com/getYesterdayZTPool`
- 第 1993 行: Potential unsafe division `data.eastmoney.com/dzjy`
- 第 1994 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1994 行: Potential unsafe division `data/v1`
- 第 2019 行: Potential unsafe division `data.eastmoney.com/dzjy`
- 第 2020 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2020 行: Potential unsafe division `data/v1`
- 第 2040 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2041 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2041 行: Potential unsafe division `data/v1`
- 第 2062 行: Potential unsafe division `data.eastmoney.com/dxf`
- 第 2062 行: Potential unsafe division `q/600000.html`
- 第 2063 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2063 行: Potential unsafe division `data/v1`
- 第 2081 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2082 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2082 行: Potential unsafe division `data/v1`
- 第 2105 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2106 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2106 行: Potential unsafe division `data/v1`
- 第 2129 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 2129 行: Potential unsafe division `202003/yjyg.html`
- 第 2130 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2130 行: Potential unsafe division `data/v1`
- 第 2148 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 2148 行: Potential unsafe division `202003/yjkb.html`
- 第 2149 行: Potential unsafe division `datacenter.eastmoney.com/securities`
- 第 2149 行: Potential unsafe division `api/data`
- 第 2149 行: Potential unsafe division `v1/get`
- 第 2172 行: Potential unsafe division `data.eastmoney.com/hsgt`
- 第 2173 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2173 行: Potential unsafe division `data/v1`
- 第 2199 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 2200 行: Potential unsafe division `push2.eastmoney.com/api`
- 第 2200 行: Potential unsafe division `qt/clist`
- 第 2216 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 2217 行: Potential unsafe division `push2.eastmoney.com/api`
- 第 2217 行: Potential unsafe division `qt/clist`
- 第 2268 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2269 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2269 行: Potential unsafe division `data/v1`
- 第 2301 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 2302 行: Potential unsafe division `82.push2.eastmoney.com/api`
- 第 2302 行: Potential unsafe division `qt/clist`
- 第 2328 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 2329 行: Potential unsafe division `88.push2.eastmoney.com/api`
- 第 2329 行: Potential unsafe division `qt/clist`
- 第 2345 行: Potential unsafe division `quote.eastmoney.com/sz159707.html`
- 第 2346 行: Potential unsafe division `push2his.eastmoney.com/api`
- 第 2346 行: Potential unsafe division `qt/stock`
- 第 2346 行: Potential unsafe division `kline/get`
- 第 2395 行: Potential unsafe division `fundf10.eastmoney.com/jjjz_511280.html`
- 第 2396 行: Potential unsafe division `api.fund.eastmoney.com/f10`
- 第 2428 行: Potential unsafe division `data.eastmoney.com/kzz`
- 第 2429 行: Potential unsafe division `data.eastmoney.com/kzz`
- 第 2458 行: Potential unsafe division `fundf10.eastmoney.com/ccmx_000001.html`
- 第 2459 行: Potential unsafe division `fundf10.eastmoney.com/FundArchivesDatas.aspx`
- 第 2476 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 2477 行: Potential unsafe division `88.push2.eastmoney.com/api`
- 第 2477 行: Potential unsafe division `qt/clist`
- 第 2674 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2675 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2675 行: Potential unsafe division `data/v1`
- 第 2728 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2729 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2729 行: Potential unsafe division `data/v1`
- 第 2782 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2783 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2783 行: Potential unsafe division `data/v1`
- 第 2833 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 2834 行: Potential unsafe division `web.eastmoney.com/api`
- 第 2834 行: Potential unsafe division `data/v1`

### alt_data_pipeline/data/alt_connectors/base.py

- 第 177 行: Potential float equality comparison, consider using np.isclose
- 第 55 行: Potential unsafe division `publication/availability`
- 第 56 行: Potential unsafe division `JSON/dict`
- 第 86 行: Potential unsafe division `pass/fail`

### alt_data_pipeline/data/alt_connectors/examples.py

- 第 47 行: Direct division without safe_divide wrapper
- 第 115 行: Direct division without safe_divide wrapper
- 第 179 行: Direct division without safe_divide wrapper
- 第 187 行: Direct division without safe_divide wrapper
- 第 281 行: Direct division without safe_divide wrapper
- 第 47 行: Potential unsafe division `np.pi / 365`
- 第 115 行: Potential unsafe division `np.pi / 365`
- 第 179 行: Potential unsafe division `np.pi / 365`
- 第 187 行: Potential unsafe division `new_postings / len`
- 第 281 行: Potential unsafe division `news_volume/3`

### alt_data_pipeline/data/alt_connectors/mock_comprehensive.py

- 第 101 行: Direct division without safe_divide wrapper
- 第 102 行: Direct division without safe_divide wrapper
- 第 164 行: Direct division without safe_divide wrapper
- 第 214 行: Direct division without safe_divide wrapper
- 第 215 行: Direct division without safe_divide wrapper
- 第 232 行: Direct division without safe_divide wrapper
- 第 255 行: Direct division without safe_divide wrapper
- 第 341 行: Potential float equality comparison, consider using np.isclose
- 第 344 行: Potential float equality comparison, consider using np.isclose
- 第 364 行: Potential float equality comparison, consider using np.isclose
- 第 378 行: Potential float equality comparison, consider using np.isclose
- 第 455 行: Potential float equality comparison, consider using np.isclose
- 第 32 行: Potential unsafe division `entry/exit`
- 第 51 行: Potential unsafe division `entry/exit`
- 第 101 行: Potential unsafe division `100 / 100`
- 第 102 行: Potential unsafe division `.tm_yday / 365`
- 第 164 行: Potential unsafe division `.tm_yday / 365`
- 第 214 行: Potential unsafe division `total_spending / 50`
- 第 215 行: Potential unsafe division `total_spending / max`
- 第 255 行: Potential unsafe division `new_postings / len`

### alt_data_pipeline/data/alt_connectors/real_akshare.py

- 第 86 行: Potential float equality comparison, consider using np.isclose
- 第 189 行: Direct division without safe_divide wrapper
- 第 291 行: Direct division without safe_divide wrapper
- 第 415 行: Potential float equality comparison, consider using np.isclose
- 第 417 行: Potential float equality comparison, consider using np.isclose
- 第 419 行: Potential float equality comparison, consider using np.isclose
- 第 421 行: Potential float equality comparison, consider using np.isclose
- 第 423 行: Potential float equality comparison, consider using np.isclose
- 第 431 行: Direct division without safe_divide wrapper
- 第 446 行: Direct division without safe_divide wrapper
- 第 619 行: Potential float equality comparison, consider using np.isclose
- 第 625 行: Potential float equality comparison, consider using np.isclose
- 第 647 行: Potential float equality comparison, consider using np.isclose
- 第 431 行: Potential unsafe division `institutional_flow / max`

### alt_data_pipeline/data/baostock_adapter.py

- 第 27 行: Potential float equality comparison, consider using np.isclose
- 第 215 行: Potential float equality comparison, consider using np.isclose
- 第 219 行: Potential float equality comparison, consider using np.isclose
- 第 222 行: Potential float equality comparison, consider using np.isclose
- 第 225 行: Potential float equality comparison, consider using np.isclose
- 第 228 行: Potential float equality comparison, consider using np.isclose
- 第 250 行: Potential float equality comparison, consider using np.isclose
- 第 252 行: Potential float equality comparison, consider using np.isclose
- 第 254 行: Potential float equality comparison, consider using np.isclose
- 第 283 行: Potential float equality comparison, consider using np.isclose
- 第 292 行: Potential float equality comparison, consider using np.isclose
- 第 301 行: Potential float equality comparison, consider using np.isclose
- 第 485 行: Potential float equality comparison, consider using np.isclose
- 第 487 行: Potential float equality comparison, consider using np.isclose
- 第 489 行: Potential float equality comparison, consider using np.isclose
- 第 557 行: Potential float equality comparison, consider using np.isclose
- 第 560 行: Potential float equality comparison, consider using np.isclose
- 第 563 行: Potential float equality comparison, consider using np.isclose
- 第 601 行: Potential float equality comparison, consider using np.isclose
- 第 57 行: Potential unsafe division `sh.600000 / sz.000001`

### alt_data_pipeline/data/bigquant_data_adapter.py

- 第 44 行: Direct division without safe_divide wrapper
- 第 44 行: Direct division without safe_divide wrapper
- 第 44 行: Direct division without safe_divide wrapper
- 第 48 行: Direct division without safe_divide wrapper
- 第 48 行: Direct division without safe_divide wrapper
- 第 48 行: Direct division without safe_divide wrapper
- 第 48 行: Direct division without safe_divide wrapper
- 第 49 行: Direct division without safe_divide wrapper
- 第 50 行: Direct division without safe_divide wrapper
- 第 50 行: Direct division without safe_divide wrapper
- 第 53 行: Direct division without safe_divide wrapper
- 第 53 行: Direct division without safe_divide wrapper
- 第 53 行: Direct division without safe_divide wrapper
- 第 111 行: Potential float equality comparison, consider using np.isclose
- 第 153 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 6 行: Potential unsafe division `Task/TaskRun`
- 第 17 行: Potential unsafe division `data/session.json`
- 第 42 行: Potential unsafe division `analysis_v2/data`
- 第 42 行: Potential unsafe division `../..`
- 第 42 行: Potential unsafe division `skills/bigquant_strategy`
- 第 73 行: Potential unsafe division `bigquant_strategy/data_source`

### alt_data_pipeline/data/eastmoney_adapter.py

- 第 39 行: Potential float equality comparison, consider using np.isclose
- 第 41 行: Potential float equality comparison, consider using np.isclose
- 第 44 行: Potential float equality comparison, consider using np.isclose
- 第 157 行: Potential float equality comparison, consider using np.isclose
- 第 178 行: Potential float equality comparison, consider using np.isclose
- 第 349 行: Potential float equality comparison, consider using np.isclose
- 第 350 行: Potential float equality comparison, consider using np.isclose
- 第 351 行: Potential float equality comparison, consider using np.isclose
- 第 359 行: Potential float equality comparison, consider using np.isclose
- 第 364 行: Potential float equality comparison, consider using np.isclose
- 第 369 行: Potential float equality comparison, consider using np.isclose
- 第 410 行: Direct division without safe_divide wrapper
- 第 536 行: Potential float equality comparison, consider using np.isclose
- 第 780 行: Potential float equality comparison, consider using np.isclose
- 第 784 行: Potential float equality comparison, consider using np.isclose
- 第 788 行: Potential float equality comparison, consider using np.isclose
- 第 792 行: Potential float equality comparison, consider using np.isclose
- 第 796 行: Potential float equality comparison, consider using np.isclose
- 第 1056 行: Potential float equality comparison, consider using np.isclose
- 第 1063 行: Potential float equality comparison, consider using np.isclose
- 第 1103 行: Potential float equality comparison, consider using np.isclose
- 第 1105 行: Potential float equality comparison, consider using np.isclose
- 第 1182 行: Potential float equality comparison, consider using np.isclose
- 第 1184 行: Potential float equality comparison, consider using np.isclose
- 第 1217 行: Potential float equality comparison, consider using np.isclose
- 第 1219 行: Potential float equality comparison, consider using np.isclose
- 第 1277 行: Potential float equality comparison, consider using np.isclose
- 第 1279 行: Potential float equality comparison, consider using np.isclose
- 第 1527 行: Potential float equality comparison, consider using np.isclose
- 第 1544 行: Potential float equality comparison, consider using np.isclose
- 第 1561 行: Potential float equality comparison, consider using np.isclose
- 第 1578 行: Potential float equality comparison, consider using np.isclose
- 第 1645 行: Potential float equality comparison, consider using np.isclose
- 第 1666 行: Potential float equality comparison, consider using np.isclose
- 第 136 行: Potential unsafe division `quote.eastmoney.com/concept`
- 第 137 行: Potential unsafe division `push2his.eastmoney.com/api`
- 第 137 行: Potential unsafe division `qt/stock`
- 第 137 行: Potential unsafe division `kline/get`
- 第 206 行: Potential unsafe division `web.sqt.gtimg.cn/q`
- 第 232 行: Potential unsafe division `data.eastmoney.com/gzfx`
- 第 232 行: Potential unsafe division `detail/300766.html`
- 第 233 行: Potential unsafe division `web.eastmoney.com/api`
- 第 233 行: Potential unsafe division `data/v1`
- 第 280 行: Potential unsafe division `data.eastmoney.com/xxpl`
- 第 281 行: Potential unsafe division `datacenter.eastmoney.com/securities`
- 第 281 行: Potential unsafe division `api/data`
- 第 281 行: Potential unsafe division `v1/get`
- 第 382 行: Potential unsafe division `emweb.securities.eastmoney.com/PC_HSF10`
- 第 382 行: Potential unsafe division `BusinessAnalysis/Index`
- 第 383 行: Potential unsafe division `emweb.securities.eastmoney.com/PC_HSF10`
- 第 383 行: Potential unsafe division `BusinessAnalysis/PageAjax`
- 第 426 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 427 行: Potential unsafe division `web.eastmoney.com/api`
- 第 427 行: Potential unsafe division `data/v1`
- 第 476 行: Potential unsafe division `quote.eastmoney.com/zz`
- 第 477 行: Potential unsafe division `push2his.eastmoney.com/api`
- 第 477 行: Potential unsafe division `qt/stock`
- 第 477 行: Potential unsafe division `kline/get`
- 第 507 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 508 行: Potential unsafe division `web.eastmoney.com/api`
- 第 508 行: Potential unsafe division `data/v1`
- 第 610 行: Potential unsafe division `data.eastmoney.com/cjsj`
- 第 611 行: Potential unsafe division `datacenter.eastmoney.com/api`
- 第 611 行: Potential unsafe division `data/get`
- 第 635 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 636 行: Potential unsafe division `82.push2.eastmoney.com/api`
- 第 636 行: Potential unsafe division `qt/clist`
- 第 656 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 657 行: Potential unsafe division `push2.eastmoney.com/api`
- 第 657 行: Potential unsafe division `qt/stock`
- 第 657 行: Potential unsafe division `fflow/kline`
- 第 682 行: Potential unsafe division `data.eastmoney.com/hsgt`
- 第 683 行: Potential unsafe division `web.eastmoney.com/api`
- 第 683 行: Potential unsafe division `data/v1`
- 第 706 行: Potential unsafe division `data.eastmoney.com/hsgtcg`
- 第 707 行: Potential unsafe division `web.eastmoney.com/api`
- 第 707 行: Potential unsafe division `data/v1`
- 第 731 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 731 行: Potential unsafe division `202003/yjyg.html`
- 第 732 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 732 行: Potential unsafe division `202003/yjyg.html`
- 第 753 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 754 行: Potential unsafe division `web.eastmoney.com/api`
- 第 754 行: Potential unsafe division `data/v1`
- 第 783 行: Potential unsafe division `O/N`
- 第 878 行: Potential unsafe division `data.eastmoney.com/rzrq`
- 第 879 行: Potential unsafe division `web.eastmoney.com/api`
- 第 879 行: Potential unsafe division `data/v1`
- 第 937 行: Potential unsafe division `data.eastmoney.com/stock`
- 第 938 行: Potential unsafe division `web.eastmoney.com/api`
- 第 938 行: Potential unsafe division `data/v1`
- 第 959 行: Potential unsafe division `data.eastmoney.com/stock`
- 第 960 行: Potential unsafe division `web.eastmoney.com/api`
- 第 960 行: Potential unsafe division `data/v1`
- 第 977 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 978 行: Potential unsafe division `push2ex.eastmoney.com/getTopicZTPool`
- 第 997 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 998 行: Potential unsafe division `push2ex.eastmoney.com/getTopicDTPool`
- 第 1015 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 1016 行: Potential unsafe division `push2ex.eastmoney.com/getYesterdayZTPool`
- 第 1034 行: Potential unsafe division `quote.eastmoney.com/ztb`
- 第 1035 行: Potential unsafe division `push2ex.eastmoney.com/getTopicZTPool`
- 第 1090 行: Potential unsafe division `data.eastmoney.com/dzjy`
- 第 1091 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1091 行: Potential unsafe division `data/v1`
- 第 1114 行: Potential unsafe division `data.eastmoney.com/dzjy`
- 第 1115 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1115 行: Potential unsafe division `data/v1`
- 第 1133 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1134 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1134 行: Potential unsafe division `data/v1`
- 第 1151 行: Potential unsafe division `data.eastmoney.com/dxf`
- 第 1151 行: Potential unsafe division `q/600000.html`
- 第 1152 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1152 行: Potential unsafe division `data/v1`
- 第 1171 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1172 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1172 行: Potential unsafe division `data/v1`
- 第 1204 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1205 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1205 行: Potential unsafe division `data/v1`
- 第 1228 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 1228 行: Potential unsafe division `202003/yjyg.html`
- 第 1229 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1229 行: Potential unsafe division `data/v1`
- 第 1246 行: Potential unsafe division `data.eastmoney.com/bbsj`
- 第 1246 行: Potential unsafe division `202003/yjkb.html`
- 第 1247 行: Potential unsafe division `datacenter.eastmoney.com/securities`
- 第 1247 行: Potential unsafe division `api/data`
- 第 1247 行: Potential unsafe division `v1/get`
- 第 1265 行: Potential unsafe division `data.eastmoney.com/hsgt`
- 第 1266 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1266 行: Potential unsafe division `data/v1`
- 第 1290 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 1291 行: Potential unsafe division `push2.eastmoney.com/api`
- 第 1291 行: Potential unsafe division `qt/clist`
- 第 1307 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 1308 行: Potential unsafe division `push2.eastmoney.com/api`
- 第 1308 行: Potential unsafe division `qt/clist`
- 第 1330 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1331 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1331 行: Potential unsafe division `data/v1`
- 第 1352 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 1353 行: Potential unsafe division `82.push2.eastmoney.com/api`
- 第 1353 行: Potential unsafe division `qt/clist`
- 第 1398 行: Potential unsafe division `quote.eastmoney.com/sz159707.html`
- 第 1399 行: Potential unsafe division `push2his.eastmoney.com/api`
- 第 1399 行: Potential unsafe division `qt/stock`
- 第 1399 行: Potential unsafe division `kline/get`
- 第 1426 行: Potential unsafe division `fundf10.eastmoney.com/jjjz_511280.html`
- 第 1427 行: Potential unsafe division `api.fund.eastmoney.com/f10`
- 第 1459 行: Potential unsafe division `data.eastmoney.com/kzz`
- 第 1460 行: Potential unsafe division `data.eastmoney.com/kzz`
- 第 1480 行: Potential unsafe division `fundf10.eastmoney.com/ccmx_000001.html`
- 第 1481 行: Potential unsafe division `fundf10.eastmoney.com/FundArchivesDatas.aspx`
- 第 1500 行: Potential unsafe division `quote.eastmoney.com/center`
- 第 1501 行: Potential unsafe division `88.push2.eastmoney.com/api`
- 第 1501 行: Potential unsafe division `qt/clist`
- 第 1721 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1722 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1722 行: Potential unsafe division `data/v1`
- 第 1747 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1748 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1748 行: Potential unsafe division `data/v1`
- 第 1773 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1774 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1774 行: Potential unsafe division `data/v1`
- 第 1800 行: Potential unsafe division `data.eastmoney.com/gpzy`
- 第 1801 行: Potential unsafe division `web.eastmoney.com/api`
- 第 1801 行: Potential unsafe division `data/v1`

### alt_data_pipeline/data/jk2bt_data_adapter.py

- 第 78 行: Potential float equality comparison, consider using np.isclose
- 第 157 行: Potential float equality comparison, consider using np.isclose
- 第 586 行: Potential float equality comparison, consider using np.isclose
- 第 659 行: Potential float equality comparison, consider using np.isclose
- 第 670 行: Potential float equality comparison, consider using np.isclose
- 第 683 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/data/joinquant_adapter.py

- 第 105 行: Potential float equality comparison, consider using np.isclose
- 第 145 行: Potential float equality comparison, consider using np.isclose
- 第 215 行: Potential float equality comparison, consider using np.isclose
- 第 280 行: Direct division without safe_divide wrapper
- 第 395 行: Potential float equality comparison, consider using np.isclose
- 第 403 行: Potential float equality comparison, consider using np.isclose
- 第 404 行: Potential float equality comparison, consider using np.isclose
- 第 405 行: Potential float equality comparison, consider using np.isclose
- 第 422 行: Potential float equality comparison, consider using np.isclose
- 第 449 行: Direct division without safe_divide wrapper
- 第 924 行: Potential float equality comparison, consider using np.isclose
- 第 1222 行: Potential float equality comparison, consider using np.isclose
- 第 71 行: Potential unsafe division `PE/PB`
- 第 71 行: Potential unsafe division `PS/PCF`
- 第 77 行: Potential unsafe division `ETF/LOF`
- 第 174 行: Potential unsafe division `XSHE/XSHG`

### alt_data_pipeline/data/joinquant_cli_adapter.py

- 第 125 行: Potential float equality comparison, consider using np.isclose
- 第 339 行: Potential float equality comparison, consider using np.isclose
- 第 457 行: Potential float equality comparison, consider using np.isclose
- 第 4 行: Potential unsafe division `jqdata/jqdatasdk`
- 第 30 行: Potential unsafe division `Users/fengzhi`
- 第 30 行: Potential unsafe division `Downloads/git`
- 第 30 行: Potential unsafe division `testlixingren/skills`
- 第 30 行: Potential unsafe division `joinquant_notebook/data_source`
- 第 65 行: Potential unsafe division `jqdata/jqdatasdk`
- 第 77 行: Potential unsafe division `skills/joinquant_notebook`
- 第 77 行: Potential unsafe division `data_source/
            notebook_url`
- 第 397 行: Potential unsafe division `www.joinquant.com/user`
- 第 397 行: Potential unsafe division `xxxx/notebooks`

### alt_data_pipeline/data/lixinger_adapter.py

- 第 330 行: Potential float equality comparison, consider using np.isclose
- 第 361 行: Potential float equality comparison, consider using np.isclose
- 第 412 行: Potential float equality comparison, consider using np.isclose
- 第 424 行: Potential float equality comparison, consider using np.isclose
- 第 459 行: Potential float equality comparison, consider using np.isclose
- 第 543 行: Potential float equality comparison, consider using np.isclose
- 第 557 行: Potential float equality comparison, consider using np.isclose
- 第 557 行: Potential float equality comparison, consider using np.isclose
- 第 622 行: Potential float equality comparison, consider using np.isclose
- 第 659 行: Potential float equality comparison, consider using np.isclose
- 第 660 行: Potential float equality comparison, consider using np.isclose
- 第 661 行: Potential float equality comparison, consider using np.isclose
- 第 686 行: Potential float equality comparison, consider using np.isclose
- 第 744 行: Potential float equality comparison, consider using np.isclose
- 第 805 行: Potential float equality comparison, consider using np.isclose
- 第 846 行: Potential float equality comparison, consider using np.isclose
- 第 899 行: Potential float equality comparison, consider using np.isclose
- 第 907 行: Potential float equality comparison, consider using np.isclose
- 第 907 行: Potential float equality comparison, consider using np.isclose
- 第 910 行: Potential float equality comparison, consider using np.isclose
- 第 951 行: Potential float equality comparison, consider using np.isclose
- 第 1024 行: Potential float equality comparison, consider using np.isclose
- 第 1084 行: Potential float equality comparison, consider using np.isclose
- 第 1120 行: Potential float equality comparison, consider using np.isclose
- 第 1171 行: Potential float equality comparison, consider using np.isclose
- 第 1246 行: Potential float equality comparison, consider using np.isclose
- 第 1335 行: Potential float equality comparison, consider using np.isclose
- 第 1347 行: Potential float equality comparison, consider using np.isclose
- 第 1384 行: Potential float equality comparison, consider using np.isclose
- 第 1413 行: Potential float equality comparison, consider using np.isclose
- 第 1413 行: Potential float equality comparison, consider using np.isclose
- 第 1440 行: Potential float equality comparison, consider using np.isclose
- 第 1558 行: Potential float equality comparison, consider using np.isclose
- 第 1684 行: Direct division without safe_divide wrapper
- 第 1687 行: Potential float equality comparison, consider using np.isclose
- 第 1688 行: Potential float equality comparison, consider using np.isclose
- 第 1693 行: Potential float equality comparison, consider using np.isclose
- 第 1718 行: Potential float equality comparison, consider using np.isclose
- 第 1762 行: Potential float equality comparison, consider using np.isclose
- 第 1804 行: Potential float equality comparison, consider using np.isclose
- 第 1862 行: Potential float equality comparison, consider using np.isclose
- 第 1935 行: Potential float equality comparison, consider using np.isclose
- 第 1987 行: Potential float equality comparison, consider using np.isclose
- 第 2031 行: Potential float equality comparison, consider using np.isclose
- 第 2075 行: Potential float equality comparison, consider using np.isclose
- 第 2130 行: Potential float equality comparison, consider using np.isclose
- 第 2149 行: Potential float equality comparison, consider using np.isclose
- 第 2157 行: Potential float equality comparison, consider using np.isclose
- 第 2179 行: Potential float equality comparison, consider using np.isclose
- 第 2213 行: Potential float equality comparison, consider using np.isclose
- 第 2236 行: Potential float equality comparison, consider using np.isclose
- 第 2265 行: Potential float equality comparison, consider using np.isclose
- 第 2299 行: Potential float equality comparison, consider using np.isclose
- 第 2330 行: Potential float equality comparison, consider using np.isclose
- 第 2359 行: Potential float equality comparison, consider using np.isclose
- 第 2394 行: Potential float equality comparison, consider using np.isclose
- 第 2436 行: Potential float equality comparison, consider using np.isclose
- 第 2478 行: Potential float equality comparison, consider using np.isclose
- 第 2525 行: Potential float equality comparison, consider using np.isclose
- 第 2567 行: Potential float equality comparison, consider using np.isclose
- 第 2609 行: Potential float equality comparison, consider using np.isclose
- 第 2651 行: Potential float equality comparison, consider using np.isclose
- 第 2696 行: Potential float equality comparison, consider using np.isclose
- 第 2751 行: Potential float equality comparison, consider using np.isclose
- 第 2783 行: Potential float equality comparison, consider using np.isclose
- 第 2807 行: Potential float equality comparison, consider using np.isclose
- 第 2836 行: Potential float equality comparison, consider using np.isclose
- 第 2860 行: Potential float equality comparison, consider using np.isclose
- 第 2880 行: Potential float equality comparison, consider using np.isclose
- 第 2926 行: Potential float equality comparison, consider using np.isclose
- 第 2938 行: Potential float equality comparison, consider using np.isclose
- 第 2967 行: Potential float equality comparison, consider using np.isclose
- 第 3013 行: Potential float equality comparison, consider using np.isclose
- 第 3059 行: Potential float equality comparison, consider using np.isclose
- 第 3108 行: Potential float equality comparison, consider using np.isclose
- 第 6 行: Potential unsafe division `analysis_v2/core`
- 第 47 行: Potential unsafe division `open.lixinger.com/api`
- 第 93 行: Potential unsafe division `cn/company`
- 第 105 行: Potential unsafe division `application/json`
- 第 329 行: Potential unsafe division `cn/company`
- 第 411 行: Potential unsafe division `cn/company`
- 第 411 行: Potential unsafe division `fundamental/non_financial`
- 第 458 行: Potential unsafe division `cn/company`
- 第 458 行: Potential unsafe division `fundamental/non_financial`
- 第 542 行: Potential unsafe division `cn/index`
- 第 597 行: Potential unsafe division `fs/non_financial`
- 第 621 行: Potential unsafe division `cn/company`
- 第 621 行: Potential unsafe division `fs/non_financial`
- 第 641 行: Potential unsafe division `stockCode/symbol`
- 第 677 行: Potential unsafe division `fundamental/non_financial`
- 第 685 行: Potential unsafe division `cn/company`
- 第 685 行: Potential unsafe division `fundamental/non_financial`
- 第 743 行: Potential unsafe division `cn/company`
- 第 804 行: Potential unsafe division `cn/index`
- 第 845 行: Potential unsafe division `cn/index`
- 第 891 行: Potential unsafe division `cn/company`
- 第 898 行: Potential unsafe division `cn/company`
- 第 950 行: Potential unsafe division `macro/interest`
- 第 1023 行: Potential unsafe division `cn/index`
- 第 1083 行: Potential unsafe division `cn/index`
- 第 1109 行: Potential unsafe division `cn/company`
- 第 1119 行: Potential unsafe division `cn/company`
- 第 1170 行: Potential unsafe division `cn/company`
- 第 1245 行: Potential unsafe division `cn/company`
- 第 1288 行: Potential unsafe division `macro/price`
- 第 1292 行: Potential unsafe division `macro/price`
- 第 1296 行: Potential unsafe division `macro/gdp`
- 第 1300 行: Potential unsafe division `macro/money`
- 第 1304 行: Potential unsafe division `macro/social`
- 第 1308 行: Potential unsafe division `macro/interest`
- 第 1312 行: Potential unsafe division `macro/interest`
- 第 1383 行: Potential unsafe division `hk/index`
- 第 1383 行: Potential unsafe division `hot/mm_ah`
- 第 1439 行: Potential unsafe division `cn/company`
- 第 1557 行: Potential unsafe division `cn/company`
- 第 1717 行: Potential unsafe division `cn/company`
- 第 1761 行: Potential unsafe division `cn/company`
- 第 1803 行: Potential unsafe division `cn/company`
- 第 1861 行: Potential unsafe division `cn/company`
- 第 1934 行: Potential unsafe division `cn/company`
- 第 1934 行: Potential unsafe division `fs/non_financial`
- 第 1986 行: Potential unsafe division `cn/company`
- 第 2030 行: Potential unsafe division `cn/company`
- 第 2074 行: Potential unsafe division `cn/company`
- 第 2129 行: Potential unsafe division `cn/index`
- 第 2148 行: Potential unsafe division `cn/index`
- 第 2178 行: Potential unsafe division `cn/company`
- 第 2212 行: Potential unsafe division `cn/company`
- 第 2232 行: Potential unsafe division `cn/fund`
- 第 2235 行: Potential unsafe division `cn/fund`
- 第 2256 行: Potential unsafe division `cn/fund`
- 第 2264 行: Potential unsafe division `cn/fund`
- 第 2292 行: Potential unsafe division `cn/fund`
- 第 2298 行: Potential unsafe division `cn/fund`
- 第 2325 行: Potential unsafe division `cn/fund`
- 第 2329 行: Potential unsafe division `cn/fund`
- 第 2355 行: Potential unsafe division `cn/fund`
- 第 2358 行: Potential unsafe division `cn/fund`
- 第 2393 行: Potential unsafe division `macro/price`
- 第 2435 行: Potential unsafe division `macro/price`
- 第 2477 行: Potential unsafe division `macro/price`
- 第 2524 行: Potential unsafe division `macro/money`
- 第 2566 行: Potential unsafe division `macro/gdp`
- 第 2608 行: Potential unsafe division `macro/gold`
- 第 2650 行: Potential unsafe division `macro/crude`
- 第 2695 行: Potential unsafe division `macro/interest`
- 第 2750 行: Potential unsafe division `macro/social`
- 第 2806 行: Potential unsafe division `macro/foreign`
- 第 2859 行: Potential unsafe division `macro/currency`
- 第 2900 行: Potential unsafe division `macro/price`
- 第 2901 行: Potential unsafe division `macro/price`
- 第 2902 行: Potential unsafe division `macro/gdp`
- 第 2903 行: Potential unsafe division `macro/money`
- 第 2904 行: Potential unsafe division `macro/social`
- 第 2905 行: Potential unsafe division `macro/interest`
- 第 2906 行: Potential unsafe division `macro/interest`
- 第 2907 行: Potential unsafe division `macro/interest`
- 第 2908 行: Potential unsafe division `macro/interest`
- 第 2966 行: Potential unsafe division `cn/company`
- 第 3012 行: Potential unsafe division `cn/company`
- 第 3058 行: Potential unsafe division `cn/company`
- 第 3107 行: Potential unsafe division `cn/company`

### alt_data_pipeline/data/mock_adapter.py

- 第 362 行: Potential float equality comparison, consider using np.isclose
- 第 375 行: Direct division without safe_divide wrapper
- 第 380 行: Direct division without safe_divide wrapper
- 第 381 行: Direct division without safe_divide wrapper
- 第 381 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 384 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 385 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 397 行: Direct division without safe_divide wrapper
- 第 406 行: Direct division without safe_divide wrapper
- 第 445 行: Potential float equality comparison, consider using np.isclose
- 第 455 行: Potential float equality comparison, consider using np.isclose
- 第 465 行: Potential float equality comparison, consider using np.isclose
- 第 475 行: Potential float equality comparison, consider using np.isclose
- 第 492 行: Direct division without safe_divide wrapper
- 第 492 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 505 行: Direct division without safe_divide wrapper
- 第 507 行: Direct division without safe_divide wrapper
- 第 545 行: Direct division without safe_divide wrapper
- 第 549 行: Direct division without safe_divide wrapper
- 第 583 行: Potential float equality comparison, consider using np.isclose
- 第 619 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 649 行: Potential float equality comparison, consider using np.isclose
- 第 675 行: Direct division without safe_divide wrapper
- 第 706 行: Potential float equality comparison, consider using np.isclose
- 第 709 行: Potential float equality comparison, consider using np.isclose
- 第 725 行: Direct division without safe_divide wrapper
- 第 726 行: Direct division without safe_divide wrapper
- 第 730 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 730 行: Direct division without safe_divide wrapper
- 第 733 行: Potential float equality comparison, consider using np.isclose
- 第 755 行: Direct division without safe_divide wrapper
- 第 756 行: Direct division without safe_divide wrapper
- 第 862 行: Potential float equality comparison, consider using np.isclose
- 第 866 行: Direct division without safe_divide wrapper
- 第 914 行: Direct division without safe_divide wrapper
- 第 1072 行: Potential float equality comparison, consider using np.isclose
- 第 1223 行: Potential float equality comparison, consider using np.isclose
- 第 1246 行: Direct division without safe_divide wrapper
- 第 1246 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 1247 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 1304 行: Potential float equality comparison, consider using np.isclose
- 第 1308 行: Potential float equality comparison, consider using np.isclose
- 第 1338 行: Potential float equality comparison, consider using np.isclose
- 第 1349 行: Direct division without safe_divide wrapper
- 第 1349 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 1350 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 1363 行: Direct division without safe_divide wrapper
- 第 1384 行: Potential float equality comparison, consider using np.isclose
- 第 1386 行: Potential float equality comparison, consider using np.isclose
- 第 1434 行: Potential float equality comparison, consider using np.isclose
- 第 1580 行: Potential float equality comparison, consider using np.isclose
- 第 1609 行: Potential float equality comparison, consider using np.isclose
- 第 1642 行: Potential float equality comparison, consider using np.isclose
- 第 1686 行: Potential float equality comparison, consider using np.isclose
- 第 1702 行: Direct division without safe_divide wrapper
- 第 1706 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 1827 行: Potential float equality comparison, consider using np.isclose
- 第 1887 行: Potential float equality comparison, consider using np.isclose
- 第 1902 行: Direct division without safe_divide wrapper
- 第 1942 行: Potential float equality comparison, consider using np.isclose
- 第 1949 行: Direct division without safe_divide wrapper
- 第 1963 行: Direct division without safe_divide wrapper
- 第 1966 行: Direct division without safe_divide wrapper
- 第 1967 行: Direct division without safe_divide wrapper
- 第 1990 行: Potential float equality comparison, consider using np.isclose
- 第 2021 行: Potential float equality comparison, consider using np.isclose
- 第 2031 行: Potential float equality comparison, consider using np.isclose
- 第 2041 行: Potential float equality comparison, consider using np.isclose
- 第 2107 行: Potential float equality comparison, consider using np.isclose
- 第 2185 行: Potential float equality comparison, consider using np.isclose
- 第 2193 行: Potential float equality comparison, consider using np.isclose
- 第 2243 行: Potential float equality comparison, consider using np.isclose
- 第 2249 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 2271 行: Potential float equality comparison, consider using np.isclose
- 第 2277 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 2314 行: Potential float equality comparison, consider using np.isclose
- 第 2320 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 2427 行: Potential float equality comparison, consider using np.isclose
- 第 2457 行: Potential float equality comparison, consider using np.isclose
- 第 2485 行: Potential float equality comparison, consider using np.isclose
- 第 2510 行: Potential float equality comparison, consider using np.isclose
- 第 375 行: Potential unsafe division `annual_drift / 252`
- 第 381 行: Potential unsafe division `volatility / np.sqrt`
- 第 406 行: Potential unsafe division `base_price / float_cap`
- 第 505 行: Potential unsafe division `i / max`
- 第 577 行: Potential unsafe division `PE/PB`
- 第 577 行: Potential unsafe division `PS/PCF`
- 第 675 行: Potential unsafe division `target_pb / target_pe`
- 第 726 行: Potential unsafe division `base_net_profit / net_margin`
- 第 730 行: Potential unsafe division `revenue_growth / n`
- 第 756 行: Potential unsafe division `net_profit_attributable / shares`
- 第 866 行: Potential unsafe division `revenues / asset_turnover`
- 第 1058 行: Potential unsafe division `ROE/ROA`
- 第 1246 行: Potential unsafe division `volatility / np.sqrt`
- 第 1282 行: Potential unsafe division `000/600`
- 第 1282 行: Potential unsafe division `601/603`
- 第 1282 行: Potential unsafe division `002/300`
- 第 1349 行: Potential unsafe division `volatility / np.sqrt`
- 第 1967 行: Potential unsafe division `total_shares / num_shareholders`
- 第 2558 行: Potential unsafe division `.com/article`
- 第 362 行: Potential float equality check `n == 0`
- 第 583 行: Potential float equality check `n == 0`
- 第 649 行: Potential float equality check `n == 0`
- 第 1072 行: Potential float equality check `n == 0`
- 第 1223 行: Potential float equality check `n == 0`
- 第 1338 行: Potential float equality check `n == 0`
- 第 1434 行: Potential float equality check `n == 0`
- 第 1580 行: Potential float equality check `n == 0`
- 第 1642 行: Potential float equality check `n == 0`
- 第 1686 行: Potential float equality check `n == 0`
- 第 1827 行: Potential float equality check `n == 0`
- 第 1887 行: Potential float equality check `n == 0`
- 第 1942 行: Potential float equality check `n == 0`
- 第 2107 行: Potential float equality check `n == 0`
- 第 2185 行: Potential float equality check `n == 0`
- 第 2243 行: Potential float equality check `n == 0`
- 第 2271 行: Potential float equality check `n == 0`
- 第 2314 行: Potential float equality check `n == 0`
- 第 2427 行: Potential float equality check `n == 0`
- 第 2457 行: Potential float equality check `n == 0`
- 第 2485 行: Potential float equality check `n == 0`
- 第 2510 行: Potential float equality check `n == 0`

### alt_data_pipeline/data/newsnow_adapter.py

- 第 36 行: Potential float equality comparison, consider using np.isclose
- 第 58 行: Potential float equality comparison, consider using np.isclose
- 第 117 行: Potential float equality comparison, consider using np.isclose
- 第 35 行: Potential unsafe division `api/sources`
- 第 57 行: Potential unsafe division `api/sources`
- 第 78 行: Potential unsafe division `alt_data_pipeline/data`
- 第 113 行: Potential unsafe division `api/news`
- 第 176 行: Potential unsafe division `.com/article`

### alt_data_pipeline/data/ricequant_adapter.py

- 第 79 行: Potential float equality comparison, consider using np.isclose
- 第 174 行: Potential float equality comparison, consider using np.isclose
- 第 55 行: Potential unsafe division `ricequant_strategy/data_source`

### alt_data_pipeline/data/router.py

- 第 259 行: Potential float equality comparison, consider using np.isclose
- 第 262 行: Potential float equality comparison, consider using np.isclose
- 第 265 行: Potential float equality comparison, consider using np.isclose
- 第 268 行: Potential float equality comparison, consider using np.isclose
- 第 271 行: Potential float equality comparison, consider using np.isclose
- 第 274 行: Potential float equality comparison, consider using np.isclose
- 第 277 行: Potential float equality comparison, consider using np.isclose
- 第 280 行: Potential float equality comparison, consider using np.isclose
- 第 283 行: Potential float equality comparison, consider using np.isclose
- 第 307 行: Potential float equality comparison, consider using np.isclose
- 第 315 行: Potential float equality comparison, consider using np.isclose
- 第 317 行: Potential float equality comparison, consider using np.isclose
- 第 319 行: Potential float equality comparison, consider using np.isclose
- 第 357 行: Potential float equality comparison, consider using np.isclose
- 第 419 行: Potential float equality comparison, consider using np.isclose
- 第 419 行: Potential float equality comparison, consider using np.isclose
- 第 422 行: Potential float equality comparison, consider using np.isclose
- 第 426 行: Potential float equality comparison, consider using np.isclose
- 第 432 行: Potential float equality comparison, consider using np.isclose
- 第 446 行: Potential float equality comparison, consider using np.isclose
- 第 449 行: Potential float equality comparison, consider using np.isclose
- 第 451 行: Potential float equality comparison, consider using np.isclose
- 第 456 行: Potential float equality comparison, consider using np.isclose
- 第 315 行: Potential float equality check `result_type == pd.DataFrame`
- 第 317 行: Potential float equality check `result_type == list`

### alt_data_pipeline/data/test_bigquant_data.py

- 第 133 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 9 行: Potential unsafe division `path/to`
- 第 12 行: Potential unsafe division `file /path`
- 第 12 行: Potential unsafe division `to/session.json`

### alt_data_pipeline/data/thsquant_adapter.py

- 第 76 行: Potential float equality comparison, consider using np.isclose
- 第 92 行: Potential float equality comparison, consider using np.isclose
- 第 40 行: Potential unsafe division `Users/fengzhi`
- 第 40 行: Potential unsafe division `Downloads/git`
- 第 40 行: Potential unsafe division `testlixingren/skills`
- 第 40 行: Potential unsafe division `thsquant_strategy/thsquant`
- 第 41 行: Potential unsafe division `Users/fengzhi`
- 第 41 行: Potential unsafe division `Downloads/git`
- 第 41 行: Potential unsafe division `testlixingren/skills`
- 第 41 行: Potential unsafe division `.sessions/thsquant.json`

### alt_data_pipeline/data/tickflow_adapter.py

- 第 357 行: Potential float equality comparison, consider using np.isclose
- 第 401 行: Potential float equality comparison, consider using np.isclose
- 第 404 行: Potential float equality comparison, consider using np.isclose
- 第 474 行: Potential float equality comparison, consider using np.isclose
- 第 536 行: Potential float equality comparison, consider using np.isclose
- 第 541 行: Potential float equality comparison, consider using np.isclose
- 第 546 行: Potential float equality comparison, consider using np.isclose
- 第 560 行: Potential float equality comparison, consider using np.isclose
- 第 584 行: Potential float equality comparison, consider using np.isclose
- 第 585 行: Potential float equality comparison, consider using np.isclose
- 第 586 行: Potential float equality comparison, consider using np.isclose
- 第 621 行: Potential float equality comparison, consider using np.isclose
- 第 7 行: Potential unsafe division `analysis_v2/core`
- 第 133 行: Potential unsafe division `8/4`
- 第 163 行: Potential unsafe division `8/4`
- 第 300 行: Potential unsafe division `start_time/end_time`
- 第 310 行: Potential unsafe division `start_time / end_time`
- 第 530 行: Potential unsafe division `financials.income / balance_sheet`

### alt_data_pipeline/data/tushare_adapter.py

- 第 54 行: Potential float equality comparison, consider using np.isclose
- 第 59 行: Potential float equality comparison, consider using np.isclose
- 第 61 行: Potential float equality comparison, consider using np.isclose
- 第 63 行: Potential float equality comparison, consider using np.isclose
- 第 128 行: Potential float equality comparison, consider using np.isclose
- 第 132 行: Direct division without safe_divide wrapper
- 第 316 行: Potential float equality comparison, consider using np.isclose
- 第 318 行: Potential float equality comparison, consider using np.isclose
- 第 320 行: Potential float equality comparison, consider using np.isclose
- 第 328 行: Potential float equality comparison, consider using np.isclose
- 第 330 行: Potential float equality comparison, consider using np.isclose
- 第 640 行: Potential float equality comparison, consider using np.isclose
- 第 642 行: Potential float equality comparison, consider using np.isclose
- 第 644 行: Potential float equality comparison, consider using np.isclose
- 第 646 行: Potential float equality comparison, consider using np.isclose
- 第 648 行: Potential float equality comparison, consider using np.isclose
- 第 650 行: Potential float equality comparison, consider using np.isclose
- 第 652 行: Potential float equality comparison, consider using np.isclose
- 第 654 行: Potential float equality comparison, consider using np.isclose
- 第 656 行: Potential float equality comparison, consider using np.isclose
- 第 658 行: Potential float equality comparison, consider using np.isclose
- 第 677 行: Potential float equality comparison, consider using np.isclose
- 第 50 行: Potential unsafe division `600000.SH / 000001.SZ`

### alt_data_pipeline/factors/analyst.py

- 第 33 行: Potential float equality comparison, consider using np.isclose
- 第 34 行: Potential float equality comparison, consider using np.isclose
- 第 46 行: Direct division without safe_divide wrapper
- 第 73 行: Potential float equality comparison, consider using np.isclose
- 第 79 行: Potential float equality comparison, consider using np.isclose
- 第 82 行: Direct division without safe_divide wrapper
- 第 79 行: Potential float equality check `mean_val == 0`

### alt_data_pipeline/factors/api/cached.py

- 第 183 行: Potential float equality comparison, consider using np.isclose
- 第 225 行: Direct division without safe_divide wrapper
- 第 225 行: Direct division without safe_divide wrapper
- 第 288 行: Direct division without safe_divide wrapper
- 第 288 行: Direct division without safe_divide wrapper
- 第 466 行: Direct division without safe_divide wrapper
- 第 466 行: Direct division without safe_divide wrapper
- 第 522 行: Potential float equality comparison, consider using np.isclose
- 第 527 行: Potential float equality comparison, consider using np.isclose
- 第 532 行: Potential float equality comparison, consider using np.isclose
- 第 152 行: Potential unsafe division `start_date/end_date`
- 第 225 行: Potential unsafe division `self.store.base_dir / latest`
- 第 288 行: Potential unsafe division `self.store.base_dir / date`
- 第 466 行: Potential unsafe division `self._api.store.base_dir / date`

### alt_data_pipeline/factors/api/core.py

- 第 212 行: Potential float equality comparison, consider using np.isclose
- 第 285 行: Potential float equality comparison, consider using np.isclose
- 第 311 行: Direct division without safe_divide wrapper

### alt_data_pipeline/factors/barra.py

- 第 148 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 283 行: Direct division without safe_divide wrapper
- 第 378 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 379 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 380 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 435 行: Potential float equality comparison, consider using np.isclose
- 第 500 行: Potential float equality comparison, consider using np.isclose
- 第 547 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 589 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 664 行: Potential float equality comparison, consider using np.isclose
- 第 2 行: Potential unsafe division `CNE5/CNE6`
- 第 466 行: Potential unsafe division `B/P`
- 第 614 行: Potential unsafe division `operating_profit / total_equity`
- 第 732 行: Potential unsafe division `total_debt / total_assets`

### alt_data_pipeline/factors/base.py

- 第 107 行: Potential float equality comparison, consider using np.isclose
- 第 124 行: Potential float equality comparison, consider using np.isclose
- 第 133 行: Potential float equality comparison, consider using np.isclose
- 第 142 行: Potential float equality comparison, consider using np.isclose
- 第 551 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 552 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 556 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 557 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 703 行: Potential float equality comparison, consider using np.isclose
- 第 706 行: Potential float equality comparison, consider using np.isclose
- 第 723 行: Potential float equality comparison, consider using np.isclose
- 第 758 行: Potential float equality comparison, consider using np.isclose
- 第 810 行: Potential float equality comparison, consider using np.isclose
- 第 917 行: Potential float equality comparison, consider using np.isclose
- 第 212 行: Potential unsafe division `close / close.shift`
- 第 333 行: Potential unsafe division `globals/locals`
- 第 779 行: Potential unsafe division `close / close.shift`
- 第 790 行: Potential unsafe division `close / close.shift`

### alt_data_pipeline/factors/batch_compute.py

- 第 44 行: Potential float equality comparison, consider using np.isclose
- 第 274 行: Direct division without safe_divide wrapper
- 第 455 行: Potential float equality comparison, consider using np.isclose
- 第 6 行: Potential unsafe division `indicators/indicators.py`
- 第 43 行: Potential unsafe division `DataFrame/Series`
- 第 258 行: Potential unsafe division `amount/close`
- 第 274 行: Potential unsafe division `vol_short / vol_long`
- 第 433 行: Potential unsafe division `HHV / LLV`

### alt_data_pipeline/factors/candlestick.py

- 第 30 行: Direct division without safe_divide wrapper
- 第 50 行: Direct division without safe_divide wrapper
- 第 70 行: Direct division without safe_divide wrapper
- 第 89 行: Direct division without safe_divide wrapper
- 第 106 行: Direct division without safe_divide wrapper
- 第 123 行: Direct division without safe_divide wrapper
- 第 30 行: Potential unsafe division `body / amplitude`
- 第 50 行: Potential unsafe division `upper_shadow / amplitude`
- 第 70 行: Potential unsafe division `lower_shadow / amplitude`

### alt_data_pipeline/factors/custom.py

- 第 61 行: Potential float equality comparison, consider using np.isclose
- 第 61 行: Direct division without safe_divide wrapper
- 第 187 行: Direct division without safe_divide wrapper
- 第 189 行: Potential float equality comparison, consider using np.isclose
- 第 190 行: Direct division without safe_divide wrapper
- 第 235 行: Direct division without safe_divide wrapper
- 第 340 行: Potential float equality comparison, consider using np.isclose
- 第 342 行: Potential float equality comparison, consider using np.isclose
- 第 345 行: Potential float equality comparison, consider using np.isclose
- 第 348 行: Direct division without safe_divide wrapper
- 第 350 行: Potential float equality comparison, consider using np.isclose
- 第 352 行: Direct division without safe_divide wrapper
- 第 355 行: Direct division without safe_divide wrapper
- 第 390 行: Potential float equality comparison, consider using np.isclose
- 第 11 行: Potential unsafe division `zscore/zscore_slope`
- 第 187 行: Potential unsafe division `1.0 / len`
- 第 190 行: Potential unsafe division `1.0 / len`
- 第 352 行: Potential unsafe division `1.0 / len`
- 第 355 行: Potential unsafe division `weights_array / weights_array.sum`

### alt_data_pipeline/factors/events.py

- 第 31 行: Direct division without safe_divide wrapper
- 第 71 行: Potential float equality comparison, consider using np.isclose
- 第 78 行: Direct division without safe_divide wrapper
- 第 78 行: Potential unsafe division `trailing_div / market_cap`

### alt_data_pipeline/factors/factory.py

- 第 287 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/factors/financials.py

- 第 163 行: Potential float equality comparison, consider using np.isclose
- 第 217 行: Potential float equality comparison, consider using np.isclose
- 第 223 行: Direct division without safe_divide wrapper
- 第 261 行: Potential float equality comparison, consider using np.isclose
- 第 267 行: Direct division without safe_divide wrapper
- 第 344 行: Potential float equality comparison, consider using np.isclose
- 第 435 行: Potential float equality comparison, consider using np.isclose
- 第 473 行: Potential float equality comparison, consider using np.isclose
- 第 542 行: Potential float equality comparison, consider using np.isclose
- 第 711 行: Potential float equality comparison, consider using np.isclose
- 第 847 行: Potential float equality comparison, consider using np.isclose
- 第 1145 行: Potential float equality comparison, consider using np.isclose
- 第 1222 行: Potential float equality comparison, consider using np.isclose
- 第 1228 行: Direct division without safe_divide wrapper
- 第 1266 行: Potential float equality comparison, consider using np.isclose
- 第 1272 行: Direct division without safe_divide wrapper
- 第 1342 行: Potential float equality comparison, consider using np.isclose
- 第 1426 行: Potential float equality comparison, consider using np.isclose
- 第 1554 行: Potential float equality comparison, consider using np.isclose
- 第 1606 行: Potential float equality comparison, consider using np.isclose
- 第 1742 行: Potential float equality comparison, consider using np.isclose
- 第 1810 行: Potential float equality comparison, consider using np.isclose
- 第 1964 行: Potential float equality comparison, consider using np.isclose
- 第 2037 行: Potential float equality comparison, consider using np.isclose
- 第 2045 行: Direct division without safe_divide wrapper
- 第 2046 行: Direct division without safe_divide wrapper
- 第 2089 行: Potential float equality comparison, consider using np.isclose
- 第 2129 行: Potential float equality comparison, consider using np.isclose
- 第 2165 行: Potential float equality comparison, consider using np.isclose
- 第 2229 行: Potential float equality comparison, consider using np.isclose
- 第 2267 行: Potential float equality comparison, consider using np.isclose
- 第 2369 行: Potential float equality comparison, consider using np.isclose
- 第 2404 行: Potential float equality comparison, consider using np.isclose
- 第 2461 行: Direct division without safe_divide wrapper
- 第 2505 行: Direct division without safe_divide wrapper
- 第 2547 行: Potential float equality comparison, consider using np.isclose
- 第 2550 行: Direct division without safe_divide wrapper
- 第 2595 行: Direct division without safe_divide wrapper
- 第 2635 行: Potential float equality comparison, consider using np.isclose
- 第 2641 行: Direct division without safe_divide wrapper
- 第 2683 行: Potential float equality comparison, consider using np.isclose
- 第 2686 行: Direct division without safe_divide wrapper
- 第 2735 行: Direct division without safe_divide wrapper
- 第 2826 行: Potential float equality comparison, consider using np.isclose
- 第 2890 行: Potential float equality comparison, consider using np.isclose
- 第 2896 行: Direct division without safe_divide wrapper
- 第 2951 行: Potential float equality comparison, consider using np.isclose
- 第 3017 行: Potential float equality comparison, consider using np.isclose
- 第 3055 行: Potential float equality comparison, consider using np.isclose
- 第 3106 行: Potential float equality comparison, consider using np.isclose
- 第 490 行: Potential unsafe division `1 / pcf_ratio`
- 第 2778 行: Potential unsafe division `1 / ps_ratio`
- 第 3255 行: Potential unsafe division `ROE/ROA`

### alt_data_pipeline/factors/gs_quant_factors.py

- 第 4 行: Potential unsafe division `indicators/gs_quant.py`
- 第 102 行: Potential unsafe division `VaR / ES`

### alt_data_pipeline/factors/industry.py

- 第 217 行: Potential float equality comparison, consider using np.isclose
- 第 259 行: Potential float equality comparison, consider using np.isclose
- 第 297 行: Potential float equality comparison, consider using np.isclose
- 第 54 行: Potential unsafe division `eastmoney/akshare`
- 第 336 行: Potential unsafe division `winsorize/neutralize`
- 第 259 行: Potential float equality check `stock_industry == self.industry_name`

### alt_data_pipeline/factors/intraday.py

- 第 39 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 39 行: Use of np.sqrt, check for invalid inputs (negative, zero)

### alt_data_pipeline/factors/intraday_autocorr.py

- 第 142 行: Potential float equality comparison, consider using np.isclose
- 第 145 行: Direct division without safe_divide wrapper
- 第 150 行: Direct division without safe_divide wrapper
- 第 150 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 150 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 179 行: Potential float equality comparison, consider using np.isclose
- 第 182 行: Direct division without safe_divide wrapper
- 第 212 行: Potential float equality comparison, consider using np.isclose
- 第 215 行: Direct division without safe_divide wrapper
- 第 145 行: Potential unsafe division `numerator / denominator`
- 第 163 行: Potential unsafe division `High/Low`
- 第 182 行: Potential unsafe division `max_high / min_low`
- 第 142 行: Potential float equality check `denominator == 0`
- 第 179 行: Potential float equality check `min_low == 0`
- 第 212 行: Potential float equality check `range_val == 0`

### alt_data_pipeline/factors/intraday_distribution.py

- 第 75 行: Potential float equality comparison, consider using np.isclose
- 第 79 行: Direct division without safe_divide wrapper
- 第 114 行: Potential float equality comparison, consider using np.isclose
- 第 115 行: Potential float equality comparison, consider using np.isclose
- 第 119 行: Direct division without safe_divide wrapper
- 第 154 行: Potential float equality comparison, consider using np.isclose
- 第 155 行: Potential float equality comparison, consider using np.isclose
- 第 159 行: Direct division without safe_divide wrapper
- 第 79 行: Potential unsafe division `close_range / price_range`
- 第 93 行: Potential unsafe division `Up/Down`
- 第 119 行: Potential unsafe division `up_count / down_count`
- 第 75 行: Potential float equality check `price_range == 0.0`
- 第 115 行: Potential float equality check `up_count == 0`
- 第 155 行: Potential float equality check `q95 == 0.0`

### alt_data_pipeline/factors/intraday_pattern.py

- 第 46 行: Potential float equality comparison, consider using np.isclose
- 第 49 行: Direct division without safe_divide wrapper
- 第 94 行: Potential float equality comparison, consider using np.isclose
- 第 97 行: Direct division without safe_divide wrapper
- 第 128 行: Potential float equality comparison, consider using np.isclose
- 第 131 行: Direct division without safe_divide wrapper
- 第 172 行: Potential float equality comparison, consider using np.isclose
- 第 175 行: Direct division without safe_divide wrapper
- 第 46 行: Potential float equality check `prev_close == 0.0`
- 第 94 行: Potential float equality check `first_open == 0.0`
- 第 128 行: Potential float equality check `median_price == 0.0`
- 第 172 行: Potential float equality check `last_morning_close == 0.0`

### alt_data_pipeline/factors/intraday_price_volume.py

- 第 42 行: Potential float equality comparison, consider using np.isclose
- 第 45 行: Direct division without safe_divide wrapper
- 第 47 行: Direct division without safe_divide wrapper
- 第 121 行: Direct division without safe_divide wrapper
- 第 152 行: Potential float equality comparison, consider using np.isclose
- 第 155 行: Direct division without safe_divide wrapper
- 第 45 行: Potential unsafe division `total_pv / total_v`
- 第 155 行: Potential unsafe division `total_volume / median_volume`
- 第 42 行: Potential float equality check `total_v == 0`
- 第 152 行: Potential float equality check `median_volume == 0`

### alt_data_pipeline/factors/intraday_volatility.py

- 第 70 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 70 行: Direct division without safe_divide wrapper
- 第 104 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 104 行: Direct division without safe_divide wrapper
- 第 138 行: Potential float equality comparison, consider using np.isclose
- 第 142 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 142 行: Direct division without safe_divide wrapper
- 第 145 行: Direct division without safe_divide wrapper
- 第 216 行: Direct division without safe_divide wrapper
- 第 46 行: Potential unsafe division `pi/2`
- 第 70 行: Potential unsafe division `np.pi / 2`
- 第 104 行: Potential unsafe division `np.pi / 2`
- 第 114 行: Potential unsafe division `Jump / RV`
- 第 142 行: Potential unsafe division `np.pi / 2`
- 第 145 行: Potential unsafe division `jump / rv`
- 第 186 行: Potential unsafe division `2 / sum`
- 第 138 行: Potential float equality check `rv == 0.0`

### alt_data_pipeline/factors/macro.py

- 第 48 行: Direct division without safe_divide wrapper
- 第 48 行: Potential unsafe division `cov / var`

### alt_data_pipeline/factors/momentum.py

- 第 23 行: Direct division without safe_divide wrapper
- 第 52 行: Direct division without safe_divide wrapper
- 第 81 行: Direct division without safe_divide wrapper
- 第 149 行: Direct division without safe_divide wrapper
- 第 265 行: Direct division without safe_divide wrapper
- 第 269 行: Direct division without safe_divide wrapper
- 第 301 行: Direct division without safe_divide wrapper
- 第 328 行: Direct division without safe_divide wrapper
- 第 350 行: Direct division without safe_divide wrapper
- 第 385 行: Direct division without safe_divide wrapper
- 第 407 行: Direct division without safe_divide wrapper
- 第 427 行: Direct division without safe_divide wrapper
- 第 448 行: Direct division without safe_divide wrapper
- 第 472 行: Direct division without safe_divide wrapper
- 第 501 行: Direct division without safe_divide wrapper
- 第 530 行: Direct division without safe_divide wrapper
- 第 661 行: Direct division without safe_divide wrapper
- 第 690 行: Direct division without safe_divide wrapper
- 第 23 行: Potential unsafe division `numerator / denominator.replace`
- 第 149 行: Potential unsafe division `rank / len`
- 第 472 行: Potential unsafe division `x / np.mean`
- 第 501 行: Potential unsafe division `x / np.mean`
- 第 530 行: Potential unsafe division `x / np.mean`

### alt_data_pipeline/factors/money_flow.py

- 第 29 行: Direct division without safe_divide wrapper
- 第 34 行: Direct division without safe_divide wrapper
- 第 106 行: Direct division without safe_divide wrapper

### alt_data_pipeline/factors/northbound.py

- 第 87 行: Direct division without safe_divide wrapper
- 第 87 行: Potential unsafe division `net_buy_estimate / denominator.replace`

### alt_data_pipeline/factors/pipeline.py

- 第 138 行: Potential float equality comparison, consider using np.isclose
- 第 189 行: Potential float equality comparison, consider using np.isclose
- 第 193 行: Potential float equality comparison, consider using np.isclose
- 第 200 行: Potential float equality comparison, consider using np.isclose
- 第 206 行: Potential float equality comparison, consider using np.isclose
- 第 213 行: Potential float equality comparison, consider using np.isclose
- 第 243 行: Direct division without safe_divide wrapper
- 第 62 行: Potential unsafe division `winsorize / neutralize`
- 第 62 行: Potential unsafe division `standardize / rank`

### alt_data_pipeline/factors/preprocess.py

- 第 28 行: Potential float equality comparison, consider using np.isclose
- 第 33 行: Direct division without safe_divide wrapper
- 第 64 行: Potential float equality comparison, consider using np.isclose
- 第 103 行: Potential float equality comparison, consider using np.isclose
- 第 107 行: Direct division without safe_divide wrapper
- 第 112 行: Direct division without safe_divide wrapper
- 第 141 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 273 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 4 行: Potential unsafe division `core/utils.py`
- 第 121 行: Potential unsafe division `and/or`

### alt_data_pipeline/factors/price_position.py

- 第 29 行: Potential float equality comparison, consider using np.isclose
- 第 31 行: Direct division without safe_divide wrapper
- 第 52 行: Potential float equality comparison, consider using np.isclose
- 第 54 行: Direct division without safe_divide wrapper
- 第 75 行: Direct division without safe_divide wrapper
- 第 94 行: Direct division without safe_divide wrapper
- 第 114 行: Direct division without safe_divide wrapper
- 第 133 行: Direct division without safe_divide wrapper

### alt_data_pipeline/factors/qlib_alpha.py

- 第 27 行: Direct division without safe_divide wrapper
- 第 134 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 150 行: Potential float equality comparison, consider using np.isclose
- 第 152 行: Direct division without safe_divide wrapper
- 第 164 行: Direct division without safe_divide wrapper
- 第 175 行: Direct division without safe_divide wrapper
- 第 1001 行: Direct division without safe_divide wrapper
- 第 1571 行: Direct division without safe_divide wrapper
- 第 2987 行: Potential float equality comparison, consider using np.isclose
- 第 3000 行: Direct division without safe_divide wrapper
- 第 3025 行: Potential float equality comparison, consider using np.isclose
- 第 3087 行: Potential float equality comparison, consider using np.isclose
- 第 3127 行: Potential float equality comparison, consider using np.isclose
- 第 3234 行: Direct division without safe_divide wrapper
- 第 3263 行: Direct division without safe_divide wrapper
- 第 3263 行: Direct division without safe_divide wrapper
- 第 3346 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 3497 行: Potential float equality comparison, consider using np.isclose
- 第 3553 行: Potential float equality comparison, consider using np.isclose
- 第 3557 行: Potential float equality comparison, consider using np.isclose
- 第 3557 行: Direct division without safe_divide wrapper
- 第 3640 行: Potential float equality comparison, consider using np.isclose
- 第 3640 行: Direct division without safe_divide wrapper
- 第 3669 行: Direct division without safe_divide wrapper
- 第 3697 行: Direct division without safe_divide wrapper
- 第 4489 行: Direct division without safe_divide wrapper
- 第 4526 行: Direct division without safe_divide wrapper
- 第 4598 行: Direct division without safe_divide wrapper
- 第 4599 行: Direct division without safe_divide wrapper
- 第 4599 行: Direct division without safe_divide wrapper
- 第 4600 行: Direct division without safe_divide wrapper
- 第 4600 行: Direct division without safe_divide wrapper
- 第 4601 行: Direct division without safe_divide wrapper
- 第 4635 行: Direct division without safe_divide wrapper
- 第 4708 行: Direct division without safe_divide wrapper
- 第 4989 行: Direct division without safe_divide wrapper
- 第 4990 行: Direct division without safe_divide wrapper
- 第 4993 行: Direct division without safe_divide wrapper
- 第 5033 行: Potential float equality comparison, consider using np.isclose
- 第 5270 行: Direct division without safe_divide wrapper
- 第 5302 行: Direct division without safe_divide wrapper
- 第 5340 行: Direct division without safe_divide wrapper
- 第 6539 行: Direct division without safe_divide wrapper
- 第 6583 行: Direct division without safe_divide wrapper
- 第 6761 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 6789 行: Direct division without safe_divide wrapper
- 第 6892 行: Direct division without safe_divide wrapper
- 第 6925 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 6956 行: Direct division without safe_divide wrapper
- 第 7020 行: Direct division without safe_divide wrapper
- 第 7242 行: Direct division without safe_divide wrapper
- 第 7243 行: Direct division without safe_divide wrapper
- 第 7243 行: Direct division without safe_divide wrapper
- 第 7244 行: Direct division without safe_divide wrapper
- 第 7244 行: Direct division without safe_divide wrapper
- 第 7245 行: Direct division without safe_divide wrapper
- 第 7472 行: Direct division without safe_divide wrapper
- 第 7474 行: Direct division without safe_divide wrapper
- 第 7537 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 7671 行: Direct division without safe_divide wrapper
- 第 7743 行: Direct division without safe_divide wrapper
- 第 7928 行: Direct division without safe_divide wrapper
- 第 7928 行: Direct division without safe_divide wrapper
- 第 7929 行: Direct division without safe_divide wrapper
- 第 7929 行: Direct division without safe_divide wrapper
- 第 8068 行: Direct division without safe_divide wrapper
- 第 8268 行: Direct division without safe_divide wrapper
- 第 8269 行: Direct division without safe_divide wrapper
- 第 8271 行: Direct division without safe_divide wrapper
- 第 8298 行: Direct division without safe_divide wrapper
- 第 8337 行: Direct division without safe_divide wrapper
- 第 8338 行: Direct division without safe_divide wrapper
- 第 8363 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 8473 行: Direct division without safe_divide wrapper
- 第 8693 行: Direct division without safe_divide wrapper
- 第 8846 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 8872 行: Direct division without safe_divide wrapper
- 第 1 行: Potential unsafe division `Alpha101/Alpha191`
- 第 3 行: Potential unsafe division `pandas/numpy.`
- 第 152 行: Potential unsafe division `target_sum / total`
- 第 175 行: Potential unsafe division `weights / weights.sum`
- 第 213 行: Potential unsafe division `close/Delay`
- 第 236 行: Potential unsafe division `Open / Close`
- 第 249 行: Potential unsafe division `volume/Mean`
- 第 251 行: Potential unsafe division `volume/Mean`
- 第 252 行: Potential unsafe division `volume/Mean`
- 第 253 行: Potential unsafe division `volume/Mean`
- 第 254 行: Potential unsafe division `volume/Mean`
- 第 255 行: Potential unsafe division `volume/Mean`
- 第 256 行: Potential unsafe division `volume/Mean`
- 第 257 行: Potential unsafe division `volume/Mean`
- 第 258 行: Potential unsafe division `volume/Mean`
- 第 259 行: Potential unsafe division `volume/Mean`
- 第 260 行: Potential unsafe division `volume/Mean`
- 第 261 行: Potential unsafe division `volume/Mean`
- 第 262 行: Potential unsafe division `volume/Mean`
- 第 263 行: Potential unsafe division `volume/Mean`
- 第 264 行: Potential unsafe division `volume/Mean`
- 第 265 行: Potential unsafe division `volume/Mean`
- 第 267 行: Potential unsafe division `volume/Mean`
- 第 268 行: Potential unsafe division `volume/Mean`
- 第 269 行: Potential unsafe division `volume/Mean`
- 第 270 行: Potential unsafe division `volume/Mean`
- 第 271 行: Potential unsafe division `volume/Mean`
- 第 272 行: Potential unsafe division `volume/Mean`
- 第 273 行: Potential unsafe division `volume/Mean`
- 第 274 行: Potential unsafe division `volume/Mean`
- 第 275 行: Potential unsafe division `volume/Mean`
- 第 276 行: Potential unsafe division `volume/Mean`
- 第 277 行: Potential unsafe division `volume/Mean`
- 第 278 行: Potential unsafe division `volume/Mean`
- 第 279 行: Potential unsafe division `volume/Mean`
- 第 280 行: Potential unsafe division `volume/Mean`
- 第 281 行: Potential unsafe division `volume/Mean`
- 第 282 行: Potential unsafe division `volume/Mean`
- 第 283 行: Potential unsafe division `volume/Mean`
- 第 284 行: Potential unsafe division `volume/Mean`
- 第 1010 行: Potential unsafe division `Close/Delay`
- 第 1439 行: Potential unsafe division `1/Close`
- 第 1583 行: Potential unsafe division `Open / Close`
- 第 1723 行: Potential unsafe division `Close/Open`
- 第 1889 行: Potential unsafe division `Volume/Avg_Volume`
- 第 1913 行: Potential unsafe division `Close/Open`
- 第 1938 行: Potential unsafe division `Close/Open`
- 第 1938 行: Potential unsafe division `Volume/Avg_Volume`
- 第 1963 行: Potential unsafe division `Volume/Avg_Volume`
- 第 1963 行: Potential unsafe division `Close/Open`
- 第 1988 行: Potential unsafe division `Volume/Avg_Volume`
- 第 1988 行: Potential unsafe division `Close/Open`
- 第 2013 行: Potential unsafe division `Close/Open`
- 第 2013 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2038 行: Potential unsafe division `Close/Open`
- 第 2038 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2063 行: Potential unsafe division `Close/Open`
- 第 2063 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2088 行: Potential unsafe division `Close/Open`
- 第 2088 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2113 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2113 行: Potential unsafe division `Close/Open`
- 第 2138 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2138 行: Potential unsafe division `Close/Open`
- 第 2163 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2163 行: Potential unsafe division `Close/Open`
- 第 2188 行: Potential unsafe division `Close/Open`
- 第 2188 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2213 行: Potential unsafe division `Close/Open`
- 第 2213 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2238 行: Potential unsafe division `Close/Open`
- 第 2238 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2263 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2263 行: Potential unsafe division `Close/Open`
- 第 2288 行: Potential unsafe division `Close/Open`
- 第 2288 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2337 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2337 行: Potential unsafe division `Close/Open`
- 第 2362 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2362 行: Potential unsafe division `Close/Open`
- 第 2387 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2387 行: Potential unsafe division `Close/Open`
- 第 2412 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2412 行: Potential unsafe division `Close/Open`
- 第 2437 行: Potential unsafe division `Close/Open`
- 第 2437 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2462 行: Potential unsafe division `Close/Open`
- 第 2462 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2487 行: Potential unsafe division `Close/Open`
- 第 2487 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2512 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2512 行: Potential unsafe division `Close/Open`
- 第 2537 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2537 行: Potential unsafe division `Close/Open`
- 第 2562 行: Potential unsafe division `Close/Open`
- 第 2562 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2587 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2587 行: Potential unsafe division `Close/Open`
- 第 2612 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2612 行: Potential unsafe division `Close/Open`
- 第 2637 行: Potential unsafe division `Close/Open`
- 第 2637 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2662 行: Potential unsafe division `Close/Open`
- 第 2662 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2687 行: Potential unsafe division `Close/Open`
- 第 2687 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2712 行: Potential unsafe division `Close/Open`
- 第 2712 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2737 行: Potential unsafe division `Close/Open`
- 第 2737 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2762 行: Potential unsafe division `Volume/Avg_Volume`
- 第 2762 行: Potential unsafe division `Close/Open`
- 第 2793 行: Potential unsafe division `volume/Mean`
- 第 2793 行: Potential unsafe division `volume/Mean`
- 第 2803 行: Potential unsafe division `Open/Delay`
- 第 2806 行: Potential unsafe division `Close/Delay`
- 第 2812 行: Potential unsafe division `Volume/MEAN`
- 第 2817 行: Potential unsafe division `Close/Delay`
- 第 2862 行: Potential unsafe division `Close/Delay`
- 第 2862 行: Potential unsafe division `Close/Delay`
- 第 2871 行: Potential unsafe division `Volume/MEAN`
- 第 2913 行: Potential unsafe division `1/2`
- 第 2921 行: Potential unsafe division `Close/Delay`
- 第 2928 行: Potential unsafe division `Volume/MEAN`
- 第 2930 行: Potential unsafe division `Close/Delay`
- 第 2935 行: Potential unsafe division `Close/Delay`
- 第 2935 行: Potential unsafe division `BanchmarkIndexClose/Delay`
- 第 2938 行: Potential unsafe division `Close/Delay`
- 第 2938 行: Potential unsafe division `Close/Delay`
- 第 2952 行: Potential unsafe division `Close/Delay`
- 第 2952 行: Potential unsafe division `Close/Delay`
- 第 2952 行: Potential unsafe division `Close/Delay`
- 第 2955 行: Potential unsafe division `Volume/MEAN`
- 第 2957 行: Potential unsafe division `1/Close`
- 第 2959 行: Potential unsafe division `100/SUM`
- 第 2959 行: Potential unsafe division `100/SUM`
- 第 2959 行: Potential unsafe division `100/SUM`
- 第 2959 行: Potential unsafe division `100/SUM`
- 第 2968 行: Potential unsafe division `Close/Delay`
- 第 2968 行: Potential unsafe division `Close/Delay`
- 第 2973 行: Potential unsafe division `Open/Close`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2974 行: Potential unsafe division `100/SUM`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `Close/Delay`
- 第 2978 行: Potential unsafe division `1/20`
- 第 3023 行: Potential unsafe division `Min/Max`
- 第 3379 行: Potential unsafe division `Open/Delay`
- 第 3455 行: Potential unsafe division `Close/Delay`
- 第 3557 行: Potential unsafe division `cov / var`
- 第 3669 行: Potential unsafe division `mean_close_7 / 7`
- 第 3697 行: Potential unsafe division `weights / weights.sum`
- 第 3787 行: Potential unsafe division `Close/Delay`
- 第 4118 行: Potential unsafe division `Up/down`
- 第 4416 行: Potential unsafe division `values / total`
- 第 4526 行: Potential unsafe division `count_up / 12`
- 第 4599 行: Potential unsafe division `l_d_close_1 / 2`
- 第 4600 行: Potential unsafe division `h_d_close_1 / 2`
- 第 4708 行: Potential unsafe division `count_up / 20`
- 第 4993 行: Potential unsafe division `hl_range / volume`
- 第 5023 行: Potential unsafe division `DTM/DBM`
- 第 5267 行: Potential unsafe division `Close/Delay`
- 第 5267 行: Potential unsafe division `Close/Delay`
- 第 5270 行: Potential unsafe division `ret_abs / volume`
- 第 5552 行: Potential unsafe division `Volume/MEAN`
- 第 6583 行: Potential unsafe division `numerator / denominator`
- 第 6922 行: Potential unsafe division `1/2`
- 第 7174 行: Potential unsafe division `Close/Delay`
- 第 7243 行: Potential unsafe division `l_d_close / 2`
- 第 7244 行: Potential unsafe division `h_d_close / 2`
- 第 7389 行: Potential unsafe division `Volume/MEAN`
- 第 7468 行: Potential unsafe division `Close/Delay`
- 第 7472 行: Potential unsafe division `ret_abs / amount`
- 第 7704 行: Potential unsafe division `Close/Delay`
- 第 7704 行: Potential unsafe division `Close/Delay`
- 第 8131 行: Potential unsafe division `Close/Delay`
- 第 8131 行: Potential unsafe division `Close/Delay`
- 第 8131 行: Potential unsafe division `Close/Delay`
- 第 8202 行: Potential unsafe division `Volume/MEAN`
- 第 8252 行: Potential unsafe division `1/Close`
- 第 8327 行: Potential unsafe division `A/D`
- 第 8328 行: Potential unsafe division `A/D`
- 第 8473 行: Potential unsafe division `100 / 20`
- 第 8613 行: Potential unsafe division `close/open`
- 第 8703 行: Potential unsafe division `Open/Close`
- 第 150 行: Potential float equality check `total == 0`
- 第 5033 行: Potential float equality check `sum_dtm == sum_dbm`

### alt_data_pipeline/factors/qlib_factors.py

- 第 2 行: Potential unsafe division `Alpha158/360`

### alt_data_pipeline/factors/return_derived.py

- 第 28 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 46 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 97 行: Direct division without safe_divide wrapper
- 第 115 行: Direct division without safe_divide wrapper
- 第 116 行: Direct division without safe_divide wrapper
- 第 134 行: Direct division without safe_divide wrapper

### alt_data_pipeline/factors/risk.py

- 第 65 行: Potential float equality comparison, consider using np.isclose
- 第 67 行: Potential float equality comparison, consider using np.isclose
- 第 69 行: Potential float equality comparison, consider using np.isclose
- 第 126 行: Direct division without safe_divide wrapper
- 第 132 行: Direct division without safe_divide wrapper
- 第 137 行: Direct division without safe_divide wrapper
- 第 139 行: Direct division without safe_divide wrapper
- 第 160 行: Use of np.exp, check for invalid inputs (negative, zero)
- 第 160 行: Direct division without safe_divide wrapper
- 第 160 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 235 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 246 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 247 行: Direct division without safe_divide wrapper
- 第 249 行: Direct division without safe_divide wrapper
- 第 399 行: Direct division without safe_divide wrapper
- 第 531 行: Direct division without safe_divide wrapper
- 第 602 行: Direct division without safe_divide wrapper
- 第 656 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 748 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 751 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 757 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 804 行: Direct division without safe_divide wrapper
- 第 813 行: Potential float equality comparison, consider using np.isclose
- 第 816 行: Direct division without safe_divide wrapper
- 第 852 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 854 行: Direct division without safe_divide wrapper
- 第 873 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 875 行: Direct division without safe_divide wrapper
- 第 894 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 896 行: Direct division without safe_divide wrapper
- 第 126 行: Potential unsafe division `X_centered / stds`
- 第 139 行: Potential unsafe division `phi / delta`
- 第 247 行: Potential unsafe division `portfolio_weights / portfolio_vol`
- 第 249 行: Potential unsafe division `cr / portfolio_vol`
- 第 531 行: Potential unsafe division `cov / var_m`
- 第 602 行: Potential unsafe division `price_end / price_start`
- 第 816 行: Potential unsafe division `eigenvalues / total`

### alt_data_pipeline/factors/run_validation.py

- 第 137 行: Direct division without safe_divide wrapper
- 第 143 行: Potential float equality comparison, consider using np.isclose
- 第 149 行: Direct division without safe_divide wrapper
- 第 155 行: Potential float equality comparison, consider using np.isclose
- 第 162 行: Potential float equality comparison, consider using np.isclose
- 第 169 行: Potential float equality comparison, consider using np.isclose
- 第 247 行: Direct division without safe_divide wrapper
- 第 304 行: Potential float equality comparison, consider using np.isclose
- 第 305 行: Potential float equality comparison, consider using np.isclose
- 第 306 行: Potential float equality comparison, consider using np.isclose
- 第 307 行: Direct division without safe_divide wrapper
- 第 313 行: Potential float equality comparison, consider using np.isclose
- 第 315 行: Potential float equality comparison, consider using np.isclose
- 第 334 行: Potential float equality comparison, consider using np.isclose
- 第 335 行: Potential float equality comparison, consider using np.isclose
- 第 339 行: Direct division without safe_divide wrapper
- 第 363 行: Direct division without safe_divide wrapper
- 第 364 行: Direct division without safe_divide wrapper
- 第 365 行: Direct division without safe_divide wrapper
- 第 371 行: Potential float equality comparison, consider using np.isclose
- 第 372 行: Potential float equality comparison, consider using np.isclose
- 第 381 行: Direct division without safe_divide wrapper
- 第 445 行: Potential float equality comparison, consider using np.isclose
- 第 525 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 354 行: Potential unsafe division `factors/day`
- 第 363 行: Potential unsafe division `passed/total`
- 第 364 行: Potential unsafe division `warned/total`
- 第 365 行: Potential unsafe division `failed/total`
- 第 386 行: Potential unsafe division `Error/Warning`
- 第 391 行: Potential unsafe division `Series/DataFrame`
- 第 493 行: Potential unsafe division `try/except`

### alt_data_pipeline/factors/run_validation_fixed.py

- 第 183 行: Direct division without safe_divide wrapper
- 第 189 行: Potential float equality comparison, consider using np.isclose
- 第 195 行: Direct division without safe_divide wrapper
- 第 201 行: Potential float equality comparison, consider using np.isclose
- 第 208 行: Potential float equality comparison, consider using np.isclose
- 第 215 行: Potential float equality comparison, consider using np.isclose
- 第 293 行: Direct division without safe_divide wrapper
- 第 349 行: Potential float equality comparison, consider using np.isclose
- 第 350 行: Potential float equality comparison, consider using np.isclose
- 第 351 行: Potential float equality comparison, consider using np.isclose
- 第 352 行: Direct division without safe_divide wrapper
- 第 358 行: Potential float equality comparison, consider using np.isclose
- 第 360 行: Potential float equality comparison, consider using np.isclose
- 第 379 行: Potential float equality comparison, consider using np.isclose
- 第 380 行: Potential float equality comparison, consider using np.isclose
- 第 384 行: Direct division without safe_divide wrapper
- 第 408 行: Direct division without safe_divide wrapper
- 第 409 行: Direct division without safe_divide wrapper
- 第 410 行: Direct division without safe_divide wrapper
- 第 416 行: Potential float equality comparison, consider using np.isclose
- 第 417 行: Potential float equality comparison, consider using np.isclose
- 第 426 行: Direct division without safe_divide wrapper
- 第 490 行: Potential float equality comparison, consider using np.isclose
- 第 570 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 18 行: Potential unsafe division `missing/optional`
- 第 399 行: Potential unsafe division `factors/day`
- 第 408 行: Potential unsafe division `passed/total`
- 第 409 行: Potential unsafe division `warned/total`
- 第 410 行: Potential unsafe division `failed/total`
- 第 431 行: Potential unsafe division `Error/Warning`
- 第 436 行: Potential unsafe division `Series/DataFrame`
- 第 538 行: Potential unsafe division `try/except`

### alt_data_pipeline/factors/run_validation_v2.py

- 第 178 行: Direct division without safe_divide wrapper
- 第 184 行: Potential float equality comparison, consider using np.isclose
- 第 190 行: Direct division without safe_divide wrapper
- 第 196 行: Potential float equality comparison, consider using np.isclose
- 第 203 行: Potential float equality comparison, consider using np.isclose
- 第 210 行: Potential float equality comparison, consider using np.isclose
- 第 288 行: Direct division without safe_divide wrapper
- 第 344 行: Potential float equality comparison, consider using np.isclose
- 第 345 行: Potential float equality comparison, consider using np.isclose
- 第 346 行: Potential float equality comparison, consider using np.isclose
- 第 347 行: Direct division without safe_divide wrapper
- 第 353 行: Potential float equality comparison, consider using np.isclose
- 第 355 行: Potential float equality comparison, consider using np.isclose
- 第 374 行: Potential float equality comparison, consider using np.isclose
- 第 375 行: Potential float equality comparison, consider using np.isclose
- 第 379 行: Direct division without safe_divide wrapper
- 第 403 行: Direct division without safe_divide wrapper
- 第 404 行: Direct division without safe_divide wrapper
- 第 405 行: Direct division without safe_divide wrapper
- 第 411 行: Potential float equality comparison, consider using np.isclose
- 第 412 行: Potential float equality comparison, consider using np.isclose
- 第 421 行: Direct division without safe_divide wrapper
- 第 485 行: Potential float equality comparison, consider using np.isclose
- 第 565 行: Potential float equality comparison, consider using np.isclose
- 第 1 行: Potential unsafe division `usr/bin`
- 第 19 行: Potential unsafe division `missing/optional`
- 第 394 行: Potential unsafe division `factors/day`
- 第 403 行: Potential unsafe division `passed/total`
- 第 404 行: Potential unsafe division `warned/total`
- 第 405 行: Potential unsafe division `failed/total`
- 第 426 行: Potential unsafe division `Error/Warning`
- 第 431 行: Potential unsafe division `Series/DataFrame`
- 第 533 行: Potential unsafe division `try/except`

### alt_data_pipeline/factors/sentiment.py

- 第 27 行: Direct division without safe_divide wrapper
- 第 45 行: Direct division without safe_divide wrapper
- 第 50 行: Direct division without safe_divide wrapper
- 第 122 行: Direct division without safe_divide wrapper
- 第 191 行: Direct division without safe_divide wrapper
- 第 211 行: Potential float equality comparison, consider using np.isclose
- 第 214 行: Direct division without safe_divide wrapper
- 第 232 行: Direct division without safe_divide wrapper
- 第 251 行: Direct division without safe_divide wrapper
- 第 214 行: Potential unsafe division `numerator / denominator.replace`

### alt_data_pipeline/factors/style_quality.py

- 第 115 行: Potential float equality comparison, consider using np.isclose
- 第 176 行: Potential float equality comparison, consider using np.isclose
- 第 183 行: Direct division without safe_divide wrapper
- 第 210 行: Potential float equality comparison, consider using np.isclose
- 第 243 行: Potential float equality comparison, consider using np.isclose
- 第 324 行: Potential float equality comparison, consider using np.isclose
- 第 395 行: Potential float equality comparison, consider using np.isclose
- 第 1473 行: Potential float equality comparison, consider using np.isclose
- 第 1478 行: Potential float equality comparison, consider using np.isclose
- 第 1512 行: Potential float equality comparison, consider using np.isclose
- 第 1518 行: Direct division without safe_divide wrapper
- 第 1642 行: Potential float equality comparison, consider using np.isclose
- 第 1675 行: Potential float equality comparison, consider using np.isclose
- 第 1742 行: Potential float equality comparison, consider using np.isclose
- 第 1775 行: Potential float equality comparison, consider using np.isclose
- 第 2056 行: Potential float equality comparison, consider using np.isclose
- 第 2214 行: Direct division without safe_divide wrapper
- 第 2278 行: Direct division without safe_divide wrapper
- 第 169 行: Potential unsafe division `1/8`
- 第 183 行: Potential unsafe division `1.0 / 8`
- 第 2194 行: Potential unsafe division `1/8`
- 第 2214 行: Potential unsafe division `1.0 / 8`
- 第 2258 行: Potential unsafe division `1/8`
- 第 2278 行: Potential unsafe division `1.0 / 8`

### alt_data_pipeline/factors/style_value.py

- 第 50 行: Direct division without safe_divide wrapper
- 第 342 行: Potential float equality comparison, consider using np.isclose
- 第 385 行: Potential float equality comparison, consider using np.isclose
- 第 436 行: Use of np.log, check for invalid inputs (negative, zero)

### alt_data_pipeline/factors/technical.py

- 第 25 行: Direct division without safe_divide wrapper
- 第 288 行: Direct division without safe_divide wrapper
- 第 484 行: Direct division without safe_divide wrapper
- 第 502 行: Direct division without safe_divide wrapper
- 第 522 行: Direct division without safe_divide wrapper
- 第 544 行: Direct division without safe_divide wrapper
- 第 548 行: Direct division without safe_divide wrapper
- 第 669 行: Direct division without safe_divide wrapper
- 第 686 行: Direct division without safe_divide wrapper
- 第 703 行: Direct division without safe_divide wrapper
- 第 720 行: Direct division without safe_divide wrapper
- 第 737 行: Direct division without safe_divide wrapper
- 第 754 行: Direct division without safe_divide wrapper
- 第 771 行: Direct division without safe_divide wrapper
- 第 812 行: Direct division without safe_divide wrapper
- 第 829 行: Direct division without safe_divide wrapper
- 第 846 行: Direct division without safe_divide wrapper
- 第 863 行: Direct division without safe_divide wrapper
- 第 880 行: Direct division without safe_divide wrapper
- 第 897 行: Direct division without safe_divide wrapper
- 第 21 行: Potential unsafe division `close / mean`
- 第 25 行: Potential unsafe division `x / np.mean`

### alt_data_pipeline/factors/technical_talib.py

- 第 155 行: Potential unsafe division `A/D`

### alt_data_pipeline/factors/trend_efficiency.py

- 第 33 行: Direct division without safe_divide wrapper
- 第 51 行: Direct division without safe_divide wrapper
- 第 78 行: Direct division without safe_divide wrapper
- 第 94 行: Direct division without safe_divide wrapper
- 第 95 行: Direct division without safe_divide wrapper
- 第 96 行: Direct division without safe_divide wrapper
- 第 116 行: Potential float equality comparison, consider using np.isclose
- 第 140 行: Direct division without safe_divide wrapper
- 第 141 行: Direct division without safe_divide wrapper
- 第 142 行: Direct division without safe_divide wrapper
- 第 78 行: Potential unsafe division `score / 3.0`
- 第 95 行: Potential unsafe division `2.0 / 3.0`
- 第 96 行: Potential unsafe division `2.0 / 31.0`
- 第 141 行: Potential unsafe division `2.0 / 3.0`
- 第 142 行: Potential unsafe division `2.0 / 31.0`
- 第 116 行: Potential float equality check `result.size == 0`

### alt_data_pipeline/factors/volatility_extended.py

- 第 47 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 48 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 48 行: Direct division without safe_divide wrapper
- 第 48 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 48 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 67 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 68 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 69 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 72 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 72 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 91 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 98 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 117 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 136 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 153 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 171 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 190 行: Use of np.sqrt, check for invalid inputs (negative, zero)

### alt_data_pipeline/factors/volume.py

- 第 127 行: Direct division without safe_divide wrapper
- 第 144 行: Direct division without safe_divide wrapper
- 第 161 行: Direct division without safe_divide wrapper
- 第 308 行: Direct division without safe_divide wrapper

### alt_data_pipeline/factors/volume_extended.py

- 第 29 行: Direct division without safe_divide wrapper
- 第 47 行: Direct division without safe_divide wrapper

### alt_data_pipeline/features/alt_data_extractors.py

- 第 79 行: Direct division without safe_divide wrapper
- 第 97 行: Potential float equality comparison, consider using np.isclose
- 第 131 行: Potential float equality comparison, consider using np.isclose
- 第 133 行: Potential float equality comparison, consider using np.isclose
- 第 135 行: Potential float equality comparison, consider using np.isclose
- 第 137 行: Potential float equality comparison, consider using np.isclose
- 第 173 行: Potential float equality comparison, consider using np.isclose
- 第 193 行: Direct division without safe_divide wrapper
- 第 196 行: Direct division without safe_divide wrapper
- 第 253 行: Potential float equality comparison, consider using np.isclose
- 第 279 行: Direct division without safe_divide wrapper
- 第 283 行: Direct division without safe_divide wrapper
- 第 349 行: Potential float equality comparison, consider using np.isclose
- 第 493 行: Potential float equality comparison, consider using np.isclose
- 第 193 行: Potential unsafe division `occupancy_ts / occupancy_ts.shift`
- 第 279 行: Potential unsafe division `spending_ts / spending_ts.shift`
- 第 281 行: Potential unsafe division `std / mean`

### alt_data_pipeline/features/engineering.py

- 第 53 行: Potential float equality comparison, consider using np.isclose
- 第 107 行: Direct division without safe_divide wrapper
- 第 135 行: Potential float equality comparison, consider using np.isclose
- 第 137 行: Potential float equality comparison, consider using np.isclose
- 第 139 行: Potential float equality comparison, consider using np.isclose
- 第 141 行: Potential float equality comparison, consider using np.isclose
- 第 143 行: Potential float equality comparison, consider using np.isclose
- 第 145 行: Potential float equality comparison, consider using np.isclose
- 第 297 行: Potential float equality comparison, consider using np.isclose
- 第 302 行: Potential float equality comparison, consider using np.isclose
- 第 354 行: Direct division without safe_divide wrapper
- 第 358 行: Direct division without safe_divide wrapper
- 第 369 行: Direct division without safe_divide wrapper
- 第 541 行: Potential float equality comparison, consider using np.isclose
- 第 543 行: Potential float equality comparison, consider using np.isclose
- 第 545 行: Potential float equality comparison, consider using np.isclose
- 第 7 行: Potential unsafe division `PCA/ICA`
- 第 355 行: Potential unsafe division `price/earnings`
- 第 359 行: Potential unsafe division `price/book`

### alt_data_pipeline/health.py

- 第 51 行: Potential float equality comparison, consider using np.isclose
- 第 53 行: Potential float equality comparison, consider using np.isclose
- 第 53 行: Potential float equality comparison, consider using np.isclose
- 第 147 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/indicators/__init__.py

- 第 5 行: Potential unsafe division `DataFrame/Series`

### alt_data_pipeline/indicators/gs_quant.py

- 第 39 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 39 行: Direct division without safe_divide wrapper
- 第 49 行: Direct division without safe_divide wrapper
- 第 54 行: Direct division without safe_divide wrapper
- 第 64 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 64 行: Direct division without safe_divide wrapper
- 第 70 行: Direct division without safe_divide wrapper
- 第 73 行: Potential float equality comparison, consider using np.isclose
- 第 75 行: Direct division without safe_divide wrapper
- 第 75 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 81 行: Direct division without safe_divide wrapper
- 第 85 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 86 行: Potential float equality comparison, consider using np.isclose
- 第 88 行: Direct division without safe_divide wrapper
- 第 88 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 94 行: Potential float equality comparison, consider using np.isclose
- 第 96 行: Direct division without safe_divide wrapper
- 第 102 行: Potential float equality comparison, consider using np.isclose
- 第 104 行: Direct division without safe_divide wrapper
- 第 104 行: Direct division without safe_divide wrapper
- 第 110 行: Potential float equality comparison, consider using np.isclose
- 第 112 行: Direct division without safe_divide wrapper
- 第 125 行: Potential float equality comparison, consider using np.isclose
- 第 125 行: Direct division without safe_divide wrapper
- 第 150 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 174 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 174 行: Direct division without safe_divide wrapper
- 第 183 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 183 行: Direct division without safe_divide wrapper
- 第 197 行: Direct division without safe_divide wrapper
- 第 204 行: Direct division without safe_divide wrapper
- 第 256 行: Direct division without safe_divide wrapper
- 第 257 行: Direct division without safe_divide wrapper
- 第 266 行: Direct division without safe_divide wrapper
- 第 4 行: Potential unsafe division `Series/DataFrame`
- 第 5 行: Potential unsafe division `factor/generator`
- 第 5 行: Potential unsafe division `custom/gs_quant.py`
- 第 8 行: Potential unsafe division `Series/DataFrame`
- 第 39 行: Potential unsafe division `prices / prices.shift`
- 第 49 行: Potential unsafe division `prices / prices.iloc`
- 第 54 行: Potential unsafe division `prices / prices.shift`
- 第 64 行: Potential unsafe division `prices / prices.shift`
- 第 70 行: Potential unsafe division `risk_free_rate / annualization_factor`
- 第 81 行: Potential unsafe division `risk_free_rate / annualization_factor`
- 第 104 行: Potential unsafe division `risk_free_rate / 252`
- 第 125 行: Potential unsafe division `gain / loss`
- 第 174 行: Potential unsafe division `mu / sd`
- 第 183 行: Potential unsafe division `mu / dd`
- 第 257 行: Potential unsafe division `annualization_factor / n`
- 第 266 行: Potential unsafe division `cov / var`
- 第 86 行: Potential float equality check `dd == 0`
- 第 102 行: Potential float equality check `beta == 0`
- 第 110 行: Potential float equality check `dd == 0`
- 第 125 行: Potential float equality check `loss == 0`

### alt_data_pipeline/indicators/indicators.py

- 第 66 行: Direct division without safe_divide wrapper
- 第 153 行: Potential float equality comparison, consider using np.isclose
- 第 196 行: Direct division without safe_divide wrapper
- 第 197 行: Direct division without safe_divide wrapper
- 第 198 行: Potential float equality comparison, consider using np.isclose
- 第 198 行: Potential float equality comparison, consider using np.isclose
- 第 229 行: Potential float equality comparison, consider using np.isclose
- 第 229 行: Direct division without safe_divide wrapper
- 第 230 行: Direct division without safe_divide wrapper
- 第 231 行: Direct division without safe_divide wrapper
- 第 256 行: Direct division without safe_divide wrapper
- 第 278 行: Direct division without safe_divide wrapper
- 第 281 行: Direct division without safe_divide wrapper
- 第 327 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 366 行: Direct division without safe_divide wrapper
- 第 389 行: Direct division without safe_divide wrapper
- 第 395 行: Direct division without safe_divide wrapper
- 第 395 行: Direct division without safe_divide wrapper
- 第 481 行: Direct division without safe_divide wrapper
- 第 495 行: Direct division without safe_divide wrapper
- 第 539 行: Direct division without safe_divide wrapper
- 第 540 行: Direct division without safe_divide wrapper
- 第 541 行: Direct division without safe_divide wrapper
- 第 543 行: Direct division without safe_divide wrapper
- 第 544 行: Direct division without safe_divide wrapper
- 第 546 行: Direct division without safe_divide wrapper
- 第 5 行: Potential unsafe division `DataFrame/Series`
- 第 196 行: Potential unsafe division `gain / loss`
- 第 230 行: Potential unsafe division `1/m1`
- 第 231 行: Potential unsafe division `1/m2`
- 第 395 行: Potential unsafe division `positive_mf / negative_mf`
- 第 538 行: Potential unsafe division `1/window`
- 第 539 行: Potential unsafe division `1 / window`
- 第 540 行: Potential unsafe division `1 / window`
- 第 541 行: Potential unsafe division `1 / window`
- 第 543 行: Potential unsafe division `smoothed_plus_dm / smoothed_tr`
- 第 544 行: Potential unsafe division `smoothed_minus_dm / smoothed_tr`
- 第 229 行: Potential float equality check `denom == 0`

### alt_data_pipeline/indicators/qlib.py

- 第 81 行: Direct division without safe_divide wrapper
- 第 90 行: Direct division without safe_divide wrapper
- 第 97 行: Potential float equality comparison, consider using np.isclose
- 第 99 行: Direct division without safe_divide wrapper
- 第 100 行: Direct division without safe_divide wrapper
- 第 101 行: Direct division without safe_divide wrapper
- 第 107 行: Direct division without safe_divide wrapper
- 第 114 行: Direct division without safe_divide wrapper
- 第 119 行: Direct division without safe_divide wrapper
- 第 125 行: Direct division without safe_divide wrapper
- 第 128 行: Direct division without safe_divide wrapper
- 第 185 行: Potential float equality comparison, consider using np.isclose
- 第 258 行: Direct division without safe_divide wrapper
- 第 273 行: Potential float equality comparison, consider using np.isclose
- 第 317 行: Direct division without safe_divide wrapper
- 第 333 行: Potential float equality comparison, consider using np.isclose
- 第 2 行: Potential unsafe division `Alpha158/360`
- 第 4 行: Potential unsafe division `Alpha158/360`
- 第 5 行: Potential unsafe division `factor/generator`
- 第 70 行: Potential unsafe division `open/high`
- 第 70 行: Potential unsafe division `low/close`
- 第 119 行: Potential unsafe division `feat_root / sym.lower`
- 第 125 行: Potential unsafe division `sym_dir / f`

### alt_data_pipeline/indicators/talib_wrapper.py

- 第 51 行: Potential float equality comparison, consider using np.isclose
- 第 76 行: Potential unsafe division `DataFrame/Series`
- 第 51 行: Potential float equality check `result.ndim == 1`

### alt_data_pipeline/lake/duckdb_storage.py

- 第 49 行: Direct division without safe_divide wrapper
- 第 52 行: Direct division without safe_divide wrapper
- 第 235 行: Direct division without safe_divide wrapper
- 第 312 行: Direct division without safe_divide wrapper
- 第 364 行: Direct division without safe_divide wrapper
- 第 235 行: Potential unsafe division `self.schemas_path / f`
- 第 312 行: Potential unsafe division `self.schemas_path / f`

### alt_data_pipeline/lake/iceberg_storage.py

- 第 62 行: Direct division without safe_divide wrapper
- 第 77 行: Direct division without safe_divide wrapper
- 第 231 行: Direct division without safe_divide wrapper
- 第 323 行: Direct division without safe_divide wrapper
- 第 5 行: Potential unsafe division `add/rename`
- 第 40 行: Potential unsafe division `add/rename`
- 第 231 行: Potential unsafe division `self.schemas_path / f`
- 第 323 行: Potential unsafe division `self.schemas_path / f`

### alt_data_pipeline/lake/lifecycle.py

- 第 75 行: Direct division without safe_divide wrapper
- 第 196 行: Direct division without safe_divide wrapper
- 第 243 行: Direct division without safe_divide wrapper
- 第 178 行: Potential unsafe division `DuckDB/Iceberg`
- 第 178 行: Potential unsafe division `min/max`
- 第 196 行: Potential unsafe division `self.archive_path / f`

### alt_data_pipeline/lake/schema_registry.py

- 第 84 行: Direct division without safe_divide wrapper
- 第 118 行: Potential float equality comparison, consider using np.isclose
- 第 158 行: Potential float equality comparison, consider using np.isclose
- 第 228 行: Potential float equality comparison, consider using np.isclose
- 第 7 行: Potential unsafe division `Forward/backward`
- 第 61 行: Potential unsafe division `Forward/backward`
- 第 84 行: Potential unsafe division `self.registry_path / f`

### alt_data_pipeline/library/registry.py

- 第 128 行: Potential float equality comparison, consider using np.isclose
- 第 134 行: Potential float equality comparison, consider using np.isclose
- 第 211 行: Direct division without safe_divide wrapper
- 第 211 行: Potential unsafe division `self.storage_path / f`

### alt_data_pipeline/monitoring/mlflow_integration.py

- 第 381 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 484 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 31 行: Potential unsafe division `./mlruns`
- 第 64 行: Potential unsafe division `create/get`
- 第 524 行: Potential unsafe division `./mlruns`

### alt_data_pipeline/monitoring/system.py

- 第 103 行: Potential float equality comparison, consider using np.isclose
- 第 106 行: Direct division without safe_divide wrapper
- 第 184 行: Potential float equality comparison, consider using np.isclose
- 第 187 行: Direct division without safe_divide wrapper
- 第 387 行: Potential float equality comparison, consider using np.isclose
- 第 388 行: Potential float equality comparison, consider using np.isclose
- 第 389 行: Potential float equality comparison, consider using np.isclose
- 第 414 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 415 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 187 行: Potential unsafe division `recent_turnover / baseline_turnover`

### alt_data_pipeline/pit/dataset_builder.py

- 第 375 行: Potential float equality comparison, consider using np.isclose
- 第 5 行: Potential unsafe division `known/available`
- 第 53 行: Potential unsafe division `known/available`
- 第 385 行: Potential unsafe division `America/New_York`

### alt_data_pipeline/risk/drawdown.py

- 第 22 行: Direct division without safe_divide wrapper
- 第 39 行: Potential float equality comparison, consider using np.isclose
- 第 87 行: Potential float equality comparison, consider using np.isclose
- 第 101 行: Potential float equality comparison, consider using np.isclose
- 第 39 行: Potential float equality check `max_dd == 0`

### alt_data_pipeline/risk/position.py

- 第 35 行: Direct division without safe_divide wrapper
- 第 67 行: Direct division without safe_divide wrapper
- 第 71 行: Direct division without safe_divide wrapper
- 第 94 行: Direct division without safe_divide wrapper
- 第 121 行: Potential float equality comparison, consider using np.isclose
- 第 124 行: Direct division without safe_divide wrapper
- 第 173 行: Direct division without safe_divide wrapper
- 第 67 行: Potential unsafe division `1/v`
- 第 71 行: Potential unsafe division `v / total_inv_vol`
- 第 94 行: Potential unsafe division `1.0 / len`
- 第 124 行: Potential unsafe division `target_volatility / current_vol`
- 第 173 行: Potential unsafe division `max_loss / risk_per_share`
- 第 121 行: Potential float equality check `current_vol == 0`

### alt_data_pipeline/risk/volatility.py

- 第 37 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 43 行: Direct division without safe_divide wrapper
- 第 122 行: Potential float equality comparison, consider using np.isclose
- 第 125 行: Direct division without safe_divide wrapper
- 第 43 行: Potential unsafe division `atr_value / prices.iloc`
- 第 125 行: Potential unsafe division `target_volatility / current_vol`
- 第 122 行: Potential float equality check `current_vol == 0`

### alt_data_pipeline/risk_control/fdr_control.py

- 第 109 行: Potential float equality comparison, consider using np.isclose
- 第 111 行: Potential float equality comparison, consider using np.isclose
- 第 113 行: Potential float equality comparison, consider using np.isclose
- 第 115 行: Potential float equality comparison, consider using np.isclose
- 第 227 行: Direct division without safe_divide wrapper
- 第 244 行: Direct division without safe_divide wrapper
- 第 266 行: Direct division without safe_divide wrapper
- 第 275 行: Direct division without safe_divide wrapper
- 第 279 行: Direct division without safe_divide wrapper
- 第 318 行: Potential float equality comparison, consider using np.isclose
- 第 318 行: Direct division without safe_divide wrapper
- 第 324 行: Direct division without safe_divide wrapper
- 第 324 行: Direct division without safe_divide wrapper
- 第 324 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 339 行: Potential float equality comparison, consider using np.isclose
- 第 266 行: Potential unsafe division `bias_indicators / len`
- 第 275 行: Potential unsafe division `boundary_sig / len`

### alt_data_pipeline/risk_control/neutralization_pipeline.py

- 第 130 行: Potential float equality comparison, consider using np.isclose
- 第 132 行: Potential float equality comparison, consider using np.isclose
- 第 354 行: Direct division without safe_divide wrapper
- 第 369 行: Direct division without safe_divide wrapper
- 第 350 行: Potential unsafe division `B/M`
- 第 354 行: Potential unsafe division `1.0 / market_caps`
- 第 362 行: Potential unsafe division `ROE/ROA`

### alt_data_pipeline/risk_control/overfitting_detection.py

- 第 174 行: Potential float equality comparison, consider using np.isclose
- 第 174 行: Direct division without safe_divide wrapper
- 第 175 行: Potential float equality comparison, consider using np.isclose
- 第 175 行: Direct division without safe_divide wrapper
- 第 182 行: Direct division without safe_divide wrapper
- 第 182 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 182 行: Direct division without safe_divide wrapper
- 第 182 行: Direct division without safe_divide wrapper
- 第 256 行: Direct division without safe_divide wrapper
- 第 273 行: Direct division without safe_divide wrapper
- 第 309 行: Potential float equality comparison, consider using np.isclose
- 第 310 行: Direct division without safe_divide wrapper
- 第 334 行: Potential float equality comparison, consider using np.isclose
- 第 346 行: Potential float equality comparison, consider using np.isclose
- 第 347 行: Direct division without safe_divide wrapper
- 第 427 行: Potential float equality comparison, consider using np.isclose
- 第 36 行: Potential unsafe division `OOS/IS`
- 第 174 行: Potential unsafe division `oos_ic / is_ic`
- 第 182 行: Potential unsafe division `combined_var / len`
- 第 182 行: Potential unsafe division `combined_var / len`
- 第 310 行: Potential unsafe division `test_ic / train_ic`
- 第 347 行: Potential unsafe division `oos_ic / is_ic`

### alt_data_pipeline/risk_control/quality_gate.py

- 第 191 行: Potential float equality comparison, consider using np.isclose
- 第 196 行: Direct division without safe_divide wrapper
- 第 325 行: Potential float equality comparison, consider using np.isclose
- 第 330 行: Potential float equality comparison, consider using np.isclose
- 第 339 行: Direct division without safe_divide wrapper
- 第 355 行: Direct division without safe_divide wrapper
- 第 370 行: Direct division without safe_divide wrapper
- 第 397 行: Direct division without safe_divide wrapper
- 第 495 行: Potential float equality comparison, consider using np.isclose
- 第 4 行: Potential unsafe division `Rank/Pearson`
- 第 76 行: Potential unsafe division `PASSED/FAILED`
- 第 196 行: Potential unsafe division `ic_mean / ic_std`
- 第 339 行: Potential unsafe division `dollar_capacity / 10`
- 第 370 行: Potential unsafe division `avg_change / avg_value`
- 第 397 行: Potential unsafe division `capacity_result.adv_based_capacity / 1000000`

### alt_data_pipeline/risk_control/style_factors.py

- 第 152 行: Use of np.log, check for invalid inputs (negative, zero)

### alt_data_pipeline/risk_control/tests/test_suite.py

- 第 192 行: Direct division without safe_divide wrapper
- 第 273 行: Direct division without safe_divide wrapper
- 第 274 行: Direct division without safe_divide wrapper
- 第 277 行: Direct division without safe_divide wrapper
- 第 321 行: Direct division without safe_divide wrapper
- 第 346 行: Direct division without safe_divide wrapper
- 第 354 行: Direct division without safe_divide wrapper
- 第 273 行: Potential unsafe division `adv_data / factor_volatility`
- 第 277 行: Potential unsafe division `adv_data / adv_data.mean`

### alt_data_pipeline/signals/breakthrough.py

- 第 62 行: Potential float equality comparison, consider using np.isclose
- 第 65 行: Direct division without safe_divide wrapper
- 第 73 行: Direct division without safe_divide wrapper
- 第 84 行: Direct division without safe_divide wrapper
- 第 89 行: Direct division without safe_divide wrapper
- 第 89 行: Direct division without safe_divide wrapper
- 第 210 行: Potential float equality comparison, consider using np.isclose
- 第 223 行: Potential float equality comparison, consider using np.isclose
- 第 278 行: Direct division without safe_divide wrapper
- 第 293 行: Direct division without safe_divide wrapper
- 第 84 行: Potential unsafe division `1 / self.multiplier`
- 第 89 行: Potential unsafe division `1 / self.multiplier`

### alt_data_pipeline/signals/cross.py

- 第 126 行: Potential float equality comparison, consider using np.isclose
- 第 126 行: Direct division without safe_divide wrapper
- 第 215 行: Potential float equality comparison, consider using np.isclose
- 第 390 行: Direct division without safe_divide wrapper
- 第 401 行: Direct division without safe_divide wrapper

### alt_data_pipeline/signals/divergence.py

- 第 30 行: Potential float equality comparison, consider using np.isclose
- 第 31 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/signals/extreme.py

- 第 67 行: Direct division without safe_divide wrapper
- 第 77 行: Direct division without safe_divide wrapper
- 第 277 行: Direct division without safe_divide wrapper
- 第 293 行: Direct division without safe_divide wrapper
- 第 353 行: Direct division without safe_divide wrapper
- 第 365 行: Direct division without safe_divide wrapper
- 第 353 行: Potential unsafe division `cci_val / 200`

### alt_data_pipeline/signals/patterns.py

- 第 42 行: Potential float equality comparison, consider using np.isclose
- 第 99 行: Potential float equality comparison, consider using np.isclose
- 第 159 行: Direct division without safe_divide wrapper
- 第 164 行: Direct division without safe_divide wrapper
- 第 206 行: Direct division without safe_divide wrapper
- 第 211 行: Direct division without safe_divide wrapper
- 第 252 行: Direct division without safe_divide wrapper
- 第 261 行: Direct division without safe_divide wrapper
- 第 266 行: Direct division without safe_divide wrapper
- 第 270 行: Direct division without safe_divide wrapper
- 第 309 行: Direct division without safe_divide wrapper
- 第 318 行: Direct division without safe_divide wrapper
- 第 323 行: Direct division without safe_divide wrapper
- 第 327 行: Direct division without safe_divide wrapper
- 第 367 行: Direct division without safe_divide wrapper
- 第 380 行: Direct division without safe_divide wrapper
- 第 164 行: Potential unsafe division `gap_pct / 0.02`
- 第 211 行: Potential unsafe division `gap_pct / 0.02`
- 第 252 行: Potential unsafe division `body / amplitude`
- 第 309 行: Potential unsafe division `body / amplitude`
- 第 367 行: Potential unsafe division `body / amplitude`
- 第 380 行: Potential unsafe division `body / max`

### alt_data_pipeline/signals/regime.py

- 第 52 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 53 行: Use of np.sqrt, check for invalid inputs (negative, zero)
- 第 55 行: Direct division without safe_divide wrapper
- 第 71 行: Direct division without safe_divide wrapper
- 第 83 行: Direct division without safe_divide wrapper
- 第 90 行: Direct division without safe_divide wrapper
- 第 90 行: Direct division without safe_divide wrapper
- 第 91 行: Direct division without safe_divide wrapper
- 第 165 行: Direct division without safe_divide wrapper
- 第 185 行: Direct division without safe_divide wrapper
- 第 55 行: Potential unsafe division `short_vol / long_vol.replace`
- 第 83 行: Potential unsafe division `1 / self.threshold`
- 第 90 行: Potential unsafe division `1 / self.threshold`
- 第 91 行: Potential unsafe division `1 / self.threshold`

### alt_data_pipeline/signals/rsrs.py

- 第 81 行: Direct division without safe_divide wrapper
- 第 99 行: Direct division without safe_divide wrapper
- 第 114 行: Direct division without safe_divide wrapper
- 第 203 行: Direct division without safe_divide wrapper
- 第 218 行: Direct division without safe_divide wrapper
- 第 226 行: Direct division without safe_divide wrapper
- 第 99 行: Potential unsafe division `z / 2`
- 第 218 行: Potential unsafe division `z / 2`

### alt_data_pipeline/signals/sentiment.py

- 第 266 行: Direct division without safe_divide wrapper
- 第 319 行: Potential float equality comparison, consider using np.isclose
- 第 574 行: Potential float equality comparison, consider using np.isclose
- 第 226 行: Potential unsafe division `1/PE`
- 第 304 行: Potential unsafe division `1/PE`

### alt_data_pipeline/utils/data.py

- 第 61 行: Potential float equality comparison, consider using np.isclose

### alt_data_pipeline/utils/dataframe.py

- 第 39 行: Potential float equality comparison, consider using np.isclose
- 第 41 行: Potential float equality comparison, consider using np.isclose
- 第 42 行: Use of np.log, check for invalid inputs (negative, zero)
- 第 42 行: Direct division without safe_divide wrapper
- 第 53 行: Potential float equality comparison, consider using np.isclose
- 第 55 行: Potential float equality comparison, consider using np.isclose
- 第 57 行: Potential float equality comparison, consider using np.isclose
- 第 67 行: Potential float equality comparison, consider using np.isclose
- 第 74 行: Potential float equality comparison, consider using np.isclose
- 第 75 行: Direct division without safe_divide wrapper
- 第 42 行: Potential unsafe division `prices / prices.shift`

### alt_data_pipeline/utils/generate_industry_config.py

- 第 136 行: Potential float equality comparison, consider using np.isclose
- 第 162 行: Potential float equality comparison, consider using np.isclose
- 第 11 行: Potential unsafe division `factors/constants.py`
- 第 11 行: Potential unsafe division `core/config.py`
- 第 73 行: Potential unsafe division `FACTOR_LIBRARY / FACTOR_CATALOG`

### alt_data_pipeline/utils/logging.py

- 第 40 行: Direct division without safe_divide wrapper
- 第 40 行: Potential unsafe division `config.paths.log_dir / f`

## 最佳实践建议

1. **使用 safe_divide 代替直接除法**
2. **使用 np.isclose 比较浮点数是否相等**
3. **使用 np.errstate 上下文管理数值警告**
4. **验证对数/指数/平方根的输入范围**
5. **检查计算结果的有限性 (np.isfinite)**
6. **在滚动窗口计算中设置合理的 min_periods**
        