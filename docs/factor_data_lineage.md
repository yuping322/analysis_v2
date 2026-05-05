# 因子数据血缘图 (Factor Data Lineage)

本文档描述了 analysis_v2 系统中所有因子与其底层数据源之间的完整映射关系。

## 1. 顶层架构图

### 1.1 系统分层架构

```mermaid
graph TB
    subgraph 上游数据提供商
        TX[腾讯 API]
        EM[东方财富]
        SINA[新浪财经]
        THS[同花顺]
        JC[巨潮资讯]
    end

    subgraph 数据源适配层
        AK[AKShareDataSource<br/>akshare_adapter.py]
        Mock[MockDataSource<br/>mock_adapter.py]
        JK2BT[jk2bt_data_adapter.py]
    end

    subgraph 抽象接口层
        ADS[AbstractDataSource<br/>abstract_data_source.py<br/>26个抽象方法]
    end

    subgraph 数据加载层
        DL[DataLoader<br/>daily_job/data_loader.py]
    end

    subgraph 因子计算层
        FR[FactorRegistry<br/>factors/base.py<br/>注册表类]
        FB[FactorBase<br/>因子基类]
        Factors[各类因子实现<br/>factors/*.py]
    end

    subgraph 用户接口层
        API[因子API / 策略引擎]
    end

    TX --> AK
    EM --> AK
    SINA --> AK
    THS --> AK
    JC --> AK

    AK --> ADS
    Mock --> ADS
    JK2BT --> ADS

    ADS --> DL
    ADS --> FB
    ADS --> Factors

    DL --> FR
    FR --> FB
    FB --> Factors
    Factors --> API
```

### 1.2 因子类继承体系

```mermaid
graph TB
    subgraph 因子继承体系
        ABC[ABC<br/>抽象基类]
        FetchMixin[FetchMixin<br/>数据获取Mixin<br/>独立类，不继承ABC]
        FactorBase[FactorBase<br/>因子基类]
        ExpressionFactor[ExpressionFactor<br/>表达式因子]
        Factors[具体因子实现<br/>factors/*.py]
    end

    ABC --> FactorBase
    FactorBase --> FetchMixin
    FactorBase --> ExpressionFactor
    FactorBase --> Factors
```

**继承关系说明：**
- `ABC`: Python 内置抽象基类
- `FetchMixin`: 数据获取能力复用，提供 `fetch_ohlcv()`, `fetch_valuation()` 等方法。**独立类，不继承 ABC**
- `FactorBase`: 继承自 `ABC` 和 `FetchMixin`，定义 `compute()` 抽象方法
- `FactorRegistry`: **独立的注册表类**，不继承 `FactorBase`，通过装饰器模式注册因子
- `ExpressionFactor`: 支持表达式语言的因子基类

## 2. 抽象数据源接口分类

```mermaid
graph LR
    subgraph AbstractDataSource 接口
        A1[get_stock_daily]
        A2[get_stock_daily_batch]
        A3[get_stock_minute]
        A4[get_call_auction]

        B1[get_valuation]
        B2[get_valuation_batch]
        B3[get_index_valuation]

        C1[get_financial<br/>table=income/balance/cashflow]
        C2[get_finance_indicators]
        C3[get_dividend]

        D1[get_index_daily]
        D2[get_index_components]
        D3[get_industry_daily]
        D4[get_industry_list]
        D5[get_industry_classification]

        E1[get_bond_yield]
        E2[get_market_spot]
        E3[get_money_flow]
        E4[get_north_money_holdings]
        E5[get_north_money]
        E6[get_analyst_forecast]
        E7[get_shareholder_data]
        E8[get_macro_indicator]

        F1[get_trading_calendar]
        F2[get_stock_info]
        F3[get_margin_trading]
    end
```

## 3. 因子到数据源的映射关系

### 3.1 技术因子 (technical) → get_stock_daily

```mermaid
graph LR
    subgraph 技术因子
        T1[ma_5, ma_10, ma_20<br/>mac_60, mac_120]
        T2[ema_12, ema_26]
        T3[macd<br/>macd_dif/dea/hist]
        T4[rsi_6, rsi_14]
        T5[kdj<br/>kdj_k/d/j]
        T6[boll<br/>boll_upper/mid/lower]
        T7[atr_6, atr_14]
        T8[aroon_down<br/>仅用low字段]
        T9[roc_6, roc_10, roc_12<br/>roc_20, roc_60, roc_120]
        T10[boll_up, boll_down<br/>boll_width]
        T11[vol_ratio]
        T12[vwap]
        T13[amount_ratio]
        T14[bias_5, bias_6, bias_10<br/>bias_12, bias_20, bias_24<br/>bias_60]
        T15[emac_10, emac_12, emac_20<br/>emac_26, emac_60, emac_120]
        T16[momentum_10]
        T17[macdc]
    end

    T1 --> OHLCV[get_stock_daily<br/>close]
    T2 --> OHLCV
    T3 --> OHLCV
    T4 --> OHLCV
    T5 --> OHLCV2[get_stock_daily<br/>high/low/close]
    T6 --> OHLCV
    T7 --> OHLCV2
    T8 --> LOW[get_stock_daily<br/>low]
    T9 --> OHLCV
    T10 --> OHLCV
    T11 --> VOL[get_stock_daily<br/>volume]
    T12 --> OHLCV4[get_stock_daily<br/>close/volume]
    T13 --> TURN[get_stock_daily<br/>turnover_rate]
    T14 --> OHLCV
    T15 --> OHLCV
    T16 --> OHLCV
    T17 --> OHLCV
```

**注**: `aroon_up_25` 和 `aroon_down_25` 属于动量因子，见 Section 3.7

### 3.2 成交量因子 (volume) → get_stock_daily

```mermaid
graph LR
    subgraph 成交量因子
        V1[vol_5, vol_10, vol_20<br/>vol_60, vol_120, vol_240]
        V2[davol_5, davol_10, davol_20]
        V3[vstd_10, vstd_20]
        V4[vroc_6, vroc_12]
        V5[vema_5, vema_10<br/>vema_12, vema_26]
        V6[vosc]
        V7[tvma_6, tvma_20]
        V8[tvstd_6, tvstd_20]
        V9[money_flow_20]
    end

    V1 --> VOL[get_stock_daily<br/>volume]
    V2 --> VOL
    V3 --> VOL
    V4 --> VOL
    V5 --> VOL
    V6 --> VOL
    V7 --> AMOUNT[get_stock_daily<br/>amount 或<br/>volume*close]
    V8 --> AMOUNT
    V9 --> AMOUNT
```

### 3.3 估值因子 (valuation) → get_valuation + get_stock_daily

```mermaid
graph LR
    subgraph 估值因子
        VAL1[market_cap<br/>circulating_market_cap]
        VAL2[pe_ratio, pb_ratio<br/>ps_ratio, pcf_ratio]
        VAL3[turnover_ratio]
        VAL4[capitalization<br/>circulating_cap]
        VAL5[natural_log_of_market_cap<br/>cube_of_size]
    end

    VAL1 --> VAL[get_valuation<br/>market_cap/circulating_market_cap]
    VAL2 --> VAL2A[get_valuation<br/>pe_ratio/pb_ratio/ps_ratio/pcf_ratio]
    VAL3 --> OHLCV[get_stock_daily<br/>turnover_rate]
    VAL4 --> BOTH[get_valuation +<br/>get_stock_daily<br/>close]
    VAL5 --> VAL
```

### 3.4 财务因子 (financial) → get_financial + get_finance_indicators + get_valuation

```mermaid
graph LR
    subgraph 财务因子
        F1[roa, roe, roic<br/>roe_pct, roa_pct]
        F2[gross_profit_margin<br/>net_profit_margin]
        F3[eps, eps_ttm]
        F4[np_parent_company_owners_ttm<br/>operating_profit_ttm<br/>net_operate_cash_flow_ttm]
        F5[total_asset_growth_rate<br/>net_operate_cashflow_growth_rate<br/>total_profit_growth_rate]
        F6[PEG]
        F7[cashflow_per_share_ttm<br/>operating_revenue_per_share_ttm]
        F8[account_receivable_turnover<br/>inventory_turnover_days<br/>total_asset_turnover]
        F9[interest_free_current_liability<br/>financial_liability]
        F10[EBIT, EBITDA]
        F11[financial_assets]
    end

    F1 --> FI[get_finance_indicators<br/>roe/roa/...]
    F1 --> FIN[get_financial<br/>income/balance]
    F2 --> FI2[get_finance_indicators<br/>gross_profit_margin<br/>net_profit_margin]
    F2 --> FIN2[get_financial<br/>income]
    F3 --> FI3[get_finance_indicators<br/>eps]
    F3 --> FIN3[get_financial<br/>income]
    F4 --> FIN4[get_financial<br/>income/cashflow<br/>quarterly + TTM]
    F5 --> FIN5[get_financial<br/>income/cashflow<br/>quarterly + YoY]
    F6 --> VAL6[get_valuation<br/>pe_ratio] & FIN6[get_financial<br/>income]
    F7 --> FIN7[get_financial<br/>cashflow/income/balance]
    F8 --> FIN8[get_financial<br/>income + balance]
    F9 --> FIN9[get_financial<br/>balance]
    F10 --> FIN10[get_financial<br/>income]
    F11 --> FIN11[get_financial<br/>balance]
```

### 3.5 成长因子 (growth) → get_financial(income)

```mermaid
graph LR
    subgraph 成长因子
        G1[np_parent_growth<br/>earnings_growth]
        G2[revenue_growth<br/>operating_revenue_growth]
    end

    G1 --> INC[get_financial<br/>table=income<br/>period=quarterly<br/>net_profit_parent]
    G2 --> INC2[get_financial<br/>table=income<br/>period=quarterly<br/>operating_revenue]
```

### 3.6 Barra 风格因子 (barra) → 多数据源组合

```mermaid
graph LR
    subgraph Barra因子
        B1[beta]
        B2[momentum]
        B3[residual_volatility]
        B4[liquidity_barra]
        B5[earnings_yield]
        B6[book_to_price]
        B7[size, non_linear_size]
        B8[profitability]
        B9[growth]
        B10[leverage]
    end

    B1 --> STOCK[get_stock_daily<br/>close] & INDEX[get_index_daily<br/>000300.XSHG close]
    B2 --> STOCK
    B3 --> STOCK2[get_stock_daily<br/>close/high/low] & INDEX
    B4 --> STOCK3[get_stock_daily<br/>turnover_rate]
    B5 --> VAL[get_valuation<br/>market_cap] & FIN[get_financial<br/>income net_profit]
    B6 --> VAL & FIN2[get_financial<br/>balance total_equity]
    B7 --> VAL3[get_valuation<br/>market_cap]
    B8 --> FIN3[get_financial<br/>balance total_equity] & FIN4[get_financial<br/>income operating_profit]
    B9 --> FIN5[get_financial<br/>income operating_revenue]
    B10 --> FIN6[get_financial<br/>balance total_liabilities/total_assets]
```

### 3.7 动量因子 (momentum) → get_stock_daily

```mermaid
graph LR
    subgraph 动量因子
        M1[aroon_up_25<br/>aroon_down_25]
        M2[mass]
        M3[rank_1m]
        M4[cci_10, cci_15, cci_20, cci_88]
        M5[cr_20]
        M6[bbic]
        M7[bear_power<br/>bull_power]
        M8[fifty_two_week_close_rank<br/>price_1m, price_3m, price_1y]
        M9[plrc_6, plrc_12, plrc_24]
        M10[single_day_vpt<br/>single_day_vpt_6<br/>single_day_vpt_12<br/>volume_1m]
        M11[trix_5, trix_10]
    end

    M1 --> OHLCV[get_stock_daily<br/>high/low]
    M2 --> OHLCV2[get_stock_daily<br/>high/low]
    M3 --> CLOSE[get_stock_daily<br/>close]
    M4 --> OHLCV
    M5 --> OHLCV
    M6 --> CLOSE
    M7 --> OHLCV
    M8 --> CLOSE
    M9 --> CLOSE
    M10 --> CLOSE
    M11 --> CLOSE
```

### 3.8 情绪因子 (sentiment) → get_stock_daily

```mermaid
graph LR
    subgraph 情绪因子
        S1[ar, br, arbr]
        S2[average_turnover_20d<br/>average_turnover_60d<br/>average_turnover_120d]
    end

    S1 --> OHLCV[get_stock_daily<br/>open/high/low/close]
    S2 --> TURN[get_stock_daily<br/>turnover_rate]
```

### 3.9 资金流因子 (money_flow) → get_stock_daily

```mermaid
graph LR
    subgraph 资金流因子
        MF1[cmf_20]
        MF2[force_index<br/>force_index_ma]
        MF3[vwma_20<br/>price_vwma_ratio]
        MF4[obv_slope]
    end

    MF1 --> OHLCV[get_stock_daily<br/>close/high/low/volume]
    MF2 --> OHLCV2[get_stock_daily<br/>close/volume]
    MF3 --> OHLCV3[get_stock_daily<br/>close/volume]
    MF4 --> OHLCV4[get_stock_daily<br/>close/volume]
```

### 3.10 北向资金因子 (northbound) → get_north_money_holdings

```mermaid
graph LR
    subgraph 北向资金因子
        N1[north_net_inflow<br/>north_momentum<br/>north_stock_flow]
        N2[north_flow_ratio]
    end

    N1 --> NORTH[get_north_money_holdings<br/>hold_shares/hold_amount]
    N2 --> NORTH2[get_north_money_holdings<br/>hold_shares/hold_amount] & STOCK[get_stock_daily<br/>close]
```

### 3.11 宏观因子 (macro) → get_stock_daily + get_macro_indicator

```mermaid
graph LR
    subgraph 宏观因子
        MAC1[shibor_beta]
    end

    MAC1 --> STOCK[get_stock_daily<br/>close] & MACRO[get_macro_indicator<br/>shibor]
```

### 3.12 日内因子 (intraday) → get_stock_minute

```mermaid
graph LR
    subgraph 日内因子
        I1[amihud_illiquidity<br/>realized_volatility<br/>intraday_skewness]
        I2[realized_variance<br/>bipower_variation<br/>jump_indicator<br/>jump_ratio]
        I3[quantile_volatility<br/>intermittency]
        I4[vwap_deviation<br/>price_impact<br/>intraday_turnover]
        I5[volume_skewness<br/>volume_kurtosis]
        I6[return_autocorr<br/>abs_return_autocorr<br/>volatility_clustering<br/>half_life]
        I7[intraday_high_low_ratio<br/>open_to_high_low]
        I8[opening_return<br/>closing_return<br/>midday_return<br/>intraday_reversal]
        I9[intraday_kurtosis<br/>return_range_ratio<br/>up_down_ratio<br/>tail_ratio]
    end

    I1 --> MIN[get_stock_minute<br/>open/high/low/close/volume<br/>freq=1min/5min/...]
    I2 --> MIN
    I3 --> MIN
    I4 --> MIN
    I5 --> MIN
    I6 --> MIN
    I7 --> MIN
    I8 --> MIN
    I9 --> MIN
```

**注**: 另有 `intraday_volatility` (别名) 对应 `realized_volatility`

### 3.13 分析师因子 (analyst) → get_analyst_forecast

```mermaid
graph LR
    subgraph 分析师因子
        A1[analyst_eps_growth<br/>analyst_consensus_strength]
    end

    A1 --> AF[get_analyst_forecast<br/>eps_mean/num_analysts<br/>...]
```

### 3.14 Qlib Alpha 因子 → get_stock_daily

```mermaid
graph LR
    subgraph Alpha101 (101个因子)
        A101_1[alpha101_001 ~ alpha101_030<br/>主要使用close]
        A101_2[alpha101_031 ~ alpha101_060<br/>混合价格+成交量]
        A101_3[alpha101_061 ~ alpha101_101<br/>大量使用open/close/volume组合]
    end

    subgraph Alpha191 (191个因子)
        A191_1[alpha191_001 ~ alpha191_070<br/>完整实现：close, high, low, volume, vwap]
        A191_2[alpha191_071 ~ alpha191_191<br/>占位符实现，仅用close]
    end

    A101_1 --> OHLCV[get_stock_daily<br/>close/open/high/low/volume]
    A101_2 --> OHLCV
    A101_3 --> OHLCV
    A191_1 --> OHLCV2[get_stock_daily<br/>含amount(vwap计算)]
    A191_2 --> CLOSE[get_stock_daily<br/>close]
```

**Alpha101 因子数据源依赖统计：**
| 依赖字段 | 使用因子数 |
|---------|-----------|
| close | ~100% |
| open | ~40% |
| volume | ~35% |
| high | ~10% |
| low | ~5% |

**Alpha191 新增字段：**
- `amount`: 用于 VWAP 计算（alpha191_007, 008, 011, 012, 015, 035, 038, 040, 043, 044, 054, 058, 061, 070）

## 4. 上游数据源映射

```mermaid
graph LR
    subgraph AKShareDataSource 内部映射
        A1[get_stock_daily] --> SINA1[新浪 API<br/>stock_zh_a_daily<br/>腾讯 API (备用)]
        A2[get_stock_minute] --> TX2[腾讯 API<br/>stock_zh_a_minute]
        A3[get_index_daily] --> SINA3[新浪 API<br/>stock_zh_index_daily]

        B1[get_valuation] --> EM1[东方财富<br/>stock_value_em]
        B2[get_valuation_batch] --> EM1
        B3[get_market_spot] --> SINA4[新浪财经<br/>stock_zh_a_spot]
        B4[get_north_money] --> EM3[东方财富<br/>stock_hsgt_hist_em]
        B5[get_north_money_holdings] --> EM4[东方财富<br/>stock_hsgt_individual_em]
        B6[get_money_flow] --> EM5[东方财富<br/>stock_individual_fund_flow]

        C1[get_financial] --> SINA5[新浪财经<br/>stock_financial_report_sina]
        C2[get_finance_indicators] --> SINA6[新浪财经<br/>stock_financial_analysis_indicator]

        D1[get_industry_list] --> THS1[同花顺<br/>stock_board_industry_name_ths]
        D2[get_industry_daily] --> THS2[同花顺<br/>stock_board_industry_index_ths]
        D3[get_industry_classification] --> JC1[巨潮资讯<br/>stock_profile_cninfo]

        E1[get_stock_info] --> JC2[巨潮资讯<br/>stock_profile_cninfo]
        E2[get_trading_calendar] --> AK1[AKShare 内置<br/>tool_trade_date_hist_sina]
        E3[get_bond_yield] --> AK2[AKShare 内置<br/>bond_zh_us_rate]
        E4[get_macro_indicator] --> AK3[AKShare 内置<br/>macro_china_shibor_all]
    end
```

## 5. 完整数据血缘总览

```mermaid
graph TB
    subgraph 外部数据源
        TX_API[腾讯 API]
        EM_API[东方财富 API]
        SINA_API[新浪财经 API]
        THS_API[同花顺 API]
        JC_API[巨潮资讯 API]
    end

    subgraph AKShare 适配层
        AK_DS[AKShareDataSource]
    end

    subgraph 抽象接口
        DS[AbstractDataSource<br/>26个抽象方法]
    end

    subgraph 因子类别
        TEC[技术因子<br/>44个]
        VOL[成交量因子<br/>~20个]
        VAL[估值因子<br/>~10个]
        FIN[财务因子<br/>~85个]
        GRO[成长因子<br/>3个]
        BAR[Barra因子<br/>11个]
        MOM[动量因子<br/>25个]
        SEN[情绪因子<br/>16个]
        MF[资金流因子<br/>~6个]
        NOR[北向因子<br/>~4个]
        MAC[宏观因子<br/>1个]
        INT[日内因子<br/>28个]
        ANA[分析师因子<br/>2个]
        QLIB[Qlib Alpha<br/>292个]
        SQ[风格质量<br/>75个]
        OTHER[其他因子<br/>~40个]
    end

    TX_API --> AK_DS
    EM_API --> AK_DS
    SINA_API --> AK_DS
    THS_API --> AK_DS
    JC_API --> AK_DS

    AK_DS --> DS

    DS --> |get_stock_daily| TEC
    DS --> |get_stock_daily| VOL
    DS --> |get_valuation| VAL
    DS --> |get_stock_daily + get_valuation| VAL2[部分估值因子]
    DS --> |get_financial<br/>get_finance_indicators<br/>get_valuation| FIN
    DS --> |get_financial| GRO
    DS --> |get_stock_daily<br/>get_index_daily<br/>get_valuation<br/>get_financial| BAR
    DS --> |get_stock_daily| MOM
    DS --> |get_stock_daily| SEN
    DS --> |get_stock_daily| MF
    DS --> |get_north_money_holdings| NOR
    DS --> |get_stock_daily<br/>get_macro_indicator| MAC
    DS --> |get_stock_minute| INT
    DS --> |get_analyst_forecast| ANA
    DS --> |get_stock_daily| QLIB
    DS --> |get_stock_daily| SQ
    DS --> |get_stock_daily| OTHER
```

## 6. 每日批量计算数据流

```mermaid
sequenceDiagram
    participant User as 用户/策略
    participant FC as FactorComputer
    participant DL as DataLoader
    participant DS as DataSource
    participant AK as AKShare
    participant API as 外部API

    User->>FC: 请求计算因子
    FC->>DL: 初始化数据加载
    DL->>DS: get_stock_daily_batch
    DS->>AK: stock_zh_a_hist_tx
    AK->>API: 腾讯API
    API-->>AK: 日线数据
    AK-->>DS: DataFrame
    DS-->>DL: 缓存日线数据

    DL->>DS: get_valuation
    DS->>AK: stock_value_em
    AK->>API: 东方财富API
    API-->>AK: 估值数据
    AK-->>DS: DataFrame
    DS-->>DL: 缓存估值数据

    loop 遍历 symbols 和 tables
        DL->>DS: get_financial(symbol, table, period)
        DS->>AK: stock_financial_report_sina
        AK->>API: 新浪财经API
        API-->>AK: 财务报表
        AK-->>DS: DataFrame
        DS-->>DL: 缓存财务数据
    end

    DL-->>FC: 所有数据加载完成

    FC->>FC: 替换DataSourceContext为DL

    loop 遍历所有因子
        FC->>Factors: compute(symbol)
        Factors->>DL: 读取缓存数据
        DL-->>Factors: 返回DataFrame
        Factors->>Factors: 计算因子值
        Factors-->>FC: 返回Series
    end

    FC->>FC: 恢复原始DataSourceContext
    FC-->>User: 返回因子结果
```

## 7. 数据源方法详细说明

| 方法名 | 参数 | 数据类别 | 返回列 | 上游API | 因子使用示例 |
|--------|------|---------|--------|---------|-------------|
| `get_stock_daily` | symbol, end_date, count?, adjust? | 股票日线 | open, high, low, close, volume, amount, turnover_rate | 新浪 stock_zh_a_daily (主)，腾讯 stock_zh_a_hist_tx (备) | ma_5, rsi_14, vol_5, beta |
| `get_stock_daily_batch` | symbols, end_date, count?, adjust? | 批量股票日线 | 同 get_stock_daily | 同 get_stock_daily | 批量计算 |
| `get_stock_minute` | symbol, end_date, freq? | 股票分钟线 | open, high, low, close, volume, amount | 腾讯 stock_zh_a_minute | realized_volatility |
| `get_call_auction` | symbol, end_date | 集合竞价 | open, high, low, close, volume | 新浪 stock_zh_a_hist_tx | 开盘策略 |
| `get_valuation` | symbol, end_date? | 估值数据 | pe_ratio, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap | 东方财富 stock_value_em | pe_ratio, market_cap, size |
| `get_valuation_batch` | symbols, end_date? | 批量估值数据 | 同 get_valuation | 同 get_valuation | 批量估值因子 |
| `get_index_valuation` | index_symbol, end_date? | 指数估值 | pe, pb, dividend_ratio | 东方财富 | 指数估值 |
| `get_financial` | symbol, table, period? | 财务报表 | 利润表/资产负债表/现金流量表各科目 | 新浪财经 stock_financial_report_sina | roe, eps, revenue_growth |
| `get_finance_indicators` | symbol, end_date? | 财务指标 | roe, roa, gross_profit_margin, ... | 新浪财经 stock_financial_analysis_indicator | roe_pct, eps |
| `get_dividend` | symbol | 分红送转 | dividend_yield, bonus_ratio, rights_ratio | 新浪财经 | 分红因子 |
| `get_index_daily` | index_symbol, end_date? | 指数日线 | open, high, low, close, volume | 新浪 stock_zh_index_daily | beta, residual_volatility |
| `get_index_components` | index_symbol | 指数成分股 | symbol, weight, ... | 新浪/腾讯 | 成分股权重 |
| `get_industry_daily` | industry_code, end_date? | 行业指数日线 | 同 get_index_daily | 同花顺 | 行业轮动 |
| `get_industry_list` | level? (默认sw_l1) | 行业列表 | industry_code, industry_name | 同花顺 stock_board_industry_name_ths | 行业分类 |
| `get_industry_classification` | symbols, level? | 行业分类 | industry_code, industry_name | 巨潮资讯 stock_profile_cninfo | 行业中性化 |
| `get_bond_yield` | bond_code, end_date? | 国债收益率 | yield, duration, convexity | AKShare bond_zh_us_rate | 宏观因子 |
| `get_market_spot` | date | 市场快照 | open, high, low, close, volume, amount | 新浪财经 stock_zh_a_spot | 市场概览 |
| `get_money_flow` | symbol, end_date? | 资金流向 | net_inflow, net_inflow_small/medium/large/super | 东方财富 stock_individual_fund_flow | money_flow_20 |
| `get_north_money_holdings` | end_date? | 北向持仓 | hold_shares, hold_ratio, hold_amount | 东方财富 stock_hsgt_individual_em | north_net_inflow |
| `get_north_money` | end_date? | 北向资金流 | north_inflow, south_inflow | 东方财富 stock_hsgt_hist_em | north_momentum |
| `get_analyst_forecast` | symbol | 分析师预测 | eps_mean, num_analysts, rating | 东方财富 stock_analyst_detail_em | analyst_eps_growth |
| `get_shareholder_data` | symbol, end_date? | 股东数据 | shareholder_count, share_ratio | 东方财富 | 股东因子 |
| `get_macro_indicator` | indicator_type | 宏观指标 | shibor, cpi, ppi, pmi | AKShare macro_china_* | shibor_beta |
| `get_trading_calendar` | exchange? | 交易日历 | date, is_trading_day | AKShare tool_trade_date_hist_sina | 日期过滤 |
| `get_stock_info` | symbol | 股票基本信息 | name, industry, market, ... | 巨潮资讯 stock_profile_cninfo | 基本面筛选 |
| `get_margin_trading` | symbol, end_date? | 融资融券 | margin_balance, short_balance, ... | 东方财富 | 杠杆因子 |

**参数说明：**
- `count?`: 最近N个交易日，与 start_date/end_date 互斥
- `adjust?`: 复权类型 ("qfq"|"hfq"|"none")，默认"qfq"
- `period?`: 报告周期 ("quarterly"|"annual"|"ttm")，默认"quarterly"
- `table`: 报表类型 ("income"|"balance"|"cashflow")
- `level?`: 行业级别 ("sw_l1"|"sw_l2"|"sw_l3")，默认"sw_l1"

## 8. 关键文件清单

| 文件路径 | 说明 |
|---------|------|
| `analysis_v2/data/abstract_data_source.py` | 数据源抽象接口定义（26个方法） |
| `analysis_v2/data/akshare_adapter.py` | AKShare 数据源实现 |
| `analysis_v2/data/fetcher.py` | 通用数据获取器 |
| `analysis_v2/data/jk2bt_data_adapter.py` | 极简数据适配器 |
| `analysis_v2/data/mock_adapter.py` | Mock 数据源实现（测试用） |
| `analysis_v2/factors/base.py` | 因子基类与注册表 |
| `analysis_v2/factors/technical.py` | 技术因子（44个） |
| `analysis_v2/factors/volume.py` | 成交量因子（~20个） |
| `analysis_v2/factors/style_value.py` | 估值因子（~10个） |
| `analysis_v2/factors/financials.py` | 财务因子（~80个） |
| `analysis_v2/factors/style_growth.py` | 成长因子（~5个） |
| `analysis_v2/factors/barra.py` | Barra 风格因子（~10个） |
| `analysis_v2/factors/momentum.py` | 动量因子（25个） |
| `analysis_v2/factors/sentiment.py` | 情绪因子（16个） |
| `analysis_v2/factors/money_flow.py` | 资金流因子（~6个） |
| `analysis_v2/factors/northbound.py` | 北向资金因子（~4个） |
| `analysis_v2/factors/macro.py` | 宏观因子（~2个） |
| `analysis_v2/factors/intraday*.py` | 日内因子（28个，6个文件） |
| `analysis_v2/factors/analyst.py` | 分析师因子（~3个） |
| `analysis_v2/factors/qlib_alpha.py` | Qlib Alpha因子（292个） |
| `analysis_v2/factors/style_quality.py` | 风格质量因子（75个） |
| `analysis_v2/factors/candlestick.py` | K线形态因子 |
| `analysis_v2/factors/custom.py` | 自定义因子 |
| `analysis_v2/factors/events.py` | 事件驱动因子 |
| `analysis_v2/factors/risk.py` | 风险因子 |
| `analysis_v2/factors/volatility_extended.py` | 波动率扩展因子 |
| `analysis_v2/factors/price_position.py` | 价格位置因子 |
| `analysis_v2/factors/return_derived.py` | 收益衍生因子 |
| `analysis_v2/factors/trend_efficiency.py` | 趋势效率因子 |
| `analysis_v2/factors/volume_extended.py` | 成交量扩展因子 |
| `analysis_v2/factors/batch_compute.py` | 批量因子计算 |
| `analysis_v2/factors/factory.py` | 因子工厂 |
| `analysis_v2/factors/industry.py` | 行业因子 |
| `analysis_v2/factors/pipeline.py` | 因子流水线 |
| `analysis_v2/factors/preprocess.py` | 因子预处理 |
| `analysis_v2/factors/processors.py` | 因子处理器 |
| `analysis_v2/factors/qlib_factors.py` | Qlib因子封装 |
| `analysis_v2/daily_job/data_loader.py` | 批量数据加载器 |
| `analysis_v2/daily_job/factor_computer.py` | 批量因子计算器 |
| `analysis_v2/daily_job/runner.py` | 每日任务运行器 |
| `analysis_v2/daily_job/config.py` | 任务配置 |
| `analysis_v2/core/config.py` | 核心配置 |
| `analysis_v2/core/types.py` | 核心类型定义 |
| `analysis_v2/core/utils.py` | 核心工具函数 |
| `analysis_v2/indicators/` | 技术指标模块 |
| `analysis_v2/signals/` | 信号生成模块 |
| `analysis_v2/risk/` | 风险计算模块 |

---

*本文档自动生成，描述了 analysis_v2 系统中因子与数据源的完整映射关系。*
