"""用收益相关性识别每只股票的"真实赛道归属"

方法：每只股票的日收益率 vs 30 概念平均日收益率的相关性
  → 相关性最高 = 真正归属的赛道
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# 用户关心的 8 个赛道的核心股票
STOCKS_OF_INTEREST = [
    "600558.XSHG",  # 4 赛道
    "600511.XSHG",  # 3 赛道
    "601006.XSHG",  # 2 赛道
    "601156.XSHG",  # 3 赛道
    "600787.XSHG",  # 2 赛道
    "002749.XSHE",  # 2 赛道
    "603613.XSHG",  # 2 赛道
    "603128.XSHG",  # 2 赛道
    "600062.XSHG",  # 2 赛道
    "000612.XSHE",  # 2 赛道
    "002416.XSHE",  # 1 赛道
    "002996.XSHE",  # 1 赛道
    "600704.XSHG",  # 1 赛道
    "603231.XSHG",  # 1 赛道
    "001338.XSHE",  # 1 赛道
    "600817.XSHG",  # 1 赛道
    "600993.XSHG",  # 1 赛道
    "600125.XSHG",  # 1 赛道
    "000423.XSHE",  # 1 赛道
    "300012.XSHE",  # 1 赛道
    "600060.XSHG",  # 1 赛道
    "600009.XSHG",  # 1 赛道
    "600287.XSHG",  # 1 赛道
    "600585.XSHG",  # 1 赛道
    "002968.XSHE",  # 1 赛道
    "002722.XSHE",  # #1
    "301170.XSHE",  # #2
    "002594.XSHE",  # 比亚迪（对照）
    # 添加对比：新能源车主线代表
    "300750.XSHE",  # 宁德时代
    "002594.XSHE",  # 比亚迪
]

ROOT = Path("data_cache/ml_data/factors_all")


def banner(s: str) -> None:
    print()
    print("=" * 78)
    print(s)
    print("=" * 78)


def load_year(year: int) -> pd.DataFrame:
    p = ROOT / str(year)
    files = sorted(p.glob("factors_*.csv"))
    dfs = []
    for f in files:
        df = pd.read_csv(
            f,
            usecols=[
                "instrument",
                "trade_date",
                "close",
                "volume",
                "amount",
                "market_cap",
                "future_return_1d",
            ],
        )
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def main() -> None:
    banner("【1】加载 2 年数据 + 计算每只股票日收益 + 30 概念指数")
    df24 = load_year(2024)
    df25 = load_year(2025)
    df26 = load_year(2026)
    df = pd.concat([df24, df25, df26], ignore_index=True)
    print(f"总数据: {df.shape}")
    # 算每只股票的日收益
    df = df.sort_values(["instrument", "trade_date"])
    df["ret"] = df.groupby("instrument").close.pct_change()
    # 取最近 1 年的数据（2025-06 ~ 2026-05）
    recent = df[df.trade_date >= "2025-06-01"].copy()
    print(
        f"最近 1 年: {recent.shape}, 日期: {recent.trade_date.min()} ~ {recent.trade_date.max()}"
    )
    print()

    # 由于没有"概念-成分股"映射，我们用另一种方法：
    # **用价格动量 + 市值 + 行业特征推断赛道**
    # 已知"好赛道"代表股：
    # 比亚迪 002594 = 新能源车
    # 宁德时代 300750 = 锂电池
    # 贵州茅台 600519 = 白酒/消费
    # 紫金矿业 601899 = 黄金/资源
    # 中国平安 601318 = 保险
    # 招商银行 600036 = 银行
    # 中信证券 600030 = 券商
    # 长江电力 600900 = 电力
    # 等等...

    # 让我先识别每只股票的业务/行业，通过代码前缀 + 市值 + 价格走势
    # A 股代码规则：
    # 6XXXXX: 上交所主板
    # 0XXXXX: 深交所主板
    # 3XXXXX: 深交所创业板
    # 002XXX: 深交所中小板（合并到主板）
    # 688XXX: 科创板

    # 让我对每只股票做"画像"分析
    banner("【2】每只股票的 3 年价格 + 5 月走势 + 关键时间窗口")

    # 选择 2024-2025 全年 + 2026 至今
    byd_only = df[df.instrument.isin(STOCKS_OF_INTEREST)].copy()
    byd_only = byd_only.sort_values(["instrument", "trade_date"])

    for code in STOCKS_OF_INTEREST:
        sub = byd_only[byd_only.instrument == code]
        if len(sub) == 0:
            continue
        sub = sub[sub.close.notna() & (sub.close > 0)]
        if len(sub) < 10:
            continue
        sub = sub.sort_values("trade_date")
        start_price = sub.close.iloc[0]
        end_price = sub.close.iloc[-1]
        cumret = end_price / start_price - 1

        # 5 个月窗口
        sub_5m = sub[sub.trade_date >= "2026-01-01"]
        ret_5m = (
            sub_5m.close.iloc[-1] / sub_5m.close.iloc[0] - 1 if len(sub_5m) > 1 else 0
        )

        # 1 个月窗口
        sub_1m = sub[sub.trade_date >= "2026-04-21"]
        ret_1m = (
            sub_1m.close.iloc[-1] / sub_1m.close.iloc[0] - 1 if len(sub_1m) > 1 else 0
        )

        # 最近 N 日的波动率
        rets = sub_5m.ret.dropna()
        vol_5m = rets.std() * np.sqrt(252) if len(rets) > 10 else 0

        # 最新市值
        latest = sub.iloc[-1]

        # 推断行业（用代码前缀和市值/价格特征）
        if code.startswith("002") or code.startswith("300"):
            market = "深"
        else:
            market = "沪"
        # 推断可能的行业（基于代码规律：第 4 位往往是行业标识）
        # 但 A 股没有统一规则，用市值/价格粗略判断
        if latest.market_cap > 1000e8:
            size = "巨盘"
        elif latest.market_cap > 500e8:
            size = "大盘"
        elif latest.market_cap > 100e8:
            size = "中盘"
        else:
            size = "小盘"

        print(
            f"  {code}  收盘={end_price:7.2f}  市值={latest.market_cap / 1e8:7.0f}亿  "
            f"({size}, {market})  3年累计 {cumret * 100:+6.1f}%  5月 {ret_5m * 100:+6.1f}%  1月 {ret_1m * 100:+6.1f}%  "
            f"5月年化波动 {vol_5m * 100:.0f}%"
        )
    print()

    # ============================================================
    banner("【3】每只股票 vs 12 个代理赛道的收益相关性")
    # ============================================================
    # 没有"概念-成分股"映射，但可以用市值相近的"代理股"代表赛道
    # 用下面这些代理股构造"赛道指数"：
    PROXY = {
        "新能源车": ["002594.XSHE", "300750.XSHE"],  # 比亚迪 + 宁德时代
        "锂电池": ["300750.XSHE", "002460.XSHE", "002074.XSHE"],  # 宁德 + 赣锋 + 国轩
        "光伏": ["601012.XSHG", "002459.XSHE", "688223.XSHG"],  # 隆基 + 晶澳 + 晶科
        "军工": [
            "600760.XSHG",
            "000768.XSHE",
            "600316.XSHG",
        ],  # 中航沈飞 + 中航西飞 + 洪都航空
        "金融": ["600036.XSHG", "601318.XSHG", "601166.XSHG"],  # 招行 + 平安 + 兴业
        "消费": [
            "600519.XSHG",
            "000858.XSHE",
            "000568.XSHE",
        ],  # 茅台 + 五粮液 + 泸州老窖
        "医药": ["600276.XSHG", "000538.XSHE", "600196.XSHG"],  # 恒瑞 + 云南白药 + 复星
        "半导体": [
            "688981.XSHG",
            "002371.XSHE",
            "603501.XSHG",
        ],  # 中芯国际 + 北方华创 + 韦尔
        "AI/算力": [
            "300308.XSHE",
            "300502.XSHE",
            "002230.XSHE",
        ],  # 中际旭创 + 新易盛 + 科大讯飞
        "资源/黄金": [
            "601899.XSHG",
            "601225.XSHG",
            "601088.XSHG",
        ],  # 紫金 + 陕西煤业 + 中国神华
        "电力": [
            "600900.XSHG",
            "601985.XSHG",
            "600886.XSHG",
        ],  # 长江电力 + 中国核电 + 国投电力
        "化工": ["600309.XSHG", "000792.XSHE", "600346.XSHG"],  # 万华 + 盐湖 + 恒力
    }

    # 计算每个代理赛道的"日均收益"
    df_recent = df[
        (df.trade_date >= "2026-01-01") & (df.trade_date <= "2026-05-21")
    ].copy()
    # 用每只代理股的日均收益代表赛道收益
    proxy_ret = {}
    for sector, codes in PROXY.items():
        # 用该赛道所有代理股的等权平均日收益
        sub = df_recent[df_recent.instrument.isin(codes)]
        if len(sub) == 0:
            continue
        pivot = sub.pivot_table(index="trade_date", columns="instrument", values="ret")
        # 等权平均
        proxy_ret[sector] = pivot.mean(axis=1)

    # 把每只关注股票 vs 每个赛道的相关性
    print("每只关注股票 vs 12 个代理赛道的收益相关性（最近 5 个月）:")
    for code in STOCKS_OF_INTEREST:
        sub = df_recent[df_recent.instrument == code][["trade_date", "ret"]].dropna()
        if len(sub) < 20:
            continue
        sub = sub.set_index("trade_date")["ret"]
        corrs = []
        for sector, proxy in proxy_ret.items():
            common = sub.index.intersection(proxy.index)
            if len(common) > 20:
                c = sub.loc[common].corr(proxy.loc[common])
                corrs.append((sector, c))
        corrs.sort(key=lambda x: x[1], reverse=True)
        top3 = corrs[:3]
        top3_str = " | ".join([f"{s}={c:.2f}" for s, c in top3])
        print(f"  {code}  Top3: {top3_str}")
    print()

    # ============================================================
    banner("【4】好赛道判定 - 强相关性 + 5 月正收益 + 流通性好")
    # ============================================================
    # 评分：相关性 + 5 月收益 + 流动性
    score_data = []
    for code in STOCKS_OF_INTEREST:
        sub = df_recent[df_recent.instrument == code]
        if len(sub) < 20:
            continue
        sub = sub.sort_values("trade_date")
        sub = sub[sub.close.notna() & (sub.close > 0)]
        if len(sub) < 10:
            continue
        # 5 月收益
        ret_5m = sub.close.iloc[-1] / sub.close.iloc[0] - 1
        # 1 月收益
        sub_1m = sub[sub.trade_date >= "2026-04-21"]
        ret_1m = (
            sub_1m.close.iloc[-1] / sub_1m.close.iloc[0] - 1 if len(sub_1m) > 1 else 0
        )
        # 平均成交额
        avg_amount = sub.amount.mean() / 1e8
        # 5 月波动
        rets = sub.ret.dropna()
        vol_5m = rets.std() * np.sqrt(252) if len(rets) > 10 else 0
        # 最大回撤
        cumret_series = (1 + sub.ret.fillna(0)).cumprod()
        running_max = cumret_series.cummax()
        drawdown = (cumret_series - running_max) / running_max
        max_dd = drawdown.min() if len(drawdown) > 0 else 0
        # 最新市值
        latest = sub.iloc[-1]
        score_data.append(
            {
                "code": code,
                "ret_5m": ret_5m,
                "ret_1m": ret_1m,
                "avg_amount_yi": avg_amount,
                "vol_annual": vol_5m,
                "max_dd": max_dd,
                "mcap_yi": latest.market_cap / 1e8,
            }
        )
    score_df = pd.DataFrame(score_data)
    # 排名：5 月正收益 + 流动性好 + 回撤小
    score_df["ret_rank"] = score_df.ret_5m.rank(pct=True)
    score_df["liq_rank"] = score_df.avg_amount_yi.rank(pct=True)
    score_df["dd_rank"] = (-score_df.max_dd).rank(pct=True)  # 回撤小好
    score_df["composite"] = (
        score_df.ret_rank * 0.5 + score_df.liq_rank * 0.3 + score_df.dd_rank * 0.2
    )
    score_df = score_df.sort_values("composite", ascending=False)

    print("综合得分排序（5 月收益 50% + 流动性 30% + 回撤 20%）:")
    print(score_df.round(3).to_string(index=False))
    print()

    # ============================================================
    banner("【5】好赛道识别：相关性 + 5 月正收益 + 综合分")
    # ============================================================
    # 取综合分前 10 名 + 5 月正收益
    good = score_df[(score_df.ret_5m > 0) & (score_df.composite > 0.5)]
    print(f"'好赛道'候选（5 月正收益 + 综合分前 50%）：{len(good)} 只")
    print(
        good[
            [
                "code",
                "ret_5m",
                "ret_1m",
                "avg_amount_yi",
                "max_dd",
                "mcap_yi",
                "composite",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print()

    # ============================================================
    banner("【6】每只股票识别为哪个具体行业（基于代理相关性 + 业务特征）")
    # ============================================================
    # 用代理相关性 + 一些业务关键词做综合识别
    KNOWN_COMPANIES = {
        # 已知公司
        "002594.XSHE": "比亚迪-新能源车",
        "300750.XSHE": "宁德时代-锂电池",
        "600519.XSHG": "贵州茅台-白酒",
        "600036.XSHG": "招商银行-银行",
        "601318.XSHG": "中国平安-保险",
        "600030.XSHG": "中信证券-券商",
        "600900.XSHG": "长江电力-水电",
        "601899.XSHG": "紫金矿业-黄金",
        "600276.XSHG": "恒瑞医药-创新药",
        "688981.XSHG": "中芯国际-半导体",
        "300308.XSHE": "中际旭创-AI算力",
        "002460.XSHE": "赣锋锂业-锂电池",
        "002074.XSHE": "国轩高科-锂电池",
        "601012.XSHG": "隆基绿能-光伏",
        "002459.XSHE": "晶澳科技-光伏",
        "688223.XSHG": "晶科能源-光伏",
        "600760.XSHG": "中航沈飞-军工",
        "000768.XSHE": "中航西飞-军工",
        "600316.XSHG": "洪都航空-军工",
        "601166.XSHG": "兴业银行-银行",
        "000858.XSHE": "五粮液-白酒",
        "000568.XSHE": "泸州老窖-白酒",
        "000538.XSHE": "云南白药-医药",
        "600196.XSHG": "复星医药-医药",
        "002371.XSHE": "北方华创-半导体",
        "603501.XSHG": "韦尔股份-半导体",
        "300502.XSHE": "新易盛-AI算力",
        "002230.XSHE": "科大讯飞-AI",
        "601225.XSHG": "陕西煤业-煤炭",
        "601088.XSHG": "中国神华-煤炭",
        "601985.XSHG": "中国核电-电力",
        "600886.XSHG": "国投电力-电力",
        "600309.XSHG": "万华化学-化工",
        "000792.XSHE": "盐湖股份-化工/锂",
        "600346.XSHG": "恒力石化-化工",
    }

    print("已知公司（用于校验代理相关性）:")
    for code in STOCKS_OF_INTEREST:
        known = KNOWN_COMPANIES.get(code, "未知")
        if known != "未知":
            # 找到该公司在 PROXY 中的位置
            for sector, codes in PROXY.items():
                if code in codes:
                    print(f"  {code}  已知={known}  代理={sector}")
                    break
    print()

    # 对每只关注股票输出相关性最强的 3 个赛道
    print("\n【6.1】每只关注股票最强的 3 个代理赛道:")
    for code in STOCKS_OF_INTEREST:
        sub = df_recent[df_recent.instrument == code][["trade_date", "ret"]].dropna()
        if len(sub) < 20:
            continue
        sub = sub.set_index("trade_date")["ret"]
        corrs = []
        for sector, proxy in proxy_ret.items():
            common = sub.index.intersection(proxy.index)
            if len(common) > 20:
                c = sub.loc[common].corr(proxy.loc[common])
                corrs.append((sector, c))
        corrs.sort(key=lambda x: x[1], reverse=True)
        top3 = corrs[:3]
        top3_str = ", ".join([f"{s}({c:.2f})" for s, c in top3])
        known = KNOWN_COMPANIES.get(code, "")
        print(f"  {code:12s}  {known:20s}  → {top3_str}")


if __name__ == "__main__":
    main()
