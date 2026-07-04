"""
优必选 (UBTECH, 09880.HK) 新闻事件因子分析

流程：
1. 从东方财富搜索 API 获取全部 优必选 相关新闻
2. 用现有情感词典做情感分析
3. 获取港股日线行情
4. 构建新闻情感因子 + 事件热度因子
5. 评估因子效果 (IC, 分层回测, 胜率)
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# =====================================================================
# 1. 从东方财富搜索优必选新闻
# =====================================================================

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'Referer': 'https://so.eastmoney.com/news/s',
    'Accept': '*/*',
}

SEARCH_URL = 'https://search-api-web.eastmoney.com/search/jsonp'


def fetch_ubtech_news(max_pages: int = 20, page_size: int = 100) -> pd.DataFrame:
    """Fetch all news articles about 优必选 from east money search API."""
    all_articles = []
    
    for page in range(1, max_pages + 1):
        inner_param = {
            'uid': '',
            'keyword': '优必选',
            'type': ['cmsArticleWebOld'],
            'client': 'web',
            'clientType': 'web',
            'clientVersion': 'curr',
            'param': {
                'cmsArticleWebOld': {
                    'searchScope': 'default',
                    'sort': 'default',
                    'pageIndex': page,
                    'pageSize': page_size,
                    'preTag': '<em>',
                    'postTag': '</em>',
                }
            },
        }
        cb = f'jQuery_{int(time.time() * 1000)}_{page}'
        params = {
            'cb': cb,
            'param': json.dumps(inner_param, ensure_ascii=False),
            '_': str(int(time.time() * 1000) + page),
        }
        try:
            resp = requests.get(SEARCH_URL, params=params, headers=HEADERS, timeout=30)
            text = resp.text
            start = text.index('(') + 1
            end = text.rindex(')')
            data = json.loads(text[start:end])
            
            if data['code'] != 0:
                print(f'  Page {page}: API error {data["code"]}')
                break
            
            articles = data['result']['cmsArticleWebOld']
            if not articles:
                print(f'  Page {page}: no more articles')
                break
            
            for art in articles:
                all_articles.append({
                    'title': art['title'].replace('<em>', '').replace('</em>', ''),
                    'content': art['content'].replace('<em>', '').replace('</em>', ''),
                    'date': art['date'],
                    'media_name': art.get('mediaName', ''),
                    'url': art.get('url', ''),
                    'code': art.get('code', ''),
                })
            
            print(f'  Page {page}: {len(articles)} articles (total fetched: {len(all_articles)})')
            
            # 如果累计已达总条数，停止
            if len(all_articles) >= data.get('hitsTotal', 0):
                break
                
        except Exception as e:
            print(f'  Page {page}: error - {e}')
            break
    
    if not all_articles:
        print('No news articles found!')
        return pd.DataFrame()
    
    df = pd.DataFrame(all_articles)
    df['datetime'] = pd.to_datetime(df['date'])
    df['date_only'] = df['datetime'].dt.normalize()  # date only
    df.sort_values('datetime', ascending=True, inplace=True)
    
    print(f'\nTotal news: {len(df)}')
    print(f'Date range: {df["date_only"].min().date()} ~ {df["date_only"].max().date()}')
    print(f'Unique dates: {df["date_only"].nunique()}')
    
    return df


# =====================================================================
# 2. 情感评分 (复用现有逻辑, 不依赖模块)
# =====================================================================

# 正面情感词典
POSITIVE_WORDS: set[str] = {
    "增长", "上涨", "大涨", "暴涨", "飙升", "攀升", "走高", "走强",
    "回升", "反弹", "突破", "创新高", "新高", "涨停", "冲高", "上扬",
    "回暖", "复苏", "企稳", "走牛", "盈利", "净利润", "营收增长",
    "利润增长", "业绩增长", "高增长", "利好", "重大利好", "利好消息",
    "政策利好", "获批", "核准", "通过", "批准", "许可", "签订",
    "签约", "合同", "订单", "中标", "大单", "合作", "战略合作",
    "超预期", "业绩超预期", "分红", "派息", "回购", "增持",
    "收购", "并购", "重组", "资产注入", "放量", "放量上涨",
    "量价齐升", "资金流入", "净流入", "牛市", "多头", "看多",
    "看好", "乐观", "正面", "积极", "向好", "景气", "高景气",
    "供不应求", "产能扩张", "降准", "降息", "宽松", "龙头",
    "领军", "领先", "领涨", "领跑", "稀缺", "优质", "低估",
    "价值洼地", "估值修复", "反转", "拐点", "触底反弹", "强势",
    "坚挺", "稳健", "机遇", "机会", "风口", "赛道", "红利",
    "爆发", "热销", "赋能", "升级", "转型", "买入", "买入评级",
    "增持评级", "强烈推荐", "扭亏", "扭亏为盈", "减亏", "亏损收窄",
    "改善", "创收", "增收", "扩产", "满产", "卓越", "优秀",
    "提振", "刺激", "激活", "催生", "带动", "里程碑", "标志性",
    "历史新高", "纪录", "刷新", "溢价", "升值", "抗跌",
    "扩张", "拓展", "发力", "加码", "提速", "加快", "出色",
    "亮眼", "靓丽", "可喜", "振奋", "鼓舞", "连涨", "持续上涨",
    "活跃", "升温", "开门红", "摘帽", "出海", "全球化",
    "人形机器人", "仿生", "智能化", "AI", "人工智能", "订单",
    "出货", "量产", "交付", "供应", "合作", "签约",
    "突破性", "里程碑", "首发", "首秀", "亮相", "发布",
}

# 负面情感词典
NEGATIVE_WORDS: set[str] = {
    "下跌", "下降", "大跌", "暴跌", "重挫", "跳水", "下挫",
    "走低", "走弱", "回落", "下调", "阴跌", "连跌", "持续下跌",
    "破位", "失守", "探底", "亏损", "巨亏", "净亏损", "大幅亏损",
    "预亏", "亏损扩大", "违约", "债务违约", "利空", "重大利空",
    "减持", "大股东减持", "套现", "处罚", "罚款", "诉讼", "起诉",
    "纠纷", "退市", "退市风险", "跌停", "崩盘", "股灾", "熔断",
    "熊市", "空头", "看空", "看跌", "悲观", "负面", "消极",
    "堪忧", "恶化", "加剧", "危机", "风险", "隐患", "爆雷",
    "黑天鹅", "缩水", "蒸发", "腰斩", "归零", "资金流出",
    "净流出", "放量下跌", "量价齐跌", "加息", "缩表", "收紧",
    "紧缩", "贸易战", "制裁", "封锁", "禁令", "停牌",
    "立案", "调查", "稽查", "监管", "问询", "关注函", "造假",
    "财务造假", "欺诈", "违规", "违法", "内幕交易",
    "商誉减值", "减值", "计提", "逾期", "延期", "评级下调",
    "疲软", "低迷", "萎靡", "不振", "萧条", "过剩", "饱和",
    "关停", "停产", "裁员", "降薪", "欠薪", "踩雷", "失控",
    "混乱", "动荡", "震荡", "冲击", "拖累", "困境", "困局",
    "做空", "唱空", "打压", "砸盘", "严重", "下滑", "滑坡",
    "低潮", "低谷", "冰点", "恐慌", "焦虑", "担忧", "抛售",
    "清仓", "出逃", "放缓", "停滞", "预警", "警报", "压力",
    "承压", "通胀", "通缩", "坏账", "不良率", "挤兑",
    "终止", "暂停", "搁置", "不及预期", "低于预期",
    "整顿", "整改", "清理", "ST", "风险警示", "清盘",
    "解散", "倒闭", "停业", "歇业", "关门",
    "利润下滑", "营收下滑", "资金链断裂", "产能过剩",
    "恶性竞争", "贸易摩擦", "贸易争端", "地缘风险", "政策风险",
    "高管离职", "核心人员流失", "股权质押", "质押爆仓",
    "关联交易", "资金占用",
}

NEGATION_WORDS: set[str] = {
    "不", "不是", "不会", "不能", "没有", "无", "未", "并非",
    "毫不", "绝不是", "难以", "不易", "无法", "未能",
}

DEGREE_ADVERBS: dict[str, float] = {
    "极度": 2.0, "极其": 2.0, "极": 2.0, "绝对": 2.0,
    "非常": 1.6, "十分": 1.6, "相当": 1.5, "特别": 1.5,
    "很": 1.5, "较": 1.3, "比较": 1.2, "较为": 1.3,
    "更": 1.3, "更加": 1.4, "大幅": 1.8, "显著": 1.6,
    "明显": 1.5, "快速": 1.4, "迅速": 1.4, "急剧": 1.8,
    "强势": 1.5, "历史性": 1.8, "前所未有": 2.0,
    "持续": 1.3, "连续": 1.3, "全面": 1.5, "全线": 1.5,
    "大规模": 1.4, "惊人": 1.6, "严重": 1.6,
}


def tokenize(text: str) -> list[str]:
    """简易中文分词，优先匹配复合词"""
    tokens = []
    i = 0
    while i < len(text):
        matched = False
        for length in (4, 3, 2):
            if i + length <= len(text):
                chunk = text[i:i + length]
                if (chunk in POSITIVE_WORDS or chunk in NEGATIVE_WORDS
                        or chunk in NEGATION_WORDS or chunk in DEGREE_ADVERBS):
                    tokens.append(chunk)
                    i += length
                    matched = True
                    break
        if not matched:
            tokens.append(text[i])
            i += 1
    return tokens


def score_sentiment(text: str) -> float:
    """对文本进行情感评分，返回 [-1, 1]"""
    if not text:
        return 0.0
    
    tokens = tokenize(text)
    total_score = 0.0
    word_count = 0
    negation_active = False
    degree_multiplier = 1.0
    
    for tok in tokens:
        if tok in DEGREE_ADVERBS:
            degree_multiplier = DEGREE_ADVERBS[tok]
            continue
        if tok in NEGATION_WORDS:
            negation_active = True
            continue
        
        weight = 0.0
        if tok in POSITIVE_WORDS:
            weight = 1.0
        elif tok in NEGATIVE_WORDS:
            weight = -1.0
        
        if weight != 0.0:
            if negation_active:
                weight = -weight
                negation_active = False
            total_score += weight * degree_multiplier
            word_count += 1
            degree_multiplier = 1.0
        elif negation_active:
            negation_active = False
    
    if word_count == 0:
        return 0.0
    
    raw = total_score / math.sqrt(word_count)
    return max(-1.0, min(1.0, raw))


# =====================================================================
# 3. 获取优必选港股行情
# =====================================================================

def fetch_ubtech_price() -> pd.DataFrame:
    """从 akshare 获取优必选 HK 日线数据"""
    import akshare as ak
    df = ak.stock_hk_daily(symbol='09880', adjust='qfq')
    df.columns = [c.lower() for c in df.columns]
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    
    # 计算收益率
    df['return_1d'] = df['close'].pct_change()
    df['return_5d'] = df['close'].pct_change(5)
    df['return_10d'] = df['close'].pct_change(10)
    df['return_20d'] = df['close'].pct_change(20)
    
    # 未来收益 (向前看)
    df['fwd_return_1d'] = df['close'].pct_change(-1)  # 下一日收益
    df['fwd_return_5d'] = df['close'].pct_change(-5)  # 未来5日收益
    df['fwd_return_10d'] = df['close'].pct_change(-10)  # 未来10日收益
    
    print(f'Price data: {len(df)} rows')
    print(f'Date range: {df["date"].min().date()} ~ {df["date"].max().date()}')
    print(f'Price range: {df["low"].min():.2f} ~ {df["high"].max():.2f}')
    
    return df


# =====================================================================
# 4. 构建因子
# =====================================================================

def build_factors(news_df: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
    """构建新闻情感因子并合并价格数据"""
    
    # 对每条新闻做情感评分
    print('Computing sentiment scores...')
    news_df['sentiment'] = news_df.apply(
        lambda r: max(score_sentiment(r['title']), score_sentiment(r['content'])), 
        axis=1
    )
    
    # 按日聚合
    daily = news_df.groupby('date_only').agg(
        news_volume=('sentiment', 'count'),
        sentiment_mean=('sentiment', 'mean'),
        sentiment_std=('sentiment', 'std'),
        sentiment_max=('sentiment', 'max'),
        sentiment_min=('sentiment', 'min'),
        positive_ratio=('sentiment', lambda x: (x > 0).sum() / max(len(x), 1)),
        negative_ratio=('sentiment', lambda x: (x < 0).sum() / max(len(x), 1)),
    ).reset_index()
    
    daily.columns = ['date', 'news_volume', 'sentiment_mean', 'sentiment_std',
                     'sentiment_max', 'sentiment_min', 'positive_ratio', 'negative_ratio']
    daily['sentiment_std'] = daily['sentiment_std'].fillna(0)
    
    # 滚动窗口特征
    daily = daily.sort_values('date')
    
    for w in [3, 5, 10]:
        daily[f'sentiment_ma_{w}'] = daily['sentiment_mean'].rolling(w, min_periods=1).mean()
        daily[f'volume_ma_{w}'] = daily['news_volume'].rolling(w, min_periods=1).mean()
        daily[f'sentiment_std_{w}'] = daily['sentiment_mean'].rolling(w, min_periods=1).std().fillna(0)
    
    # 情感动量 (短期均值 - 长期均值)
    daily['sentiment_momentum_5_10'] = daily['sentiment_ma_5'] - daily['sentiment_ma_10']
    daily['sentiment_momentum_3_10'] = daily['sentiment_ma_3'] - daily['sentiment_ma_10']
    
    # 新闻爆发度
    for w in [5, 10]:
        daily[f'burst_intensity_{w}'] = daily['news_volume'] / daily[f'volume_ma_{w}'].replace(0, np.nan)
        daily[f'burst_intensity_{w}'] = daily[f'burst_intensity_{w}'].fillna(1.0)
    
    # Z-score 标准化
    for w in [5, 10, 20]:
        if len(daily) >= w:
            mean_ = daily['sentiment_mean'].rolling(w, min_periods=1).mean()
            std_ = daily['sentiment_mean'].rolling(w, min_periods=1).std().replace(0, np.nan)
            daily[f'sentiment_zscore_{w}'] = (daily['sentiment_mean'] - mean_) / std_
            daily[f'sentiment_zscore_{w}'] = daily[f'sentiment_zscore_{w}'].fillna(0)
    
    # 累计情感
    daily['cumulative_sentiment_5'] = daily['sentiment_mean'].rolling(5, min_periods=1).sum()
    daily['cumulative_sentiment_10'] = daily['sentiment_mean'].rolling(10, min_periods=1).sum()
    
    # 极端新闻占比 (|sentiment| > 0.3)
    daily['extreme_ratio'] = (
        news_df.groupby('date_only')['sentiment']
        .apply(lambda x: (abs(x) > 0.3).sum() / max(len(x), 1))
        .reset_index(level=0, drop=True)
    )
    daily['extreme_ratio'] = daily['extreme_ratio'].fillna(0)
    
    # 合并价格数据
    price_df['date'] = pd.to_datetime(price_df['date']).dt.normalize()
    daily['date'] = pd.to_datetime(daily['date'])
    
    merged = pd.merge(daily, price_df, on='date', how='left')
    
    # 前向填充因子到所有交易日 (新闻只在有新闻的日子有值)
    # 用价格日期作为基准
    all_dates = price_df[['date']].copy()
    merged = pd.merge(all_dates, merged, on='date', how='left')
    
    # 前向填充因子 (没有新闻的日子沿用最近的因子值)
    factor_cols = [c for c in merged.columns if c not in 
                   ['date', 'open', 'high', 'low', 'close', 'volume', 'amount',
                    'return_1d', 'return_5d', 'return_10d', 'return_20d',
                    'fwd_return_1d', 'fwd_return_5d', 'fwd_return_10d'] 
                   and c not in ['symbol']]
    
    for col in factor_cols:
        merged[col] = merged[col].fillna(method='ffill').fillna(0)
    
    merged = merged.sort_values('date').reset_index(drop=True)
    
    return merged


# =====================================================================
# 5. 评估因子
# =====================================================================

def evaluate_factors(df: pd.DataFrame) -> dict:
    """评估各因子的预测能力"""
    
    results = {}
    
    factor_names = [
        'sentiment_mean', 'sentiment_ma_3', 'sentiment_ma_5', 'sentiment_ma_10',
        'sentiment_zscore_5', 'sentiment_zscore_10', 'sentiment_zscore_20',
        'sentiment_momentum_5_10', 'sentiment_momentum_3_10',
        'news_volume', 'burst_intensity_5', 'burst_intensity_10',
        'positive_ratio', 'sentiment_std_5', 'cumulative_sentiment_5',
        'cumulative_sentiment_10', 'extreme_ratio',
    ]
    
    target_returns = ['fwd_return_1d', 'fwd_return_5d', 'fwd_return_10d']
    
    print(f'\n{"=" * 80}')
    print(f'  Factor Evaluation Results')
    print(f'{"=" * 80}')
    
    summary_rows = []
    
    for factor in factor_names:
        if factor not in df.columns:
            continue
        
        factor_data = df[factor].values
        factor_data = np.where(np.isinf(factor_data), 0, factor_data)
        
        for target in target_returns:
            if target not in df.columns:
                continue
            
            ret_data = df[target].values
            mask = ~(np.isnan(factor_data) | np.isnan(ret_data))
            f_vals = factor_data[mask]
            r_vals = ret_data[mask]
            
            if len(f_vals) < 10:
                continue
            
            # Rank IC (Spearman correlation)
            from scipy.stats import spearmanr
            ic, ic_pval = spearmanr(f_vals, r_vals)
            
            # 方向准确率
            f_sign = (f_vals > np.median(f_vals)).astype(int)
            r_sign = (r_vals > 0).astype(int)
            hit_ratio = (f_sign == r_sign).mean()
            
            # 分组收益 (多空)
            n_groups = min(5, len(f_vals) // 4)
            if n_groups >= 2:
                try:
                    df_temp = pd.DataFrame({'factor': f_vals, 'ret': r_vals})
                    df_temp['group'] = pd.qcut(df_temp['factor'], n_groups, labels=False, duplicates='drop')
                    group_returns = df_temp.groupby('group')['ret'].mean()
                    if len(group_returns) >= 2:
                        long_short = group_returns.iloc[-1] - group_returns.iloc[0]
                    else:
                        long_short = 0.0
                except Exception:
                    long_short = 0.0
            else:
                long_short = 0.0
            
            horizon = {'fwd_return_1d': '1D', 'fwd_return_5d': '5D', 'fwd_return_10d': '10D'}[target]
            key = f'{factor} vs {horizon}'
            
            results[key] = {
                'factor': factor,
                'horizon': horizon,
                'rank_ic': round(ic, 4),
                'ic_pvalue': round(ic_pval, 4),
                'hit_ratio': round(hit_ratio, 4),
                'long_short_return': round(long_short, 4),
                'n_obs': len(f_vals),
            }
            
            summary_rows.append(results[key])
    
    summary = pd.DataFrame(summary_rows)
    
    # 打印汇总
    print(f'\n{"Factor":<30} {"Horizon":<8} {"Rank IC":<10} {"IC P-val":<10} {"Hit Rate":<10} {"L/S Ret":<10} {"N":<8}')
    print(f'{"-" * 86}')
    
    for _, row in summary.iterrows():
        sig = '***' if row['ic_pvalue'] < 0.01 else ('**' if row['ic_pvalue'] < 0.05 else ('*' if row['ic_pvalue'] < 0.1 else ''))
        print(f'{row["factor"]:<30} {row["horizon"]:<8} {row["rank_ic"]:<10.4f} {row["ic_pvalue"]:<10.4f} {row["hit_ratio"]:<10.4f} {row["long_short_return"]:<10.4f} {row["n_obs"]:<8}{sig}')
    
    # 显著因子汇总
    sig_factors = summary[summary['ic_pvalue'] < 0.1].copy()
    print(f'\nSignificant factors (p < 0.1): {len(sig_factors)} out of {len(summary)}')
    if not sig_factors.empty:
        print(f'\nTop factors by |IC|:')
        sig_factors['abs_ic'] = sig_factors['rank_ic'].abs()
        sig_factors = sig_factors.sort_values('abs_ic', ascending=False)
        for _, row in sig_factors.iterrows():
            print(f'  {row["factor"]:<30} {row["horizon"]:<8} IC={row["rank_ic"]:<8.4f} p={row["ic_pvalue"]:<8.4f} Hit={row["hit_ratio"]:<8.4f} L/S={row["long_short_return"]:<8.4f}')
    
    return results


# =====================================================================
# 6. 简单策略回测
# =====================================================================

def backtest_strategy(df: pd.DataFrame, factor: str, top_pct: float = 0.3) -> dict:
    """基于因子信号的简单多空策略回测"""
    
    df = df.dropna(subset=[factor, 'fwd_return_1d']).copy()
    df['factor_val'] = df[factor]
    
    # Z-score 标准化因子
    from scipy.stats import zscore
    df['factor_z'] = zscore(df['factor_val'].fillna(0))
    
    # 信号: 因子Z > 阈值 → 做多, Z < -阈值 → 做空
    threshold = 0.5
    df['signal'] = 0
    df.loc[df['factor_z'] > threshold, 'signal'] = 1
    df.loc[df['factor_z'] < -threshold, 'signal'] = -1
    
    # 策略收益
    df['strategy_return'] = df['signal'].shift(1) * df['fwd_return_1d']
    
    strategy_df = df[df['signal'] != 0].copy()
    
    if len(strategy_df) < 5:
        return {'trades': 0}
    
    # 统计
    total_trades = len(strategy_df)
    long_trades = (strategy_df['signal'] == 1).sum()
    short_trades = (strategy_df['signal'] == -1).sum()
    
    win_rate = (strategy_df['strategy_return'] > 0).mean()
    
    # 盈亏统计
    wins = strategy_df[strategy_df['strategy_return'] > 0]['strategy_return']
    losses = strategy_df[strategy_df['strategy_return'] < 0]['strategy_return']
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    profit_factor = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float('inf')
    
    # 累计收益
    cumulative = (1 + strategy_df['strategy_return']).cumprod()
    total_return = cumulative.iloc[-1] - 1
    
    # 最大回撤
    peak = cumulative.expanding().max()
    drawdown = (cumulative - peak) / peak
    max_drawdown = drawdown.min()
    
    # 夏普比 (年化)
    if len(strategy_df) > 1:
        daily_sharpe = strategy_df['strategy_return'].mean() / strategy_df['strategy_return'].std()
        sharpe = daily_sharpe * np.sqrt(252)
    else:
        sharpe = 0
    
    return {
        'trades': total_trades,
        'long_pct': long_trades / total_trades,
        'short_pct': short_trades / total_trades,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'total_return': total_return,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe,
    }


# =====================================================================
# Main
# =====================================================================

def main():
    print('=' * 80)
    print('  优必选 (09880.HK) 新闻事件因子分析')
    print('=' * 80)
    
    # 1. 获取新闻
    print('\n[1/4] Fetching news data...')
    news_df = fetch_ubtech_news(max_pages=20)
    if news_df.empty:
        print('No news data available. Exiting.')
        return
    
    # 2. 获取价格
    print('\n[2/4] Fetching price data...')
    price_df = fetch_ubtech_price()
    if price_df.empty:
        print('No price data available. Exiting.')
        return
    
    # 3. 构建因子
    print('\n[3/4] Building factors...')
    merged = build_factors(news_df, price_df)
    
    # 保存到缓存
    output_dir = PROJECT_ROOT / 'data_cache' / 'temp' / 'reports'
    output_dir.mkdir(parents=True, exist_ok=True)
    news_path = output_dir / 'ubtech_news.csv'
    factor_path = output_dir / 'ubtech_factors.csv'
    
    news_df.to_csv(news_path, index=False)
    merged.to_csv(factor_path, index=False)
    print(f'\nSaved news data to: {news_path}')
    print(f'Saved factor data to: {factor_path}')
    
    # 输出基本统计
    print(f'\nNews Stats:')
    print(f'  Total articles: {len(news_df)}')
    trading_days = len(merged[merged["close"].notna()])
    print(f'  Total trading days: {trading_days}')
    print(f'  Avg articles per day: {news_df.groupby("date_only").size().mean():.1f}')
    print(f'  Sentiment range: {news_df["sentiment"].min():.4f} ~ {news_df["sentiment"].max():.4f}')
    print(f'  Avg sentiment: {news_df["sentiment"].mean():.4f}')
    
    # 4. 评估因子
    print('\n[4/4] Evaluating factors...')
    results = evaluate_factors(merged)
    
    if not results:
        print('No evaluation results.')
        return
    
    # 5. 最佳因子策略回测
    summary = pd.DataFrame(results.values())
    best_factor = summary.loc[summary['rank_ic'].abs().idxmax(), 'factor']
    print(f'\n最佳因子: {best_factor}')
    print(f'\nBacktesting strategy based on {best_factor}...')
    
    bt = backtest_strategy(merged, best_factor)
    
    if bt.get('trades', 0) > 0:
        print(f'\nStrategy Results (factor: {best_factor}):')
        print(f'  Total trades: {bt["trades"]}')
        print(f'  Long/Short: {bt["long_pct"]:.0%} / {bt["short_pct"]:.0%}')
        print(f'  Win rate: {bt["win_rate"]:.1%}')
        print(f'  Avg win: {bt["avg_win"]:.4f} | Avg loss: {bt["avg_loss"]:.4f}')
        print(f'  Profit factor: {bt["profit_factor"]:.2f}')
        print(f'  Total return: {bt["total_return"]:.2%}')
        print(f'  Max drawdown: {bt["max_drawdown"]:.2%}')
        print(f'  Sharpe ratio (ann.): {bt["sharpe_ratio"]:.2f}')
    
    # 保存结果
    eval_path = output_dir / 'ubtech_evaluation.csv'
    summary.to_csv(eval_path, index=False)
    print(f'\nSaved evaluation to: {eval_path}')
    print(f'\nDone!')


if __name__ == '__main__':
    main()

