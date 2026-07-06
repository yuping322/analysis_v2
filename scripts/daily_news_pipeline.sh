#!/bin/bash
# 每日新闻情感管道: NewsNow → sentiment → industry → concept
# 用法: bash scripts/daily_news_pipeline.sh [YYYY-MM-DD]

set -e
cd "$(dirname "$0")/.."

DATE=${1:-$(date +%Y-%m-%d)}
echo "[$(date)] Running news pipeline for $DATE"

uv run python -c "
import pandas as pd
from pathlib import Path
from analysis_v2.data.news.news_sentiment_pipeline import NewsSentimentPipeline
from analysis_v2.data.news.entity_linking import link_news_to_stocks
from analysis_v2.data.news.sentiment_scorer import batch_score

pipe = NewsSentimentPipeline(base_url='https://newsnow.busiyi.world')
raw = pipe._fetch_sources(limit_per_source=30)
print(f'Fetched: {len(raw)} items')

linked = link_news_to_stocks(raw, source_id_col='source_id')
has = linked['symbols'].apply(lambda x: len(x) > 0 if isinstance(x, list) else False)
linked = linked[has]
if linked.empty:
    print('No stock matches, exiting')
    exit(0)

scored = batch_score(linked, text_column='title')
rows = []
for _, row in scored.iterrows():
    for sym in (row.get('symbols', []) or []):
        r = row.to_dict()
        r['symbol_str'] = sym
        r['_date'] = pipe._normalize_date(row.get('pub_date'))
        rows.append(r)

exploded = pd.DataFrame(rows).dropna(subset=['_date'])
agg = exploded.groupby(['symbol_str', '_date'], as_index=False).agg(
    sentiment_mean=('sentiment_score', 'mean'),
    sentiment_std=('sentiment_score', 'std'),
    news_volume=('sentiment_score', 'count'),
    positive_ratio=('sentiment_score', lambda x: (x > 0).sum() / max(len(x), 1)),
    source_count=('sentiment_score', 'count'),
)
agg['sentiment_std'] = agg['sentiment_std'].fillna(0.0)
agg = agg.rename(columns={'symbol_str': 'symbol', '_date': 'date'})
for sym in agg['symbol'].unique():
    mask = agg['symbol'] == sym
    s = agg.loc[mask, 'sentiment_mean']
    m = s.expanding(min_periods=1).mean()
    sd = s.expanding(min_periods=1).std(ddof=0)
    agg.loc[mask, 'sentiment_zscore'] = ((s - m) / sd.replace(0, pd.NA)).fillna(0.0)

date_str = '$DATE'
out = Path('data_cache/market_data/daily/news_sentiment_daily') / f'date={date_str}'
out.mkdir(parents=True, exist_ok=True)
agg.to_parquet(out / 'data.parquet')
print(f'Saved: {len(agg)} rows, {agg[\"symbol\"].nunique()} stocks')
"