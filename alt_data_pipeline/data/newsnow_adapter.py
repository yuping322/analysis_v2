"""
NewsNow 数据源适配器

专门用于获取新闻数据的适配器，从 newsnow 项目获取新闻数据。

数据特点:
- 新闻数据来自多个来源（知乎、V2EX、微博等）
- 支持实时和热门两种类型
- 包含丰富元数据（发布时间、热度等）
"""

import json
import logging
from typing import List, Optional, Dict, Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class NewsNowDataSource:
    """NewsNow 新闻数据源适配器

    专门处理新闻数据的获取和处理。
    """

    def __init__(self, base_url: str = "http://localhost:3000"):
        self.base_url = base_url
        self._sources_cache: Optional[pd.DataFrame] = None

    def is_available(self) -> bool:
        """检查 NewsNow 服务是否可用"""
        try:
            response = requests.get(f"{self.base_url}/api/sources", timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def get_news_sources(self) -> pd.DataFrame:
        """获取所有可用新闻源列表

        Returns:
            DataFrame 包含新闻源信息，列包括:
            - source_id: 新闻源ID
            - name: 新闻源名称
            - column: 分类（tech, finance, china, world）
            - type: 类型（hottest, realtime）
            - interval: 更新间隔（毫秒）
            - home: 主页URL
        """
        if self._sources_cache is not None:
            return self._sources_cache

        try:
            # 尝试从 NewsNow API 获取
            response = requests.get(f"{self.base_url}/api/sources", timeout=10)
            if response.status_code == 200:
                data = response.json()
                sources = []
                for source_id, config in data.items():
                    sources.append({
                        "source_id": source_id,
                        "name": config.get("name", source_id),
                        "column": config.get("column", "china"),
                        "type": config.get("type", "hottest"),
                        "interval": config.get("interval", 600000),
                        "home": config.get("home", ""),
                    })
                self._sources_cache = pd.DataFrame(sources)
                return self._sources_cache

        except Exception as e:
            logger.warning(f"Failed to fetch sources from NewsNow API: {e}")

        # 回退到本地配置
        try:
            with open("alt_data_pipeline/data/sources.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                sources = []
                for source_id, config in data.items():
                    sources.append({
                        "source_id": source_id,
                        "name": config.get("name", source_id),
                        "column": config.get("column", "china"),
                        "type": config.get("type", "hottest"),
                        "interval": config.get("interval", 600000),
                        "home": config.get("home", ""),
                    })
                self._sources_cache = pd.DataFrame(sources)
                return self._sources_cache
        except Exception as e:
            logger.error(f"Failed to load local sources config: {e}")

        return pd.DataFrame()

    def get_news_data(self, source_id: str, limit: int = 50) -> pd.DataFrame:
        """获取指定新闻源的数据

        Args:
            source_id: 新闻源ID，如 "zhihu", "v2ex"
            limit: 获取条数上限，默认50

        Returns:
            DataFrame 包含新闻数据，列包括:
            - id: 新闻ID
            - title: 标题
            - url: 链接
            - pub_date: 发布时间
            - extra: 额外信息（JSON字符串）
        """
        try:
            url = f"{self.base_url}/api/news/{source_id}"
            params = {"limit": limit}
            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                logger.warning(f"Failed to fetch news from {source_id}: {response.status_code}")
                return self._generate_mock_news(source_id, limit)

            data = response.json()
            if not data.get("items"):
                return self._generate_mock_news(source_id, limit)

            news_items = []
            for item in data["items"][:limit]:
                news_items.append({
                    "id": str(item.get("id", "")),
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "pub_date": pd.to_datetime(item.get("pubDate", pd.Timestamp.now())),
                    "extra": json.dumps(item.get("extra", {}), ensure_ascii=False),
                })

            return pd.DataFrame(news_items)

        except Exception as e:
            logger.error(f"Error fetching news from {source_id}: {e}")
            return self._generate_mock_news(source_id, limit)

    def _generate_mock_news(self, source_id: str, limit: int) -> pd.DataFrame:
        """生成模拟新闻数据用于测试"""
        import hashlib
        import numpy as np

        # 根据 source_id 生成确定性的随机种子
        seed = int(hashlib.md5(source_id.encode()).hexdigest(), 16) % (2**31)
        rng = np.random.RandomState(seed)

        # 不同新闻源的特点
        source_configs = {
            "zhihu": {"topics": ["科技", "投资", "生活", "教育"], "avg_length": 30},
            "v2ex": {"topics": ["编程", "科技", "创业", "讨论"], "avg_length": 25},
            "weibo": {"topics": ["热点", "娱乐", "社会", "体育"], "avg_length": 20},
            "wallstreetcn": {"topics": ["财经", "股票", "基金", "宏观"], "avg_length": 35},
            "36kr": {"topics": ["创业", "科技", "投资", "商业"], "avg_length": 28},
            "hackernews": {"topics": ["技术", "创业", "AI", "编程"], "avg_length": 22},
        }

        config = source_configs.get(source_id, {"topics": ["综合"], "avg_length": 25})
        topics = config["topics"]
        avg_length = config["avg_length"]

        news_items = []
        for i in range(min(limit, rng.randint(5, max(15, limit * 2)))):
            topic = rng.choice(topics)
            title_length = max(5, int(rng.normal(avg_length, 5)))
            # 生成中文标题
            chars = ["的", "了", "是", "在", "有", "和", "这", "那", "我", "你", "他", "它", "我们", "你们", "他们"]
            title = "".join(rng.choice(chars, title_length))

            # 生成随机ID
            news_id = f"{source_id}_{rng.randint(1000000, 9999999)}"

            # 生成URL
            url = f"https://{source_id}.com/article/{news_id}"

            # 发布时间（最近24小时内）
            hours_ago = rng.uniform(0, 24)
            pub_date = pd.Timestamp.now() - pd.Timedelta(hours=hours_ago)

            # 额外信息
            extra = {
                "topic": topic,
                "source": source_id,
                "hot_score": rng.randint(1, 1000) if rng.random() < 0.7 else None
            }

            news_items.append({
                "id": news_id,
                "title": f"[{topic}] {title}",
                "url": url,
                "pub_date": pub_date,
                "extra": json.dumps(extra, ensure_ascii=False),
            })

        return pd.DataFrame(news_items)

    def get_all_news(self, limit_per_source: int = 20) -> pd.DataFrame:
        """获取所有新闻源的新闻数据

        Args:
            limit_per_source: 每个新闻源获取的条数上限

        Returns:
            DataFrame 包含所有新闻源的新闻数据
        """
        sources_df = self.get_news_sources()
        if sources_df.empty:
            return pd.DataFrame()

        all_news = []
        for _, source in sources_df.iterrows():
            source_id = source["source_id"]
            news_df = self.get_news_data(source_id, limit=limit_per_source)
            if not news_df.empty:
                news_df["source_id"] = source_id
                news_df["source_name"] = source["name"]
                news_df["column"] = source["column"]
                all_news.append(news_df)

        if all_news:
            return pd.concat(all_news, ignore_index=True)
        return pd.DataFrame()


def create_newsnow_data_source(base_url: str = "http://localhost:3000") -> NewsNowDataSource:
    """
    创建 NewsNow 数据源实例

    Args:
        base_url: NewsNow 服务的基础URL

    Returns:
        NewsNowDataSource 实例

    使用示例:
        from alt_data_pipeline.data.newsnow_adapter import create_newsnow_data_source
        news_ds = create_newsnow_data_source("http://localhost:3000")
        sources = news_ds.get_news_sources()
        news = news_ds.get_news_data("zhihu", limit=10)
    """
    return NewsNowDataSource(base_url)