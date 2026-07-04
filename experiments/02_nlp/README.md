# 02_nlp — NLP 因子

**大白话**：机器每天读几万条新闻和社交媒体，判断大家都在夸哪些股票、骂哪些股票。没有新闻就看成交量有没有突然异常放大。
- nlp_news_tfidf_proxy：新闻里被密集讨论的股票（正面负面都算，有人关注就是冲击）
- nlp_lexicon_sentiment_proxy：新闻里被夸的股票得分高，被骂的得分低

## 插件列表

### nlp_news_tfidf_proxy — 新闻话题冲击因子

- **核心算法**: 读取 panel 的 `news_text` 列，用 sklearn 的 `TfidfVectorizer`（max_features=128, ngram=(1,2)）将文本转为 TF-IDF 矩阵，再用 `TruncatedSVD`（LSA, n_components=5）降维，取第一主成分作为每只股票每日的"话题冲击"得分 → `cs_rank`。
- **无文本兜底**: 取 `|z(turnover)|`（换手率异常）作为冲击代理。
- **为什么 expression 做不了**: 表达式引擎不支持 sklearn 的向量化器 + SVD 矩阵分解，这些操作依赖外部库的 `fit_transform` 和词汇表构建。

### nlp_lexicon_sentiment_proxy — 词典情感得分因子

- **算法 A（有文本）**: `TfidfVectorizer` 将 `text_blob` 向量化 → 在词空间中查找内置金融情感词典（中英文积极/消极词汇）→ 计算每个文档的 TF-IDF 加权情感净得分 → `cs_rank`。
- **算法 B（无文本兜底）**: 用价格加速度（对数价格的二阶导）拟合情绪代理 → `cs_rank`。文献依据：Antweiler & Frank (2004)。
- **为什么 expression 做不了**: 需要 sklearn 向量化 + 词汇表索引查找（`vec.vocabulary_`），表达式引擎无法做词典匹配和稀疏矩阵操作。
