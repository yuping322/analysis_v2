# CLI 参数参考手册

> **日期**: 2026-07-03  
> **域**: data, factor, eval, mine, backtest, timing, market, research, viz, theme, attribution

---

## data 域 — 数据管理

```
data meta                          # 发现：列出数据源/方法
data fetch                         # 获取数据
  --type TYPE                      #   数据类型 (stock_daily, north_money, ...)
  --auto                           #   自动补全模式
  --years YEARS                    #   自动补全年数 (默认 3)
  --symbols SYMBOLS                #   逗号分隔股票代码
  --source SOURCE                  #   数据源名称
  --start/--end                    #   日期范围
  --timeout TIMEOUT                #   数据源调用超时(秒), 默认10
  --test                           #   测试所有适配器连通性
  --list-tables                    #   列出所有可用表
data sync [{daily,bulk,all}]       # 同步数据
  --dry-run                        #   预览下载计划
  --workers                        #   并发数
  --background/--timeout           #   后台任务
data qa                            # 质量检查
  availability                     #   检查数据源可用性
  quality [--samples N]            #   五维数据质量评分卡
  validate                         #   数据质量定时校验
  compare                          #   多源交叉对比
  spot-check                       #   随机数据抽查
  scan                             #   扫描所有表的 null 率
  inventory                        #   缓存清单与健康检查
data backfill                      # 回填因子 parquet 缺失列
  --dry-run                        #   仅预览
  --year YEAR                      #   指定基准年份
data auto-update                   # 智能增量更新（只补缺失日期）
  --daily-only                     #   只处理日频表
  --workers                        #   并发数 (默认 4)
data pool pool_name                # 查看股票池成分股
  --date DATE                      #   日期 YYYY-MM-DD
```

## factor 域 — 因子管理

```
factor list                        # 列出因子
  --categories                     #   按分类列出 (48分类)
  --category CATEGORY              #   指定分类 (momentum/volume/...)
  --cache/--date/--start/--end     #   查看缓存因子
  --audit                          #   审计注册/别名/parquet 状态
  --status                         #   缓存状态概览
factor info name                   # 因子详情 (名称/别名/表达式/参数)
  --json                           #   JSON 格式输出
factor eval                        # 因子全面评估
  --factors FACTORS                #   逗号分隔因子名
  --expr/--expr-file               #   表达式评估
  --quick                          #   快速模式 (IC + 分组收益)
  --full                           #   完整评估 (含稳定性+对比+相关性)
  --stability                      #   多年滚动 IC_IR
  --compare                        #   商业数据对比
  --correlation                    #   因子间相关性
  --skip-returns                   #   跳过收益分析
  --start/--end/--date             #   日期范围
  --periods                        #   远期收益周期
  --workers                        #   并行 worker 数 (默认 4)
  --chunk-days                     #   按日期分块评估
factor pool                        # 因子池 (向量化算90+因子)
  --start/--end                    #   日期范围
  --min-dates/--min-stocks         #   最低要求
  --cache-dir/--output-dir
factor composite                   # 因子组合: 聚类去重+枚举寻优
factor api                         # FactorAPI 实时查询
factor series                      # 单因子时序
factor expr                        # 表达式引擎 (compile/compute/functions)
factor cluster                     # 因子聚类选股
factor full-report                 # 单因子完整报告 (评估+回测+Plotly)
factor factor-batch                # 因子离线批量计算 (新引擎)
factor external                    # 外部因子导入与管理
```

## eval 域 — 因子评估

```
eval run                           # 因子全面评估
  --factors FACTORS                #   逗号分隔因子名 (如 price_1m,volume_1m)
  --quick                          #   快速评估模式
  --full                           #   完整评估 (稳定性+对比+相关性)
  --stability                      #   多年滚动 IC_IR
  --compare                        #   商业数据对比
  --correlation                    #   因子间相关性
  --skip-returns                   #   跳过收益分析
  --expr/--expr-file               #   表达式评估
  --start/--end/--date             #   日期范围
  --periods                        #   远期收益周期
  --workers                        #   并行 worker 数
  --chunk-days                     #   按日期分块评估
eval eval-by-index                 # 按指数分组评估
eval full-report                   # 单因子完整报告
eval html-report                   # 交互式 HTML 因子报告 (Plotly)
eval tear-sheet                    # 因子 Tear Sheet
eval dedup                         # 因子去重
  --threshold                      #   相关性阈值 (默认 0.7)
  --full                           #   全量: 构建面板+IC去重
```

## mine 域 — 因子挖掘

```
mine run                           # GA挖掘→去重→注册 (全自动闭环)
  --population                     #   GA 种群大小 (默认 30)
  --generations                    #   GA 进化代数 (默认 5)
  --top-k                          #   保留 Top-K (默认 5)
  --horizon                        #   预测周期 T+N (默认 1)
  --corr-threshold                 #   相关性去重阈值 (默认 0.7)
  --start/--end                    #   日期范围
  --symbols                        #   最大股票数 (默认 200)
mine eval                          # 评估因子表达式文件
  --factor-file                    #   表达式文件路径
  --start/--end                    #   日期范围 (必填)
  --max-factors                    #   最大评估数
  --backtest                       #   同时执行回测
  --direction                      #   long/short/long_short
  --quantiles                      #   分位数组数
mine champions                     # 列出冠军因子 / 执行回测
  --top                            #   Top N
  --backtest                       #   执行回测
  --start/--end                    #   回测日期范围
  --direction                      #   long/short
  --n-quantiles                    #   分档数
  --commission/--capital
mine explore                       # GA 网格搜索 x 多期 OOS 验证
  --dry-run                        #   预览
  --parallel                       #   并行度
mine validate                      # Walk-forward: 训练->OOS验证
mine ensemble                      # 低相关因子组合回测
mine ml                            # ML 因子组合训练 (LightGBM)
  --train-end/--test-end           #   训练/测试截止日期
  --n-estimators                   #   树数量
  --learning-rate                  #   学习率
  --max-depth                      #   最大深度
  --min-samples-leaf               #   叶节点最小样本数
mine full                          # 完整管道: weekly->explore->validate->ensemble->ml->report
mine ga                            # GA 探索实验管理
mine lab                           # 非 ML A+ 因子挖掘
  run/eval/list/promote/backtest/report  # 6个子命令
```

## backtest 域 — 回测

```
backtest run                       # 回测运行
  --mode                           #   single/batch/compare/walkforward/strategy/regime-timing
  --factor/-s                      #   因子 (单因子用 --factor, 多因子用 --factors)
  --pool                           #   股票池 (HS300/ZZ500/ZZ800/...)
  --start/--end                    #   日期范围
  --direction                      #   long/short/both
  --n-quantiles                    #   分档数
  --commission/--capital           #   交易成本/初始资金
  --benchmark                      #   基准
  --factor1/--factor2              #   对比回测
  --train/--test                   #   walkforward 训练/测试区间
  --strategy-name                  #   策略回测
  --output-dir                     #   输出目录
backtest optimize                  # 组合优化
  --method                         #   mean_variance/risk_parity/black_litterman
backtest analyze                   # 组合分析
backtest risk                      # 风控分析 (凯利公式)
backtest report                    # 生成回测 Markdown 报告
backtest strategy-a                # Strategy A: 质量多因子组合选股/回测
```

## market 域 — 市场分析

```
market state                       # 市场状态报告
  report                           #   当前状态报告
  run                              #   完整市场状态验证
market assess                      # 市场评估
  --chart                          #   生成可视化图
  --no-summary                     #   跳过详细日志
market dims                        # 标准化市场评估
  --preset {4d,8d,15d,18d,all,active}  # 预设维度集
  --presets                        #   列出可用预设
  --start/--end                    #   日期范围
  --quiet                          #   静默模式
  --no-summary                     #   不打印摘要
market news                        # 新闻分析
  discover-concepts                #   LLM 概念发现
  sector-rank                      #   板块排名 (-date/-level/-top)
  concept-heat                     #   概念热度 (-date/-concepts/-top)
market score                       # 评分 (ETF/主动基金/组合评估/拥挤度)
market sentiment                   # 情绪周期截面验证
market sentiment-real              # 情绪周期真实数据验证
```

## 其他域

```
research                           # 因子研究
  html-report [-factor] [-no-backtest]  # 交互式 HTML 报告
  tear-sheet [-factor]             # 因子 Tear Sheet
  dedup [--threshold]              # 因子去重 (IC相关性)

viz chart                          # 生成图表

theme                              # 主题验证系统
  verify                           #   运行主题验证管线 (5 阶段)
  list                             #   列出所有注册主题

attribution                        # 成败归因
  record                           #   从 JSON 文件批量导入判断
  verify                           #   计算事后验证结果
  report                           #   生成归因 Markdown 报告

timing                             # 择时引擎
  scan/live/calibrate/golden/replay/signal
```

## 通用参数

所有命令支持：
- `--background` — 后台任务提交 (返回 task_id)
- `--timeout TIMEOUT` — 后台任务超时秒数 (默认 7200)
- `--json` — JSON 格式输出
- `--help` — 查看帮助
