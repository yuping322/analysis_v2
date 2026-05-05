# signalos/ — 信号监控与报警系统

## TL;DR

> **核心目标**：在 analysis_v2 的 120 个信号基础上，构建独立的监控 + 报警系统。
> 
> **交付物**：
> - `signalos/` 独立包（根目录，不修改 analysis_v2）
> - 日常扫描、持仓监控、报警推送三大功能
> - 可配置的报警规则引擎，支持钉钉/微信/邮件
> 
> **状态**：PLANNING ONLY — 不进行实现

---

## 1. 为什么独立在根目录

| 因素 | 说明 |
|------|------|
| **非核心依赖** | 监控是"消费端"，analysis_v2 是"生产端"。不应耦合 |
| **独立部署** | 监控可能部署在云服务器上（crontab），analysis_v2 在本地开发 |
| **独立配置** | 监控需要自己的配置：钉钉token、邮箱密码、监控股票列表 |
| **版本独立** | 监控系统可能有自己的迭代节奏，不应捆绑 |

---

## 2. 系统架构

```
signalos/
├── __init__.py                  # 版本号
├── config.py                    # 配置加载（YAML/JSON + 环境变量）
│
├── scanner/                     # 扫描层 — 何时扫什么
│   ├── __init__.py
│   ├── daily.py                 # 收盘后全市场异动扫描
│   ├── portfolio.py             # 持仓股票深度扫描
│   ├── market_snapshot.py       # 市场全局状态快照
│   └── scheduler.py            # 定时调度（兼容 crontab + 内置循环）
│
├── engine/                      # 引擎层 — 信号 → 事件
│   ├── __init__.py
│   ├── runner.py                # 核心执行器：加载信号 → 跑数据 → 输出事件
│   ├── state.py                 # 状态存储：记录上次信号，检测变化
│   └── rules.py                 # 报警规则引擎（规则 = 条件 + 阈值 + 动作）
│
├── alert/                       # 报警层 — 怎么通知
│   ├── __init__.py
│   ├── formatter.py             # 消息格式化（异常列表 → Markdown/纯文本）
│   ├── channels.py              # 钉钉机器人 / 微信 / 邮件 / 本地日志
│   └── dedup.py                 # 去重：同一信号连续5天不重复报警
│
├── cli.py                       # CLI 入口
├── config.yaml                  # 默认配置模板
└── README.md                    # 使用文档
```

---

## 3. 数据流

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  scanner/    │────▶│   engine/    │────▶│   alert/     │
│  (数据获取)   │     │  (信号→事件)  │     │  (推送通知)   │
└──────────────┘     └──────┬───────┘     └──────────────┘
                            │
                     ┌──────▼───────┐
                     │  state/      │
                     │  (跨天记忆)   │
                     └──────────────┘
```

**扫一次完整流程**：
1. `scanner/daily.py` 从配置读取股票池（或全市场），调用 `DataSourceContext` 获取当日数据
2. `engine/runner.py` 对每只股票运行配置的监控信号集
3. `engine/rules.py` 检查每条 signal 输出是否触发报警规则
4. `engine/state.py` 对比上次运行结果，标记"新出现"、"已消失"、"持续中"
5. `alert/formatter.py` 将异常事件列表格式化成消息
6. `alert/channels.py` 通过钉钉/微信/邮件推送给用户
7. `alert/dedup.py` 记录已推送的事件，避免重复骚扰

---

## 4. 各模块详细设计

### 4.1 config.py — 统一配置

```python
class MonitorConfig:
    """监控全局配置，从 config.yaml + 环境变量加载"""
    
    # 数据源
    data_source: str = "eastmoney"     # akhare / tushare / eastmoney
    
    # 扫描对象
    watchlist: List[str]               # 持仓股票列表 或 "ALL"
    index_code: str = "000300"         # 市场指数代码
    
    # 扫描频率
    daily_scan_enabled: bool = True
    intraday_scan_enabled: bool = False  # 盘中扫描（需要分钟数据）
    scan_hour: int = 16                 # 收盘后16:00扫描
    scan_minute: int = 0
    
    # 报警规则
    rules: List[RuleConfig]             # 规则列表
    max_alerts_per_scan: int = 50       # 每次最多推送条数
    dedup_window_days: int = 5          # 去重窗口
    
    # 通知渠道
    dingtalk_webhook: Optional[str]     # 钉钉机器人hook
    wechat_bot_key: Optional[str]       # 企业微信bot key
    email_smtp: Optional[EmailConfig]   # 邮件配置
    local_log_path: str = "logs/monitor.log"
```

### 4.2 scanner/daily.py — 全市场异动扫描

```python
class DailyScanner:
    """
    每天收盘后扫描一次，找出当天最值得关注的股票。
    
    运行哪些信号（轻量级，单只<10ms）：
    - VolumeBreakoutSignal(20) → 放量
    - VolumeClimaxSignal(20) → 量能异动
    - GapUpSignal / GapDownSignal → 跳空
    - HighLowSignal(60) → 60日新高
    - ThreeWhiteBlackSignal → 三连阳/阴
    - BreakoutSignal(20) → 价格突破
    - BollingerBreakoutSignal(20) → 布林突破
    - DojiSignal → 十字星
    - HammerSignal → 锤头
    
    输出：
    - 每日异动Top 10（按信号强度排序）
    - 每个异动的触发信号类型和方向
    """
```

### 4.3 scanner/portfolio.py — 持仓深度扫描

```python
class PortfolioWatcher:
    """
    对用户持仓股票做深度分析（每只跑50+信号）。
    
    运行哪些信号（完整信号集）：
    - 趋势类：MACross, EMACross, ADXTrend, SuperTrend, Ichimoku
    - 反转类：RSISignal, KDJSignal, WRSignal, CCISignal, BIASExtreme
    - 背离类：RSIDivergenceSignal, MACDDivergenceSignal
    - 成交量：MFIExtreme, CMFSignal, OBVDivergence
    - 形态类：全部12个candlestick信号
    - 基本面：PERatio, PBRatio, ROEExtreme, PEG
    
    输出：
    - 每只股票的综合评分（加权投票）
    - 信号变化："昨日buy→今日sell"的告警
    - 基本面异动："PE从20%分位突破到80%分位"
    """
```

### 4.4 scanner/market_snapshot.py — 市场全景

```python
class MarketSnapshotter:
    """
    全局市场状态（不需要逐股扫描）。
    
    运行哪些信号（市场级）：
    - VIXStyleSignal → 恐慌指数
    - AdvanceDeclineSignal → 涨跌比
    - McClellanOscSignal → 麦克连指标
    - StocksAboveMASignal → 站上均线比例
    - MarketBreadthThrust → 宽度推力
    - NewHighLowRatioSignal → 新高新低比
    - CrowdingRatioSignal → 拥挤度
    - GISISignal → 投资者情绪
    - FedModelSignal → 股债性价比
    
    输出：
    - 今日市场状态标签："强势市场 / 震荡偏弱 / 恐慌下跌"
    - 各指标数值 + 历史分位数
    - 异常值标注（如拥挤度 > 90% 分位）
    """
```

### 4.5 engine/runner.py — 核心执行器

```python
class SignalRunner:
    """管理信号加载、数据获取、信号执行、事件收集"""
    
    def __init__(self, config: MonitorConfig):
        self.config = config
        self.data_source = self._init_data_source()
        self.signals = self._load_signals()
        self.state = SignalState()
        self.rules = RuleEngine(config.rules)
    
    def run_daily_scan(self, date=None) -> List[AlertEvent]:
        """执行一次日常扫描"""
        ...
    
    def run_portfolio_scan(self, date=None) -> List[AlertEvent]:
        """执行一次持仓扫描"""
        ...
    
    def run_market_snapshot(self, date=None) -> MarketReport:
        """执行一次市场快照"""
        ...
```

### 4.6 engine/state.py — 状态存储

```python
class SignalState:
    """
    跨天记忆：记录每次运行的信号结果，用于：
    1. 检测信号方向变化（buy → sell 告警）
    2. 检测新信号出现（昨天没有，今天有）
    3. 去重（连续多天同一信号不重复告警）
    
    存储方式：本地 SQLite 或 JSON 文件
    """
    
    def save(self, date, symbol, signal_name, direction, strength):
        """保存一次信号结果"""
    
    def get_last(self, symbol, signal_name) -> Optional[SignalRecord]:
        """获取上次记录"""
    
    def has_changed(self, symbol, signal_name, current_direction) -> bool:
        """方向是否发生了改变"""
    
    def is_new(self, symbol, signal_name) -> bool:
        """是否是新出现的信号"""
```

### 4.7 engine/rules.py — 规则引擎

```python
class RuleEngine:
    """
    规则 = 条件(condition) + 严重级别(severity) + 动作(action)
    
    规则类型：
    1. 信号触发规则：某信号在某股票上触发 → 告警
    2. 方向变化规则：信号由buy变sell → 告警
    3. 强度阈值规则：信号强度 > 0.8 → 告警
    4. 复合规则：多信号共振 → 告警
    5. 异常数值规则：PE分位 > 90% → 告警
    6. 市场状态规则：拥挤度 > 60% → 告警
    
    severity: info / warning / critical
    - info: 仅记录日志
    - warning: 推送到钉钉/微信
    - critical: 推送 + 邮件
    """
```

```yaml
# config.yaml 中的规则定义示例
rules:
  - name: "持仓信号反转"
    condition: "signal_direction_changed"
    severity: critical
    
  - name: "新高突破"
    condition: "signal_triggered"
    signal: "new_high_low"
    symbol_filter: "watchlist"
    severity: warning
    
  - name: "RSI极端超卖"
    condition: "signal_strength_above"
    signal: "rsi_signal"
    threshold: 0.8
    direction: "buy"
    severity: info
    
  - name: "放量下跌"
    condition: "composite"
    signals: ["volume_climax", "breakout"]
    must_agree: 2
    severity: critical
    
  - name: "拥挤度过高"
    condition: "market_state"
    indicator: "crowding_ratio"
    threshold: 60
    severity: warning
```

### 4.8 alert/ — 报警推送

```python
# alert/channels.py
class DingTalkChannel:
    """钉钉机器人通知"""
    def send(self, title: str, content: str, severity: str):
        ...

class WeChatWorkChannel:
    """企业微信通知"""
    ...

class EmailChannel:
    """邮件通知"""
    ...

# alert/formatter.py  
class AlertFormatter:
    """格式化告警消息"""
    def format_daily_report(self, scan_results, market_report) -> str:
        """生成每日报告（Markdown格式）"""
        ...

# alert/dedup.py
class Deduplicator:
    """告警去重"""
    def should_alert(self, symbol, signal_name) -> bool:
        """最近N天内同一信号是否已告警过"""
        ...
```

### 4.9 cli.py — 命令行入口

```python
# 用法
python -m signalos.cli scan              # 执行一次全量扫描
python -m signalos.cli watch             # 启动循环监控（每N分钟）
python -m signalos.cli report            # 生成今日报告
python -m signalos.cli backtest --days 30 # 回放过去30天的监控
python -m signalos.cli test              # 测试报警通道是否正常
```

---

## 5. 配置示例

```yaml
# signalos/config.yaml
data_source: eastmoney
watchlist:
  - "000001.SZ"   # 平安银行
  - "600519.SH"   # 贵州茅台
  - "300750.SZ"   # 宁德时代

scan:
  daily_scan_enabled: true
  daily_scan_hour: 16
  portfolio_scan_enabled: true
  market_snapshot_enabled: true

alerts:
  dingtalk_webhook: "https://oapi.dingtalk.com/robot/send?access_token=xxx"
  max_per_scan: 20
  dedup_window_days: 3

rules:
  - name: "信号反转告警"
    condition: "signal_direction_changed"
    severity: critical
  - name: "基本面异常"
    condition: "signal_strength_above"
    signal: "pe_percentile"
    threshold: 0.8
    severity: warning
```

---

## 6. 部署方式

### 方式A：Crontab（最简单）
```bash
# 每天16:00跑一次
0 16 * * 1-5 cd /path/to/project && python -m signalos.cli scan >> logs/monitor.log 2>&1
```

### 方式B：Docker 容器（推荐）
```dockerfile
FROM python:3.12
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "-m", "signalos.cli", "watch"]
```

### 方式C：Systemd 服务（生产级）
```ini
[Unit]
Description=SignalOS Monitor
After=network.target

[Service]
Type=simple
User=monitor
WorkingDirectory=/opt/signalos
ExecStart=/opt/signalos/venv/bin/python -m signalos.cli watch
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

---

## 7. 与 analysis_v2 的集成点

```python
# signalos/engine/runner.py 中的关键集成代码

from analysis_v2.signals import (
    SignalDetector,
    # 监控信号子集...
)
from analysis_v2.data.abstract_data_source import DataSourceContext

class SignalRunner:
    def _init_data_source(self):
        """根据配置初始化数据源"""
        from analysis_v2.data.eastmoney_adapter import EastMoneyAdapter
        # 或 akshare_adapter, tushare_adapter
        adapter = EastMoneyAdapter()
        DataSourceContext.set_data_source(adapter)
        return adapter
    
    def _load_signals(self):
        """加载配置中指定的监控信号"""
        detector = SignalDetector()
        # 只加载轻量级信号用于全市场扫描
        for sig in self.config.daily_scan_signals:
            detector.register(sig)
        return detector
```

**analysis_v2 不需要任何修改**。signalos 只依赖它的公开 API：
- `DataSourceContext` — 数据源单例
- `SignalDetector` — 信号注册和执行
- 各个信号类 — `MACrossSignal`, `RSISignal` 等

---

## 8. 实现计划

| Phase | 内容 | 文件 | 预计工作量 |
|-------|------|------|-----------|
| P1 | `config.py` + `cli.py` | 2 | 配置加载 + CLI入口 |
| P2 | `scanner/` 全部 | 4 | 数据获取 + 三种扫描 |
| P3 | `engine/` 全部 | 3 | 执行器 + 状态 + 规则 |
| P4 | `alert/` 全部 | 4 | 格式化 + 渠道 + 去重 |
| P5 | `config.yaml` + `README.md` | 2 | 默认配置 + 文档 |

---

## 9. 关键设计决策

| 决策点 | 选择 | 原因 |
|--------|------|------|
| 状态存储 | SQLite 本地文件 | 无外部依赖，部署简单 |
| 规则引擎 | 配置驱动（YAML） | 非技术人员也能改规则 |
| 定时调度 | crontab 优先，内置循环备选 | 先简单，后复杂 |
| 报警去重 | 基于 (symbol, signal_name, date) 的MD5 | 避免刷屏 |
| 消息格式 | Markdown（钉钉/微信都支持） | 格式统一 |
| 配置方式 | YAML + 环境变量 | YAML可读，环境变量覆盖敏感信息 |
