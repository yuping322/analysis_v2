# ADR (Architecture Decision Records)

本目录收录**已决策**的架构决策记录。调研档请放 `docs/research/`，进度台账请放
`docs/research/` 或 `docs/plans/`。

## 编号规则

- 文件名 `NNNN-slug.md`，`NNNN` 从 `0001` 起严格递增
- 落盘前先 `ls docs/adr/` 取最大号 +1，**禁止重号**
- 编号一被占用即永久占用，即使决策被废弃也不回收 —— 旧 ADR 标
  `Superseded by ADR-NNNN`，新 ADR 起新号

## 状态语义

每个 ADR 顶部必须有 `状态` 字段，取值限定下列之一：

| 状态 | 含义 |
|---|---|
| `已采纳` / `Accepted` | 已决策、开始或完成实施 |
| `已实施` | 已采纳且实施完成（含验收） |
| `Proposed` | **不应出现在本目录** —— 改放 `docs/research/<topic>_YYYYMMDD.md` |
| `Superseded by ADR-NNNN` | 被后续 ADR 替代，本文件保留作为历史 |
| `Deprecated` | 决策失效但未被明确替代 |

> 「Proposed」调研档请放 `docs/research/` 而非本目录。本目录的 ADR 都是
> "已决策、准备或正在执行"的状态记录，不是"待用户拍板"的进度台账。

## 已收录 ADR

| # | 主题 | 状态 |
|---|---|---|
| 0001 | 组件组合架构 | 已采纳 |
| 0002 | Rebalance Sample Mode for Long/Short Backtest | 已采纳 |
| 0003 | 策略层归一与直线分层 | 已实施 |
| 0004 | 策略统一可比化 | 已实施 |
| 0005 | 回测执行核心收敛 | 已实施 |
| 0006 | api 门面与 qsearch 消费契约 | 已实施 |
| 0007 | 策略的唯一形态是 strategies/protocol.Strategy | 已采纳 |
| 0008 | 错误处理判据（含 OPEN 项） | 已采纳（OPEN 待填） |
| 0009 | ml 定位收敛：独立分数工厂 + 文件契约 + 策略零耦合 | 已采纳 |
| 0010 | call_auction 路由归属 | 已采纳 |
| 0011 | 数据适配层与下载层的边界 | 已采纳 |
| 0012 | qsearch parity contract — execute_weights 对照验证 | 已采纳 |
| 0013 | 派生数据层（Derived Tier）—— 衍生列是数据不是因子 | 草案（待采纳） |
| 0014 | 项目定位收敛为「单策略研究平台」 | 已采纳 |

## 新写 ADR 前的判据

只当三件事**同时成立**才写 ADR（抄自 domain-modeling skill）：

1. **难以回退** —— 改主意成本显著
2. **没有上下文会显得反常** —— 未来读者会问"为什么这么做"
3. **真正的折衷** —— 存在多个真实备选，因为具体理由选了其中之一

不满足任一条 → 不写 ADR，写代码注释或 docs/research/ 即可。
