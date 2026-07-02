# Settings Merge Preview（待合入，未合入）

> 日期：2026-07-01
> 状态：**未合入**。本文件仅展示若按 `docs/claude_settings_patch.md` 合入将发生的变更。
> 用途：让你在合入前看清完整 diff，确认 OK 再合并。
> 关联文件：
> - 当前状态：`.claude/settings.local.json`（55 allow / 0 deny）
> - 待合入补丁：`docs/claude_settings_patch.md`
> - v2 计划：`docs/task_automation_plan_20260701.md` §3.4

## TL;DR

| 维度 | 现状 | 合并后 | 变化 |
|---|---|---|---|
| `permissions.allow` 条数 | 55 | ~82 | +27（其中 7 条已存在，去重） |
| `permissions.deny` 条数 | 0（字段不存在） | 24 | +24（新增字段） |
| 14 域 broad 模式覆盖 | 3/14（data / factor / factor-batch） | 14/14 | +11 |
| 危险命令防御 | 0 条 deny | 24 条 deny | 全新拦截 |
| 影响 Claude Code runtime 行为 | 否 | 是 | 首次合入需手动 |

## 一、当前状态（snapshot）

```jsonc
{
  "permissions": {
    "allow": [
      // 55 条具体命令授权
      // 3 条是 broad 模式：data / factor / factor-batch
      // 0 条 deny
    ]
  }
}
```

**结构**：
- 单层 `permissions.allow`
- 无 `permissions.deny` 字段
- 大量 `Bash(python -c '...')` 一行式查询（一次性，48+ 条）
- 少量 `Bash(analysis-v2 <domain> *)`（3 条）

## 二、合并后状态（preview）

```jsonc
{
  "permissions": {
    "allow": [
      // ── v2 patch 新增（27 条去重后）──
      "Bash(analysis-v2 pool *)",          // NEW
      "Bash(analysis-v2 signal *)",        // NEW
      "Bash(analysis-v2 backtest *)",      // NEW
      "Bash(analysis-v2 timing *)",        // NEW
      "Bash(analysis-v2 research *)",      // NEW
      "Bash(analysis-v2 ml *)",            // NEW
      "Bash(analysis-v2 viz *)",           // NEW
      "Bash(analysis-v2 evaluation *)",    // NEW
      "Bash(analysis-v2 external *)",      // NEW
      "Bash(analysis-v2 alpha-lab *)",     // NEW
      "Bash(analysis-v2 news *)",          // NEW
      "Bash(analysis-v2 unified *)",       // NEW
      "Bash(analysis-v2 cli-test *)",      // NEW
      "Bash(analysis-v2 agent *)",         // NEW
      // ── uv 入口 ──
      "Bash(uv run analysis-v2 *)",        // NEW
      "Bash(uv run python -m analysis_v2.cli *)",  // NEW
      // ── help / status ──
      "Bash(analysis-v2 --help)",
      "Bash(analysis-v2 <domain> --help)",
      "Bash(analysis-v2 <domain> <sub> --help)",
      "Bash(analysis-v2 factor list *)",
      "Bash(analysis-v2 data meta *)",
      "Bash(analysis-v2 task status *)",
      // ── 后台任务 ──
      "Bash(analysis-v2 * --background)",
      "Bash(analysis-v2 * --timeout *)",
      // ── 结果读取 ──
      "Bash(cat data_cache/temp/**)",
      "Bash(ls data_cache/temp/**)",
      "Bash(jq data_cache/temp/**)",
      // ── 静态检查（mypy 是新加）──
      "Bash(mypy analysis_v2/)",           // NEW
      // ── 以下为现有 55 条保持原样 ──
      // ...
    ],
    "deny": [
      // ── 数据销毁 ──
      "Bash(rm -rf /)",
      "Bash(rm -rf ~)",
      "Bash(rm -rf data_cache/)",
      "Bash(rm -rf data_cache/market_data/)",
      "Bash(rm -rf logs/)",
      // ── 危险 git ──
      "Bash(git push --force origin main)",
      "Bash(git push --force origin master)",
      "Bash(git push -f origin main)",
      "Bash(git push -f origin master)",
      "Bash(git reset --hard*)",
      "Bash(git clean -fd)",
      "Bash(git clean -fdx)",
      "Bash(git checkout -- .)",
      "Bash(git stash drop)",
      // ── 远程代码执行 ──
      "Bash(curl * | sh)",
      "Bash(curl * | bash)",
      "Bash(wget * | sh)",
      "Bash(wget * | bash)",
      // ── 权限提升 ──
      "Bash(sudo *)",
      "Bash(su -*)",
      // ── 系统破坏 ──
      "Bash(dd if=* of=/dev/*)",
      "Bash(mkfs.*)",
      "Bash(shutdown *)",
      "Bash(reboot *)",
      "Bash(halt *)"
    ]
  }
}
```

## 三、关键变更（unified diff 摘要）

```diff
   "permissions": {
     "allow": [
+      // ── v2 patch 新增 27 条（顶部插入）──
+      "Bash(analysis-v2 pool *)",
+      "Bash(analysis-v2 signal *)",
+      "Bash(analysis-v2 backtest *)",
+      ... (共 27 条新) ...
       // ── 以下为现有 55 条保持原样 ──
       "Bash(python3 -c ' *)",
       ...
     },
+    "deny": [
+      "Bash(rm -rf /)",
+      ... (共 24 条) ...
+    ]
   }
```

## 四、风险评估

| 风险 | 等级 | 说明 | 缓解 |
|---|---|---|---|
| broad 模式误批危险子命令 | 中 | `Bash(analysis-v2 * --background)` 等 broad 模式会放过带 `--background` 的所有命令 | 已用 deny 拦截最危险模式；备份回滚 |
| deny 字段缺失导致 JSON 失效 | 低 | 当前文件无 `deny` 字段，需正确插入 | 用 `jq` 合入前验证 |
| 通配符 `*` 与现有规则冲突 | 低 | broad 模式与现有精确模式同时存在，Claude Code 按顺序匹配；不会破坏现有规则 | 不动现有 55 条，仅追加 |
| 用户习惯被改变 | 低 | Claude Code 之前弹权限询问；合入后不再弹 | 用户已有心理预期（v2 plan §3.4） |
| 紧急情况无法 `rm -rf data_cache/` | 中 | deny 会拦截；如确需执行，要先改 settings | 备份脚本写到 `/tmp/` 等临时目录 |
| 我的 Claude Code 会话被影响 | 中 | 改动 runtime 行为，下次启动就生效 | 合入前停止所有 Claude Code 会话 |

## 五、回滚预案

```bash
# 1. 合入前备份
cp .claude/settings.local.json .claude/settings.local.json.bak.20260701

# 2. 合入（仅当你说"合入"后我才执行）

# 3. 验证
jq . .claude/settings.local.json > /dev/null && echo "JSON OK"
jq '.permissions.allow | length' .claude/settings.local.json   # 期望 ~82
jq '.permissions.deny | length' .claude/settings.local.json    # 期望 24

# 4. 异常时回滚
mv .claude/settings.local.json.bak.20260701 .claude/settings.local.json
```

回滚时间：< 1 秒。无副作用。

## 六、合并 checklist（合入前人工确认）

执行合入的人（你本人）需要确认：

- [ ] 已读 `docs/claude_settings_patch.md` 完整内容
- [ ] 已读本文档（特别是 §四风险评估）
- [ ] 已备份当前 `.claude/settings.local.json`
- [ ] 当前无活跃 Claude Code 会话
- [ ] 已确认 `Bash(analysis-v2 * --background)` 不会误放行危险子命令
- [ ] 已确认 `Bash(rm -rf data_cache/)` 等 24 条 deny 都是想要的
- [ ] 合并完成后会用 `jq` 验证 JSON 合法
- [ ] 合并完成后会跑一次小命令测试（如 `analysis-v2 --help`）

## 七、决策

**选项 A：合入**（推荐）
- 14 域 broad 模式启用 → 5 个核心任务首次跑不弹权限
- 24 条 deny 防御危险命令

**选项 B：部分合入**（保守）
- 只合入 deny 列表（24 条）→ 防御提升，allow 不变
- 仍需要 Claude Code 弹权限询问 → 但更安全

**选项 C：不合入**（暂停）
- 维持现状（55 allow / 0 deny）
- 文档侧已完成，可以"用现有授权手动跑"

**选项 D：定制**
- 选部分 allow + 全部 deny
- 我可以根据你的选择重新生成 patch

## 八、我没做的事

- 没有自动 apply 这个 patch
- 没有改 `.claude/settings.local.json`
- 没有触碰现有 55 条 allow
- 没有引入新文件到项目（仅本 preview doc）

等你看完本预览和 `docs/claude_settings_patch.md` 后，明确说"合入 A/B/C/D"再执行。

## 九、关联

- `docs/task_automation_plan_20260701.md` §3.4（权限策略扩展）
- `docs/claude_settings_patch.md`（patch 内容）
- `AGENTS.md` §错误处理（红线："涉及 `.env` 或密钥"必须停下问用户；本 patch 涉及 Claude Code runtime 配置，等同等级别）
