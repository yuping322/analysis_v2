# Claude Code 权限补丁（待评审，未合入）

> 用途：这是 **draft JSON 补丁**，不是直接修改 `.claude/settings.local.json`。
> 评审通过后由人手合并到 `.claude/settings.local.json` 的 `permissions.allow` 列表**顶部**
> （顶部优先级更高，覆盖时方便）。
> 详细计划见 `docs/task_automation_plan_20260701.md` §3.4。

---

## 一、`allow` 新增（broad 模式，一次批 14 域）

把以下条目**插入到** `.claude/settings.local.json` 的 `permissions.allow` 数组**最前面**：

```jsonc
[
  // ── 14 域 broad 模式 ──
  "Bash(analysis-v2 data *)",
  "Bash(analysis-v2 pool *)",
  "Bash(analysis-v2 factor *)",        // 现有，允许 broad 化
  "Bash(analysis-v2 factor-batch *)",  // 现有，允许 broad 化
  "Bash(analysis-v2 signal *)",
  "Bash(analysis-v2 backtest *)",
  "Bash(analysis-v2 timing *)",
  "Bash(analysis-v2 research *)",
  "Bash(analysis-v2 ml *)",
  "Bash(analysis-v2 viz *)",
  "Bash(analysis-v2 evaluation *)",
  "Bash(analysis-v2 external *)",
  "Bash(analysis-v2 alpha-lab *)",
  "Bash(analysis-v2 news *)",
  "Bash(analysis-v2 unified *)",
  "Bash(analysis-v2 cli-test *)",
  "Bash(analysis-v2 agent *)",
  // ── uv 入口（已有，允许显式） ──
  "Bash(uv run analysis-v2 *)",
  "Bash(uv run python -m analysis_v2.cli *)",
  // ── 只读 / 状态查询（新增） ──
  "Bash(analysis-v2 --help)",
  "Bash(analysis-v2 <domain> --help)",
  "Bash(analysis-v2 <domain> <sub> --help)",
  "Bash(analysis-v2 factor list *)",
  "Bash(analysis-v2 data meta *)",
  "Bash(analysis-v2 task status *)",
  // ── 后台任务模式 ──
  "Bash(analysis-v2 * --background)",
  "Bash(analysis-v2 * --timeout *)",
  // ── 结果读取 ──
  "Bash(cat data_cache/temp/**)",
  "Bash(ls data_cache/temp/**)",
  "Bash(jq data_cache/temp/**)",
  // ── 测试 / 静态检查（已有，复用） ──
  "Bash(python -m pytest tests/ -x -q --tb=short --ignore=tests/commercial)",
  "Bash(ruff check *)",
  "Bash(ruff format *)",
  "Bash(mypy analysis_v2/)"
]
```

合并方法：
1. 打开 `.claude/settings.local.json`
2. 在 `permissions.allow` 数组**开头**插入上面 JSONC 内容（去掉注释行）
3. 保留原有 50+ 条目不变
4. 用 `jq .` 验证 JSON 合法
5. 保存

**预估效果**：14 域的所有子命令首次跑都不弹权限询问。

---

## 二、`deny` 新增（危险命令防御）

把以下 `permissions.deny` 数组**整个**写入（如果还没有 `deny` 字段）或**追加**：

```jsonc
{
  "permissions": {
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

合并方法：
1. 打开 `.claude/settings.local.json`
2. 如果没有 `"deny"` 字段，在 `"allow"` 数组后加 `"deny": [...]`
3. 如果已有 `"deny"` 字段，把上面内容追加到现有数组
4. 用 `jq .` 验证
5. 保存

**优先级**：Claude Code 的 `deny` 优先级高于 `allow`，即使 `allow` 里有更宽的模式，`deny` 里的精确模式仍会被拦截。

---

## 三、合并前自查

合并前用这些命令检查：

```bash
# 验证 JSON 合法
jq . /Users/fengzhi/Downloads/git2/analysis_v2/.claude/settings.local.json > /dev/null && echo "JSON OK"

# 确认有 allow 数组且条数 ≥ 50
jq '.permissions.allow | length' /Users/fengzhi/Downloads/git2/analysis_v2/.claude/settings.local.json

# 确认有 deny 字段
jq '.permissions.deny' /Users/fengzhi/Downloads/git2/analysis_v2/.claude/settings.local.json
```

合并后再跑：

```bash
# 验证
jq . .claude/settings.local.json > /dev/null && echo "OK"

# 看 allow 总条数（应 +17 左右）
jq '.permissions.allow | length' .claude/settings.local.json

# 看 deny 总条数（应 0 → ~23）
jq '.permissions.deny | length' .claude/settings.local.json
```

---

## 四、回滚预案

如果合并后 Claude Code 行为异常：

1. 备份当前文件：`cp .claude/settings.local.json .claude/settings.local.json.bak`
2. 合并 → 测试 → 异常 → `mv .claude/settings.local.json.bak .claude/settings.local.json`
3. 重启 Claude Code

---

## 五、为什么不直接合并

按 `AGENTS.md` §Behavioral Guidelines 的 **Surgical Changes** 原则：
- 现有 `.claude/settings.local.json` 包含 50+ 累积授权
- 任何修改都可能影响 Claude Code 当前行为
- 你（项目主）应该亲自审过、亲手合并，不要 AI 自动改

所以本文件是 **draft for human merge**，不是自动 apply。
