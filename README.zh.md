# paper-signal

🌐 [English](README.md) | **中文** | [日本語](README.ja.md)

**注意力优先**的文献发现流水线与本地 Web 仪表盘，为研究者而建。它不会每天往你的收件箱里倾倒几十篇关键词匹配的论文，而是把**主题相关性**与**真实阅读价值**分开判断——每天最多只推出 **0–3 篇 `must_read`**，外加简短的跨论文 **macro learnings**，其余全部干净地归档进 SQLite。

与任何单一 LLM 厂商或 Agent 框架解耦：可以用本地模型（llama.cpp / NInfer / Ollama / vLLM）跑，也可以自动回落到云端模型（如通过 Responses API 的 Meta Muse Ember)，可以用纯 `cron`/`launchd` 定时运行，也可以交给 Agent 编排器驱动。

## 功能特性

- **三条发现轴 + 活档案（Living Dossiers）**
  - `daily` —— **Frontier Radar（前沿雷达）**: 通过 **arXiv + OpenAlex**（可选 Semantic Scholar）发现近期预印本与刚发表的会议/期刊论文。
  - `expand` —— **引用图谱扩展**: 向后参考文献（奠基背景）与向前引用（不同术语下的后续工作）。
  - `backfill` —— **历史与会议回填**: 跨所有 venue 与年份的高被引标志性论文与综述。
  - `brief` —— **Living Topic Dossier（活主题档案）**: 从本地数据库综合出一个主题的 `奠基 → 演进 → 前沿 → 开放问题` 简报。
- **阅读价值分诊（注意力稀缺）**
  - Stage 1 严格规则初筛：词边界匹配 + 负向 venue 过滤（`avoid_venues`，如 `Zenodo`）。
  - Stage 2 低 token 批量相关性打分（`quick_score_batch`）。
  - Stage 2.5 选择性 **Read-Value** 裁定（`must_read` / `skim` / `skip`）、一行 `learning`、一行直白理由，以及跨论文 `macro_learnings`。
  - 导出紧凑的 **Review Packet**（`.md`/`.json`），让任何更强的模型复核候选并通过 `apply-verdicts` 或 `POST /api/verdicts` 写回裁定。
- **两级主题树仪表盘（Research Signal Cockpit）**
  - 可折叠 `pillar → 子主题` 层级，实时汇总计数、`must_read` 徽章、一键反馈（`read` / `seed` / `skip`）、`Learnings` 页签、`Library` 搜索与 `Idea Board`。
  - 暂停的主题在 SQLite 中原样保留（绝不删除），默认隐藏。
- **Token 高效、Agent 可选**
  - 一条确定性 CLI 取代多轮 Agent 脚本（日常实测：每次运行 **1 次工具调用**、输入 **<25K tokens**）。

## 快速开始

```bash
# 1. 安装
git clone https://github.com/jacklxc/paper-signal.git
cd paper-signal
pip install -e ".[all]"   # 安装 requests + flask + pymupdf/pypdf

# 2. 配置（所有个人设置都留在仓库之外）
cp .env.example .env
paper-signal-profile init

# 3. 跑第一轮发现
paper-signal daily --days 7 --max-push 3 --skip-deep-read

# 4. 启动 Research Signal Cockpit 仪表盘
paper-signal-dashboard --host 127.0.0.1 --port 8080
# 想在可信局域网内用其他设备浏览时可用 --host 0.0.0.0
```

> **存储小贴士（macOS）:** 把 `LRA_STORAGE` 放在内置 APFS 磁盘上（默认 `~/LiteratureReview`）。不要把 SQLite WAL 数据库放在外置 exFAT 盘上——macOS TCC 可能拦截后台 cron 任务，exFAT 下 WAL 锁定也不可靠。

## CLI 参考

```bash
# 前沿雷达（每日增量）
paper-signal daily --days 7 --sources arxiv,openalex --max-push 3 --max-deep-read 2

# 回填某主题在所有 venue 的奠基与综述论文
paper-signal backfill --topic coding_agent_safety --min-citations 10 --limit 25

# 从种子/高分论文扩展引用图谱（向后参考文献 + 向前引用）
paper-signal expand --min-score 4 --limit-seeds 10

# 从本地数据库生成活主题档案
paper-signal brief --topic rl_coding_agent --output ./rl_brief.md

# 导入外部/更强 LLM 的 Review Packet 裁定
paper-signal apply-verdicts --file ./verdicts.json --source external_brain

# 数据库统计与快速检查
paper-signal-db stats
```

## 个性化配置（`~/LiteratureReview/profile/interest_profile.json`）

所有个人设置都在代码之外（环境变量覆盖 JSON）：

```json
{
  "display_name": "Your Name",
  "role": "Applied Scientist",
  "author_aliases": ["Your Name"],
  "s2_author_ids": [],
  "paused_topics": [],
  "avoid_venues": ["Zenodo"],
  "dashboard_url": "http://localhost:8080"
}
```

## LLM 配置

所有调用走同一个 OpenAI 兼容客户端（`paper_signal/deepseek_client.py`）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_URL` | `http://127.0.0.1:5010/v1` | 主端点（自动补 `/chat/completions`） |
| `LLM_MODEL` | `qwen` | 主模型 ID |
| `LLM_API_KEY` | `dummy` | 主 API key |
| `LLM_FALLBACK_BASE_URL` | `https://api.meta.ai/v1` | 主端点不可达时的自动回落端点 |
| `LLM_FALLBACK_MODEL` | `muse-ember-1.1` | 回落模型 ID |
| `LLM_FALLBACK_API_MODE` | `responses` | `responses` 或 `chat_completions` |
| `LLM_FALLBACK_API_KEY` | *（未设置）* | 也接受 `META_MODEL_API_KEY` |

旧的 `DEEPSEEK_URL` / `DEEPSEEK_MODEL` / `DEEPSEEK_API_KEY` 环境变量仍作为 fallback 保留。

## 定时运行（零 token cron 或 Agent 驱动）

- **零 token（`cron` / `launchd`）**: 直接运行 `paper-signal daily --days 7 --max-push 3 --slack-webhook "$LRA_SLACK_WEBHOOK"`。
- **Agent 驱动**: 先用 `paper-signal daily --skip-triage` 做预跑，让只有紧凑的 Review Packet 进入 Agent 上下文，再由 Agent 裁定 `must_read`/`skim`/`skip` 并 `POST http://127.0.0.1:8080/api/verdicts`。

## License

MIT —— 见 [LICENSE](LICENSE)。
