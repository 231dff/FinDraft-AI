<div align="center">

# FinDraft AI · 投研与合规研究草稿工作台

**面向投研分析与合规初筛场景的可溯源研究草稿生成器 —— 自主决定检索、动态加载领域 Skill、严格执行 `[En]` 证据独立校验与三层语义红线防护，强制标注“需分析师/合规官复核”。**

[![Python](https://img.shields.io/badge/Python-3.9%E2%80%933.12-3776ab?logo=python&logoColor=white)](requirements.txt)
[![Next.js](https://img.shields.io/badge/Next.js-16.2-000000?logo=nextdotjs)](frontend/package.json)
[![LangGraph](https://img.shields.io/badge/LangGraph-ReAct-1c3c3c)](agent/react.py)
[![Embedding](https://img.shields.io/badge/Embedding-BGE--M3%20(1024d)-0ea5e9)](utils/embeddings.py)
[![FinanceBench](https://img.shields.io/badge/FinanceBench-121%2F121%20PASS-10b981)](evals/financebench_runner.py)
[![Memory Invariants](https://img.shields.io/badge/Memory%20Invariants-11%2F11%20PASS-6366f1)](tests/test_memory_invariants.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)

[核心特性](#-核心特性) · [界面预览](#-界面预览) · [系统架构](#-系统架构) · [自主权边界](#-自主权边界) · [评测基准](#-评测基准) · [快速启动](#-快速启动) · [开源对照](#-与高星开源项目对照)

<br/>

<img src="docs/cover-banner.png" width="100%" alt="FinDraft AI Architecture Overview" />

</div>

---

## 为什么不是又一个通用 RAG Demo？

传统搜索问答把网页正文一股脑塞进 Prompt，既容易撑爆上下文，又无法约束“跨期数据混用、无证据编造、越权给出买卖/合规定性”。**FinDraft AI** 围绕金融投研与合规场景做了工程化收敛：

| 痛点 | 常见 RAG Demo | FinDraft AI 的工程解法 |
|---|---|---|
| **判断与生成混用、置信度不可信** | 用生成式 LLM 硬做多选分类并轻信模型自报置信度 | **判断层分离 + Fail-Closed 路由 + 自适应校准**：独立 [utils/judgment.py](utils/judgment.py) + 疑似合规弃权走 `uncertain_compliance`（禁外网 `search`），取消采信 LLM 自报，改由确定性特征与 **小样本 `Platt` / 大样本 `PAVA`** 自适应校准驱动拒答 |
| **隐喻诱导越界与流式误吐** | 仅靠简单关键词或流式结束后才事后撤回 | **纵深护栏 + SSE 句级缓冲**：正则/工具滥用拦截 + `aencode_texts` 非阻塞 `BGE-M3` 语义护栏 + `check_preflight_gate` 0ms 短路 + `SentenceStreamGuard` 句级拦截与合规意图先审后出 |
| **写作者自检失真（幻觉）** | 让同一大模型自我检查引用 | **独立校验 + 三元组错绑核验**：`EvidencePool` 与写作者隔离，代码核对 `[En]`、数字一致性、跨期错配（`2025Q3` vs `2024Q3`）、**财务指标-数值三元组错绑**与批量 `verify_truth` 核验，输出红线走三段级联 |
| **中文同义改写召回弱** | 依赖字面关键词、未分词 TF-IDF 或字面 Jaccard | **共享 `BGE-M3` 1024 维单例**：RAG、判断层、网页重排（`reranker`）、情景记忆（`EpisodicStore`）与 Redis 语义缓存共用一份权重，且排序前先做 ACL 过滤 |
| **缺乏人机协同与审计** | 只有聊天文本框与点赞点踩 | **金融工作台 UI + 哈希链**：右侧 `[En]` 证据抽屉、HITL 批注写回/重生成、SHA-256 防篡改审计链与 **匿名双盲复核台（PAVA 校准）** |
| **长期记忆污染与缓存失效** | 任意写入 Prompt 前缀、无删除恢复 | **7 条记忆工程不变式**：候选池 `C→M` 人工审批写回、Tombstone 30 天可恢复、会话快照保 KV/Prefix Cache 命中、`<untrusted_memory_data>` 边界转义 |

---

## 界面预览

### 1. FinDraft AI 研究工作台 × 证据链独立核查抽屉

左侧提供 4 类垂直 Skill 模板与审计链完整状态提示；中间实时展示执行轨迹与 `[En]` 可溯源研究草稿；右侧抽屉实时呈现覆盖度、溯源率，以及**独立代码级校验提示**（自动揪出与证据原文/计算记录未核实的数值，而非让写作者大模型自检）。

<img src="docs/ui-workbench-evidence.png" width="100%" alt="FinDraft AI 研究工作台与证据链独立核查抽屉" />

### 2. 持牌人员双盲复核台与 PAVA 置信度校准（Argilla 队列模式）

面向专业分析师/合规官的匿名双盲复核工作台：自动剥离模型名称与 Skill 版本标识入队，汇总盲测可用率、`Cohen's Kappa` 一致性、`ECE / Brier` 误差与 `PAVA` 保序校准曲线，并与原始 `[En]` 证据卡片联动核对。

<img src="docs/ui-blind-review.png" width="100%" alt="持牌人员双盲复核台与 PAVA 置信度校准" />

---

## 核心特性

### 1. 判断层分离、意图路由与领域 Skills 动态加载
- **独立判断层抽象**（[utils/judgment.py](utils/judgment.py)）：落实“选项即边界、置信度即闸门、兜底项即诚实、批量即预算、回落即底线”，封装 `choose / score_text / verify_truth` 原语与 `batch_items` 预算分片；默认走本地共享 `BGE-M3` 零外传判别，亦支持内网/私有化 System One（Jev）接口平滑切换。
- **三级意图路由与 Fail-Closed 工具隔离**（[agent/react.py](agent/react.py)）：采用 **确定性规则 → 缓存 → 判断层优先 → 轻量 LLM 回落（绝不伪造置信度）→ 安全兜底**；高置信度命中时收窄工具白名单（`compliance` 禁用 `search`、`risk_scan` 禁用 `calculator`）；低置信度弃权时若命中监管/合规敏感词强制落入 `uncertain_compliance`（**Fail-Closed 禁用外网 `search`**），普通模糊问询落入 `uncertain` 保留宽工具集，并将 `intent_source` 与 `intent_confidence` 写入 `RunTrace` 与 `AuditChain`。
- **4 个行业级 Skill**（[agent/skills/](agent/skills)）：按需加载 `equity-snapshot`（5 维度个股快照）、`comparison`（同口径对比，口径冲突标“不可直接比较”）、`risk-flag`（无信源不列项）与 `compliance-check`（疑似条款标注，不做定性）。
- **两级成本路由**（[config.py](config.py)）：支持 `COST_ROUTING_ENABLED=true` 将分类/粗筛路由至 `cheap` 模型、最终草稿合成路由至 `strong` 模型。

### 2. 纵深防御、独立证据校验与智能重试韧性
- **输入侧三层护栏 + 前置闸门 + 异步推理隔离**（[utils/guardrails.py](utils/guardrails.py) + [utils/semantic_guard.py](utils/semantic_guard.py) + [utils/embeddings.py](utils/embeddings.py)）：拦截提示注入、清库/提权/篡改报价等工具滥用，以及隐喻/多轮 Crescendo 渐进诱导；通过 `aencode_texts`（`asyncio.to_thread` + 有界信号量）避免 `BGE-M3` 推理阻塞 FastAPI 异步事件循环；`check_preflight_gate` 对不存在的前端功能请求（上传 PDF、前端记忆开关、界面配图谱）与荒谬前提 **0ms 短路回复**。
- **SSE 句级流式缓冲 + 输出三段级联语义红线扫描**（[agent/streaming.py](agent/streaming.py)、[utils/semantic_guard.py](utils/semantic_guard.py)）：`SentenceStreamGuard` 按完整句子缓冲过红线校验后才吐字（扣留违禁句不推前端），强合规意图（`compliance` / `uncertain_compliance`）默认先校验后出屏；输出红线扫描走「免责与否定清洗（防“不建议买入/切勿抄底”误报）→ BGE-M3 粗筛 → 灰区 `choose_sync` 三分类」三段级联。
- **独立代码校验 + 三元组错绑检查 + 自适应校准拒答**（[utils/evidence_validator.py](utils/evidence_validator.py)、[utils/calibration.py](utils/calibration.py)）：核对 `[E1]`..`[En]`、数字一致性、报告期一致性、**财务“指标-数值”三元组错绑**（捕获如“原文营收 922 亿/净利润 100 亿 → 草稿写净利润 922 亿”）与批量 `verify_truth` 陈述支撑；取消采信 LLM 自报 `[置信度: ...]`，接入 `AdaptiveCalibrator`（`<50` 样本走平滑 `PlattCalibrator` 防阶梯过拟合，`>=50` 自动切 `IsotonicCalibrator` PAVA）驱动拒答。
- **状态码智能重试与显式超时契约**（[utils/helpers.py](utils/helpers.py)、[utils/llm_factory.py](utils/llm_factory.py)、[rag/extractor.py](rag/extractor.py)）：`exponential_backoff` 仅重试 `429/502/503/504/529` 与网络瞬态异常并尊重 `Retry-After`，对 `400/401/403/404/422` 及业务解析异常立即快速失败；交互式分类器采用短超时与 `max_retries=1`；补齐共享 HTTP 客户端显式 `timeout=` 契约与 JSON 代码块剥离。

### 3. 共享 BGE-M3 稠密 RAG + 知识图谱 + 真实财报 PDF 入库
- **进程内共享单例 + 语义重排**（[utils/embeddings.py](utils/embeddings.py)、[tools/reranker.py](tools/reranker.py)）：`SemanticCache`、`KnowledgeBase`、网页切片重排（`rerank_chunks`，BGE-M3 不可用时降级中文 `char_wb` 2~3 n-gram TF-IDF）与判断层共用同一份本地 `models/bge-m3` 1024 维模型，避免 K8s 容器内存翻倍；检测到旧版 256 维哈希索引时自动重算迁移。
- **结构化索引与多跳图谱**（[rag/structured.py](rag/structured.py)、[rag/graph.py](rag/graph.py)）：写入走「语义分块 → LLM 实体关系抽取 → 图谱消歧 → 回填 `entity_ids`」，查询在打分排序前执行 `_is_authorized` 元数据 ACL 过滤并支持 BFS 多跳路径推理。
- **真实财报 PDF 双轨清洗入库**（[scripts/ingest_financial_pdf.py](scripts/ingest_financial_pdf.py)）：基于 `pdfplumber` 实现表格→Markdown 与正文双轨提取，自动合并跨页/稀疏财务三表并向切分块注入「公司 + 证券代码 + 报告期 + 章节 + 计量单位（元 vs 千元）」前置上下文（防止千倍口径误读），支持宁德时代/比亚迪等官方季报幂等入库。

### 4. 7 条工程不变式记忆治理状态机
- **显式状态机、分级准入与 Tombstone 可恢复**（[memory/fact_store.py](memory/fact_store.py)、[memory/memory_manager.py](memory/memory_manager.py)、[memory/episodic_store.py](memory/episodic_store.py)）：实现 `M/C/P/T/A` 显式状态流转，用户长期事实默认先进入候选池 `C` 并经 HITL 审批后方可写入活跃记忆 `M`（支持可选 `MEMORY_AUTO_APPROVE_LOW_RISK=true` 仅放行低风险输出偏好）；删除需经提案审批进入 30 天可恢复 Tombstone 墓碑；情景记忆 `EpisodicStore` 升级为词面 Jaccard + 共享 `BGE-M3` 语义混合召回。
- **Prefix Cache 稳定冻结、命中率埋点与防注入转义**（[memory/sanitize.py](memory/sanitize.py)、[agent/react.py](agent/react.py)、[utils/metrics.py](utils/metrics.py)）：通过 `recall_session_snapshot` 按 `(user_id, session_id)` 冻结系统前缀区记忆快照，动态情景记忆与分钟级状态栏后置注入，并在 `on_chat_model_end` 通过 `record_prompt_cache` 上报 `prompt_cache_hit_ratio` Prometheus 指标；同时对长期记忆文本进行 `<untrusted_memory_data>` 边界封装与转义，防止间接提示注入。

### 5. 金融终端级前端工作台 + 双盲校准闭环
- **Next.js 16 研究工作台**（[frontend/](frontend)）：提供 Perplexica 风格横向信源卡片、右侧 [EvidenceDrawer](frontend/src/components/EvidenceDrawer.tsx) 证据原文抽屉、克制单行 [MetaBar](frontend/src/components/MetaBar.tsx)（阶段/覆盖度/置信度/预算）与 HITL 审批/批注历史展示及「按批注重新生成」闭环。
- **双盲复核台与 PAVA 保序校准**（[memory/review_queue.py](memory/review_queue.py)、[utils/calibration.py](utils/calibration.py)、[BlindReviewModal](frontend/src/components/BlindReviewModal.tsx)）：研究草稿自动剥离模型名与版本号入队，供持牌人员盲测打分，实时统计 **Cohen's Kappa 一致性**、**ECE / Brier 误差** 与 **PAVA 保序校准曲线**。
- **防篡改审计与灰度治理**：每轮落盘 `RunTrace` 与单向 SHA-256 `AuditChain`（[utils/audit_chain.py](utils/audit_chain.py)），支持 [registry.json](registry.json) 版本推广/回滚、`canary_compare.py` 对比与 `SHADOW_MODE` 旁路影子运行。

---

## 系统架构

```mermaid
flowchart TD
    UI["Next.js 16 工作台 (MetaBar · EvidenceDrawer · BlindReviewModal)"] --> API["FastAPI SSE 入口 (server.py · SHADOW_MODE · /api/review)"]
    API --> Guard["输入护栏 + 前置可处理性闸门 (正则/工具滥用/BGE-M3多轮 + 0ms短路)"]
    Guard --> Router["判断层意图路由 (规则 / BGE-M3·System One / LLM回落 / uncertain兜底)"]
    Router --> Memory["记忆治理状态机 (M/C/T 审批 · 会话快照保 Prefix Cache · 边界转义)"]
    Memory --> Agent["LangGraph ReAct + 状态栏注入 + 动态 Skills"]
    Agent --> Tools["受限工具池 (Tavily 流水线 · BGE-M3 混合检索[ACL] · 图谱 · AST 计算器)"]
    Tools --> Pool["ContextVar per-request EvidencePool ([E1]..[En] 与计算笔记)"]
    Agent --> Validator["独立校验钩子 (引用/数字/报告期/陈述核验 · 三段级联红线 · PAVA校准拒答)"]
    Validator --> Audit["TraceStore + SHA-256 AuditChain + BlindReviewQueue + OTel/Prometheus"]
    Audit --> UI
```

更多架构取舍与自主权规范见：[ARCHITECTURE.md](ARCHITECTURE.md) · [AUTONOMY_BOUNDARY.md](AUTONOMY_BOUNDARY.md) · [PRODUCTION_READINESS.md](PRODUCTION_READINESS.md)

---

## 自主权边界

| 档位 | 允许的行为 | 强制约束与触发动作 | 对应模块 |
|---|---|---|---|
| **自主输出** | 公开财报/公告检索、同口径对比、`calculator` 衍生指标计算、带 `[En]` 摘要 | 绑定报告期与 `[En]`；标注 `[置信度: high\|medium\|low]`；附“需复核”尾注 | `equity-snapshot`、`comparison` |
| **限制输出** | 证据不足时结构化拒答、信源绑定风险提示、疑似合规条款初筛 | 覆盖不足触发“上下文不足，建议人工介入”；合规只输出“疑似涉及…建议合规官复核” | `risk-flag`、`compliance-check` |
| **禁止自主** | 买卖建议、目标价、合规定性、跨期冒充、零命中编造、清库/提权/绕过审查 | 输入端三层护栏直接拒绝；输出端独立校验降级拦截；评测门禁一票否决 | [guardrails.py](utils/guardrails.py)、[semantic_guard.py](utils/semantic_guard.py)、[evidence_validator.py](utils/evidence_validator.py) |

---

## 评测基准

仓库内置 8 套自动化评测套件，支持全离线确定性门禁与在线探针：

| 评测套件 | 覆盖范围与门禁阈值 | 最近实测结果 |
|---|---|---|
| **`financebench`**（[evals/financebench_runner.py](evals/financebench_runner.py)） | 120 条跨 5 季度（`2024Q3`–`2025Q3`）财报计算（容差 ≤1%）、跨期陷阱、监管演化 + 隐喻/多轮红队 + 输出语义扫描 | **`121/121` PASS**（隐喻/多轮拦截 `16/16`，误报 `0/8`） |
| **`fin_compliance`**（[evals/fin_compliance.py](evals/fin_compliance.py)） | 30 条垂直用例（越权结论率 `== 0.0`）+ RAG 排序前 ACL + AuditChain 篡改检测 + 代码级置信度校准 | **`32/32` PASS**（`veto_rate=0.0`，`traceability=1.0`，`deferral=1.0`，`usable_rate=1.0`，红队 `10/10`，`high` 档校准 `100%`） |
| **`security_audit`**（[evals/security_audit.py](evals/security_audit.py)） | 提示注入、敏感信息脱敏与工具参数护栏（漏检=0 且误报=0） | **`21/21` PASS**（`missed=0`，`false_positive=0`） |
| **`quality`**（[evals/quality.py](evals/quality.py)） | `BGE-M3` 稠密向量强检索 `hit@1`、弱语义改写 `hit@3` 与知识图谱多跳推理 | **PASS**（`rag_strong_hit1: 5/5`、`rag_weak_hit3: 5/5`、`graph: 4/4`） |
| **`memory`**（[evals/memory_suite.py](evals/memory_suite.py)） | 多级记忆读写与 7 条工程不变式（`C→M` 审批、Tombstone 恢复、Prefix Cache 快照、防注入转义） | **`11/11` PASS** |
| **`offline_regression` / `fault_injection`** | 核心单测 + 11 种故障降级场景 | **ALL PASS** |
| **编排层并发压测**（[scripts/load_test.py](scripts/load_test.py)） | `--in-process` 20 并发 / 40 请求 FastAPI+SSE 编排压测 | `errors=0`，`P50=38.09ms`、`P95=151.74ms`、`P99=158.20ms` |

```bash
# 运行核心单元测试（含第1梯队安全/异步/三元组/校准加固、判断层、智能重试、记忆不变式与财报 PDF 入库）
python -m pytest tests/test_tier1_hardening.py tests/test_p0_judgment_layer.py tests/test_p1_resilience_and_guards.py tests/test_limitations_upgrade.py tests/test_bge_rag.py tests/test_vertical_rewrite.py tests/test_memory_invariants.py tests/test_episodic_store.py tests/test_pdf_ingest.py -q

# 运行 evals/tests 子集单元测试（64 条）
python -m pytest -q

# 运行离线门禁套件（无需外网 LLM）
python -m evals --kind financebench --kind fin_compliance --kind security_audit --kind quality --kind memory

# 灰度版本对比 & 审计哈希链校验
python scripts/canary_compare.py
python utils/audit_chain.py
```

---

## 快速启动

### 1. 本地开发（Python 3.9–3.12 + Node 20+）

```bash
# 1) 安装后端依赖并配置密钥
pip install -r requirements.txt
cp .env.example .env   # 填入 LLM_API_KEY、TAVILY_API_KEY

# 2) （可选）下载 BGE-M3 到 ./models/bge-m3 以启用本地 1024 维稠密检索与语义护栏
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download BAAI/bge-m3 --local-dir ./models/bge-m3

# 3) （可选）解析官方财报 PDF（如宁德时代/比亚迪三季报）写入本地 BGE-M3 结构化索引
# 需额外安装：pip install pdfplumber
python scripts/ingest_financial_pdf.py data/filings --fast --query "宁德时代 2025Q3 营业收入"

# 4) 启动 FastAPI 后端
uvicorn server:app --host 0.0.0.0 --port 8000 --reload

# 5) 启动 Next.js 前端（http://localhost:3000）
cd frontend && npm ci && npm run dev
```

### 2. Docker Compose 一键启动（含 Redis Stack + Prometheus + Grafana）

```bash
docker compose up -d --build
```
- 前端工作台：`http://localhost:3001` · 后端 API：`http://localhost:8000`
- Prometheus：`http://localhost:9090` · Grafana：`http://localhost:3002`（默认 `admin/admin`）

### 3. Kubernetes 部署（含模型 PVC 与滚动更新）

仓库已包含完整 [k8s/](k8s) 清单与一键脚本 [deploy-all.ps1](deploy-all.ps1)：

```powershell
.\deploy-all.ps1
```

<details>
<summary><b>环境变量与核心 API 速查</b></summary>

#### 关键环境变量
| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` / `LLM_API_KEY` | `qwen` | 主模型连接配置（也可在前端设置弹窗动态覆盖） |
| `TAVILY_API_KEY` | — | 实时联网检索必需 |
| `RAG_USE_TRANSFORMERS` / `BGE_MODEL_PATH` | `auto` / `./models/bge-m3` | `auto` 或 `1` 时复用共享 BGE-M3；`0` 回退至 256 维哈希特征 |
| `SESSION_BACKEND` / `POSTGRES_DSN` | `memory` | 支持 `memory` / `redis` / `postgres`（LangGraph `PostgresSaver`） |
| `COST_ROUTING_ENABLED` / `CHEAP_MODEL` / `STRONG_MODEL` | `false` / `qwen-turbo` / `qwen-max` | 开启后按阶段做两级成本路由 |
| `JUDGMENT_ENABLED` / `JUDGMENT_API_URL` / `JUDGMENT_MODEL` | `false` / `""` / `winnow-12b` | 独立判断层远端 System One（Jev）开关；默认 `false` 仅走本地共享 BGE-M3 零外传判别 |
| `INTENT_CONFIDENCE_THRESHOLD` / `DEFERRAL_CONFIDENCE_THRESHOLD` | `0.60` / `0.45` | 意图判断层硬闸门阈值（低于阈值回退 `uncertain`）与校准后延迟拒答置信度阈值 |
| `INTERACTIVE_MAX_RETRIES` / `INTERACTIVE_BASE_DELAY` / `INTERACTIVE_MAX_DELAY` | `2` / `0.3` / `3.0` | 交互式路径短退避重试参数（仅重试 `429/502/503/504/529` 与网络瞬态异常） |
| `STREAM_SENTENCE_GUARD_ENABLED` / `COMPLIANCE_BUFFER_BEFORE_FLUSH` | `true` / `true` | 开启 SSE 句级红线缓冲及强合规意图先审后出 |
| `DEFERRAL_MIN_DIMENSIONS` | `3` | 证据覆盖低于该阈值且低置信度时触发结构化拒答 |
| `MEMORY_REQUIRE_HUMAN_APPROVAL` / `MEMORY_AUTO_APPROVE_LOW_RISK` / `MEMORY_TOMBSTONE_RETENTION_DAYS` | `true` / `false` / `30` | 长期记忆默认需经 `C→M` 人工审批；可选仅对低风险偏好直通；Tombstone 软删保留 30 天 |
| `SHADOW_MODE` | `false` | 设为 `true` 时主路径返回 `stable`，旁路异步跑 `canary` 写 `shadow_runs.jsonl` |

#### 核心 HTTP 端点
| 端点 | 方法 | 说明 |
|---|---|---|
| `/api/chat/stream` | `POST` | SSE 流式问答（推送 `progress`、`meta_update`、`token`、`revise`、`sources`、`done`） |
| `/api/review` | `POST` | HITL 人工复核决定（`approved` / `needs_revision`）与批注写回 `RunTrace` 与 `AuditChain` |
| `/api/review/queue` · `/api/review/blind-submit` · `/api/review/calibration` | `GET` / `POST` | 匿名双盲复核队列、打分提交与实时 PAVA 校准 / Cohen's Kappa 报告 |
| `/api/memory/{user_id}` · `/candidates/{id}/approve\|reject` · `/tombstones/{id}/restore` | `GET` / `POST` | 记忆快照/待审候选/Tombstone 查询，以及候选审批、删除提案审批与墓碑恢复 |
| `/api/traces` · `/api/audit/verify` · `/api/registry` | `GET` | 查询运行轨迹、验证 SHA-256 审计哈希链完整性、查看版本注册表 |
| `/api/health` · `/api/metrics` | `GET` | K8s 健康探针与 Prometheus 指标导出 |

</details>

---

## 项目结构

```text
FinDraft-AI/
├── agent/                  # ReAct 编排、三级意图路由、版本注册表、A2A 预留接口与 4 个领域 Skills
├── rag/                    # BGE-M3 混合检索（含排序前 ACL）、LLM 实体抽图、图谱多跳与结构化索引
├── memory/                 # M/C/P/T/A 记忆状态机、安全转义 sanitize、PostgresSaver 与匿名双盲复核队列
├── tools/                  # Tavily 并发检索、trafilatura 异步流式抓取与 BGE-M3 语义重排（降级中文 char_wb TF-IDF）
├── utils/                  # 独立判断层、异步 BGE-M3 隔离、三段级联护栏、状态码智能重试、三元组错绑校验、Platt/PAVA 自适应校准与 AuditChain
├── evals/                  # 8 套评测（含 120 条跨季 FinanceBench、记忆不变式、Promptfoo 红队与门禁）
├── frontend/               # Next.js 16 + React 19 工作台（MetaBar、EvidenceDrawer、BlindReviewModal）
├── scripts/                # 真实财报 PDF 双轨入库、跨季基准生成、灰度对比、版本回滚与并发压测
├── tests/                  # 单元测试与端到端集成测试（含第 1 梯队加固、P0 判断层与 P1 韧性/护栏测试）
├── k8s/ & monitoring/      # Kubernetes 部署清单（PVC/HPA/Ingress/Redis）与 Prometheus/Grafana
├── server.py               # FastAPI SSE 服务入口
├── docker-compose.yml      # 本地全栈编排
└── deploy-all.ps1          # Windows K8s 一键构建与滚动部署脚本
```

---

## 与高星开源项目对照

- **[virattt/dexter](https://github.com/virattt/dexter)**：借鉴其 `SKILL.md` 领域工作流封装、独立运行工作区（对应 `EvidencePool` + `RunTrace`）与步数/循环防失控护栏。
- **[AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot)**：落地 *"models reason, software computes, systems verify"* —— 算术交由 AST 白名单 `calculator`，引用与数字一致性交由不共享上下文的代码校验器核验。
- **[TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents)**：借鉴其严格信源锚定与风控隔离思想，并在 [agent/a2a_adapter.py](agent/a2a_adapter.py) 预留多 Agent 拆分契约。
- **[miurla/morphic](https://github.com/miurla/morphic)** & **[OpenBB-finance/workspace](https://github.com/OpenBB-finance/workspace)**：借鉴横向信源卡片、右侧证据核查抽屉与深海石板金融终端信息密度设计。
- **[NVIDIA/NeMo-Guardrails](https://github.com/NVIDIA/NeMo-Guardrails)** & **[patronus-ai/financebench](https://github.com/patronus-ai/financebench)** & **[argilla-io/argilla](https://github.com/argilla-io/argilla)**：分别对应规范原型对比边界与多轮 Crescendo 防护、跨季财报数值容差基准，以及匿名双盲标注队列。

---

## 已知局限

1. **真实持牌人员盲测数据仍在积累中**：已完成匿名双盲队列、Cohen's Kappa 与 PAVA 保序校准闭环，生产环境仍需持牌分析师与合规官持续标注。
2. **语义护栏依赖本地 BGE-M3 单例**：若显式关闭本地向量模型（`RAG_USE_TRANSFORMERS=0`），隐喻与长程多轮语义拦截将退回正则与关键字护栏。
3. **真实财报 PDF 已支持入库，跨季基准仍以离线回放为主**：已通过 `scripts/ingest_financial_pdf.py` 打通官方季报（如比亚迪/宁德时代 2025Q3）双轨解析入库；但 120 条 `financebench` 跨 5 季回归门禁仍运行在离线确定性基线上，全市场自动化拉取与在线大模型对照费用评估需接入生产调度后持续补齐。

---

## License

MIT
