# Git Worktree Feature Plans

## Feature 1: Entity-Aware Knowledge Graph Builder
**任务描述**: 从 `ner_rel_fulltext_full.json` 加载实体和关系标注，构建跨文档实体关系网络，识别高频实体三角，为问题生成提供结构化知识基础。

**实现文件**: `src/agents/kg_builder.py`

---

## Feature 2: Entity-Driven Question Generator
**任务描述**: 基于实体图谱采样跨文档实体链，利用 LLM 生成需要多步推理的跨文档问题（比较类、机制类、验证类），确保问题涉及至少2篇文献。

**实现文件**: `src/agents/question_generator.py`

---

## Feature 3: Document Retriever with Noise Injection
**任务描述**: 根据问题实体检索相关 Gold Papers，实现智能噪音文献选择策略（相同实体但无关关系、Jaccard 相似度 0.3-0.6），加载句子级文本。

**实现文件**: `src/agents/doc_retriever.py`

---

## Feature 4: Supporting Fact Extractor
**任务描述**: 利用 sid 标注快速定位包含实体和关系的句子，使用 LLM 选择支撑推理的最小句子集合，验证最小性（删除任意句子导致无法回答）。

**实现文件**: `src/agents/fact_extractor.py`

---

## Feature 5: CopyPaste Answer Generator
**任务描述**: 生成包含 `<|EVIDENCE|>` 标签的推理过程，强制逐字复制 Supporting Facts 文本，进行字符级匹配验证，确保上下文忠实性。

**实现文件**: `src/agents/answer_generator.py`

---

## Feature 6: Multi-Dimensional Quality Controller
**任务描述**: 实施四维度质量控制：跨文档验证（≥2 pmcids）、实体覆盖检查、最小化验证、逐字复制验证，输出通过/失败决策及详细日志。

**实现文件**: `src/agents/quality_controller.py`

---

## Feature 7: LangGraph State Machine
**任务描述**: 定义 `SynthesisState` TypedDict，实现6节点状态图（对应6个阶段），配置检查点支持（SqliteSaver），提供可视化功能（Mermaid）。

**实现文件**: `src/graph/synthesis_graph.py`

---

## Feature 8: Main Agent Orchestrator
**任务描述**: 封装完整的数据合成流程，初始化 LLM 客户端（OpenAI SDK 兼容），加载标注数据，执行端到端管线，实现错误重试和状态恢复。

**实现文件**: `src/agents/copypaste_agent.py`

---

## Feature 10: Parallel Experiment Runner
**任务描述**: 跨多个 worktree 并行执行实验，分布式批量生成（2000 样本分配到不同 worktree），聚合实验结果，检测和解决冲突。

**实现文件**: `scripts/run_parallel_experiments.py`

**配置文件**: `config/experiments.yaml`

---

## Feature 11: Experiment Comparison Tool
**任务描述**: 比较不同 worktree 的实验质量指标（通过率、Evidence F1、实体覆盖率），生成对比报告（Markdown/HTML），统计显著性测试，合并成功实验到 main 分支。

**实现文件**: `scripts/compare_experiments.py`

---

## Feature 12: Sentencised XML Parser
**任务描述**: 解析带 `<SENT sid="N">` 标签的 XML 文献，根据 sid 提取句子文本，批量加载多个 PMCID，实现缓存提升性能。

**实现文件**: `src/data/xml_parser.py`

**API 示例**:
```python
parser = SentencisedXMLParser("articles/Sentencised/")
text = parser.get_sentence("PMC1234567", sid=42)
```

---

## Feature 13: Annotation Loader
**任务描述**: 加载和过滤 `ner_rel_fulltext_full.json`，按 PMCID 提取实体（GP/DS/OG）和关系（YGD/NGD），提供统计和验证功能。

**实现文件**: `src/data/annotation_loader.py`

---

## Feature 14: Dataset Exporter
**任务描述**: 导出训练集为 JSON 格式，生成统计报告，划分 train/val/test 集合，验证数据格式。

**实现文件**: `src/data/dataset_exporter.py`

**输出文件**:
- `data/final/copypaste_training_dataset.json`
- `data/final/dataset_stats.json`

---

## Feature 15: Configuration Management System
**任务描述**: 实现基于环境的配置系统，支持多层级配置（base/dev/production），管理 LLM API 参数、数据路径、实验参数。

**实现文件**: `config/settings.py`

**配置文件**:
- `config/base.yaml`
- `config/dev.yaml`
- `config/production.yaml`

---

## Feature 16: Secrets Management
**任务描述**: 安全存储 GLM-4.7 API 密钥，支持环境变量覆盖，启动时验证配置，防止密钥泄露到 git 仓库。

**实现文件**: `config/secrets.yaml` (gitignored)

---

## Feature 17: Batch Dataset Generator
**任务描述**: 批量生成 2000 个训练样本，支持并行 API 调用（速率限制），实现检查点/恢复功能，定期保存（每 100 样本），错误日志和恢复。

**实现文件**: `scripts/generate_dataset.py`

**使用示例**:
```bash
python scripts/generate_dataset.py \
  --num-samples 2000 \
  --batch-size 10 \
  --checkpoint-interval 100
```

---

## Feature 18: Progress Monitoring Dashboard
**任务描述**: 实时显示生成进度、成功/失败率、ETA 计算、资源使用监控（API 调用次数、token 消耗、预估成本）。

**实现文件**: `scripts/monitor_progress.py`

**Dashboard 示例**:
```
Progress: 450/2000 (22.5%) | ETA: 2h 15m
✓ Passed: 412 (91.6%)
✗ Failed: 38 (8.4%)
Current Stage: generate_answer
```

---

## Feature 19: Structured Logging System
**任务描述**: 实现 JSON 格式结构化日志，按样本和阶段记录，区分日志级别（INFO/WARNING/ERROR/DEBUG），追踪 API 失败和数据错误。

**实现文件**: `src/utils/logger.py`

---

## Feature 20: Metrics Collector
**任务描述**: 收集 API 调用延迟、token 使用量、质量指标聚合、成本估算，提供可视化仪表盘。

**实现文件**: `src/utils/metrics.py`

**输出指标**:
- 总 API 调用次数
- 平均延迟
- Token 消耗
- 预估成本

---

## Feature 21: Unit Test Suite
**任务描述**: 编写单元测试覆盖核心功能（实体索引构建、关系图谱、跨文档链检测、问题生成、事实提取、证据复制验证）。

**测试目录**: `tests/unit/`

**测试框架**: pytest

---

## Feature 22: Integration Test Suite
**任务描述**: 端到端管线测试（小样本）、质量控制验证、API mock 测试、数据格式验证。

**测试目录**: `tests/integration/`

---

## Feature 23: Dataset Validation Script
**任务描述**: 验证整个数据集格式、检查 schema 合规性、计算质量指标、生成验证报告。

**实现文件**: `scripts/validate_dataset.py`

---

## Feature 24: Experiment Report Generator
**任务描述**: 生成 HTML/Markdown 实验报告，包含质量指标、可视化图表、样本分析（优秀/糟糕示例）、API 使用统计、改进建议。

**实现文件**: `scripts/generate_report.py`

**报告章节**:
1. 概览（样本数、通过率）
2. 质量指标（实体覆盖、最小化、Evidence F1）
3. 样本分析
4. API 使用统计
5. 建议

---

## Feature 25: Dependency Management
**任务描述**: 定义 Python 依赖包（openai, langgraph, networkx, lxml, pydantic 等），版本管理，环境隔离。

**实现文件**: `requirements.txt`

**核心依赖**:
```
openai>=1.0.0
langgraph>=0.2.0
networkx>=3.0
lxml>=5.0
pydantic>=2.0
```

---

## Feature 26: Pre-commit Hooks
**任务描述**: 配置 pre-commit 钩子实现自动代码检查（Python linting、类型检查、格式验证、密钥检测），防止低质量代码提交。

**实现文件**: `.pre-commit-config.yaml`

**钩子列表**:
- ruff (Python linting)
- mypy (Type checking)
- Schema validation (数据格式)
- Secret detection (防止 API key 提交)

---

## Feature 27: Project Structure Initialization
**任务描述**: 创建项目目录结构（src/, tests/, data/, config/, scripts/），设置 __init__.py，配置 .gitignore。

**脚本**: `scripts/init_project.py`

**目录结构**:
```
europepmc-corpus/
├── src/
│   ├── agents/
│   ├── graph/
│   ├── data/
│   └── utils/
├── tests/
│   ├── unit/
│   └── integration/
├── data/
│   ├── interim/
│   └── final/
├── config/
├── scripts/
└── docs/
```

---

## Feature 28: API Documentation Generator
**任务描述**: 自动生成 API 文档，包含所有公共接口、使用示例、参数说明、代码注释。

**实现文件**: `docs/API.md` (auto-generated)

**工具**: sphinx 或 mkdocs

---

## 实施顺序建议

### 阶段 0: 基础设施
1. Feature 27: 项目结构初始化
2. Feature 25: 依赖管理
3. Feature 15: 配置系统
4. Feature 16: 密钥管理
5. Feature 12: XML Parser (worktree: feature-xml-parser)
6. Feature 13: Annotation Loader (worktree: feature-annotation-loader)

### 阶段 1: 核心管线（并行开发）
7. Feature 1: KG Builder (worktree: feature-kg-builder)
8. Feature 2: Question Generator (worktree: feature-question-gen)
9. Feature 3: Doc Retriever (worktree: feature-doc-retrieval)


### 阶段 2: 答案生成与质量控制（并行开发）
10. Feature 4: Fact Extractor (worktree: feature-fact-extractor)
11. Feature 5: Answer Generator (worktree: feature-answer-gen)
12. Feature 6: Quality Controller (worktree: feature-quality)

### 阶段 3: 集成与编排
13. Feature 7: LangGraph 状态机
14. Feature 8: 主 Agent 编排器

### 阶段 4: 批量处理与监控
15. Feature 17: 批量生成脚本
16. Feature 18: 进度监控
17. Feature 19: 结构化日志
18. Feature 20: 指标收集

### 阶段 5: 数据导出与验证
19. Feature 14: 数据集导出器
20. Feature 23: 数据集验证
21. Feature 21: 单元测试
22. Feature 22: 集成测试

### 阶段 6: 实验与优化
23. Feature 10: 并行实验运行器
24. Feature 11: 实验对比工具
25. Feature 24: 实验报告生成器

### 阶段 7: 发布准备
26. Feature 28: API 文档生成器
27. Feature 26: Pre-commit 钩子

---

## Git Worktree 分支策略

### 主分支
- `main`: 稳定的生产代码

### 特性分支（并行开发）
- `feature-kg-builder`: Feature 1 实现期间
- `feature-question-gen`: Feature 2 实现期间
- `feature-doc-retrieval`: Feature 3 实现期间
- `feature-fact-extractor`: Feature 4 实现期间
- `feature-answer-gen`: Feature 5 实现期间
- `feature-quality`: Feature 6 实现期间

### 实验分支（对比不同配置）
- `experiment-baseline`: 基线配置
- `experiment-high-temp`: 高温度采样
- `experiment-conservative`: 保守配置
- `experiment-noise-v2`: 新噪音策略
- `experiment-distillation`: 蒸馏优化

### 工作流示例
```bash
# 创建特性分支 worktree
git worktree add ../feature-kg-builder feature-kg-builder
cd ../feature-kg-builder
# 开发 Feature 1...

# 创建实验分支 worktree
git worktree add ../experiment-baseline experiment-baseline
cd ../experiment-baseline
# 运行基线实验...

# 对比实验结果
python scripts/compare_experiments.py \
  --worktrees ../experiment-baseline ../experiment-high-temp

# 合并成功的实验
git checkout main
git merge experiment-baseline
```

---

## 总结

**总计**: 28 个 Features

**核心 Features**: 8 个（数据合成管线 6 阶段 + 状态机 + 编排器）
**支撑 Features**: 12 个（数据处理、配置、日志、监控）
**测试 Features**: 3 个（单元测试、集成测试、验证）
**实验 Features**: 3 个（并行运行、对比、报告）
**工程 Features**: 2 个（依赖、钩子）

**预计开发周期**: 9 周（按阶段顺序实施）

