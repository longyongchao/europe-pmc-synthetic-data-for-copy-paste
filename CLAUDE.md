# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

### 核心目标：Reasoning with CopyPaste Dataset Synthesis

基于 Europe PMC Corpus 的 **300 篇人工标注文献**（包含 Gene/Protein、Disease、Organism 实体及 Gene-Disease 关系标注），利用 LLM Agent 技术自动合成 **Reasoning with CopyPaste** 任务所需的训练集。

- **数据源**: `annotations/JSON/ner_rel_fulltext_full.json`（专家标注的 NER + 关系数据）
- **输出**: 约 2000 条跨文档推理训练样本
- **方法**: **实体驱动** 的 LLM Agent 自动化数据合成（GLM-4.7）
- **目的**: 训练 Large Reasoning Model 在 RAG 任务中通过逐字复制证据来增强上下文忠实性和可验证性

### 实体标注数据说明

**`ner_rel_fulltext_full.json` 包含专家标注信息**:

- **实体类型**:
  - `GP` (Gene/Protein): 基因/蛋白质
  - `DS` (Disease): 疾病
  - `OG` (Organism): 生物体

- **关系类型**:
  - `YGD`: Gene-Disease 存在关系
  - `NGD`: Gene-Disease 无关系
  - `AMB`: 模糊关系

- **数据结构**:
  ```json
  {
    "PMC1234567": {
      "annotations": [
        {
          "text": "BRCA1",
          "type": "GP",
          "offset": [0, 5],
          "sid": 42
        },
        {
          "relation": "YGD",
          "arg1": "BRCA1",
          "arg2": "breast cancer"
        }
      ],
      "doc_len": 5234
    }
  }
  ```

**⚠️ 关键原则**: 数据合成过程必须**充分利用**这些人类专家标注信息，而非仅将文献视为纯文本。实体标注是数据合成的核心驱动力。

## Environment Setup

```bash
# 安装 Python 依赖
pip install openai networkx matplotlib langgraph langchain-community

# 如果需要分析原始标注数据（可选）
conda activate stats  # 使用已有的 conda 环境
```

**关键依赖**:
- `openai`: OpenAI SDK（兼容多家 API 厂商）
- `networkx`: 知识图谱构建
- `langgraph`: **Agent 框架**（基于状态图的多阶段工作流）
- `lxml`: 解析 Sentencised XML 文献

### Agent 框架选择：LangGraph

推荐使用 **LangGraph** 作为 Agent 框架，原因：

1. **状态图架构**: 6 阶段数据合成流程天然适合状态图建模
2. **成熟稳定**: LangChain 生态系统，社区活跃
3. **可视化**: 内置状态图可视化工具（Mermaid）
4. **可观测性**: 每个节点的输入输出清晰可见
5. **容错性**: 支持重试、回滚、检查点等机制

#### 框架对比

| 特性 | **LangGraph** ✅ | AutoGen | CrewAI | LangChain Agent |
|------|-----------------|---------|--------|-----------------|
| **适用场景** | 多阶段工作流 | 多 Agent 对话 | 角色扮演协作 | 工具调用 |
| **本项目匹配度** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ | ⭐⭐ |
| **状态管理** | ✅ TypedDict | ❌ | ❌ | ❌ |
| **可视化** | ✅ Mermaid | ❌ | ❌ | ❌ |
| **检查点/恢复** | ✅ SqliteSaver | ❌ | ❌ | ❌ |
| **学习曲线** | 中等 | 中等 | 低 | 中等 |

**为什么 LangGraph 最适合**:
- 本项目是**线性 6 阶段流程**（非多 Agent 对话）
- 需要**清晰的状态传递**和**中间结果保存**
- 需要**可视化调试**和**质量控制断点**

#### LangGraph 状态图示例

```
[build_kg] → [generate_question] → [retrieve_docs] → [extract_facts] → [generate_answer] → [validate_quality] → [END]
```

每个节点都是一个函数，接收 `SynthesisState` 并返回更新后的状态。

## 数据文件说明

### 输入数据

1. **`annotations/JSON/ner_rel_fulltext_full.json`** (核心输入)
   - 300 篇 PMC 文献的专家标注
   - 包含实体（GP, DS, OG）和关系（YGD, NGD）
   - 数据合成必须基于此文件

2. **`articles/Sentencised/`** (文献文本)
   - 预处理后的句子级文本
   - 格式：`<SENT sid="N">` 标注句子 ID
   - 用于提取 Supporting Facts

### 输出数据

**`data/copypaste_training_dataset.json`**: 最终生成的训练集（约 2000 条样本）

---

## Reasoning with CopyPaste 任务说明

### 概念定义

**Reasoning with CopyPaste** 是一种在 RAG（Retrieval-Augmented Generation）任务中使 Large Reasoning Model (LRM) 在推理时从不同文献中逐字复制与查询相关证据的技术。

#### 核心目标

1. **增强上下文忠实度**: 通过显式的字面锚定（literal anchoring），迫使 LRM 的推理过程更加关注检索到的上下文
2. **提高可验证性**: 用户可以点击显式标注的证据直接跳转到源文献，验证推理依据

#### 格式示例

```
<|think|>Upon reviewing the test results, I notice that <|EVIDENCE|>the patient's white blood cell count rose by 30% after antibiotic treatment</|EVIDENCE|>, which suggests infection control progress. However, since <|EVIDENCE|>their C-reactive protein level only decreased by 10%</|EVIDENCE|>, the inflammatory response might not have subsided significantly.</|think|>
<|answer|>inflammation lingers</|answer|>
```

- `<|think|>`: 推理过程，其中嵌入了 `<|EVIDENCE|>` 标签标注的证据文本
- `<|answer|>`: 最终答案（简洁的结论）

### 训练数据集格式

每条训练样本包含以下字段：

```json
{
  "question": "跨文档推理问题",
  "context": {
    "gold_papers": ["PMC1234567", "PMC2345678"],
    "noise_papers": ["PMC3456789"],
    "documents": {
      "PMC1234567": {
        "title": "...",
        "sentences": [
          {"sid": 1, "text": "..."},
          {"sid": 2, "text": "..."}
        ]
      }
    }
  },
  "supporting_facts": [
    {"pmcid": "PMC1234567", "sid": 5, "text": "..."},
    {"pmcid": "PMC2345678", "sid": 12, "text": "..."}
  ],
  "synthetic_answer": {
    "reasoning": "<|think|>...<|EVIDENCE|>...</|EVIDENCE|>...</|think|>",
    "final_answer": "<|answer|>...</|answer|>"
  }
}
```

#### 字段说明

1. **Question**
   - 必须跨越至少两份 PMC Paper 才能回答
   - 需要多步推理，而非简单的知识召回
   - 示例：比较两个基因在不同疾病中的表达差异，并推断其生物学意义

2. **Context**
   - **Gold Papers**: 回答问题所需的文献（2-5篇）
   - **Noise Papers**: 干扰性文献，包含貌似相关但无关的信息（1-3篇）
   - **Documents**: 完整的句子级文本，包含 sid（sentence ID）用于定位

3. **Supporting Facts**
   - Gold Papers 中支撑解答的最小句子集合
   - 约束：少一句不行（推理缺失），多一句也不行（冗余）
   - 每个事实包含：pmcid, sid, text

4. **Synthetic Answer**
   - **Reasoning**: 推理过程，必须嵌入 `<|EVIDENCE|>` 标签标注的逐字复制文本
   - **Final Answer**: 简洁的最终答案
   - 必须严格基于 Context 和 Supporting Facts，不得使用外部知识

### 数据合成方案：实体驱动的 LLM Agent

#### 核心原则

**充分利用人类专家标注信息**。数据合成的每个阶段都应以 `ner_rel_fulltext_full.json` 中的实体（GP, DS, OG）和关系（YGD, NGD）为核心驱动，而非将文献视为纯文本。

#### 技术方案：6 阶段实体驱动流程

##### 阶段 1: 实体感知知识图谱构建

**目标**: 构建跨文档的实体关系网络，识别推理模式

**输入**: `ner_rel_fulltext_full.json`（实体 + 关系标注）

**输出**:
- **实体索引**:
  ```python
  entity_index = {
      "GP": {
          "BRCA1": ["PMC1234567", "PMC2345678"],  # 包含该实体的文献
          "TP53": [...]
      },
      "DS": {
          "breast cancer": [...],
          "lung cancer": [...]
      }
  }
  ```

- **关系图谱**:
  ```python
  relation_graph = {
      "PMC1234567": {
          "relations": [
              ("BRCA1", "YGD", "breast cancer"),
                              ]
      }
  }
  ```

- **跨文档实体链**: 识别在多文档中共同出现的实体组合（如 Gene1-Disease1 在 5 篇文献中同时出现）

**利用实体标注的方法**:
1. 基于 `YGD/NGD` 关系构建 **Gene-Disease 二分图**
2. 识别 **高频实体三角**（如 Gene1-Disease1-Gene2）
3. 计算实体的 **跨文档共现度**（用于后续文档检索）

---

##### 阶段 2: 基于实体图谱的问题生成

**目标**: 生成需要跨文档推理的问题

**输入**: 实体索引 + 关系图谱

**策略**:

1. **实体三角采样**:
   - 从跨文档实体链中采样（如 Gene1-Disease1-Gene2 分布在 3 篇不同文献）
   - 确保实体来自至少 2 篇不同文献（强制跨文档）

2. **问题类型**:
   - **比较类**: "比较 Gene1 在 Disease1 和 Disease2 中的表达差异及其临床意义"
   - **推理类**: "基于 Gene1 和 Gene2 在 Disease1 中的 YGD 关系，推断潜在的协同机制"
   - **验证类**: "Gene1 在 Disease1 和 Disease2 中是否具有相反的调节作用？"

3. **LLM 生成**:
   ```python
   prompt = f"""
   你是生物医学文献分析专家。基于以下实体关系图谱，生成一个跨文档推理问题。

   实体三角：
   - Gene1: {gene1} (出现在文献: {docs_gene1})
   - Gene2: {gene2} (出现在文献: {docs_gene2})
   - Disease1: {disease1} (出现在文献: {docs_disease1})

   关系：
   - {gene1} YGD {disease1} (文献 A)
   - {gene2} YGD {disease1} (文献 B)
   - {gene1} NGD {disease2} (文献 C)

   要求：
   1. 问题必须跨至少两篇文献才能回答
   2. 需要多步推理（非简单检索）
   3. 涉及实体间的关系推理
   """
   ```

---

##### 阶段 3: 实体驱动的文档检索与噪音注入

**目标**: 构建包含 Gold Papers 和 Noise Papers 的 Context

**Gold Papers 检索**:
- 基于问题中的实体，从 `entity_index` 检索包含这些实体的文献
- 确保覆盖问题所需的所有实体关系

**Noise Papers 注入**（关键挑战）:
- **策略 1**: 选择包含相同实体但无关关系的文献
  - 例：问题涉及 "BRCA1 - YGD - breast cancer"，噪音文献选择 "BRCA1 - NGD - lung cancer"
- **策略 2**: 基于实体重叠度选择噪音
  - 计算噪音文献与问题实体的 Jaccard 相似度
  - 选择相似度在 0.3-0.6 之间的文献（貌似相关但实际无关）

**利用实体标注**:
- 使用 `entity_index` 快速定位包含特定实体的文献
- 使用 `relation_graph` 验证 Gold Papers 中确实包含所需关系

---

##### 阶段 4: 基于实体对齐的 Supporting Facts 提取

**目标**: 提取支撑推理的最小句子集合

**输入**: Question + Gold Papers（包含 sid 标注的句子）

**策略**:

1. **实体定位**:
   - 从 Gold Papers 中提取包含问题实体的句子
   - 利用 `ner_rel_fulltext_full.json` 中的 `sid` 信息快速定位

2. **关系句子提取**:
   - 提取包含 `YGD/NGD` 关系的句子
   - 这些句子通常是推理的核心证据

3. **最小化验证**:
   - 迭代删除句子，验证问题是否仍可回答
   - 使用 LLM 验证必要性：删除后是否导致推理缺失？

**示例**:
```python
# 问题: "比较 BRCA1 和 TP53 在 breast cancer 中的作用差异"

# Supporting Facts (最小集合):
[
  {"pmcid": "PMC1234567", "sid": 42, "text": "BRCA1 mutations lead to defective DNA repair in breast cancer cells."},
  {"pmcid": "PMC2345678", "sid": 87, "text": "TP53 acts as a tumor suppressor by inducing apoptosis in breast cancer."},
  {"pmcid": "PMC1234567", "sid": 45, "text": "Unlike BRCA1, TP53 dysfunction is associated with chemotherapy resistance."}
]
```

---

##### 阶段 5: 逐字复制格式的 Synthetic Answer 生成

**目标**: 生成包含 `<|EVIDENCE|>` 标签的推理过程

**输入**: Question + Context + Supporting Facts

**策略**:

1. **推理生成**:
   ```python
   prompt = f"""
   基于以下 Supporting Facts，生成推理过程和最终答案。

   Question: {question}

   Supporting Facts:
   {supporting_facts}

   要求：
   1. 推理过程必须逐字复制 Supporting Facts 中的文本（使用 <|EVIDENCE|> 标签）
   2. 不得添加 Supporting Facts 之外的信息
   3. 逻辑连贯，逐步推理

   格式：
   <|think|>推理过程</|think|>
   <|answer|>最终答案</|answer|>
   """
   ```

2. **逐字复制验证**:
   ```python
   def verify_evidence_copy(answer, supporting_facts):
       """验证 <|EVIDENCE|> 中的文本是否逐字复制"""
       evidence_texts = extract_evidence_texts(answer)
       for evidence in evidence_texts:
           for fact in supporting_facts:
               if evidence in fact["text"]:
                   continue
               else:
                   return False, "Evidence not in supporting facts"
       return True, "All evidences verified"
   ```

---

##### 阶段 6: 多维度质量控制

**验证维度**:

1. **跨文档验证**:
   - 问题是否需要至少 2 篇文献？（验证 Supporting Facts 的 pmcid 分布）

2. **实体标注利用验证**:
   - Supporting Facts 是否覆盖问题中的所有实体？
   - 是否利用了 `YGD/NGD` 关系标注？

3. **最小化验证**:
   - 删除任意一个 Supporting Fact，问题是否无法回答？

4. **逐字复制验证**:
   - `<|EVIDENCE|>` 中的文本是否字符级匹配 Supporting Facts？

#### 数据合成流程图

```
ner_rel_fulltext_full.json (实体+关系标注)
         ↓
   [阶段1: 实体感知知识图谱构建]
         - 构建实体索引
         - 构建关系图谱
         - 识别跨文档实体链
         ↓
   [阶段2: 基于实体图谱的问题生成]
         - 实体三角采样
         - LLM 生成跨文档问题
         ↓
   [阶段3: 实体驱动的文档检索]
         - Gold Papers: 基于实体索引检索
         - Noise Papers: 相同实体但无关关系
         ↓
   [阶段4: 基于实体对齐的 Supporting Facts 提取]
         - 利用 sid 快速定位实体句子
         - 提取 YGD/NGD 关系句子
         - 最小化验证
         ↓
   [阶段5: 逐字复制格式的 Answer 生成]
         - LLM 生成推理过程
         - 字符级匹配验证
         ↓
   [阶段6: 多维度质量控制]
         - 跨文档验证
         - 实体利用验证
         - 最小化验证
         ↓
   final_training_dataset.json (2000 samples)
```

### LLM API 配置

**模型**: GLM-4.7 (智谱 AI BigModel)

使用 OpenAI SDK 兼容接口，方便切换不同 API 厂商：

```python
from openai import OpenAI

# API 配置
API_KEY = "3054b366b2868b315f5a4cb6f5e5fae9.GVbQ1PQVYmgDzm4K"
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"  # 智谱 AI base URL
MODEL = "glm-4.7"  # 或 "glm-4-flash" (快速版)

# 初始化客户端（使用 OpenAI SDK）
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

# 调用示例
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a scientific paper analysis expert..."},
        {"role": "user", "content": "Generate a multi-hop reasoning question..."}
    ],
    temperature=0.7,
    max_tokens=2000
)

answer = response.choices[0].message.content
```

#### 切换到其他 API 厂商

只需修改 `BASE_URL` 和 `MODEL` 即可：

```python
# 示例 1: 切换到 OpenAI
client = OpenAI(
    api_key="your-openai-api-key",
    base_url="https://api.openai.com/v1"  # OpenAI base URL
)
MODEL = "gpt-4.7"

# 示例 2: 切换到 Azure OpenAI
client = OpenAI(
    api_key="your-azure-api-key",
    base_url="https://your-resource.openai.azure.com/openai/deployments/your-deployment"
)
MODEL = "gpt-4.7"

# 示例 3: 切换到本地模型（如 Ollama）
client = OpenAI(
    api_key="dummy-key",  # 本地模型可能需要 dummy key
    base_url="http://localhost:11434/v1"
)
MODEL = "llama3"
```

**优势**: 所有代码保持不变，只需修改初始化参数即可切换不同厂商。

#### Agent 架构：基于 LangGraph 的状态图实现

推荐使用 **LangGraph** 框架实现数据合成流程，将 6 个阶段建模为状态图节点。

```python
from typing import TypedDict, Annotated, List, Dict, Set
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from openai import OpenAI
import networkx as nx
import json
import operator

# ==================== 状态定义 ====================

class SynthesisState(TypedDict):
    """数据合成流程的状态"""
    # 阶段1输出
    entity_index: Dict[str, Dict[str, Set[str]]]
    relation_graph: nx.Graph
    cross_doc_chains: List[Dict]

    # 阶段2输出
    entity_chain: Dict
    question: str

    # 阶段3输出
    context: Dict

    # 阶段4输出
    supporting_facts: List[Dict]

    # 阶段5输出
    synthetic_answer: Dict

    # 阶段6输出
    quality_results: Dict
    is_valid: bool

    # 元数据
    errors: List[str]
    current_stage: str

# ==================== Agent 类 ====================

class CopyPasteDataSynthesisAgent:
    """
    基于 LangGraph 的实体感知数据合成 Agent
    """

    def __init__(
        self,
        annotations_path: str,
        api_key: str,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/",
        model: str = "glm-4-plus"
    ):
        # LLM 客户端
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

        # 加载标注数据
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)

        # 构建状态图
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """构建 LangGraph 状态图"""
        workflow = StateGraph(SynthesisState)

        # 添加节点（6个阶段）
        workflow.add_node("build_kg", self._build_knowledge_graph)
        workflow.add_node("generate_question", self._generate_question)
        workflow.add_node("retrieve_docs", self._retrieve_documents)
        workflow.add_node("extract_facts", self._extract_supporting_facts)
        workflow.add_node("generate_answer", self._generate_synthetic_answer)
        workflow.add_node("validate_quality", self._validate_quality)

        # 定义边（线性流程）
        workflow.set_entry_point("build_kg")
        workflow.add_edge("build_kg", "generate_question")
        workflow.add_edge("generate_question", "retrieve_docs")
        workflow.add_edge("retrieve_docs", "extract_facts")
        workflow.add_edge("extract_facts", "generate_answer")
        workflow.add_edge("generate_answer", "validate_quality")
        workflow.add_edge("validate_quality", END)

        # 编译图（添加检查点支持）
        memory = SqliteSaver.from_conn_string(":memory:")
        return workflow.compile(checkpointer=memory, interrupt_before=["validate_quality"])

    # ==================== 节点函数 ====================

    def _build_knowledge_graph(self, state: SynthesisState) -> SynthesisState:
        """阶段1: 构建实体感知知识图谱"""
        print("🔧 阶段1: 构建知识图谱...")

        state["entity_index"] = self._build_entity_index()
        state["relation_graph"] = self._build_relation_graph()
        state["cross_doc_chains"] = self._find_cross_doc_chains()
        state["current_stage"] = "kg_built"

        print(f"✓ 实体索引构建完成: {sum(len(v) for v in state['entity_index'].values())} 个实体")
        print(f"✓ 关系图谱构建完成: {state['relation_graph'].number_of_edges()} 条边")
        print(f"✓ 识别 {len(state['cross_doc_chains'])} 个跨文档实体链")

        return state

    def _generate_question(self, state: SynthesisState) -> SynthesisState:
        """阶段2: 基于实体图谱生成问题"""
        print("📝 阶段2: 生成跨文档问题...")

        # 随机采样一个跨文档实体链
        import random
        entity_chain = random.choice(state["cross_doc_chains"])
        state["entity_chain"] = entity_chain

        # 使用 LLM 生成问题
        prompt = f"""
你是生物医学文献分析专家。基于以下实体关系图谱，生成一个跨文档推理问题。

实体三角：
- Gene1: {entity_chain['entities'][0]} (出现在文献: {entity_chain['docs_by_entity'][entity_chain['entities'][0]]})
- Disease: {entity_chain['entities'][1]} (出现在文献: {entity_chain['docs_by_entity'][entity_chain['entities'][1]]})
- Gene2: {entity_chain['entities'][2]} (出现在文献: {entity_chain['docs_by_entity'][entity_chain['entities'][2]]})

跨文档分布：这些实体分布在 {len(entity_chain['documents'])} 篇不同的文献中。

要求：
1. 问题必须跨至少两篇文献才能回答
2. 需要多步推理（非简单检索）
3. 涉及实体间的关系推理（如比较、机制推断、验证）

示例问题：
- "比较 {entity_chain['entities'][0]} 和 {entity_chain['entities'][2]} 在 {entity_chain['entities'][1]} 中的作用机制有何不同？"
- "基于 {entity_chain['entities'][0]} 和 {entity_chain['entities'][2]} 在 {entity_chain['entities'][1]} 中的关系，推断潜在的协同或拮抗机制。"

请生成一个类似的问题（只输出问题，不要解释）：
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8
        )

        state["question"] = response.choices[0].message.content.strip()
        state["current_stage"] = "question_generated"

        print(f"✓ 问题生成完成: {state['question']}")

        return state

    def _retrieve_documents(self, state: SynthesisState) -> SynthesisState:
        """阶段3: 检索文档并注入噪音"""
        print("📚 阶段3: 检索文档并注入噪音...")

        # Gold Papers
        gold_papers = list(set(state["entity_chain"]["documents"]))

        # Noise Papers
        noise_papers = self._select_noise_papers(state["entity_chain"], num_noise=2)

        # 加载文献内容
        documents = self._load_documents(gold_papers + noise_papers)

        state["context"] = {
            "gold_papers": gold_papers,
            "noise_papers": noise_papers,
            "documents": documents
        }
        state["current_stage"] = "docs_retrieved"

        print(f"✓ 检索 {len(gold_papers)} 篇 Gold Papers")
        print(f"✓ 添加 {len(noise_papers)} 篇 Noise Papers")

        return state

    def _extract_supporting_facts(self, state: SynthesisState) -> SynthesisState:
        """阶段4: 提取 Supporting Facts"""
        print("🔍 阶段4: 提取 Supporting Facts...")

        # 从问题中提取实体
        entities = self._extract_entities_from_question(state["question"])

        # 定位包含实体的句子
        candidate_sentences = []
        for pmcid in state["context"]["gold_papers"]:
            for entity in entities:
                sentences = self._find_sentences_with_entity(pmcid, entity)
                candidate_sentences.extend(sentences)

        # 提取关系句子
        relation_sentences = self._find_relation_sentences(state["context"]["gold_papers"])

        # 使用 LLM 选择最小集合
        prompt = f"""
从以下候选句子中选择支撑问题解答的最小集合。

问题：{state['question']}

候选句子：
{self._format_sentences(candidate_sentences + relation_sentences)}

要求：
1. 选择最少的句子
2. 删除任意一个句子会导致无法回答问题
3. 优先选择包含实体间关系的句子

输出格式（JSON 数组）：
[
  {{"pmcid": "PMC1234567", "sid": 42, "text": "..."}},
  {{"pmcid": "PMC2345678", "sid": 87, "text": "..."}}
]
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        supporting_facts = json.loads(response.choices[0].message.content)
        state["supporting_facts"] = supporting_facts
        state["current_stage"] = "facts_extracted"

        print(f"✓ 提取 {len(supporting_facts)} 个 Supporting Facts")

        return state

    def _generate_synthetic_answer(self, state: SynthesisState) -> SynthesisState:
        """阶段5: 生成逐字复制格式的答案"""
        print("✍️  阶段5: 生成 Synthetic Answer...")

        prompt = f"""
基于以下 Supporting Facts，生成推理过程和最终答案。

问题：{state['question']}

Supporting Facts：
{self._format_sentences(state['supporting_facts'])}

要求：
1. 推理过程必须逐字复制 Supporting Facts 中的文本，使用 <|EVIDENCE|> 标签标注
2. 不得添加 Supporting Facts 之外的信息
3. 逻辑连贯，逐步推理
4. 答案简洁明确

格式：
<|think|>推理过程，嵌入 <|EVIDENCE|>证据文本</|EVIDENCE|></|think|>
<|answer|>最终答案</|answer|>
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6
        )

        answer_text = response.choices[0].message.content

        # 验证逐字复制
        is_valid, message = self._verify_evidence_copy(answer_text, state["supporting_facts"])

        state["synthetic_answer"] = {
            "reasoning": answer_text,
            "verification": {"is_valid": is_valid, "message": message}
        }
        state["current_stage"] = "answer_generated"

        print(f"✓ 答案生成完成: {message}")

        return state

    def _validate_quality(self, state: SynthesisState) -> SynthesisState:
        """阶段6: 多维度质量控制"""
        print("✅ 阶段6: 质量控制...")

        results = {}

        # 1. 跨文档验证
        pmcids = set([fact["pmcid"] for fact in state["supporting_facts"]])
        results["cross_doc"] = len(pmcids) >= 2
        print(f"  ✓ 跨文档验证: {len(pmcids)} 篇文献")

        # 2. 实体利用验证
        entities_in_question = self._extract_entities_from_question(state["question"])
        entities_in_facts = set()
        for fact in state["supporting_facts"]:
            entities_in_facts.update(self._extract_entities_from_text(fact["text"]))
        results["entity_coverage"] = entities_in_question.issubset(entities_in_facts)
        print(f"  ✓ 实体覆盖验证: {len(entities_in_question)} 个实体")

        # 3. 最小化验证
        results["minimized"] = self._verify_minimization(state)
        print(f"  ✓ 最小化验证: {len(state['supporting_facts'])} 个事实")

        # 4. 逐字复制验证
        answer = state["synthetic_answer"]["reasoning"]
        results["evidence_copy"] = self._verify_evidence_copy(answer, state["supporting_facts"])[0]
        print(f"  ✓ 逐字复制验证: {results['evidence_copy']}")

        # 总体质量判断
        state["quality_results"] = results
        state["is_valid"] = all(results.values())
        state["current_stage"] = "completed"

        print(f"\n{'✓ 质量控制通过' if state['is_valid'] else '✗ 质量控制失败'}")

        return state

    # ==================== 辅助方法 ====================

    def run(self, sample_id: str = None) -> Dict:
        """运行完整的数据合成流程"""
        config = {"configurable": {"thread_id": sample_id or "sample_001"}}

        # 初始化状态
        initial_state: SynthesisState = {
            "entity_index": {},
            "relation_graph": None,
            "cross_doc_chains": [],
            "entity_chain": {},
            "question": "",
            "context": {},
            "supporting_facts": [],
            "synthetic_answer": {},
            "quality_results": {},
            "is_valid": False,
            "errors": [],
            "current_stage": "initialized"
        }

        # 运行状态图
        final_state = self.graph.invoke(initial_state, config)

        return final_state

    def visualize_graph(self, output_path: str = "graph.png"):
        """可视化状态图"""
        from IPython.display import Image, display
        try:
            display(Image(self.graph.get_graph().draw_mermaid_png()))
        except:
            print("⚠️  可视化需要安装 mermaid-cli: pip install mermaid-cli")

    # ========== 以下为辅助方法（与之前相同）==========

    def _build_entity_index(self) -> Dict[str, Dict[str, Set[str]]]:
        """构建实体索引"""
        entity_index = {"GP": {}, "DS": {}, "OG": {}}
        for pmcid, data in self.annotations.items():
            for ann in data["annotations"]:
                if "type" in ann:
                    entity_type = ann["type"]
                    entity_text = ann["text"]
                    if entity_text not in entity_index[entity_type]:
                        entity_index[entity_type][entity_text] = set()
                    entity_index[entity_type][entity_text].add(pmcid)
        return entity_index

    def _build_relation_graph(self) -> nx.Graph:
        """构建关系图谱"""
        G = nx.Graph()
        for pmcid, data in self.annotations.items():
            for ann in data["annotations"]:
                if "relation" in ann:
                    gene = ann["arg1"]
                    disease = ann["arg2"]
                    relation = ann["relation"]
                    G.add_node(gene, type="GP")
                    G.add_node(disease, type="DS")
                    G.add_edge(gene, disease, relation=relation, pmcid=pmcid, sid=ann.get("sid"))
        return G

    def _find_cross_doc_chains(self) -> List[Dict]:
        """识别跨文档实体链"""
        chains = []
        for gene1 in self.relation_graph.nodes():
            if self.relation_graph.nodes[gene1].get("type") != "GP":
                continue
            diseases = [n for n in self.relation_graph.neighbors(gene1)
                       if self.relation_graph.nodes[n].get("type") == "DS"]
            for disease in diseases:
                other_genes = [n for n in self.relation_graph.neighbors(disease)
                             if self.relation_graph.nodes[n].get("type") == "GP" and n != gene1]
                for gene2 in other_genes:
                    docs_gene1 = self.entity_index["GP"].get(gene1, set())
                    docs_gene2 = self.entity_index["GP"].get(gene2, set())
                    docs_disease = self.entity_index["DS"].get(disease, set())
                    all_docs = docs_gene1 | docs_gene2 | docs_disease
                    if len(all_docs) >= 2:
                        chains.append({
                            "entities": [gene1, disease, gene2],
                            "types": ["GP", "DS", "GP"],
                            "documents": list(all_docs),
                            "docs_by_entity": {
                                gene1: list(docs_gene1),
                                disease: list(docs_disease),
                                gene2: list(docs_gene2)
                            }
                        })
        return chains

    def _select_noise_papers(self, entity_chain: Dict, num_noise: int = 2) -> List[str]:
        """选择噪音文献"""
        noise_candidates = []
        for entity in entity_chain['entities']:
            entity_type = "GP" if entity in self.entity_index["GP"] else "DS"
            all_docs = self.entity_index[entity_type].get(entity, set())
            noise_docs = all_docs - set(entity_chain['documents'])
            noise_candidates.extend(list(noise_docs))
        import random
        return list(random.sample(noise_candidates, min(num_noise, len(noise_candidates))))

    def _extract_entities_from_question(self, question: str) -> Set[str]:
        """从问题中提取实体"""
        entities = set()
        for entity_type in ["GP", "DS", "OG"]:
            for entity in self.entity_index[entity_type]:
                if entity in question:
                    entities.add(entity)
        return entities

    def _find_sentences_with_entity(self, pmcid: str, entity: str) -> List[Dict]:
        """定位包含实体的句子"""
        sentences = []
        for ann in self.annotations[pmcid]["annotations"]:
            if ann.get("text") == entity and "sid" in ann:
                sid = ann["sid"]
                text = self._load_sentence_text(pmcid, sid)
                sentences.append({"pmcid": pmcid, "sid": sid, "text": text})
        return sentences

    def _find_relation_sentences(self, pmcids: List[str]) -> List[Dict]:
        """提取关系句子"""
        sentences = []
        for pmcid in pmcids:
            for ann in self.annotations[pmcid]["annotations"]:
                if "relation" in ann and "sid" in ann:
                    sid = ann["sid"]
                    text = self._load_sentence_text(pmcid, sid)
                    sentences.append({"pmcid": pmcid, "sid": sid, "text": text})
        return sentences

    def _load_sentence_text(self, pmcid: str, sid: int) -> str:
        """加载句子文本"""
        # 实现细节：解析 Sentencised XML
        pass

    def _load_documents(self, pmcids: List[str]) -> Dict:
        """加载文献内容"""
        # 实现细节：解析 Sentencised XML
        pass

    def _format_sentences(self, sentences: List[Dict]) -> str:
        """格式化句子列表"""
        formatted = [f"[{s['pmcid']}:{s['sid']}] {s['text']}" for s in sentences]
        return "\n".join(formatted)

    def _verify_evidence_copy(self, answer: str, supporting_facts: List[Dict]) -> tuple:
        """验证逐字复制"""
        import re
        evidences = re.findall(r'<\|EVIDENCE\|>(.*?)<\|/EVIDENCE\|>', answer, re.DOTALL)
        fact_texts = [fact["text"] for fact in supporting_facts]
        for evidence in evidences:
            if not any(evidence.strip() in fact_text for fact_text in fact_texts):
                return False, f"Evidence not in facts: {evidence[:50]}..."
        return True, "All evidences verified"

    def _verify_minimization(self, state: SynthesisState) -> bool:
        """验证最小化"""
        # 实现细节：迭代删除验证
        pass

    def _extract_entities_from_text(self, text: str) -> Set[str]:
        """从文本中提取实体"""
        entities = set()
        for entity_type in ["GP", "DS", "OG"]:
            for entity in self.entity_index[entity_type]:
                if entity in text:
                    entities.add(entity)
        return entities

# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 初始化 Agent
    agent = CopyPasteDataSynthesisAgent(
        annotations_path="annotations/JSON/ner_rel_fulltext_full.json",
        api_key="3054b366b2868b315f5a4cb6f5e5fae9.GVbQ1PQVYmgDzm4K",
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        model="glm-4-plus"
    )

    # 可视化状态图
    agent.visualize_graph("data_synthesis_graph.png")

    # 运行数据合成流程
    result = agent.run(sample_id="sample_001")

    # 检查结果
    if result["is_valid"]:
        print("✓ 数据合成成功！")
        # 保存样本
        with open("data/sample_001.json", "w") as f:
            json.dump({
                "id": "sample_001",
                "question": result["question"],
                "context": result["context"],
                "supporting_facts": result["supporting_facts"],
                "synthetic_answer": result["synthetic_answer"],
                "quality_results": result["quality_results"]
            }, f, indent=2, ensure_ascii=False)
    else:
        print("✗ 数据合成失败，质量控制未通过")
```

#### LangGraph 架构的优势

1. **状态管理清晰**:
   - 每个节点的输入输出明确定义（TypedDict）
   - 状态在节点间自动传递

2. **可视化调试**:
   - `visualize_graph()` 生成流程图
   - 每个阶段的执行状态清晰可见

3. **检查点与恢复**:
   - 使用 `SqliteSaver` 保存中间状态
   - 支持从任意阶段恢复（interrupt_before）

4. **错误处理**:
   - 在 state 中添加 `errors` 字段
   - 失败时可以重试或跳过

5. **可扩展性**:
   - 添加新阶段只需添加节点和边
   - 支持条件分支（如质量控制失败后重新生成）

#### 批量生成 2000 条样本

```python
import json
from pathlib import Path

def batch_generate_samples(agent: CopyPasteDataSynthesisAgent, num_samples: int = 2000):
    """批量生成训练样本"""
    output_dir = Path("data/copypaste_training_dataset")
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_samples = []
    failed_samples = []

    for i in range(num_samples):
        print(f"\n{'='*60}")
        print(f"生成样本 {i+1}/{num_samples}")
        print(f"{'='*60}\n")

        try:
            result = agent.run(sample_id=f"sample_{i+1:04d}")

            if result["is_valid"]:
                # 保存有效样本
                sample = {
                    "id": f"sample_{i+1:04d}",
                    "question": result["question"],
                    "context": result["context"],
                    "supporting_facts": result["supporting_facts"],
                    "synthetic_answer": result["synthetic_answer"],
                    "quality_results": result["quality_results"]
                }
                valid_samples.append(sample)

                # 定期保存
                if len(valid_samples) % 100 == 0:
                    with open(output_dir / f"batch_{len(valid_samples)}.json", "w") as f:
                        json.dump(valid_samples, f, indent=2, ensure_ascii=False)
            else:
                failed_samples.append({
                    "id": f"sample_{i+1:04d}",
                    "reason": result["quality_results"]
                })

        except Exception as e:
            print(f"✗ 生成失败: {e}")
            failed_samples.append({
                "id": f"sample_{i+1:04d}",
                "error": str(e)
            })

    # 保存最终结果
    with open(output_dir / "final_training_dataset.json", "w") as f:
        json.dump({
            "dataset_info": {
                "name": "Europe PMC CopyPaste Reasoning Dataset",
                "version": "1.0",
                "num_samples": len(valid_samples),
                "num_failed": len(failed_samples)
            },
            "samples": valid_samples
        }, f, indent=2, ensure_ascii=False)

    with open(output_dir / "failed_samples.json", "w") as f:
        json.dump(failed_samples, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"批量生成完成！")
    print(f"成功: {len(valid_samples)} 条")
    print(f"失败: {len(failed_samples)} 条")
    print(f"{'='*60}\n")

    return valid_samples, failed_samples

# 运行批量生成
if __name__ == "__main__":
    agent = CopyPasteDataSynthesisAgent(
        annotations_path="annotations/JSON/ner_rel_fulltext_full.json",
        api_key="your-api-key",
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        model="glm-4-plus"
    )

    valid_samples, failed_samples = batch_generate_samples(agent, num_samples=2000)
```

#### 关键设计特点

1. **LangGraph 状态图**: 6 阶段流程清晰建模，易于可视化
2. **实体感知**: 所有阶段基于 entity_index 和 relation_graph
3. **标注驱动**: 充分利用 `ner_rel_fulltext_full.json` 中的实体和关系标注
4. **质量保证**: 多维度验证（跨文档、实体覆盖、最小化、逐字复制）
5. **批量生成**: 支持并行生成和定期保存

### 输出数据结构

最终生成的数据集保存为 `data/copypaste_training_dataset.json`：

```json
{
  "dataset_info": {
    "name": "Europe PMC CopyPaste Reasoning Dataset",
    "version": "1.0",
    "num_samples": 2000,
    "created_at": "2026-01-XX",
    "source_corpus": "Europe PMC Full Text Corpus",
    "task": "Reasoning with CopyPaste for RAG"
  },
  "samples": [
    {
      "id": "sample_0001",
      "question": "...",
      "context": {...},
      "supporting_facts": [...],
      "synthetic_answer": {...}
    }
  ]
}
```

### 实现路线图

1. **Phase 1: 数据分析与 KG 构建** (探索现有标注数据，构建实体关系图)
2. **Phase 2: Question 生成 Pipeline** (实现多类问题生成策略)
3. **Phase 3: Document Retrieval 与 Noise 注入** (构建干扰性 Context)
4. **Phase 4: Answer 生成与验证** (实现 CopyPaste 格式生成)
5. **Phase 5: 质量控制与迭代优化** (多维度验证 + 人工抽样检查)
6. **Phase 6: 数据集发布与文档** (格式标准化，生成统计报告)

### 关键挑战与解决方案

| 挑战 | 解决方案 |
|------|---------|
| **实体标注利用率不足** | 构建 entity_index 和 relation_graph，所有阶段（问题生成、文档检索、事实提取）都基于实体标注 |
| **问题多样性** | 设计模板库 + 实体三角采样 + 推理模式分类 |
| **Supporting Facts 最小化** | 迭代删除 + 必要性验证（删除后是否可回答） |
| **逐字复制精确性** | 字符级匹配验证 + 后处理正则检查 |
| **噪音文献质量** | 基于实体重叠度 + 语义相似度动态调整 |
| **跨文档推理验证** | 验证 Supporting Facts 的 pmcid 分布是否 ≥ 2 |
| **实体覆盖验证** | 验证问题中的所有实体是否出现在 Supporting Facts 中 |
| **数据规模（2000条）** | 并行化调用 API + 批量生成 + 质量过滤 |

### 实体标注利用的关键检查点

为确保数据合成充分利用 `ner_rel_fulltext_full.json` 中的专家标注，每个阶段都应通过以下检查：

1. **阶段 1（KG 构建）**: 是否成功提取所有实体类型（GP, DS, OG）和关系（YGD, NGD）？
2. **阶段 2（问题生成）**: 问题是否基于实体三角？是否利用关系标注？
3. **阶段 3（文档检索）**: Gold Papers 是否基于 entity_index 检索？Noise Papers 是否包含相同实体？
4. **阶段 4（事实提取）**: 是否利用 sid 快速定位实体句子？是否提取 YGD/NGD 关系句子？
5. **阶段 5（答案生成）**: Supporting Facts 中的实体是否完全覆盖问题中的实体？
6. **阶段 6（质量控制）**: 是否验证实体覆盖率和跨文档分布？

### 参考资源

- **原始论文**: (待添加 CopyPaste 相关论文)
- **类似任务**: HotpotQA, MultiHop QA, StrategyQA
- **评估指标**: Evidence F1, Answer EM, Reasoning Consistency
