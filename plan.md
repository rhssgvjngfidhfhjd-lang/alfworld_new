# SimpleMem × ALFWorld 实验设计

## Context

目标：构建一个基于 LLM + SimpleMem 长期记忆的 ALFWorld Agent。Agent 通过 SimpleMem 存储和检索过往任务经验，在新任务中利用相关记忆辅助决策，验证长期记忆对交互式决策任务的效果。

## 架构总览

```
experiments/simplemem_agent/
├── config.yaml                # 实验配置（LLM、SimpleMem、ALFWorld 参数）
├── agent.py                   # LLMMemoryAgent 主类
├── memory_interface.py        # SimpleMem ↔ ALFWorld 适配层
├── trajectory_manager.py      # Episode 轨迹 → SimpleMem Dialogue 转换
├── action_selector.py         # LLM prompt 构建 + 动作选择
├── prompts.py                 # 所有 prompt 模板
├── utils.py                   # 任务类型检测、观察文本解析
├── bootstrap_memory.py        # 脚本：专家轨迹写入记忆
├── run_experiment.py          # 脚本：运行 LLM Agent + 记忆
├── evaluate.py                # 脚本：标准分割集评估
├── analyze_results.py         # 脚本：指标分析
└── baselines/
    ├── no_memory_agent.py     # 无记忆 LLM Agent（ReAct baseline）
    └── few_shot_agent.py      # 固定 few-shot 示例 Agent
```

新代码全部在 `experiments/simplemem_agent/` 下，**不修改 SimpleMem 和 ALFWorld 的任何源码**。

## LLM 配置

- **后端**: 本地 Ollama
- **模型**: qwen3-vl:8b
- **API**: `http://localhost:11434/v1`（OpenAI 兼容）
- **max_tokens**: 8000
- **API Key**: `"ollama"`

SimpleMem 的 `config.py` 中已配置 Ollama，实验代码复用同一配置。

## 核心设计

### 1. 环境接口封装

直接复用 `AlfredTWEnv`，但绕过 `init_env()` 中对 `training_method` 的依赖：

```python
# 在 agent.py 中自行构建 env
request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
# bootstrap 模式加 AlfredExpert wrapper 获取 expert_plan
env_id = textworld.gym.register_games(game_files, request_infos,
    batch_size=1, max_episode_steps=50, wrappers=wrappers)
env = textworld.gym.make(env_id)
```

关键文件：
- `alfworld/agents/environment/alfred_tw_env.py:245-278` — `init_env()` 参考
- `alfworld/agents/environment/alfred_tw_env.py:24-51` — `AlfredDemangler`, `AlfredInfos` wrapper
- `alfworld/agents/environment/alfred_tw_env.py:60-111` — `AlfredExpert` wrapper（bootstrap 用）

### 2. 轨迹 → SimpleMem Dialogue 转换

**核心决策：Episode 级别存储，而非 Step 级别。**

每个完成的 episode 压缩为 3 条 Dialogue：

| # | speaker | 内容 |
|---|---------|------|
| 1 | `environment` | 任务描述 + 环境布局 + 可见物体 |
| 2 | `agent` | 动作序略（成功路径/失败分析），关键发现 |
| 3 | `summary` | 结果标签、任务类型、目标物体、步数、经验教训 |

**用 LLM 生成摘要**（而非手工模板），输入是原始 step-by-step 轨迹，输出是上述 3 条结构化 Dialogue。

**SimpleMem 配置调整**：`WINDOW_SIZE=5`, `OVERLAP_SIZE=0`，确保每个 episode 的 3 条对话在同一个窗口内处理。

关键文件：
- `SimpleMem/models/memory_entry.py` — `Dialogue(dialogue_id, speaker, content, timestamp)` 数据模型
- `SimpleMem/main.py` — `add_dialogues()`, `finalize()` API

### 3. 记忆检索策略

**两级检索：**

| 时机 | 触发条件 | 查询内容 | 方法 |
|------|----------|----------|------|
| **Episode 开始** | 每个新任务 | `"How to {task_type}: {task_description}"` | `HybridRetriever.retrieve()` |
| **Step 级（备用）** | 连续 2+ 次 "Nothing happens" | `"Where to find {object} in kitchen"` | `HybridRetriever.retrieve()` |

**直接用 `HybridRetriever.retrieve()` 而非 `SimpleMemSystem.ask()`**，省掉 AnswerGenerator 的额外 LLM 调用，自行格式化 MemoryEntry 注入 prompt。

关键文件：
- `SimpleMem/core/hybrid_retriever.py` — `retrieve(query) -> List[MemoryEntry]`

### 4. LLM 动作选择 Prompt

**无记忆版（baseline）：**
```
You are an agent in a household environment.
TASK: {task_description}
OBSERVATION: {current_obs}
HISTORY: {last_5_actions_and_results}
ADMISSIBLE ACTIONS: {numbered_list}
Choose the best action number.
```

**有记忆版：**
```
You are an agent in a household environment.
TASK: {task_description}

RELEVANT PAST EXPERIENCE:
- [SUCCESS] Similar task "clean plate and place on countertop": Found plate on dining table, cleaned at sinkbasin, placed on countertop 2. Key: check open surfaces before cabinets.
- [FAILURE] Searched cabinets first, wasted 30 steps. Lesson: common objects on open surfaces.

OBSERVATION: {current_obs}
HISTORY: {last_5_actions_and_results}
ADMISSIBLE ACTIONS: {numbered_list}
Based on past experience, choose the best action number.
```

### 5. 实验流程

> **快速验证策略**：先只跑 **task type 1（pick_and_place_simple）** 验证全流程可行性，预计 2-3 小时。确认无误后再扩展到全部 6 种任务类型。
>
> 配置方式：`base_config.yaml` 中 `task_types: [1]`

#### Phase 1: Bootstrap（专家记忆种子）
```
bootstrap_memory.py:
1. AlfredTWEnv(train, task_types=[1]) + AlfredExpert wrapper
2. SimpleMem(clear_db=True, table_name="alfworld", WINDOW_SIZE=5)
3. 跑 ~30 expert episodes（仅 pick_and_place_simple）
4. LLM 压缩轨迹 → 3 Dialogues/episode → SimpleMem.add_dialogues()
5. SimpleMem.finalize() → 保存 DB
预计耗时：~15 分钟
```

#### Phase 2: LLM Agent + 记忆运行
```
run_experiment.py:
1. 加载 Phase 1 的 SimpleMem DB
2. 创建 AlfredTWEnv(train, task_types=[1])（无 Expert wrapper）
3. 跑 50 episodes:
   a. 初始观察 → 检索相关记忆（task-level）
   b. 循环：LLM 选动作 → env.step → 更新历史
   c. Episode 结束 → 轨迹压缩 → 存入 SimpleMem（自我改进）
4. 记录 metrics
预计耗时：~2.5 小时
```

#### Phase 3: 评估
```
evaluate.py:
1. 加载记忆 DB（只读，不写入新记忆）
2. 在 valid_seen 和 valid_unseen 上评估（仅 task_types=[1]）
3. 输出：SR、平均步数
预计耗时：~1 小时
```

#### Phase 4: 扩展到全部任务类型（验证通过后）
```
1. task_types: [1,2,3,4,5,6]
2. Bootstrap 每类 ~100 episodes → 600 总计
3. 全量评估 valid_seen + valid_unseen
```

## Baselines

| 方法 | 描述 |
|------|------|
| **Random** | 随机选 admissible command（下界） |
| **ReAct (No Memory)** | 同一 LLM，无记忆检索 |
| **Few-Shot** | 同一 LLM，每种任务类型 1-2 个手写示例 |
| **SimpleMem Agent** | 本方案（记忆检索增强） |
| **Expert (Oracle)** | HandCodedTWAgent（上界） |

## 评估指标

- **Success Rate (SR)**: 主指标，overall + per task type
- **Avg Steps**: 成功 episode 的平均步数
- **Learning Curve**: SR vs episode 数（每 50 个 episode 一个点）
- **API Cost**: 每 episode 的 LLM 调用次数

评估集：`valid_seen`（见过的环境新实例）, `valid_unseen`（全新环境）

## 实现里程碑

| # | 目标 | 文件 | 验证 |
|---|------|------|------|
| M1 | 无记忆 LLM Agent 能跑通 | `agent.py`, `action_selector.py`, `prompts.py`, `utils.py`, `config.yaml` | 10 个 episode 能正常交互，部分成功 |
| M2 | Expert Bootstrap 管线 | `trajectory_manager.py`, `memory_interface.py`, `bootstrap_memory.py` | SimpleMem DB 中有有意义的记忆条目 |
| M3 | 记忆增强 Agent | 修改 `agent.py`, `action_selector.py` | 有记忆 vs 无记忆 SR 对比（50 episodes） |
| M4 | 自我改进循环 | 修改 `agent.py` | 200 episodes 学习曲线 |
| M5 | 完整评估 | `evaluate.py`, `analyze_results.py`, `baselines/` | 全部 baseline × 2 splits × 6 task types 结果表 |

## 关键依赖文件

| 文件 | 用途 |
|------|------|
| `SimpleMem/main.py` | SimpleMemSystem API |
| `SimpleMem/core/hybrid_retriever.py` | 直接检索 API |
| `SimpleMem/models/memory_entry.py` | Dialogue, MemoryEntry 数据模型 |
| `SimpleMem/config.py` | LLM/Embedding 配置 |
| `alfworld/agents/environment/alfred_tw_env.py` | 环境封装、AlfredExpert、game_files 收集 |
| `alfworld/agents/expert/handcoded_expert_tw.py` | Bootstrap 用专家 Agent |
| `configs/base_config.yaml` | ALFWorld 数据路径和环境参数 |
