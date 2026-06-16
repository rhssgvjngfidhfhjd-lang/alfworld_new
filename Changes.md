# Project Changes

| 操作 | 文件路径 | 改动内容 |
|---|---|---|
| 新增 | `prompts/alfworld_3prompts.json` | 12个ReAct few-shot示例（6种任务类型×2个），供ICL prompt使用 |
| 新增 | `experiments/simplemem_agent/run_parallel.py` | 多线程并行评估runner，支持多key轮询、tatsu锁、nohup后台运行 |
| 修改 | `experiments/simplemem_agent/action_selector.py` | 用`test_prompt.py`的`_build_action_prompt()`动态构建prompt替代静态模板；加ICL前缀缓存；返回`(action, idx, is_think)`三元组；加5次重试换key逻辑 |
| 修改 | `experiments/simplemem_agent/prompts.py` | 删除`ACTION_SELECTION_NO_MEMORY`和`ACTION_SELECTION_WITH_MEMORY`静态模板，保留visual和trajectory compression |
| 修改 | `experiments/simplemem_agent/agent.py` | `run_episode()`改用ACTION/OBSERVATION轨迹格式、think budget、新`select_action()` API |
| 修改 | `experiments/simplemem_agent/run_parallel.py` | 同上：ACTION/OBSERVATION轨迹格式、think budget、新`select_action()` API |
| 修改 | `experiments/simplemem_agent/utils.py` | `detect_task_type()`返回原始路径key（如`pick_and_place_simple`）以匹配`TASK_TYPE_TO_PROMPT_KEY`；`format_action_list()`从编号改为bullet格式 |
| 修改 | `experiments/simplemem_agent/config.yaml` | 加`api_key_file`字段指向`apikey.txt` |
| 修改 | `llm_utils.py` | 加`_get_client_round_robin()`多key轮询+client缓存 |
