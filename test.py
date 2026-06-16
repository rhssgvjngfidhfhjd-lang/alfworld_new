import re
import os
from types import SimpleNamespace
from llm_utils import get_llm_response


def parse_api_keys(filepath):
    """从 apikey.txt 中提取所有未注释的 nvapi-... key"""
    keys = []
    with open(filepath, "r") as f:
        for line in f:
            stripped = line.strip()
            # 跳过注释行
            if stripped.startswith("#"):
                continue
            # 提取 nvapi- 开头的 key
            for match in re.findall(r'(nvapi-[A-Za-z0-9_\-]+)', stripped):
                keys.append(match)
    # 去重并保持顺序
    seen = set()
    unique_keys = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique_keys.append(k)
    return unique_keys


def main():
    key_file = os.path.join(os.path.dirname(__file__), "apikey.txt")
    api_keys = parse_api_keys(key_file)
    print(f"Loaded {len(api_keys)} unique API keys")

    # 构造 args，匹配 llm_utils.request_task / get_llm_response 所需字段
    args = SimpleNamespace(
        api=True,
        model="qwen/qwen3-next-80b-a3b-instruct",
        api_base="https://integrate.api.nvidia.com/v1",
        api_key=api_keys,
        max_new_tokens=256,
        temperature=0.6,
        batch_size=8,
        round=3,
    )

    # 构造任务列表: (q_id, prompt_text, args)
    prompts = [f"What is {i} + {i}? Answer briefly." for i in range(1, 11)]
    task_args = [(i, prompt, args) for i, prompt in enumerate(prompts)]

    print(f"Running {len(task_args)} tasks with batch_size={args.batch_size} ...")
    results = get_llm_response(args, task_args)

    print("\n===== Results =====")
    for q_id, answer, (prompt_tokens, completion_tokens), success in results:
        status = "OK" if success else "FAIL"
        print(f"[{status}] Task {q_id} | prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}")
        print(f"  Answer: {answer[:200]}")
        print()


if __name__ == "__main__":
    main()
