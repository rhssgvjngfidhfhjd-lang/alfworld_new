"""Utility functions for ALFWorld SimpleMem Agent."""

import os
import sys
import yaml


def load_config(config_path):
    """Load experiment config from YAML."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_alfworld_config(path):
    """Load ALFWorld base config."""
    with open(os.path.expandvars(path), 'r') as f:
        return yaml.safe_load(f)


def setup_simplemem_path(simplemem_path):
    """Add SimpleMem to Python path and patch sqlite3."""
    __import__('sys').modules['sqlite3'] = __import__('pysqlite3')
    if simplemem_path not in sys.path:
        sys.path.insert(0, simplemem_path)


def parse_task_description(obs):
    """Extract task description from initial observation.

    ALFWorld observations start with the task goal, followed by environment description.
    """
    lines = obs.strip().split('\n')
    task_desc = ""
    env_desc = ""
    for i, line in enumerate(lines):
        if line.strip().startswith("Your task is to:"):
            task_desc = line.strip().replace("Your task is to:", "").strip()
        elif task_desc and not env_desc:
            env_desc = '\n'.join(lines[i:])
            break
    if not task_desc and lines:
        task_desc = lines[0].strip()
        env_desc = '\n'.join(lines[1:]) if len(lines) > 1 else ""
    return task_desc, env_desc


def detect_task_type(gamefile_path):
    """Detect task type from game file path.

    Returns the raw task type key (e.g. 'pick_and_place_simple') that
    matches test_prompt.py's TASK_TYPE_TO_PROMPT_KEY via startswith.
    """
    if not gamefile_path:
        return "unknown"
    task_type_keys = [
        "pick_and_place_simple",
        "look_at_obj_in_light",
        "pick_clean_then_place_in_recep",
        "pick_heat_then_place_in_recep",
        "pick_cool_then_place_in_recep",
        "pick_two_obj_and_place",
    ]
    for key in task_type_keys:
        if key in gamefile_path:
            return key
    return "unknown"


def format_action_list(admissible_commands):
    """Format admissible commands as bullet list."""
    return '\n'.join(f"- {cmd}" for cmd in admissible_commands)


def format_history(history, max_entries=5):
    """Format recent action history."""
    if not history:
        return "(none yet)"
    recent = history[-max_entries:]
    lines = []
    for action, result in recent:
        result_short = result.strip().split('\n')[0][:200]
        lines.append(f"  Action: {action} → {result_short}")
    return '\n'.join(lines)
