"""LLM-based action selection for ALFWorld with ReAct ICL prompts."""

import re
import os
import sys
import json
import base64
import cv2
import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_utils import _get_client_round_robin

# Import prompt-building functions from test_prompt.py
from test_prompt import (
    _build_action_prompt,
    _build_react_demo_prefix,
    _parse_action_response,
    _extract_think_response,
    INITIAL_THINK_BUDGET,
)

from prompts import (
    ACTION_SELECTION_VISUAL_NO_MEMORY,
    ACTION_SELECTION_VISUAL_WITH_MEMORY,
)


class ActionSelector:
    """Selects actions using an LLM with ReAct ICL prompts."""

    def __init__(self, api_key, base_url, model, max_tokens=8000, temperature=0.2):
        if isinstance(api_key, str):
            self.api_keys = [api_key]
        else:
            self.api_keys = list(api_key)
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        # Detect backend: Ollama (localhost) vs OpenAI-compatible (remote)
        self.is_ollama = "localhost" in base_url or "127.0.0.1" in base_url
        if self.is_ollama:
            self.ollama_host = base_url.rstrip('/').removesuffix('/v1')
            self._http = httpx.Client(timeout=120)

        # Cache for ICL prefixes per task_type
        self._icl_cache = {}

    def get_icl_prefix(self, task_type):
        """Get cached ICL prefix for a task type."""
        if task_type not in self._icl_cache:
            self._icl_cache[task_type] = _build_react_demo_prefix(task_type)
        return self._icl_cache[task_type]

    def select_action(self, task_description, observation, admissible_commands,
                      trajectory_text="", task_type=None, allow_think=False,
                      memory_entries=None, current_frame=None):
        """Select an action using ReAct ICL prompt.

        Args:
            task_description: The goal/objective text
            observation: Current observation (used only for visual mode)
            admissible_commands: List of valid actions
            trajectory_text: Pre-formatted ACTION/OBSERVATION trajectory string
            task_type: Task type string for ICL example selection
            allow_think: Whether think responses are allowed this turn
            memory_entries: Optional memory entries for retrieval-augmented prompts
            current_frame: Optional image frame for visual mode (Ollama only)

        Returns: (action_string, action_index, is_think)
            is_think=True means the response was a "think:" line, not an env action
        """
        # Format memory entries if present
        retrieved_memories = []
        if memory_entries:
            retrieved_memories = self._format_memory_list(memory_entries)

        # Visual mode (Ollama only) — uses old-style prompts
        use_visual = current_frame is not None and self.is_ollama
        if use_visual:
            return self._select_action_visual(
                task_description, observation, trajectory_text,
                admissible_commands, memory_entries, current_frame
            )

        # Get ICL prefix for this task type
        icl_prefix = self.get_icl_prefix(task_type) if task_type else ""

        # Build prompt using test_prompt.py's dynamic builder
        prompt = _build_action_prompt(
            objective=task_description,
            retrieved_memories=retrieved_memories,
            trajectory_text=trajectory_text,
            inventory="",  # inventory tracked via trajectory
            admissible=admissible_commands,
            icl_prefix=icl_prefix,
            allow_think=allow_think,
        )

        response = self._call_llm(prompt)

        # Check for think response
        if allow_think:
            think_line = _extract_think_response(response)
            if think_line is not None:
                return think_line, -1, True

        # Parse action
        action = _parse_action_response(response, admissible_commands)
        action_idx = 0
        for i, cmd in enumerate(admissible_commands):
            if cmd == action:
                action_idx = i
                break

        return action, action_idx, False

    def _select_action_visual(self, task_description, observation,
                              history_str, admissible_commands,
                              memory_entries, current_frame):
        """Visual mode selection (Ollama only) — old-style prompts."""
        from utils import format_action_list
        actions_str = format_action_list(admissible_commands)

        if memory_entries:
            memory_str = self._format_memory_str(memory_entries)
            prompt = ACTION_SELECTION_VISUAL_WITH_MEMORY.format(
                task_description=task_description,
                observation=observation,
                history=history_str,
                actions=actions_str,
                memory=memory_str,
            )
        else:
            prompt = ACTION_SELECTION_VISUAL_NO_MEMORY.format(
                task_description=task_description,
                observation=observation,
                history=history_str,
                actions=actions_str,
            )
        response = self._call_llm(prompt, image=current_frame)
        action = _parse_action_response(response, admissible_commands)
        action_idx = 0
        for i, cmd in enumerate(admissible_commands):
            if cmd == action:
                action_idx = i
                break
        return action, action_idx, False

    def _call_llm(self, prompt, image=None, max_retries=5):
        """Call LLM with retry on failure, rotating API keys each attempt."""
        for attempt in range(max_retries):
            try:
                if self.is_ollama:
                    return self._call_ollama(prompt, image)
                else:
                    return self._call_openai(prompt)
            except Exception as e:
                print(f"LLM call failed (attempt {attempt+1}/{max_retries}): {e}", flush=True)
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2)
        print(f"LLM call failed after {max_retries} retries, returning fallback", flush=True)
        return "0"

    def _call_ollama(self, prompt, image=None):
        """Ollama native API with assistant prefill to skip thinking."""
        if image is not None:
            _, buf = cv2.imencode('.jpg', image)
            b64 = base64.b64encode(buf).decode('utf-8')
            messages = [
                {"role": "user", "content": prompt, "images": [b64]},
                {"role": "assistant", "content": "Action number:"},
            ]
        else:
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": "Action number:"},
            ]

        resp = self._http.post(
            f"{self.ollama_host}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "num_predict": 5,
                    "temperature": self.temperature,
                },
            },
        )
        data = resp.json()
        return data["message"]["content"].strip()

    def _call_openai(self, prompt):
        """OpenAI-compatible API (NVIDIA NIM, etc.) with multi-key round-robin."""
        client = _get_client_round_robin(
            api_keys=self.api_keys,
            base_url=self.base_url,
            max_retries=0,
            timeout=30,
        )
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content.strip()

    def _format_memory_list(self, memory_entries):
        """Format memory entries as list of strings for _build_action_prompt."""
        if not memory_entries:
            return []
        lines = []
        for entry in memory_entries[:5]:
            if isinstance(entry, dict):
                text = entry.get('summary', entry.get('content', str(entry)))
                lines.append(text)
            else:
                text = entry.lossless_restatement
                topic = entry.topic or ""
                if topic:
                    lines.append(f"[{topic}] {text}")
                else:
                    lines.append(text)
        return lines

    def _format_memory_str(self, memory_entries):
        """Format memory entries as string for visual prompts."""
        if not memory_entries:
            return "(no relevant past experience)"
        lines = self._format_memory_list(memory_entries)
        return '\n'.join(f"- {l}" for l in lines)
