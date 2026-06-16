"""Convert ALFWorld episode trajectories into SimpleMem Dialogues."""

import json
import numpy as np
from openai import OpenAI
from prompts import TRAJECTORY_COMPRESSION


class TrajectoryManager:
    """Compresses episode trajectories into structured dialogues for SimpleMem."""

    def __init__(self, api_key, base_url, model, max_tokens=8000):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens

    def compress_trajectory(self, episode_result):
        """Compress an episode result dict into 3 (speaker, content) tuples.

        Falls back to template-based compression if LLM fails.
        """
        task_desc = episode_result['task_description']
        outcome = "SUCCESS" if episode_result['success'] else "FAILURE"
        total_steps = episode_result['total_steps']
        trajectory = episode_result['trajectory']

        # Format trajectory for LLM
        traj_lines = []
        for step in trajectory:
            traj_lines.append(f"Step {step['step']}: Action={step['action']} → {step['observation'][:200]}")
        traj_text = '\n'.join(traj_lines)

        # Truncate if too long
        if len(traj_text) > 3000:
            traj_text = traj_text[:3000] + "\n... (truncated)"

        prompt = TRAJECTORY_COMPRESSION.format(
            task_description=task_desc,
            outcome=outcome,
            total_steps=total_steps,
            trajectory=traj_text,
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=0.1,
            )
            content = resp.choices[0].message.content.strip()
            parsed = self._parse_json(content)
            if parsed:
                def _to_str(val):
                    return json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val
                return [
                    ("environment", _to_str(parsed.get("environment", task_desc))),
                    ("agent", _to_str(parsed.get("strategy", f"{outcome} in {total_steps} steps"))),
                    ("summary", _to_str(parsed.get("lessons", f"Task type: {episode_result['task_type']}, Outcome: {outcome}"))),
                ]
        except Exception as e:
            print(f"LLM compression failed: {e}")

        # Fallback: template-based
        return self._template_compress(episode_result)

    def _template_compress(self, episode_result):
        """Simple template-based fallback compression."""
        task_desc = episode_result['task_description']
        outcome = "SUCCESS" if episode_result['success'] else "FAILURE"
        total_steps = episode_result['total_steps']
        task_type = episode_result['task_type']
        trajectory = episode_result['trajectory']

        # Extract action sequence
        actions = [s['action'] for s in trajectory]
        action_summary = ' → '.join(actions[:10])
        if len(actions) > 10:
            action_summary += f" ... ({len(actions)} total)"

        env_text = f"Task: {task_desc}. First observation: {trajectory[0]['observation'][:300]}"
        strategy_text = f"{outcome} in {total_steps} steps. Actions: {action_summary}"
        lessons_text = f"Task type: {task_type}. Outcome: {outcome}. Steps: {total_steps}."

        return [
            ("environment", env_text),
            ("agent", strategy_text),
            ("summary", lessons_text),
        ]

    def select_key_frames(self, frames, max_frames=5):
        """Select representative frames from episode."""
        if not frames:
            return []
        if len(frames) <= max_frames:
            return list(frames)
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        return [frames[i] for i in indices]

    def _parse_json(self, text):
        """Extract JSON from LLM response."""
        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Try extracting from code block
        import re
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        # Try finding first { ... }
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end+1])
            except json.JSONDecodeError:
                pass
        return None
