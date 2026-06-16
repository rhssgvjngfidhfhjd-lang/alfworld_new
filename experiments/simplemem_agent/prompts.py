"""Prompt templates for ALFWorld LLM Agent.

Note: Text-mode action selection prompts are now dynamically built by
_build_action_prompt() in test_prompt.py with ReAct ICL examples.
Only visual-mode prompts and trajectory compression remain here.
"""

ACTION_SELECTION_VISUAL_NO_MEMORY = """You are an agent in a household environment. You can see the current view in the image.

TASK: {task_description}

CURRENT TEXT OBSERVATION:
{observation}

RECENT HISTORY:
{history}

ADMISSIBLE ACTIONS:
{actions}

Look at the image showing your current view and read the text observation. Choose the best action. Respond with ONLY the action number, nothing else."""

ACTION_SELECTION_VISUAL_WITH_MEMORY = """You are an agent in a household environment. You can see the current view in the image.

TASK: {task_description}

RELEVANT PAST EXPERIENCE:
{memory}

CURRENT TEXT OBSERVATION:
{observation}

RECENT HISTORY:
{history}

ADMISSIBLE ACTIONS:
{actions}

Look at the image, read the text observation, and consider your past experience. Choose the best action. Respond with ONLY the action number, nothing else."""

TRAJECTORY_COMPRESSION = """Summarize this household task episode into exactly 3 structured entries.

TASK: {task_description}
OUTCOME: {outcome}
TOTAL STEPS: {total_steps}

STEP-BY-STEP TRAJECTORY:
{trajectory}

Respond in this exact JSON format:
{{
  "environment": "Brief description of the task, environment layout, and key objects seen",
  "strategy": "What actions were taken, in what order, and why. For failures, explain what went wrong",
  "lessons": "Task type, target objects, outcome (SUCCESS/FAILURE), step count, and key takeaway for future similar tasks"
}}"""
