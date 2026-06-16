"""LLM Memory Agent for ALFWorld."""

import os
import sys
import copy
import json
import time
import yaml
import numpy as np
from datetime import datetime

import textworld
import textworld.gym

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from alfworld.agents.environment.alfred_tw_env import (
    AlfredTWEnv, AlfredDemangler, AlfredInfos, AlfredExpert, AlfredExpertType
)

from action_selector import ActionSelector
from test_prompt import INITIAL_THINK_BUDGET
from utils import (
    load_config, load_alfworld_config, parse_task_description,
    detect_task_type, format_action_list, format_history,
)


class LLMMemoryAgent:
    """LLM-based agent for ALFWorld with optional SimpleMem memory."""

    def __init__(self, config_path):
        self.config = load_config(config_path)
        self.alfworld_config = load_alfworld_config(self.config['alfworld']['config_path'])

        # Override task_types
        self.alfworld_config['env']['task_types'] = self.config['alfworld']['task_types']

        # Environment mode
        self.env_mode = self.config.get('env_mode', 'tw')

        # Initialize action selector
        llm_cfg = self.config['llm']
        self.action_selector = ActionSelector(
            api_key=llm_cfg['api_key'],
            base_url=llm_cfg['base_url'],
            model=llm_cfg['model'],
            max_tokens=llm_cfg['max_tokens'],
            temperature=llm_cfg['temperature'],
        )

        self.max_steps = self.config['alfworld']['max_steps']
        self.history_length = self.config['experiment']['history_length']
        self.memory_top_k = self.config['experiment']['memory_top_k']
        self.stuck_threshold = self.config['experiment']['stuck_threshold']

        # Memory system (initialized later if needed)
        self.simplemem = None
        self.retriever = None       # SimpleMem retriever (text mode)
        self.omni_memory = None     # OmniMemoryInterface (thor mode)

    def create_env(self, split="train", with_expert=False):
        """Create ALFWorld TextWorld environment."""
        train_eval_map = {
            "train": "train",
            "valid_seen": "eval_in_distribution",
            "valid_unseen": "eval_out_of_distribution",
        }
        tw_env = AlfredTWEnv(self.alfworld_config, train_eval=train_eval_map[split])
        game_files = tw_env.game_files

        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        request_infos = textworld.EnvInfos(
            won=True, admissible_commands=True, extras=["gamefile"]
        )

        if with_expert:
            expert_type = self.alfworld_config['env'].get('expert_type', 'handcoded')
            wrappers.append(AlfredExpert(expert_type))
            request_infos.extras.append("expert_plan")

        env_id = textworld.gym.register_games(
            game_files, request_infos,
            batch_size=1,
            max_episode_steps=self.max_steps,
            wrappers=wrappers,
        )
        env = textworld.gym.make(env_id)
        return env, game_files

    def create_thor_env(self, split="train"):
        """Create AlfredThorEnv (visual) environment."""
        from alfworld.agents.environment.alfred_thor_env import AlfredThorEnv

        train_eval_map = {
            "train": "train",
            "valid_seen": "eval_in_distribution",
            "valid_unseen": "eval_out_of_distribution",
        }
        config = copy.deepcopy(self.alfworld_config)
        config['env']['type'] = 'AlfredThorEnv'

        # Apply thor config (env var DISPLAY takes priority over config)
        thor_cfg = self.config.get('thor', {})
        if 'DISPLAY' not in os.environ and 'display' in thor_cfg:
            os.environ['DISPLAY'] = thor_cfg['display']
        if 'screen_width' in thor_cfg:
            config['env']['thor']['screen_width'] = thor_cfg['screen_width']
        if 'screen_height' in thor_cfg:
            config['env']['thor']['screen_height'] = thor_cfg['screen_height']

        env = AlfredThorEnv(config, train_eval=train_eval_map[split])
        env.init_env(batch_size=1)

        # Deduplicate: keep only the first trial per task folder
        seen_tasks = set()
        unique_files = []
        for jf in env.json_file_list:
            # task folder is two levels up from traj_data.json: .../task_name/trial_xxx/traj_data.json
            task_folder = os.path.dirname(os.path.dirname(jf))
            if task_folder not in seen_tasks:
                seen_tasks.add(task_folder)
                unique_files.append(jf)
        env.json_file_list = unique_files
        env.num_games = len(unique_files)
        print(f"Deduplicated to {len(unique_files)} unique tasks (from {len(seen_tasks)} task folders)")

        return env, env.json_file_list

    def run_episode(self, env, use_memory=False):
        """Run a single episode with ReAct ICL prompts and think budget."""
        is_thor = self.env_mode == 'thor'

        obs, infos = env.reset()
        obs_text = obs[0]
        task_desc, env_desc = parse_task_description(obs_text)
        gamefile = infos.get('extra.gamefile', ['unknown'])[0]
        task_type = detect_task_type(gamefile)

        # Capture initial frame in Thor mode
        current_frame = None
        frames = []
        if is_thor:
            current_frame = env.get_frames()[0]
            frames.append(current_frame)

        # Retrieve memories at episode start
        memory_entries = None
        if use_memory:
            query = f"How to {task_type}: {task_desc}"
            try:
                if self.omni_memory:
                    memory_entries = self.omni_memory.retrieve(query, top_k=self.memory_top_k)
                elif self.retriever:
                    memory_entries = self.retriever.retrieve(query)
                    memory_entries = memory_entries[:self.memory_top_k]
            except Exception as e:
                print(f"Memory retrieval failed: {e}")
                memory_entries = None

        # Build trajectory as ACTION/OBSERVATION lines
        trajectory_lines = [obs_text.strip()] if obs_text else []
        trajectory = []
        stuck_count = 0
        total_reward = 0.0
        env_step_count = 0

        # Think budget
        remaining_thinks = INITIAL_THINK_BUDGET
        first_action_taken = False
        turn_idx = 0

        while env_step_count < self.max_steps:
            turn_idx += 1
            admissible = list(infos['admissible_commands'][0])

            allow_think = (not first_action_taken and remaining_thinks > 0)

            action, action_idx, is_think = self.action_selector.select_action(
                task_description=task_desc,
                observation=obs_text,
                admissible_commands=admissible,
                trajectory_text="\n".join(trajectory_lines),
                task_type=task_type,
                allow_think=allow_think,
                memory_entries=memory_entries,
                current_frame=current_frame if is_thor else None,
            )

            if is_think:
                trajectory_lines.append(f"ACTION: {action}")
                trajectory_lines.append("OBSERVATION: OK.")
                remaining_thinks -= 1
                continue

            # Real action — step environment
            obs, scores, dones, infos = env.step([action])
            obs_text = obs[0]
            done = dones[0]
            first_action_taken = True
            remaining_thinks = 0
            env_step_count += 1

            # Success detection differs between TW and Thor
            if is_thor:
                won = infos.get('won', [False])[0]
                reward = 1.0 if won else 0.0
                current_frame = env.get_frames()[0]
                frames.append(current_frame)
            else:
                reward = scores[0] if scores[0] is not None else 0.0
            total_reward = reward

            # Append to trajectory in ACTION/OBSERVATION format
            trajectory_lines.append(f"ACTION: {action}")
            trajectory_lines.append(f"OBSERVATION: {obs_text.strip()}")

            trajectory.append({
                'step': env_step_count,
                'action': action,
                'observation': obs_text[:500],
                'reward': reward,
                'done': done,
            })

            # Check if stuck
            if "Nothing happens" in obs_text:
                stuck_count += 1
            else:
                stuck_count = 0

            # Step-level memory retrieval when stuck
            if (use_memory and stuck_count >= self.stuck_threshold):
                try:
                    stuck_query = f"What to do when stuck in {task_type} task: {obs_text[:200]}"
                    if self.omni_memory:
                        extra = self.omni_memory.retrieve(stuck_query, top_k=2)
                        memory_entries = (memory_entries or []) + extra
                    elif self.retriever:
                        extra = self.retriever.retrieve(stuck_query)
                        memory_entries = (memory_entries or []) + extra[:2]
                    stuck_count = 0
                except Exception:
                    pass

            if done:
                break

        success = total_reward > 0
        result = {
            'gamefile': gamefile,
            'task_type': task_type,
            'task_description': task_desc,
            'success': success,
            'total_steps': env_step_count,
            'reward': total_reward,
            'trajectory': trajectory,
        }
        if is_thor:
            result['frames'] = frames
        return result

    def run_episodes(self, env, num_episodes, use_memory=False, verbose=True):
        """Run multiple episodes and collect results."""
        results = []
        successes = 0

        for ep in range(num_episodes):
            t0 = time.time()
            result = self.run_episode(env, use_memory=use_memory)
            elapsed = time.time() - t0

            results.append(result)
            if result['success']:
                successes += 1

            if verbose:
                status = "SUCCESS" if result['success'] else "FAIL"
                sr = successes / (ep + 1) * 100
                print(f"[Episode {ep+1}/{num_episodes}] {status} | "
                      f"Steps: {result['total_steps']} | "
                      f"SR: {sr:.1f}% | Time: {elapsed:.1f}s | "
                      f"Task: {result['task_type']}")

        overall_sr = successes / len(results) * 100 if results else 0
        print(f"\n=== Results: {successes}/{len(results)} success ({overall_sr:.1f}%) ===")
        return results


def main():
    """Quick test: run LLM agent without memory on a few episodes."""
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    agent = LLMMemoryAgent(config_path)

    print("Creating environment (task_types={})...".format(
        agent.config['alfworld']['task_types']))
    env, game_files = agent.create_env(split="train", with_expert=False)
    print(f"Loaded {len(game_files)} games")

    print("\nRunning 3 episodes (no memory, quick test)...")
    results = agent.run_episodes(env, num_episodes=3, use_memory=False)

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/quick_test.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)

    env.close()


if __name__ == "__main__":
    main()
