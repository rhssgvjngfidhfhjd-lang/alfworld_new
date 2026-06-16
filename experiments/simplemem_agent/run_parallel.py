"""Parallel ALFWorld evaluation with multi-key API round-robin."""

import os
import re
import sys
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import textworld
import textworld.gym

from utils import load_config, load_alfworld_config, parse_task_description, detect_task_type
from action_selector import ActionSelector
from test_prompt import INITIAL_THINK_BUDGET
from alfworld.agents.environment.alfred_tw_env import (
    AlfredTWEnv, AlfredDemangler, AlfredInfos,
)


def parse_api_keys(filepath):
    """Extract all unique nvapi-... keys from apikey.txt, skip commented lines."""
    keys = []
    with open(filepath, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for match in re.findall(r'(nvapi-[A-Za-z0-9_\-]+)', stripped):
                keys.append(match)
    seen = set()
    unique = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


def get_game_files(config, split):
    """Get game files for a given split."""
    train_eval_map = {
        "train": "train",
        "valid_seen": "eval_in_distribution",
        "valid_unseen": "eval_out_of_distribution",
    }
    alfworld_config = load_alfworld_config(config['alfworld']['config_path'])
    alfworld_config['env']['task_types'] = config['alfworld']['task_types']
    tw_env = AlfredTWEnv(alfworld_config, train_eval=train_eval_map[split])
    return tw_env.game_files, alfworld_config


def create_env_for_games(game_files, alfworld_config, max_steps):
    """Create a TextWorld gym env for a specific set of game files."""
    wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
    request_infos = textworld.EnvInfos(
        won=True, admissible_commands=True, extras=["gamefile"]
    )
    env_id = textworld.gym.register_games(
        game_files, request_infos,
        batch_size=1,
        max_episode_steps=max_steps,
        wrappers=wrappers,
    )
    return textworld.gym.make(env_id)


def run_episode(env, action_selector, max_steps, history_length):
    """Run a single episode with ReAct ICL prompts and think budget."""
    # Serialize env.reset() — tatsu PDDL parser is not thread-safe
    with _env_lock:
        obs, infos = env.reset()
    obs_text = obs[0]
    task_desc, env_desc = parse_task_description(obs_text)
    gamefile = infos.get('extra.gamefile', ['unknown'])[0]
    task_type = detect_task_type(gamefile)

    # Build trajectory as ACTION/OBSERVATION lines (test_prompt.py style)
    trajectory_lines = [obs_text.strip()] if obs_text else []
    trajectory = []
    total_reward = 0.0
    env_step_count = 0

    # Think budget: allow up to N think lines before first real action
    remaining_thinks = INITIAL_THINK_BUDGET
    first_action_taken = False
    turn_idx = 0

    while env_step_count < max_steps:
        turn_idx += 1
        admissible = list(infos['admissible_commands'][0])

        allow_think = (not first_action_taken and remaining_thinks > 0)

        action, action_idx, is_think = action_selector.select_action(
            task_description=task_desc,
            observation=obs_text,
            admissible_commands=admissible,
            trajectory_text="\n".join(trajectory_lines),
            task_type=task_type,
            allow_think=allow_think,
        )

        if is_think:
            # Think response — append to trajectory, don't step env
            trajectory_lines.append(f"ACTION: {action}")
            trajectory_lines.append("OBSERVATION: OK.")
            remaining_thinks -= 1
            print(f"    Think: {action}", flush=True)
            continue

        # Real action — step environment
        obs, scores, dones, infos = env.step([action])
        obs_text = obs[0]
        done = dones[0]
        reward = scores[0] if scores[0] is not None else 0.0
        total_reward = reward
        first_action_taken = True
        remaining_thinks = 0
        env_step_count += 1

        # Append to trajectory in ACTION/OBSERVATION format
        trajectory_lines.append(f"ACTION: {action}")
        trajectory_lines.append(f"OBSERVATION: {obs_text.strip()}")

        print(f"    Step {env_step_count}: {action} -> reward={reward} done={done}", flush=True)

        trajectory.append({
            'step': env_step_count,
            'action': action,
            'observation': obs_text[:500],
            'reward': reward,
            'done': done,
        })

        if done:
            break

    return {
        'gamefile': gamefile,
        'task_type': task_type,
        'task_description': task_desc,
        'success': total_reward > 0,
        'total_steps': env_step_count,
        'reward': total_reward,
    }


# Global locks
_print_lock = threading.Lock()
_env_lock = threading.Lock()   # tatsu parser in TextWorld is not thread-safe
_results_lock = threading.Lock()
_global_results = []
_global_successes = 0
_global_done = 0


def worker_fn(worker_id, env, game_files, config, api_keys):
    """Worker: run all assigned episodes sequentially on a pre-created env."""
    global _global_results, _global_successes, _global_done

    max_steps = config['alfworld']['max_steps']
    history_length = config['experiment']['history_length']
    llm_cfg = config['llm']

    selector = ActionSelector(
        api_key=api_keys,
        base_url=llm_cfg['base_url'],
        model=llm_cfg['model'],
        max_tokens=llm_cfg['max_tokens'],
        temperature=llm_cfg['temperature'],
    )

    for i, gf in enumerate(game_files):
        t0 = time.time()
        result = run_episode(env, selector, max_steps, history_length)
        elapsed = time.time() - t0

        with _results_lock:
            _global_results.append(result)
            if result['success']:
                _global_successes += 1
            _global_done += 1
            done = _global_done
            succ = _global_successes

        status = "OK" if result['success'] else "FAIL"
        sr = succ / done * 100
        with _print_lock:
            print(f"[W{worker_id}] Episode {i+1}/{len(game_files)} | "
                  f"{status} | Steps: {result['total_steps']} | "
                  f"Global SR: {succ}/{done} ({sr:.1f}%) | "
                  f"Time: {elapsed:.1f}s | {result['task_type']}",
                  flush=True)

    env.close()
    return worker_id


def main():
    parser = argparse.ArgumentParser(description="Parallel ALFWorld evaluation")
    parser.add_argument('--split', default='valid_seen', choices=['train', 'valid_seen', 'valid_unseen'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=None, help='Max total episodes (None=all)')
    parser.add_argument('--config', default=None)
    args = parser.parse_args()

    config_path = args.config or os.path.join(os.path.dirname(__file__), 'config.yaml')
    config = load_config(config_path)

    # Parse API keys
    key_file = config['llm'].get('api_key_file', '../../apikey.txt')
    if not os.path.isabs(key_file):
        key_file = os.path.join(os.path.dirname(__file__), key_file)
    api_keys = parse_api_keys(key_file)
    print(f"Loaded {len(api_keys)} API keys", flush=True)

    # Get game files
    game_files, alfworld_config = get_game_files(config, args.split)
    if args.episodes and args.episodes < len(game_files):
        game_files = game_files[:args.episodes]
    total = len(game_files)
    print(f"Split: {args.split} | Total tasks: {total} | Workers: {args.workers}", flush=True)

    # Split game files across workers
    num_workers = min(args.workers, total)
    chunks = [[] for _ in range(num_workers)]
    for i, gf in enumerate(game_files):
        chunks[i % num_workers].append(gf)

    for i, chunk in enumerate(chunks):
        print(f"  Worker {i}: {len(chunk)} tasks")

    # Create envs sequentially in main thread (tatsu parser is not thread-safe)
    print(f"\nCreating {num_workers} environments (sequential)...")
    max_steps = config['alfworld']['max_steps']
    envs = []
    for wid in range(num_workers):
        env = create_env_for_games(chunks[wid], alfworld_config, max_steps)
        envs.append(env)
        print(f"  Env {wid} ready ({len(chunks[wid])} games)")

    print(f"\nStarting parallel evaluation...", flush=True)
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for wid in range(num_workers):
            f = executor.submit(worker_fn, wid, envs[wid], chunks[wid], config, api_keys)
            futures.append(f)

        for f in as_completed(futures):
            wid = f.result()
            print(f"Worker {wid} finished.", flush=True)

    total_time = time.time() - t_start
    overall_sr = _global_successes / len(_global_results) * 100 if _global_results else 0
    print(f"\n{'='*60}")
    print(f"Final: {_global_successes}/{len(_global_results)} ({overall_sr:.1f}%)")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"{'='*60}")

    # Save results
    os.makedirs("results", exist_ok=True)
    fname = f"results/parallel_{args.split}_{len(_global_results)}ep_{num_workers}w.json"
    with open(fname, 'w') as f:
        json.dump({
            'config': {
                'split': args.split,
                'workers': num_workers,
                'model': config['llm']['model'],
                'num_keys': len(api_keys),
            },
            'summary': {
                'success_rate': overall_sr,
                'total_success': _global_successes,
                'total_episodes': len(_global_results),
                'total_time_seconds': total_time,
            },
            'episodes': [{
                'gamefile': r['gamefile'],
                'task_type': r['task_type'],
                'success': r['success'],
                'total_steps': r['total_steps'],
            } for r in _global_results],
        }, f, indent=2)
    print(f"Results saved to {fname}")


if __name__ == "__main__":
    main()
