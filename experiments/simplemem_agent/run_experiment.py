"""Run LLM Agent with memory on ALFWorld."""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

from utils import load_config
from agent import LLMMemoryAgent
from memory_interface import MemoryInterface, OmniMemoryInterface
from trajectory_manager import TrajectoryManager


def run(config_path=None, use_memory=True, split="train", num_episodes=None, store_new=True, model_override=None):
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    config = load_config(config_path)
    if model_override:
        config['llm']['model'] = model_override
    env_mode = config.get('env_mode', 'tw')

    agent = LLMMemoryAgent(config_path)
    if model_override:
        agent.action_selector.model = model_override

    # Create env first to know game count
    if env_mode == 'thor':
        env, game_files = agent.create_thor_env(split=split)
    else:
        env, game_files = agent.create_env(split=split, with_expert=False)

    if num_episodes is None or num_episodes <= 0:
        num_episodes = len(game_files)

    print(f"=== Run Experiment ({env_mode} mode) ===")
    print(f"Model: {config['llm']['model']}, Memory: {use_memory}, Split: {split}")
    print(f"Loaded {len(game_files)} games, running {num_episodes} episodes")

    # Initialize memory if needed
    mem = None
    traj_mgr = None
    if use_memory:
        if env_mode == 'thor':
            omni_cfg = config['omnimem']
            mem = OmniMemoryInterface(
                omnimem_path=omni_cfg['path'],
                data_dir=omni_cfg['data_dir'],
                api_key=config['llm']['api_key'],
                base_url=config['llm']['base_url'],
                model=config['llm']['model'],
                clear_db=False,
            )
            agent.omni_memory = mem
            print(f"Loaded OmniSimpleMem from {omni_cfg['data_dir']}")
        else:
            mem = MemoryInterface(
                simplemem_path=config['simplemem']['path'],
                db_path=config['simplemem']['db_path'],
                table_name=config['simplemem']['table_name'],
                window_size=config['simplemem']['window_size'],
                overlap_size=config['simplemem']['overlap_size'],
                clear_db=False,
                api_key=config['llm']['api_key'],
                base_url=config['llm']['base_url'],
                model=config['llm']['model'],
            )
            agent.retriever = mem.retriever
            existing = mem.get_all_memories()
            print(f"Loaded {len(existing)} existing memory entries")

        if store_new:
            traj_mgr = TrajectoryManager(
                api_key=config['llm']['api_key'],
                base_url=config['llm']['base_url'],
                model=config['llm']['model'],
                max_tokens=config['llm']['max_tokens'],
            )

    results = []
    successes = 0
    max_key_frames = config.get('omnimem', {}).get('max_key_frames', 5)

    for ep in range(num_episodes):
        t0 = time.time()
        result = agent.run_episode(env, use_memory=use_memory)
        elapsed = time.time() - t0

        results.append(result)
        if result['success']:
            successes += 1

        # Store new experience
        if store_new and traj_mgr and mem:
            dialogues = traj_mgr.compress_trajectory(result)
            if env_mode == 'thor' and 'frames' in result:
                key_frames = traj_mgr.select_key_frames(
                    result['frames'], max_frames=max_key_frames)
                mem.store_episode(dialogues, key_frames=key_frames)
            else:
                mem.store_episode(dialogues)

        status = "SUCCESS" if result['success'] else "FAIL"
        sr = successes / (ep + 1) * 100
        print(f"[Episode {ep+1}/{num_episodes}] {status} | "
              f"Steps: {result['total_steps']} | SR: {sr:.1f}% | "
              f"Time: {elapsed:.1f}s")

    if mem:
        mem.finalize()

    overall_sr = successes / len(results) * 100 if results else 0
    print(f"\n=== Final: {successes}/{len(results)} ({overall_sr:.1f}%) ===")

    # Save results
    os.makedirs("results", exist_ok=True)
    tag = "with_memory" if use_memory else "no_memory"
    fname = f"results/{tag}_{env_mode}_{split}_{num_episodes}ep.json"
    with open(fname, 'w') as f:
        json.dump({
            'config': {
                'env_mode': env_mode,
                'use_memory': use_memory,
                'split': split,
                'num_episodes': num_episodes,
            },
            'summary': {
                'success_rate': overall_sr,
                'total_success': successes,
                'total_episodes': len(results),
            },
            'episodes': [{
                'task_type': r['task_type'],
                'success': r['success'],
                'total_steps': r['total_steps'],
            } for r in results],
        }, f, indent=2)
    print(f"Results saved to {fname}")

    env.close()
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-memory', action='store_true', help='Run without memory')
    parser.add_argument('--split', default='train', choices=['train', 'valid_seen', 'valid_unseen'])
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--no-store', action='store_true', help='Do not store new experiences')
    parser.add_argument('--model', type=str, default=None, help='Override LLM model name')
    args = parser.parse_args()

    run(
        use_memory=not args.no_memory,
        split=args.split,
        num_episodes=args.episodes,
        store_new=not args.no_store,
        model_override=args.model,
    )
