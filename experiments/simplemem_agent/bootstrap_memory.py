"""Bootstrap memory with expert agent trajectories."""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

from utils import load_config, detect_task_type
from agent import LLMMemoryAgent
from memory_interface import MemoryInterface, OmniMemoryInterface
from trajectory_manager import TrajectoryManager


def main():
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    config = load_config(config_path)
    env_mode = config.get('env_mode', 'tw')

    agent = LLMMemoryAgent(config_path)

    print(f"=== Phase 1: Bootstrap Memory from Expert Agent ({env_mode} mode) ===")
    print(f"Task types: {config['alfworld']['task_types']}")
    print(f"Target episodes: {config['experiment']['bootstrap_episodes']}")

    # Create env
    if env_mode == 'thor':
        env, game_files = agent.create_thor_env(split="train")
    else:
        env, game_files = agent.create_env(split="train", with_expert=True)
    print(f"Loaded {len(game_files)} games")

    # Initialize memory
    if env_mode == 'thor':
        omni_cfg = config['omnimem']
        mem = OmniMemoryInterface(
            omnimem_path=omni_cfg['path'],
            data_dir=omni_cfg['data_dir'],
            api_key=config['llm']['api_key'],
            base_url=config['llm']['base_url'],
            model=config['llm']['model'],
            clear_db=True,
        )
    else:
        mem = MemoryInterface(
            simplemem_path=config['simplemem']['path'],
            db_path=config['simplemem']['db_path'],
            table_name=config['simplemem']['table_name'],
            window_size=config['simplemem']['window_size'],
            overlap_size=config['simplemem']['overlap_size'],
            clear_db=True,
            api_key=config['llm']['api_key'],
            base_url=config['llm']['base_url'],
            model=config['llm']['model'],
        )

    traj_mgr = TrajectoryManager(
        api_key=config['llm']['api_key'],
        base_url=config['llm']['base_url'],
        model=config['llm']['model'],
        max_tokens=config['llm']['max_tokens'],
    )

    num_episodes = config['experiment']['bootstrap_episodes']
    max_key_frames = config.get('omnimem', {}).get('max_key_frames', 5)
    successes = 0
    stored = 0

    for ep in range(num_episodes):
        t0 = time.time()

        obs, infos = env.reset()
        gamefile = infos.get('extra.gamefile', ['unknown'])[0]
        obs_text = obs[0]
        done = False
        trajectory = []
        frames = []
        step = 0
        reward = 0.0

        # Capture initial frame in Thor mode
        if env_mode == 'thor':
            frames.append(env.get_frames()[0])

        while not done and step < config['alfworld']['max_steps']:
            expert_actions = infos.get('extra.expert_plan', [['look']])
            action = expert_actions[0][0] if expert_actions[0] else 'look'

            obs, scores, dones, infos = env.step([action])
            obs_text = obs[0]
            done = dones[0]

            if env_mode == 'thor':
                won = infos.get('won', [False])[0]
                reward = 1.0 if won else 0.0
                frames.append(env.get_frames()[0])
            else:
                reward = scores[0] if scores[0] is not None else 0.0

            trajectory.append({
                'step': step,
                'action': action,
                'observation': obs_text[:500],
                'reward': reward,
                'done': done,
            })
            step += 1

        success = reward > 0
        if success:
            successes += 1

        task_desc = "pick and place task"
        task_type = detect_task_type(gamefile)

        episode_result = {
            'gamefile': gamefile,
            'task_type': task_type,
            'task_description': task_desc,
            'success': success,
            'total_steps': len(trajectory),
            'reward': reward,
            'trajectory': trajectory,
        }

        # Compress and store
        dialogues = traj_mgr.compress_trajectory(episode_result)
        if env_mode == 'thor':
            key_frames = traj_mgr.select_key_frames(frames, max_frames=max_key_frames)
            mem.store_episode(dialogues, key_frames=key_frames)
        else:
            mem.store_episode(dialogues)
        stored += 1

        elapsed = time.time() - t0
        status = "SUCCESS" if success else "FAIL"
        extra = f" | Frames: {len(frames)}" if env_mode == 'thor' else ""
        print(f"[Bootstrap {ep+1}/{num_episodes}] {status} | "
              f"Steps: {len(trajectory)} | Stored: {stored}{extra} | "
              f"Time: {elapsed:.1f}s")

    mem.finalize()

    print(f"\n=== Bootstrap Complete ===")
    print(f"Episodes: {num_episodes}, Successes: {successes}, Stored: {stored}")

    if env_mode != 'thor':
        memories = mem.get_all_memories()
        print(f"Total memory entries: {len(memories)}")
        if memories:
            print(f"Sample entry: {memories[0].lossless_restatement[:200]}")

    os.makedirs("results", exist_ok=True)
    with open("results/bootstrap_log.json", 'w') as f:
        json.dump({
            'env_mode': env_mode,
            'total_episodes': num_episodes,
            'successes': successes,
            'stored': stored,
        }, f, indent=2)

    env.close()


if __name__ == "__main__":
    main()
