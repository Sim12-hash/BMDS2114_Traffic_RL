import os
import glob
import random
import numpy as np
import torch
import gymnasium as gym
import sumo_rl

# ==============================================================================
# TEAM CONSENSUS: FIXED EXPERIMENTAL CONSTANTS (ALIGNED WITH REPORT SECTION 3 & 4)
# ==============================================================================
SEEDS = [42, 100, 2026]          # 3 fixed random seeds for fair multi-seed evaluation
TOTAL_TIMESTEPS = 100_000        # Exact training budget per agent (~139 episodes)
N_EVAL_EPISODES = 5              # Number of 3600s test episodes after training
GAMMA = 0.99                     # Discount factor for long-horizon traffic planning

def set_global_seed(seed: int):
    """Lock all random number generators so every algorithm faces identical conditions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_sumo_env(algo_name: str, seed: int, is_eval: bool = False, use_gui: bool = False):
    """
    Create a standardized SUMO environment.
    - is_eval=False: Training environment (100,000 steps of trial-and-error learning).
    - is_eval=True : Testing environment (5 unseen episodes with deterministic policy).
    """
    net_file = "nets/2way-single-intersection/single-intersection.net.xml"
    route_file = "nets/2way-single-intersection/single-intersection-gen.rou.xml"
    net_file = os.path.join(nets_dir, "single-intersection.net.xml")
    route_file = os.path.join(nets_dir, "single-intersection-gen.rou.xml")

    if not os.path.exists(route_file):
        route_file = glob.glob(os.path.join(nets_dir, "*.rou.xml"))[0]

    # Use offset seed (+10000) for evaluation so all 4 models are tested on the
    # EXACT same 5 unseen traffic scenarios without overfitting to training seeds.
    env_seed = seed + 10000 if is_eval else seed
    mode_tag = "eval" if is_eval else "train"
    csv_path = os.path.join("results", f"{mode_tag}_{algo_name}_seed_{seed}")
    os.makedirs("results", exist_ok=True)

    env = gym.make(
        "sumo-rl-v0",
        net_file=net_file,
        route_file=route_file,
        num_seconds=3600,                    # 1-hour episode truncation (720 steps)
        delta_time=5,                        # 5-second decision interval
        yellow_time=3,                       # Mandatory 3-second yellow light
        min_green=5,                         # Mandatory minimum green duration
        reward_fn="diff-waiting-time",       # R_t = W_(t-1) - W_t
        use_gui=use_gui,
        sumo_seed=env_seed,
        out_csv_name=csv_path
    )

    env.reset(seed=env_seed)
    env.action_space.seed(env_seed)
    return env

def evaluate_policy_metrics(predict_fn, algo_name: str, seed: int):
    """
    Standardized 5-episode final exam used by ALL 4 algorithms.
    Returns average waiting time, average queue length, and cumulative episode reward.
    """
    # Create the evaluation environment (testing environment)
    eval_env = make_sumo_env(algo_name=algo_name, seed=seed, is_eval=True, use_gui=False)

    ep_rewards = []
    ep_mean_waiting_times = []
    ep_mean_queues = []

    # Run the test for exactly 5 episodes (as defined in N_EVAL_EPISODES)
    for ep in range(N_EVAL_EPISODES):
        # Increment seed deterministically across the 5 test episodes
        obs, info = eval_env.reset(seed=seed + 10000 + ep)
        terminated = False
        truncated = False

        total_reward = 0.0
        step_wait_times = []
        step_queues = []

        while not terminated and not truncated:
            action = predict_fn(obs) # The AI or Fixed-Time logic picks the next traffic light phase
            obs, reward, terminated, truncated, info = eval_env.step(action)

            total_reward += reward
            step_wait_times.append(info.get("system_mean_waiting_time", 0.0))
            step_queues.append(info.get("system_total_stopped", 0.0))

        ep_rewards.append(total_reward)
        ep_mean_waiting_times.append(np.mean(step_wait_times))
        ep_mean_queues.append(np.mean(step_queues))

    eval_env.close()

    return {
        "seed": seed,
        "mean_reward": float(np.mean(ep_rewards)),
        "mean_waiting_time": float(np.mean(ep_mean_waiting_times)),
        "mean_queue_length": float(np.mean(ep_mean_queues)),
    }