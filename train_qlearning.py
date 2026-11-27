from collections import defaultdict
import numpy as np
import pandas as pd
from shared_env import SEEDS, TOTAL_TIMESTEPS, GAMMA, set_global_seed, make_sumo_env, evaluate_policy_metrics

ALGO_NAME = "Tabular_QLearning"


def discretize_state(obs: np.ndarray) -> tuple:
    """
    Convert the 21-D continuous observation into discrete bins for the Q-table.
    - obs[0:4]  : Active green phase (0, 1, 2, or 3)
    - obs[4]    : Min-green elapsed flag (0 or 1)
    - obs[13:21]: Queue ratios across 8 lanes binned into 3 levels (Low=0, Med=1, High=2)
    """
    active_phase = int(np.argmax(obs[:4]))
    min_green_flag = int(round(obs[4]))
    queue_bins = tuple(np.digitize(obs[13:21], bins=[0.2, 0.5]))
    return (active_phase, min_green_flag) + queue_bins


def train_and_evaluate():
    all_seed_results = []

    for seed in SEEDS:
        print(f"\n--- Training {ALGO_NAME} | Seed {seed} ({TOTAL_TIMESTEPS} steps) ---")
        set_global_seed(seed)
        train_env = make_sumo_env(algo_name=ALGO_NAME, seed=seed, is_eval=False)

        # Initialize Q-table with 0.0 for all 4 discrete actions
        q_table = defaultdict(lambda: np.zeros(4, dtype=np.float32))
        alpha = 0.1          # Learning rate
        epsilon_start = 1.0  # Initial exploration rate
        epsilon_end = 0.05   # Final exploration rate

        obs, _ = train_env.reset(seed=seed)
        state = discretize_state(obs)

        for step in range(TOTAL_TIMESTEPS):
            # Linear epsilon decay matching DQN schedule
            progress = min(1.0, step / (TOTAL_TIMESTEPS * 0.5))
            epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)

            # Epsilon-greedy action selection
            if np.random.rand() < epsilon:
                action = train_env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))

            next_obs, reward, terminated, truncated, _ = train_env.step(action)
            next_state = discretize_state(next_obs)

            # Bellman Q-learning update rule
            best_next_q = 0.0 if terminated else np.max(q_table[next_state])
            td_target = reward + GAMMA * best_next_q
            q_table[state][action] += alpha * (td_target - q_table[state][action])

            if terminated or truncated:
                obs, _ = train_env.reset()
                state = discretize_state(obs)
            else:
                state = next_state

        train_env.close()

        # Pure greedy policy (epsilon = 0) for fair evaluation
        def greedy_predict(raw_obs):
            s = discretize_state(raw_obs)
            return int(np.argmax(q_table[s]))

        metrics = evaluate_policy_metrics(greedy_predict, algo_name=ALGO_NAME, seed=seed)
        all_seed_results.append(metrics)
        print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")

    df = pd.DataFrame(all_seed_results)
    df.to_csv(f"results/summary_{ALGO_NAME}.csv", index=False)
    print(f"\n=== {ALGO_NAME} FINAL (3-Seed Mean ± Std) ===")
    print(f"Waiting Time: {df['mean_waiting_time'].mean():.2f} ± {df['mean_waiting_time'].std():.2f} s")
    print(f"Queue Length: {df['mean_queue_length'].mean():.2f} ± {df['mean_queue_length'].std():.2f} vehicles")


if __name__ == "__main__":
    train_and_evaluate()