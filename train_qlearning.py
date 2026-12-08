from collections import defaultdict
import os
import pickle
import numpy as np
import pandas as pd

from shared_env import (
    SEEDS,
    TOTAL_TIMESTEPS,
    GAMMA,
    set_global_seed,
    make_sumo_env,
    evaluate_policy_metrics,
    print_final_summary,
)

ALGO_NAME = "Tabular_QLearning"


def discretize_state(obs: np.ndarray) -> tuple:
    """
    Build the reduced tabular state representation.

    Uses 4 phase bits, 1 minimum-green flag, and 8 lane queue ratios.
    The eight lane-density features are intentionally excluded to keep
    the Q-table manageable.
    """
    active_phase = int(np.argmax(obs[:4]))
    min_green_flag = int(round(obs[4]))
    queue_bins = tuple(np.digitize(obs[13:21], bins=[0.2, 0.5]))
    return (active_phase, min_green_flag) + queue_bins


def train_and_evaluate():
    all_seed_results = []

    for seed in SEEDS:
        print(
            f"\n--- Training {ALGO_NAME} | Seed {seed} "
            f"({TOTAL_TIMESTEPS} steps) ---"
        )
        set_global_seed(seed)
        train_env = make_sumo_env(
            algo_name=ALGO_NAME,
            seed=seed,
            is_eval=False
        )

        q_table = defaultdict(lambda: np.zeros(4, dtype=np.float32))
        alpha = 0.1
        epsilon_start = 1.0
        epsilon_end = 0.05

        obs, _ = train_env.reset(seed=seed)
        state = discretize_state(obs)

        for step in range(TOTAL_TIMESTEPS):
            progress = min(
                1.0,
                step / (TOTAL_TIMESTEPS * 0.5)
            )
            epsilon = (
                epsilon_start
                + progress * (epsilon_end - epsilon_start)
            )

            if np.random.rand() < epsilon:
                action = train_env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))

            next_obs, reward, terminated, truncated, _ = train_env.step(action)
            next_state = discretize_state(next_obs)

            # Truncation is an artificial time limit, so bootstrap from
            # the next state. A true terminal state would not be bootstrapped.
            best_next_q = 0.0 if terminated else np.max(q_table[next_state])
            td_target = reward + GAMMA * best_next_q
            q_table[state][action] += alpha * (
                td_target - q_table[state][action]
            )

            if terminated or truncated:
                obs, _ = train_env.reset()
                state = discretize_state(obs)
            else:
                state = next_state

        train_env.close()

        # Persist the trained tabular policy for later demonstration/inference.
        os.makedirs("results", exist_ok=True)
        qtable_path = f"results/qtable_{ALGO_NAME}_seed_{seed}.pkl"
        with open(qtable_path, "wb") as qtable_file:
            pickle.dump(dict(q_table), qtable_file)
        print(f"Saved Q-table: {qtable_path}")

        def greedy_predict(raw_obs):
            current_state = discretize_state(raw_obs)
            return int(np.argmax(q_table[current_state]))

        metrics = evaluate_policy_metrics(
            greedy_predict,
            algo_name=ALGO_NAME,
            seed=seed
        )
        all_seed_results.append(metrics)

        print(
            f"Seed {seed} Eval -> "
            f"Wait Time: {metrics['mean_waiting_time']:.2f}s | "
            f"Queue: {metrics['mean_queue_length']:.2f} vehicles/lane"
        )

    results_df = pd.DataFrame(all_seed_results)
    results_df.to_csv(
        f"results/summary_{ALGO_NAME}.csv",
        index=False
    )
    print_final_summary(results_df, ALGO_NAME)


if __name__ == "__main__":
    train_and_evaluate()
