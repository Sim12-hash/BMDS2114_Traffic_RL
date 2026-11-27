import os
import pandas as pd
# Import the shared evaluation base that everyone in the group uses
from shared_env import SEEDS, evaluate_policy_metrics

ALGO_NAME = "Fixed_Time_Baseline"

def run_baseline():
    all_seed_results = []
    
    print(f"\n--- Running {ALGO_NAME} (No neural network training needed) ---")
    
    # Loop through the 3 official team random seeds
    for seed in SEEDS:
        # A simple stateful counter to keep track of steps inside the inner function
        step_counter = [0]
        
        # This is the "dumb" AI logic: It doesn't look at the road, 
        # it just blindly cycles the lights every 30 seconds.
        def fixed_time_logic(raw_obs):
            # Since delta_time is 5s, forcing a switch every 6 steps yields a 30s phase.
            # Cycles blindly through Phase 0 -> 1 -> 2 -> 3
            action = (step_counter[0] // 6) % 4
            step_counter[0] += 1
            return int(action)

        # Throw this logic into the official standardized team exam simulator
        metrics = evaluate_policy_metrics(fixed_time_logic, algo_name=ALGO_NAME, seed=seed)
        all_seed_results.append(metrics)
        print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")

    # Ensure the results directory exists
    os.makedirs("results", exist_ok=True)
    
    # Save the consolidated scores into a CSV report card
    df = pd.DataFrame(all_seed_results)
    df.to_csv(f"results/summary_{ALGO_NAME}.csv", index=False)
    
    # Print the final combined score to paste into the Assignment Report
    print(f"\n=== {ALGO_NAME} FINAL EXAM RESULTS (3-Seed Mean ± Std) ===")
    print(f"Waiting Time: {df['mean_waiting_time'].mean():.2f} ± {df['mean_waiting_time'].std():.2f} s")
    print(f"Queue Length: {df['mean_queue_length'].mean():.2f} ± {df['mean_queue_length'].std():.2f} vehicles")

if __name__ == "__main__":
    run_baseline()