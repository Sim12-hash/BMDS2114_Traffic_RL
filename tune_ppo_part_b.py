"""
BMDS2114 Machine Learning Assignment - Part B (PPO Model Refinement)
====================================================================
Purpose:
    This script automates Part B optimization for the Proximal Policy
    Optimization (PPO) traffic-signal controller while strictly preserving
    the Part A baseline code (train_ppo.py) and results (results/PPO/).

Justification for Part B Design:
    1. Hyperparameter Tuning (Controlled Experiments):
       - Each SUMO simulation episode lasts 3,600 seconds with a 5-second
         decision interval (3600 / 5 = 720 steps per episode).
       - The Part A default PPO uses n_steps=2048 (~2.84 episodes per policy
         update), which limits update frequency within the 102,400-step budget,
         and its training log showed a performance plateau after ~70 episodes.
       - Therefore, we test aligning the rollout length to 1 full episode
         (n_steps=720, batch_size=90) and adding mild entropy regularization
         (ent_coef=0.01) to encourage exploration out of the plateau.
    2. Model Combination (Hard Voting Ensemble):
       - To fulfill Part B's ensemble evaluation requirement under the team's
         single-seed runtime protocol (seed=42), we combine the Part A baseline
         and the two tuned PPO models via majority voting with zero additional
         training cost.
    3. Automation & Reproducibility:
       - Training, evaluation (using the shared held-out SUMO seeds 10042-10046),
         error handling, and summary CSV export are fully automated.

Outputs:
    All artifacts are saved under results/PPO_PartB/, with the consolidated
    comparison table written to results/PPO_PartB/part_b_summary.csv.
"""

import os
import time
from collections import Counter
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

# Reuse the team's shared environment constants and standardized evaluator
# to ensure a fair, apples-to-apples comparison against Part A.
from shared_env import (
    TOTAL_TIMESTEPS,
    set_global_seed,
    make_sumo_env,
    evaluate_policy_metrics,
    get_results_dir,
)

# ==============================================================================
# EXPERIMENT CONSTANTS & TUNING GRID
# ==============================================================================
SEED = 42  # Matches the team's shared single-seed protocol
PART_A_MODEL_PATH = os.path.join("results", "PPO", "trained_model_seed_42.zip")
PART_A_SUMMARY_PATH = os.path.join("results", "PPO", "summary.csv")
PART_B_DIR = get_results_dir("PPO_PartB")

# Controlled hyperparameter configurations compared against Part A defaults
# (Part A defaults: n_steps=2048, batch_size=64, learning_rate=3e-4, ent_coef=0.0)
TUNING_CONFIGS = [
    {
        "name": "cfg1_nsteps720",
        "params": {
            "n_steps": 720,        # Align 1 rollout with 1 complete episode (720 steps)
            "batch_size": 90,      # Divides 720 evenly (8 minibatches per epoch)
            "learning_rate": 3e-4, # Keep default learning rate as control variable
            "ent_coef": 0.0,       # Keep default entropy coefficient as control variable
        },
    },
    {
        "name": "cfg2_nsteps720_ent001",
        "params": {
            "n_steps": 720,        # Align 1 rollout with 1 complete episode (720 steps)
            "batch_size": 90,      # Divides 720 evenly
            "learning_rate": 3e-4, # Keep default learning rate
            "ent_coef": 0.01,      # Mild entropy bonus to prevent premature convergence
        },
    },
]


# ==============================================================================
# POLICY WRAPPER FUNCTIONS
# ==============================================================================
def make_predict_fn(model: PPO):
    """
    Wrap a single trained PPO model into the callable interface expected by
    shared_env.evaluate_policy_metrics(predict_fn, ...).
    """
    def predict(obs) -> int:
        # Use deterministic actions during evaluation for reproducible metrics
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return predict


def make_voting_ensemble_fn(models_dict: dict, best_model_name: str):
    """
    Build a Hard Voting Ensemble predictor across all available PPO models.

    Decision Rule at Each Traffic Control Step:
        1. Each PPO model independently predicts its deterministic action.
        2. If at least 2 models agree on the same traffic phase, choose it.
        3. If all models disagree (tie), fall back to the single model with the
           lowest validated waiting time (best_model_name).
    """
    model_list = list(models_dict.values())
    fallback_model = models_dict[best_model_name]

    def ensemble_predict(obs) -> int:
        # Collect one discrete phase vote from each PPO model
        votes = [int(model.predict(obs, deterministic=True)[0]) for model in model_list]

        # Find the most frequent action and its vote count
        top_action, top_count = Counter(votes).most_common(1)[0]
        if top_count >= 2:
            return top_action

        # Tie-breaker: defer to the best-performing individual PPO controller
        fallback_action, _ = fallback_model.predict(obs, deterministic=True)
        return int(fallback_action)

    return ensemble_predict


# ==============================================================================
# MAIN PART B AUTOMATED PIPELINE
# ==============================================================================
def run_part_b():
    """Execute Part B baseline loading, hyperparameter tuning, and ensemble evaluation."""
    # Guard check: Part A baseline must exist before running Part B comparisons
    if not os.path.exists(PART_A_MODEL_PATH):
        raise FileNotFoundError(
            f"Part A baseline model not found at '{PART_A_MODEL_PATH}'. "
            "Please run train_ppo.py first."
        )

    results = []
    trained_models = {}

    # --------------------------------------------------------------------------
    # STEP 1: Load Part A Baseline PPO (Control Reference - No Retraining)
    # --------------------------------------------------------------------------
    print("=== [Step 1/3] Loading Part A Default PPO Baseline ===")
    # Explicit device='cpu' avoids CPU-GPU transfer overhead for small MLP policies
    part_a_model = PPO.load(PART_A_MODEL_PATH, device="cpu")
    trained_models["part_a_default"] = part_a_model

    if os.path.exists(PART_A_SUMMARY_PATH):
        base_metrics = pd.read_csv(PART_A_SUMMARY_PATH).iloc[0].to_dict()
        print("Loaded Part A baseline metrics from results/PPO/summary.csv.")
    else:
        print("Part A summary.csv not found; re-evaluating Part A model on shared seeds...")
        base_metrics = evaluate_policy_metrics(
            make_predict_fn(part_a_model),
            algo_name=os.path.join("PPO_PartB", "part_a_baseline_check"),
            seed=SEED,
        )

    results.append({
        "model_name": "part_a_default",
        "n_steps": 2048,
        "batch_size": 64,
        "learning_rate": 3e-4,
        "ent_coef": 0.0,
        "train_time_min": None,  # Trained earlier in Part A; kept blank instead of 0
        "mean_waiting_time": float(base_metrics["mean_waiting_time"]),
        "eval_std_waiting_time": float(base_metrics["eval_std_waiting_time"]),
        "mean_queue_length": float(base_metrics["mean_queue_length"]),
        "eval_std_queue_length": float(base_metrics["eval_std_queue_length"]),
        "mean_throughput": float(base_metrics["mean_throughput"]),
        "mean_reward": float(base_metrics["mean_reward"]),
    })

    # --------------------------------------------------------------------------
    # STEP 2: Automated Hyperparameter Tuning Loop
    # --------------------------------------------------------------------------
    print("\n=== [Step 2/3] Running Automated Part B Hyperparameter Tuning ===")
    for cfg in TUNING_CONFIGS:
        name = cfg["name"]
        params = cfg["params"]

        # Store each configuration's model, logs, and episode CSVs in its own subfolder
        algo_tag = os.path.join("PPO_PartB", name)
        run_dir = get_results_dir(algo_tag)
        model_save_base = os.path.join(run_dir, f"trained_model_seed_{SEED}")
        model_zip_path = f"{model_save_base}.zip"

        try:
            # Checkpoint resume: skip retraining if this configuration already finished
            if os.path.exists(model_zip_path):
                print(f"\n[RESUME] Found saved model for {name}: {model_zip_path}")
                model = PPO.load(model_zip_path, device="cpu")
                train_time_min = None  # Not retrained in this run
            else:
                print(f"\n[TRAIN] Starting {name} ({TOTAL_TIMESTEPS} steps) | Params: {params}")
                set_global_seed(SEED)

                # Create isolated training environment with SB3 Monitor for learning curves
                train_env = make_sumo_env(algo_name=algo_tag, seed=SEED, is_eval=False)
                train_env = Monitor(
                    train_env,
                    filename=os.path.join(run_dir, f"training_log_seed_{SEED}"),
                )

                start_time = time.perf_counter()
                try:
                    model = PPO(
                        policy="MlpPolicy",
                        env=train_env,
                        seed=SEED,
                        device="cpu",
                        verbose=0,
                        **params,
                    )
                    model.learn(total_timesteps=TOTAL_TIMESTEPS)
                    model.save(model_save_base)
                finally:
                    # Always close SUMO cleanly even if an exception interrupts training
                    train_env.close()

                train_time_min = round((time.perf_counter() - start_time) / 60.0, 2)
                print(f"[DONE] Finished training {name} in {train_time_min:.2f} min.")

            trained_models[name] = model

            # Evaluate using the exact same 5 held-out SUMO seeds (10042-10046) as Part A
            metrics = evaluate_policy_metrics(
                make_predict_fn(model),
                algo_name=algo_tag,
                seed=SEED,
            )

            results.append({
                "model_name": name,
                "n_steps": params["n_steps"],
                "batch_size": params["batch_size"],
                "learning_rate": params["learning_rate"],
                "ent_coef": params["ent_coef"],
                "train_time_min": train_time_min,
                "mean_waiting_time": float(metrics["mean_waiting_time"]),
                "eval_std_waiting_time": float(metrics["eval_std_waiting_time"]),
                "mean_queue_length": float(metrics["mean_queue_length"]),
                "eval_std_queue_length": float(metrics["eval_std_queue_length"]),
                "mean_throughput": float(metrics["mean_throughput"]),
                "mean_reward": float(metrics["mean_reward"]),
            })
            print(
                f"-> {name} Eval | Wait: {metrics['mean_waiting_time']:.2f} "
                f"+/- {metrics['eval_std_waiting_time']:.2f}s | "
                f"Queue: {metrics['mean_queue_length']:.2f} | "
                f"Throughput: {metrics['mean_throughput']:.1f}"
            )

        except Exception as exc:
            # Isolate failures so one broken configuration does not abort the pipeline
            print(f"[ERROR] Configuration '{name}' failed: {exc}")

    # --------------------------------------------------------------------------
    # STEP 3: Hard Voting Ensemble Evaluation (Zero Additional Training Cost)
    # --------------------------------------------------------------------------
    if len(trained_models) >= 2:
        print("\n=== [Step 3/3] Evaluating Multi-Configuration Hard Voting Ensemble ===")
        # Identify the best single model (lowest mean waiting time) to act as tie-breaker
        best_single_name = min(results, key=lambda row: row["mean_waiting_time"])["model_name"]
        print(f"Best single controller (tie-breaker): {best_single_name}")

        ensemble_fn = make_voting_ensemble_fn(trained_models, best_single_name)
        ens_metrics = evaluate_policy_metrics(
            ensemble_fn,
            algo_name=os.path.join("PPO_PartB", "ensemble_hard_voting"),
            seed=SEED,
        )

        results.append({
            "model_name": "ppo_hard_voting_ensemble",
            "n_steps": None,
            "batch_size": None,
            "learning_rate": None,
            "ent_coef": None,
            "train_time_min": None,  # Inference-only combination; no separate training
            "mean_waiting_time": float(ens_metrics["mean_waiting_time"]),
            "eval_std_waiting_time": float(ens_metrics["eval_std_waiting_time"]),
            "mean_queue_length": float(ens_metrics["mean_queue_length"]),
            "eval_std_queue_length": float(ens_metrics["eval_std_queue_length"]),
            "mean_throughput": float(ens_metrics["mean_throughput"]),
            "mean_reward": float(ens_metrics["mean_reward"]),
        })
        print(
            f"-> Ensemble Eval | Wait: {ens_metrics['mean_waiting_time']:.2f} "
            f"+/- {ens_metrics['eval_std_waiting_time']:.2f}s | "
            f"Queue: {ens_metrics['mean_queue_length']:.2f} | "
            f"Throughput: {ens_metrics['mean_throughput']:.1f}"
        )

    # --------------------------------------------------------------------------
    # Export Consolidated Comparison Table Sorted by Mean Waiting Time (Ascending)
    # --------------------------------------------------------------------------
    summary_df = pd.DataFrame(results).sort_values("mean_waiting_time")
    output_csv = os.path.join(PART_B_DIR, "part_b_summary.csv")
    summary_df.to_csv(output_csv, index=False)

    print(f"\n=== Part B Complete! Summary saved to: {output_csv} ===")
    display_cols = [
        "model_name",
        "mean_waiting_time",
        "eval_std_waiting_time",
        "mean_queue_length",
        "mean_throughput",
    ]
    print(summary_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    run_part_b()