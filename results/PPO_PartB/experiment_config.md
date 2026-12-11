# PPO Part B Run Configuration

- Algorithm: Proximal Policy Optimization (PPO) — Part B Single-Factor Ablation, Hyperparameter Tuning, and Hard-Voting Ensemble
- Training seed: 42
- Common evaluation SUMO seeds: 10042, 10043, 10044, 10045, 10046 (shared with Part A shortlisting and ensemble tie-breaker selection; not an untouched final test set)
- Independent final test SUMO seeds (`evaluate_independent_seeds.py`): 20042, 20043, 20044, 20045, 20046 (never used for training or model/tie-breaker selection)
- Requested training budget (`TOTAL_TIMESTEPS`): 102,400 environment steps per tuned configuration
- Actual completed rollout steps:
  - `part_a_default` (`n_steps=2048, batch_size=64, lr=3e-4, ent_coef=0.00`): 50 × 2,048 = 102,400 steps (142 full Monitor episodes = 102,240 logged steps + 160 partial steps)
  - `cfg0_nsteps720_batch64` (`n_steps=720, batch_size=64, lr=3e-4, ent_coef=0.00`): 143 × 720 = 102,960 steps (+560 steps, +0.55% overshoot; SB3 uses 11 full minibatches of 64 + 1 final minibatch of 16 per epoch; continuous training duration 119.19 min on Intel Core i3-1005G1)
  - `cfg1_nsteps720` (`n_steps=720, batch_size=90, lr=3e-4, ent_coef=0.00`): 143 × 720 = 102,960 steps (+560 steps, +0.55% overshoot; 8 even minibatches of 90)
  - `cfg2_nsteps720_ent001` (`n_steps=720, batch_size=90, lr=3e-4, ent_coef=0.01`): 143 × 720 = 102,960 steps (+560 steps, +0.55% overshoot)
- Simulation duration: 3,600 seconds per episode (`delta_time=5`, `yellow_time=3` [overrides SUMO-RL 1.4.5 default 2 s], `min_green=5`, `reward_fn="diff-waiting-time"`)
- Software stack: Python 3.12, SUMO-RL 1.4.5, Gymnasium 0.29.1, Stable-Baselines3 2.9.2, Eclipse SUMO 1.28.0 (all Part B configurations share SUMO 1.28.0)
- Verified host hardware (`cfg0` training & `20042–20046` independent test runs): Intel(R) Core(TM) i3-1005G1 CPU @ 1.20GHz, 4 GB RAM (3.7 GB usable), Windows x64, Python 3.12.4, Eclipse SUMO 1.28.0
- Ensemble rule (`make_voting_ensemble_fn`): Majority vote across deterministic predictions of the three original members (`part_a_default`, `cfg1_nsteps720`, `cfg2_nsteps720_ent001`; `cfg0` is an ablation control only and excluded from ensemble membership); on a 1–1–1 tie, falls back to `part_a_default` (selected by lowest waiting time on seeds 10042–10046).
- Wall-clock runtime note: `cfg2_nsteps720_ent001`'s recorded `train_time_min` (255.36 min) includes an ~11,588 s host sleep/suspend pause between episodes 116 and 117 in `training_log_seed_42.monitor.csv` (`t` jumps from 3,027.84 s to 14,616.36 s), so raw wall-clock duration across machines is not comparable as pure CPU compute time.
- Run status: Completed (both `part_b_summary.csv` on `10042–10046` and `independent_test_summary_20042_20046.csv` on `20042–20046` verified).
