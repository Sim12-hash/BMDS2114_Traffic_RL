# Part A baseline and Part B refinement configuration

## Purpose
Part A compares the selected learning approaches before project-specific hyperparameter tuning. Part B records and evaluates refinements after shortlisting.

The assignment brief asks the team to train diverse approaches, compare performance, analyse errors, shortlist promising models, and then refine the model/system. It does not literally require the phrase "use every library default", but using a fixed, documented library baseline for the SB3 algorithms creates a clear separation between Part A and Part B.

## Part A
- Stable-Baselines3 version: 2.9.2 (pinned in requirements.txt).
- DQN: Stable-Baselines3 2.9.2 constructor defaults (`device="auto"`); only policy, environment, seed and verbosity are supplied.
- A2C: Stable-Baselines3 2.9.2 constructor defaults (`device="auto"`); only policy, environment, seed and verbosity are supplied.
- PPO: Stable-Baselines3 2.9.2 constructor defaults (`device="auto"`, `n_steps=2048`, `batch_size=64`, `lr=3e-4`, `ent_coef=0.0`, `n_epochs=10`); only policy, environment, seed and verbosity are supplied.
- Tabular Q-Learning is implemented directly (not via Stable-Baselines3); its tabular learning rate and epsilon-greedy schedule remain explicit project settings.
- Training budget: 102,400 environment steps per algorithm. This is divisible by PPO's default 2,048-step rollout, A2C's default 5-step rollout, and DQN's 4-step training frequency.
- Training seed: 42. Each episode reset receives a reproducible incrementing SUMO seed.
- Evaluation: the same five held-out SUMO seeds are used for every algorithm.

## Preserved Part B candidate configurations
- part_b_candidates/train_dqn_previous_tuned_candidate.py preserves the team's previous custom DQN settings.
- part_b_candidates/train_a2c_previous_tuned_candidate.py preserves the team's previous custom A2C setting (ent_coef=0.001).
- These are candidate configurations, not proof of an improvement. They should only be evaluated after Part A has shortlisted a model, and then compared against that model's Part A baseline using the same test seeds and metrics.

## Important limitation
One training seed is a runtime-saving compromise. The five evaluation episodes measure variability across test traffic scenarios for one trained model; they do not estimate variability across independent training runs. The report must state this limitation and must not label the five-episode standard deviation as a multi-seed standard deviation.


## Actual Part B implementation and results (verified from code and CSV)

`tune_ppo_part_b.py --include-cfg0` uses the Part A PPO default as a comparison reference, explicitly sets `device="cpu"` (avoiding CPU–GPU transfer overhead for small `MlpPolicy` networks, whereas Part A scripts used SB3's `device="auto"` default), holds all other SB3 PPO defaults constant (`n_epochs = 10`, `clip_range = 0.2`, `gae_lambda = 0.95`, `gamma = 0.99`), and evaluates a three-step single-factor ablation chain plus a zero-retraining three-model Hard-Voting Ensemble:

| Configuration | n_steps | batch_size | learning_rate | ent_coef | n_epochs | Actual steps |
|---|---:|---:|---:|---:|---:|---:|
| Part A default PPO | 2048 | 64 | 3e-4 | 0.00 | 10 | 102,400 |
| cfg0_nsteps720_batch64 | 720 | 64 | 3e-4 | 0.00 | 10 | 102,960 |
| cfg1_nsteps720 | 720 | 90 | 3e-4 | 0.00 | 10 | 102,960 |
| cfg2_nsteps720_ent001 | 720 | 90 | 3e-4 | 0.01 | 10 | 102,960 |

All Part B candidate runs pass `TOTAL_TIMESTEPS = 102,400` (`n_steps = 720` completes 143 whole rollouts = `102,960` actual steps, +0.55% overshoot) under Eclipse SUMO 1.28.0. The implemented script does not run a 20,000-step proxy screen and does not test a `1e-4` learning rate. Comparing `Part A default -> cfg0` tests `n_steps` (`2048 -> 720`, combined rollout horizon and update cadence), `cfg0 -> cfg1` isolates `batch_size` (`64 -> 90`), and `cfg1 -> cfg2` isolates `ent_coef` (`0.00 -> 0.01`).

**Common evaluation seeds (`10042–10046`):**

| Configuration | Mean wait (s) | Wait SD (s) | Mean queue (veh/lane) | Queue SD | Throughput | Throughput SD |
|---|---:|---:|---:|---:|---:|---:|
| Part A default PPO | 10.5017 | 0.1555 | 6.2589 | 0.0239 | 2736.6 | 17.76 |
| cfg0_nsteps720_batch64 | 13.5004 | 0.0899 | 6.5402 | 0.0529 | 2905.8 | 8.79 |
| cfg1_nsteps720 | 12.6705 | 0.1622 | 6.6154 | 0.0441 | 2862.4 | 9.42 |
| cfg2_nsteps720_ent001 | 11.0932 | 0.1554 | 6.3259 | 0.0473 | 2728.6 | 19.15 |
| Hard-voting ensemble (Default+cfg1+cfg2) | 10.3702 | 0.1713 | 6.2808 | 0.0362 | 2696.2 | 6.02 |

**Untouched independent final test seeds (`20042–20046`, via `evaluate_independent_seeds.py`):**

| Configuration | Mean wait (s) | Wait SD (s) | Mean queue (veh/lane) | Queue SD | Throughput | Throughput SD |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-Time (30 s reference) | 28.0709 | 0.0433 | 7.3337 | 0.0087 | 2408.4 | 4.39 |
| Part A default PPO | 10.4121 | 0.1614 | 6.2725 | 0.0361 | 2733.2 | 10.99 |
| cfg0_nsteps720_batch64 | 13.3200 | 0.0869 | 6.4959 | 0.0219 | 2913.0 | 6.78 |
| cfg1_nsteps720 | 12.6087 | 0.0786 | 6.6038 | 0.0416 | 2861.6 | 13.45 |
| cfg2_nsteps720_ent001 | 10.9853 | 0.0936 | 6.3174 | 0.0374 | 2720.2 | 12.42 |
| Hard-voting ensemble (Default+cfg1+cfg2) | 10.5059 | 0.1166 | 6.3246 | 0.0590 | 2698.4 | 22.41 |

No single tuned configuration reduced mean waiting time relative to Part A default PPO. Although the Hard-Voting Ensemble edged out Default PPO by `-0.1314 s` on common evaluation seeds `10042–10046`, on untouched test seeds `20042–20046` Default PPO (`10.4121 s`, queue `6.2725`, throughput `2733.2 ± 10.99`) outperformed the ensemble (`10.5059 s`, queue `6.3246`, throughput `2698.4 ± 22.41`) across all operational metrics. Report this as a controlled post-selection check under one training seed (Seed 42) and constant 1:3 asymmetric route flows, not as out-of-distribution demand generalization.


## Current route-file horizon note

The evaluated route file uses a first flow block from 0 to 100,000 seconds, while each experiment runs for 3,600 seconds. Only that first block is active in the current one-hour episodes. Its route-specific flow rates are asymmetric but constant during the evaluated hour. The later route-file flow blocks do not create an intra-episode surge in the current experiments. Do not write that the current one-hour results were obtained under a Gaussian or time-varying rush-hour profile.
