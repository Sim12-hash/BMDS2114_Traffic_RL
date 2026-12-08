# Part A baseline and Part B refinement configuration

## Purpose
Part A compares the selected learning approaches before project-specific hyperparameter tuning. Part B records and evaluates refinements after shortlisting.

The assignment brief asks the team to train diverse approaches, compare performance, analyse errors, shortlist promising models, and then refine the model/system. It does not literally require the phrase "use every library default", but using a fixed, documented library baseline for the SB3 algorithms creates a clear separation between Part A and Part B.

## Part A
- Stable-Baselines3 version: 2.9.2 (pinned in requirements.txt).
- DQN: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied.
- A2C: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied.
- PPO: Stable-Baselines3 2.9.2 constructor defaults; only policy, environment, seed and verbosity are supplied. In particular, n_steps remains 2048.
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
