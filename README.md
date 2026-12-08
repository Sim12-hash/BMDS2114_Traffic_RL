# BMDS2114 Traffic Reinforcement Learning

A team project for experimenting with reinforcement-learning methods for traffic-signal control in a SUMO single-intersection environment.

## Algorithms

- **Fixed-Time Baseline** — non-learning controller; no training stage.
- **Tabular Q-Learning** — custom tabular implementation.
- **DQN, A2C and PPO** — Stable-Baselines3 implementations.

## Repository layout

```text
BMDS2114_Traffic_RL/
├── README.md
├── requirements.txt
├── shared_env.py
├── run_fixed_time.py
├── train_qlearning.py
├── train_dqn.py
├── train_a2c.py
├── train_ppo.py
├── configs/
│   └── experiment_config.md
├── docs/
│   ├── README.md
│   ├── ALGORITHM_RESULT_TEMPLATE.md
│   ├── RESULTS_CHECKLIST.md
│   └── figures/
└── results/
    ├── Fixed_Time/
    ├── Q_Learning/
    ├── DQN/
    ├── A2C/
    └── PPO/
```

The repository also contains the SUMO network and route files under `nets/`. Existing root-level files in `results/` are earlier SUMO trace outputs; keep them as historical files and do not mix them with the standardized episode and summary CSVs in the algorithm folders.

## Environment setup

The project was developed against Python 3.12 and the package versions in `requirements.txt`. SUMO is a separate system dependency and must be installed on each machine.

1. Install SUMO and make sure its executable and tools are available through your system `PATH`. Set `SUMO_HOME` if required by your SUMO installation.
2. From the repository root, create and activate a Python 3.12 virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -3.12 -m pip install --upgrade pip
   py -3.12 -m pip install -r requirements.txt
   ```

3. Run one experiment at a time from the repository root:

   ```powershell
   py -3.12 run_fixed_time.py
   py -3.12 train_qlearning.py
   py -3.12 train_dqn.py
   py -3.12 train_a2c.py
   py -3.12 train_ppo.py
   ```

Do not run multiple SUMO experiments simultaneously on the same machine unless the team has deliberately configured separate resources and output locations.

## Shared Part A experiment configuration

The current shared settings are documented in [configs/experiment_config.md](configs/experiment_config.md). Key settings:

| Setting | Value |
|---|---:|
| Training seed(s) | 42 |
| Training budget for each RL algorithm | 102,400 environment steps |
| Evaluation episodes per trained policy/configuration | 5 |
| Evaluation SUMO seeds | 10042, 10043, 10044, 10045, 10046 |
| SUMO episode duration | 3,600 seconds |
| SUMO-RL delta time | 5 seconds |
| Reward | `diff-waiting-time` |

Fixed-Time does not train a model. Its seed is an evaluation configuration seed, not a training seed.

DQN, A2C and PPO use the Stable-Baselines3 2.9.2 constructor defaults except for the explicitly supplied policy, environment, seed and verbosity. Q-Learning is a custom tabular implementation with its own documented settings.

## Results and required uploads

Each algorithm has its own folder under `results/`. The scripts save episode-level evaluation results and a summary CSV there. RL scripts also save their trained model or Q-table. Training-monitor logs are saved where implemented.

- `episodes_seed_42.csv`: one row per evaluation episode, including the SUMO seed and the measured metrics.
- `summary.csv`: aggregated evaluation metrics.
- `trained_model_seed_42.zip`: Stable-Baselines3 model for DQN/A2C/PPO.
- `q_table_seed_42.pkl` and `q_table_seed_42.csv`: Q-Learning policy table.
- `training_log_seed_42.monitor.csv`: SB3 Monitor episode return/length log, where generated.
- `training_log_seed_42.csv`: Q-Learning episode log, where generated.
- `experiment_config.md`: exact settings and source commit used for that run.

See [docs/RESULTS_CHECKLIST.md](docs/RESULTS_CHECKLIST.md) before uploading results.

## Metrics

- **Mean waiting time (seconds):** lower is generally better.
- **Mean queue length (halted vehicles per controlled incoming lane):** lower is generally better.
- **Mean throughput (arrived vehicles per episode):** higher is generally better, provided the traffic demand and simulation horizon are identical.
- **Mean reward:** interpret according to the shared reward function; do not compare reward values as if they were the same physical unit as the other metrics.

The standard deviation reported for one training seed is calculated across its five evaluation episodes. It is **not** a standard deviation across independent training runs. One training seed is a runtime-saving limitation and must be disclosed in the report.

## Git workflow for the team

Use the shared working branch:

```powershell
git switch fix/reviewed-experiment-setup
git pull --ff-only origin fix/reviewed-experiment-setup
```

Before pulling, check `git status` and commit or safely stash any local work. Do not force-reset, force-push, or merge unrelated branches into this experiment branch. Each teammate should upload only their own algorithm result folder and record the exact commit SHA used for the run.

The branch is the team's working branch; do not treat it as merged into `main` until the team has reviewed the results and agreed to merge.
