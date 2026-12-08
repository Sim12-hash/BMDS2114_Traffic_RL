# Experiment Results Upload Checklist

Each algorithm owner should complete this checklist after a run finishes successfully.

## Required for every algorithm

- [ ] Episode-level evaluation CSV (five rows for the five evaluation episodes)
- [ ] Summary CSV with the aggregate metrics
- [ ] Run-specific `experiment_config.md`
- [ ] Exact source commit SHA recorded in the run configuration
- [ ] Confirm evaluation SUMO seeds are 10042–10046 for training/base seed 42
- [ ] Confirm the run used the shared network, route file, duration and metric definitions
- [ ] Confirm there are no missing values or fabricated zero values for unavailable metrics
- [ ] Review the Terminal output for errors before marking the run complete

## Additional files for learning algorithms

### Tabular Q-Learning

- [ ] Saved Q-table (`.pkl`)
- [ ] Human-readable Q-table export (`q_table_seed_42.csv`)
- [ ] Training episode log (`training_log_seed_42.csv`)

### DQN, A2C and PPO

- [ ] Saved Stable-Baselines3 model (`.zip`)
- [ ] SB3 Monitor training log (`training_log_seed_42.monitor.csv`)

## Fixed-Time Baseline

- [ ] Episode-level evaluation CSV
- [ ] Summary CSV
- [ ] Run configuration
- [ ] Do not upload a fake model or training log; Fixed-Time has no training stage

## Suggested per-algorithm folder

```text
results/
├── Fixed_Time/
├── Q_Learning/
├── DQN/
├── A2C/
└── PPO/
```

The scripts place the generated files in their corresponding folders. Do not rename or manually edit metric values in the CSVs.

## Run-specific experiment_config.md template

Copy and complete:

```markdown
# [Algorithm] Run Configuration

- Algorithm:
- Training seed: [N/A for Fixed-Time]
- Evaluation configuration seed:
- Training timesteps: [N/A for Fixed-Time]
- Evaluation SUMO seeds:
- Source commit SHA:
- Python version:
- SUMO version:
- SUMO-RL version:
- Gymnasium version:
- Stable-Baselines3 version: [N/A for Fixed-Time/Q-Learning]
- Deviations from shared configuration: None / [describe]
- Run date:
- Run status: Completed / Failed
```

## Git upload workflow

From the repository root, after reviewing `git status`:

```powershell
git add results/<YOUR_ALGORITHM_FOLDER>/
git commit -m "Add <ALGORITHM> training and evaluation results"
git push origin fix/reviewed-experiment-setup
```

Only upload the result folder you own. Do not overwrite another teammate's files. If model files are too large for normal Git, coordinate Git LFS or a GitHub Release before uploading.
