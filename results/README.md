# Experiment Results

Each algorithm has a dedicated folder:

- `Fixed_Time/`
- `Q_Learning/`
- `DQN/`
- `A2C/`
- `PPO/`

The experiment scripts save episode-level metrics and summary CSVs into the matching folder. Learning algorithms also save their model or Q-table.

The root of this directory currently contains older SUMO per-step trace files from earlier runs. They are preserved as historical artifacts and are not the standardized five-episode result tables for the current Part A comparison. Use the per-algorithm `episodes_seed_42.csv` and `summary.csv` files for the current comparison.

See [the upload checklist](../docs/RESULTS_CHECKLIST.md) before committing new results.
