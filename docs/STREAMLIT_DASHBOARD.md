# Streamlit Dashboard

## Purpose

This is an offline analytical dashboard for the BMDS2114 Traffic Light Problem. It reads saved experiment outputs from the repository's results folders.

It does not:
- start model training;
- modify model parameters;
- run or control SUMO;
- claim that live traffic-light control is implemented.

## Setup

Use the repository's Python 3.12 environment. From the repository root:

```powershell
python -m pip install -r requirements-dashboard.txt
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in a browser.

## Pages

- **Overview:** selected algorithm's main metrics and a file-presence checklist.
- **Algorithm comparison:** compare the algorithms that have readable summary.csv files.
- **Training analysis:** plot episode reward and a 10-episode moving average from SB3 Monitor logs or the Q-Learning training log. Incomplete Q-Learning episodes are excluded.
- **Episode details:** inspect the five evaluation episodes and download the selected CSV.
- **Metric notes:** explains metric units and the single-training-seed limitation.

## Expected files

For each algorithm, the dashboard looks for:

- results/<ALGORITHM>/summary.csv
- results/<ALGORITHM>/episodes_seed_42.csv

For training charts, it also looks for one of:

- results/<ALGORITHM>/training_log_seed_42.monitor.csv
- results/Q_Learning/training_log_seed_42.csv

The dashboard detects Fixed-Time, Q-Learning, DQN, A2C and PPO automatically. It does not create placeholder data for algorithms whose results have not yet been merged into the current branch.

## Metric interpretation

- Waiting time is the time-averaged system mean waiting time returned by SUMO-RL.
- Queue is the time-averaged halted-vehicle count on controlled incoming lanes divided by the number of controlled incoming lanes; unit: vehicles per incoming lane.
- Throughput is the number of arrived vehicles per episode.
- Reward is the sum of diff-waiting-time rewards and is not a physical unit.
- The current protocol has one training seed and five evaluation episodes. Evaluation SD is not training-seed SD.

## Refreshing data

The app reads the local repository files on each run. After pulling new results, click **Refresh result files** in the sidebar or restart the Streamlit process.
