"""
Generate every figure used in the report from committed source data.

Inputs : results/**/summary.csv, results/**/training_log_seed_42*.csv,
         results/PPO_PartB/*.csv, nets/2way-single-intersection/*.rou.xml,
         section_3_4_sumo_eda.png (produced by run_eda_visualization.py)
Outputs: docs/figures/fig1..fig5_*.png   (fig6 is a screenshot of the running dashboard)

Run from the repository root:  python generate_report_figures.py
"""

import os
import re
import shutil
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = os.path.join("docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
DPI = 300

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ALGOS = [
    ("Fixed-Time", os.path.join("results", "Fixed_Time")),
    ("Q-Learning", os.path.join("results", "Q_Learning")),
    ("DQN", os.path.join("results", "DQN")),
    ("A2C", os.path.join("results", "A2C")),
    ("PPO", os.path.join("results", "PPO")),
]
COLORS = {"Fixed-Time": "#7f7f7f", "Q-Learning": "#ff7f0e", "DQN": "#1f77b4", "A2C": "#2ca02c", "PPO": "#d62728"}


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# --------------------------------------------------------------------------- fig1
def fig1():
    src = "section_3_4_sumo_eda.png"
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(FIG_DIR, "fig1_sumo_eda.png"))
        print("copied fig1_sumo_eda.png")
    else:
        print("[SKIP] fig1: section_3_4_sumo_eda.png not found")


# --------------------------------------------------------------------------- fig2
def fig2():
    tree = ET.parse(os.path.join("nets", "2way-single-intersection", "single-intersection-gen.rou.xml"))
    routes = {r.get("id"): r.get("edges").split() for r in tree.getroot().iter("route")}
    rows = []
    for flow in tree.getroot().iter("flow"):
        if float(flow.get("begin")) != 0.0:
            continue  # only the first block is active during a 3600 s episode
        origin, dest = routes[flow.get("route")][0][0].upper(), routes[flow.get("route")][1][-1].upper()
        rows.append({"origin": origin, "dest": dest, "vph": float(flow.get("vehsPerHour"))})
    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="origin", columns="dest", values="vph", aggfunc="sum", fill_value=0)
    pivot = pivot.reindex(["N", "S", "E", "W"])
    totals = pivot.sum(axis=1)
    ns, ew = totals[["N", "S"]].sum(), totals[["E", "W"]].sum()

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(pivot))
    palette = {"N": "#4c72b0", "S": "#55a868", "E": "#c44e52", "W": "#8172b2"}
    for dest in pivot.columns:
        vals = pivot[dest].values
        ax.bar(pivot.index, vals, bottom=bottom, label=f"to {dest}", color=palette[dest], edgecolor="white")
        for x, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(x, b + v / 2, f"{int(v)}", ha="center", va="center", color="white", fontsize=8)
        bottom += vals
    for x, t in enumerate(totals.values):
        ax.text(x, t + 20, f"{int(t)}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Approach (origin)")
    ax.set_ylim(0, 1400)
    ax.set_ylabel("Demand (vehicles/hour)")
    ax.set_title(f"Directional demand in the active route block\n"
                 f"North+South = {int(ns)} veh/h, East+West = {int(ew)} veh/h (1 : {ew / ns:.0f})", fontsize=10)
    ax.legend(title="Destination", ncol=2, fontsize=8, loc="upper left")
    save(fig, "fig2_directional_demand.png")
    print(f"  NS={ns}, EW={ew}")


# --------------------------------------------------------------------------- fig3
def load_curve(folder):
    mon = os.path.join(folder, "training_log_seed_42.monitor.csv")
    ql = os.path.join(folder, "training_log_seed_42.csv")
    if os.path.exists(mon):
        log = pd.read_csv(mon, comment="#")
        log["steps"] = log["l"].cumsum()
        return log["steps"], log["r"]
    if os.path.exists(ql):
        log = pd.read_csv(ql)
        log = log[log["episode_completed"].astype(str).str.lower().isin(["true", "1"])]
        return log["end_training_step"], log["episode_reward"]
    return None, None


def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for ax, name in zip(axes.ravel(), ["Q-Learning", "DQN", "A2C", "PPO"]):
        folder = dict(ALGOS)[name]
        steps, reward = load_curve(folder)
        if steps is None:
            ax.set_title(f"{name} (no log)")
            continue
        ax.plot(steps, reward, color=COLORS[name], alpha=0.3, lw=0.8, label="Episode reward")
        ma = pd.Series(reward.values).rolling(10, min_periods=1).mean()
        ax.plot(steps, ma, color=COLORS[name], lw=1.8, label="10-episode moving average")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="lower right")
    for ax in axes[1]:
        ax.set_xlabel("Cumulative environment steps")
    for ax in axes[:, 0]:
        ax.set_ylabel("Episode reward (diff-waiting-time)")
    fig.suptitle("Part A training curves (Seed 42; 142 completed 720-step episodes = 102,240 of 102,400 steps)", y=1.0)
    fig.tight_layout()
    save(fig, "fig3_training_curves.png")


# --------------------------------------------------------------------------- fig4
def fig4():
    rows = []
    for name, folder in ALGOS:
        s = pd.read_csv(os.path.join(folder, "summary.csv")).iloc[0]
        rows.append((name, s))
    names = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    specs = [
        ("mean_waiting_time", "eval_std_waiting_time", "Mean waiting time (s)", "{:.2f}"),
        ("mean_queue_length", "eval_std_queue_length", "Halted vehicles per incoming lane", "{:.2f}"),
        ("mean_throughput", None, "Arrived vehicles per episode", "{:.0f}"),
    ]
    for ax, (m, sd, label, fmt) in zip(axes, specs):
        vals = [float(r[1][m]) for r in rows]
        err = [float(r[1][sd]) for r in rows] if sd else None
        bars = ax.bar(names, vals, yerr=err, capsize=3, color=[COLORS[n] for n in names])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=28)
        ax.set_ylim(0, max(vals) * 1.16)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
    axes[0].set_title("(a) Waiting time")
    axes[1].set_title("(b) Queue length")
    axes[2].set_title("(c) Throughput")
    fig.suptitle("Part A comparison on common evaluation seeds 10042-10046 (zero-baseline; error bars: SD over 5 episodes)", y=1.03)
    fig.tight_layout()
    save(fig, "fig4_part_a_comparison.png")


# --------------------------------------------------------------------------- fig5
LABELS = {
    "part_a_default": "Default",
    "cfg0_nsteps720_batch64": "cfg0",
    "cfg1_nsteps720": "cfg1",
    "cfg2_nsteps720_ent001": "cfg2",
    "ppo_hard_voting_ensemble": "Ensemble",
}


def fig5():
    common = pd.read_csv(os.path.join("results", "PPO_PartB", "part_b_summary.csv")).set_index("model_name")
    test_path = os.path.join("results", "PPO_PartB", "independent_test_summary_20042_20046.csv")
    test = pd.read_csv(test_path).set_index("model_name") if os.path.exists(test_path) else None
    order = [m for m in LABELS if m in common.index]
    specs = [
        ("mean_waiting_time", "eval_std_waiting_time", "Mean waiting time (s)", "{:.2f}"),
        ("mean_queue_length", "eval_std_queue_length", "Halted vehicles per incoming lane", "{:.2f}"),
        ("mean_throughput", None, "Arrived vehicles per episode", "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    x = np.arange(len(order))
    offset = 0.16
    for ax, (m, sd, label, fmt) in zip(axes, specs):
        c_vals = [float(common.loc[o, m]) for o in order]
        c_err = [float(common.loc[o, sd]) for o in order] if sd else None
        ax.errorbar(x - offset, c_vals, yerr=c_err, fmt="o", ms=6, capsize=3.5, lw=1.4,
                    color="#1f5aa6", label="Common eval seeds 10042-10046")
        if "part_a_default" in common.index:
            ax.axhline(float(common.loc["part_a_default", m]), color="#1f5aa6", ls="--", lw=0.8, alpha=0.45)
        t_vals = []
        if test is not None:
            t_vals = [float(test.loc[o, m]) if o in test.index else np.nan for o in order]
            t_err = [float(test.loc[o, sd]) if o in test.index else 0.0 for o in order] if sd else None
            ax.errorbar(x + offset, t_vals, yerr=t_err, fmt="s", ms=6, capsize=3.5, lw=1.4,
                        color="#d96b1f", label="Independent test seeds 20042-20046")
        allv = [v for v in c_vals + t_vals if not np.isnan(v)]
        span = max(max(allv) - min(allv), 1e-6)
        c_errs = c_err if c_err is not None else [0.0] * len(c_vals)
        t_errs = (t_err if (test is not None and t_err is not None) else [0.0] * len(t_vals))
        for xi, cv, ce in zip(x - offset, c_vals, c_errs):
            ax.text(xi, cv + ce + span * 0.035, fmt.format(cv), ha="center", va="bottom", fontsize=7, color="#1f5aa6")
        for xi, tv, te in zip(x + offset, t_vals, t_errs):
            if not np.isnan(tv):
                ax.text(xi, tv - te - span * 0.045, fmt.format(tv), ha="center", va="top", fontsize=7, color="#d96b1f")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[o] for o in order], fontsize=9)
        ax.set_ylabel(label)
        ax.set_xlim(-0.55, len(order) - 0.45)
        hi_cap = max([cv + ce for cv, ce in zip(c_vals, c_errs)] + [tv + te for tv, te in zip(t_vals, t_errs) if not np.isnan(tv)])
        lo_cap = min([cv - ce for cv, ce in zip(c_vals, c_errs)] + [tv - te for tv, te in zip(t_vals, t_errs) if not np.isnan(tv)])
        ax.set_ylim(lo_cap - span * 0.24, hi_cap + span * 0.24)
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].set_title("(a) Waiting time")
    axes[1].set_title("(b) Queue length")
    axes[2].set_title("(c) Throughput")
    fig.suptitle(
        "Part B: PPO single-factor comparison and ensemble (point-and-error-bar plot; SD over 5 episodes)\n"
        "Default (2048/64/0.00) | cfg0 (720/64/0.00) | cfg1 (720/90/0.00) | cfg2 (720/90/0.01) | Ensemble (Default+cfg1+cfg2)",
        y=1.05,
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "fig5_part_b_comparison.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    if os.path.exists(os.path.join("results", "PPO_PartB", "part_b_summary.csv")):
        fig5()
