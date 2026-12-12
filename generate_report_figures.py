"""
Generate every figure used in the report from committed source data.

Inputs : results/**/summary.csv, results/**/training_log_seed_42*.csv,
         results/PPO_PartB/*.csv, nets/2way-single-intersection/*.rou.xml,
         section_3_4_sumo_eda.png (produced by run_eda_visualization.py)
Outputs: docs/figures/fig1..fig5_*.png, docs/figures/fig_system_architecture.png
         (fig6 is a runtime multi-tab composite screenshot of the running dashboard)

Run from the repository root:  python generate_report_figures.py
"""

import os
import re
import shutil
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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
        ("mean_throughput", "eval_std_throughput", "Arrived vehicles per episode", "{:.1f}"),
    ]
    for ax, (m, sd, label, fmt) in zip(axes, specs):
        vals = [float(r[1][m]) for r in rows]
        err = [float(r[1][sd]) if (sd and sd in r[1].index and pd.notna(r[1][sd])) else 0.0 for r in rows] if sd else None
        bars = ax.bar(names, vals, yerr=err, capsize=3, color=[COLORS[n] for n in names])
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=28)
        top_y = max(v + (e if err else 0.0) for v, e in zip(vals, err or [0.0] * len(vals)))
        ax.set_ylim(0, top_y * 1.16)
        for b, v, e in zip(bars, vals, err or [0.0] * len(vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + e + top_y * 0.022, fmt.format(v),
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
        ("mean_throughput", "eval_std_throughput", "Arrived vehicles per episode", "{:.1f}"),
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


def fig_arch():
    """Render a clean vector-style system architecture and closed-loop RL workflow diagram."""
    fig, ax = plt.subplots(figsize=(12.4, 4.85))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.85)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.07,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top",
                fontsize=8.9, fontweight="bold", color="#1a2433")
        ax.text(x + w / 2, y + h - 0.56, body, ha="center", va="top",
                fontsize=7.45, color="#222222", linespacing=1.26)

    def arrow(p1, p2, label="", lx=0.0, ly=0.0, color="#2c3e50"):
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=5.8,head_width=3.4",
            linewidth=1.35, color=color,
        )
        ax.add_patch(arr)
        if label:
            mx, my = (p1[0] + p2[0]) / 2 + lx, (p1[1] + p2[1]) / 2 + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.2,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))

    ax.text(
        6.2, 4.66,
        "End-to-End SUMO / SUMO-RL Closed-Loop Control, Ablation, and Offline Evaluation Architecture",
        ha="center", va="center", fontsize=10.3, fontweight="bold", color="#111111",
    )

    box(
        0.18, 1.52, 2.52, 2.80,
        "1. SUMO Simulator\n(Microscopic Physics)",
        "2way-single-intersection\n8 controlled incoming lanes\nKrauss car-following physics\nConstant 1:3 route flows:\nNS 800 vs. EW 2,400 veh/h\nHorizon: 3,600 s (1 s step)",
        "#eef5fc", "#2b6cb0",
    )
    box(
        3.22, 1.52, 2.78, 2.80,
        "2. Gymnasium / sumo-rl\n(shared_env.py)",
        "Decision step: Δt = 5 s (720/ep)\nLockout: 3 s yellow + 5 s green\n21-D normalized state s_t in [0,1]\n(10-tuple [0.2, 0.5] for Q-Table)\nReward R_t = D_(t-1) - D_t\n(1,000 s wait memory / 100)\n1-s tracked_sumo_step arrivals",
        "#edf8f2", "#2f855a",
    )
    box(
        6.52, 3.04, 2.72, 1.28,
        "3A. Part A Controllers\n(102,400 steps | Seed 42)",
        "Fixed-Time (30 s x 4, no train)\nTabular Q-Learning (52,488 st.)\nSB3 DQN / A2C / PPO (device=auto)",
        "#fff8eb", "#c05621",
    )
    box(
        6.52, 1.28, 2.72, 1.40,
        "3B. Part B PPO Refinement\n(tune_ppo_part_b.py | CPU)",
        "Single-factor ablation (102,960 st.):\ncfg0 (720/64) -> cfg1 (720/90)\n-> cfg2 (720/90, ent=0.01)\n3-Model Hard-Voting Ensemble",
        "#fef2f2", "#c53030",
    )
    box(
        9.76, 1.52, 2.46, 2.80,
        "4. Automated Evaluation\n& Offline Dashboard",
        "Common seeds: 10042-10046\nUntouched test: 20042-20046\nSaved models, Q-table & logs\n5-episode CSVs & summaries\n(Wait, Queue, Throughput ± SD)\ngenerate_report_figures.py\n7-Tab Streamlit UI (app.py)",
        "#f5f0ff", "#6b46c1",
    )
    box(
        0.18, 0.14, 12.04, 0.90,
        "Closed-Loop Phase Execution & Seed Isolation Protocol",
        "Action a_t in {0, 1, 2, 3} -> If phase changes after >= 8 s (3 s yellow + 5 s min_green): insert 3 s yellow clearance then green; else hold active green.\nEpisodeSeedWrapper increments training SUMO seeds from 42; deterministic evaluation & 7-tab offline Streamlit viewer do not launch live TraCI control.",
        "#f7fafc", "#718096",
    )

    arrow((2.72, 3.30), (3.20, 3.30), "TraCI\nlanes", ly=0.28)
    arrow((3.20, 2.35), (2.72, 2.35), "phase\ncmd", ly=-0.28)
    arrow((6.02, 3.84), (6.50, 3.84), "s_t, R_t", ly=0.18)
    arrow((6.50, 3.38), (6.02, 3.38), "a_t", ly=-0.18, color="#c05621")
    arrow((6.02, 2.20), (6.50, 2.20), "s_t, R_t", ly=0.18)
    arrow((6.50, 1.74), (6.02, 1.74), "a_t", ly=-0.18, color="#c53030")
    arrow((7.88, 3.01), (7.88, 2.71), "shortlist PPO", lx=0.62)
    arrow((9.26, 3.55), (9.74, 3.30), "eval", ly=0.18)
    arrow((9.26, 2.05), (9.74, 2.40), "eval", ly=-0.18)

    save(fig, "fig_system_architecture.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig_arch()
    fig3()
    fig4()
    if os.path.exists(os.path.join("results", "PPO_PartB", "part_b_summary.csv")):
        fig5()
