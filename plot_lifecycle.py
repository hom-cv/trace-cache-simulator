"""Show cleanup separately from the user-selected primary work scope."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
d = p.parse_args().directory
r = json.loads((d / "comparison.json").read_text())
rows = [s for s in r["summaries"] if s["capacity"] == 2**30]
base = next(s for s in r["summaries"] if s["capacity"] == 0)
labels = {
    "LRU": "LRU",
    "LFU": "LFU",
    "COST": "Cost-aware",
    "SIZE": "Size-aware",
    "TCG": "TCG-aware",
}
palette = {
    "LRU": "#2474b5",
    "LFU": "#e7902a",
    "COST": "#28844b",
    "SIZE": "#9662b0",
    "TCG": "#2a2a2a",
}
names = ["No cache"] + [labels[s["policy"]] for s in rows]
colors = ["#777777"] + [palette[s["policy"]] for s in rows]
rows = [base] + rows
fig, axs = plt.subplots(1, 2, figsize=(13, 5.7))
fig.subplots_adjust(top=0.78, bottom=0.25, wspace=0.25)
fig.suptitle(
    "Measured lifecycle costs: keep deferred cleanup separate",
    fontsize=20,
    fontweight="bold",
    y=0.98,
)
fig.text(
    0.5,
    0.90,
    "1 GiB cache budget • CPU task-median calibration • same trace and policy decisions",
    ha="center",
)
for ax, key, title in zip(
    axs,
    ["modeled_work_excluding_removal_ms", "modeled_service_work_ms"],
    [
        "Primary: execution, snapshots, startup + fixtures",
        "Full lifecycle: also includes teardown + image deletion",
    ],
):
    y = [s[key] / 1000 for s in rows]
    ax.bar(range(len(rows)), y, color=colors)
    for i, v in enumerate(y):
        ax.text(i, v + max(y) * 0.015, f"{v:.0f}", ha="center", fontsize=10)
    ax.set(
        xticks=range(len(rows)),
        xticklabels=names,
        title=title,
        ylabel="Modeled seconds",
        ylim=(0, max(s["modeled_service_work_ms"] / 1000 for s in rows) * 1.12),
    )
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
fig.text(
    0.08,
    0.045,
    "The primary view assumes removal can be deferred; it does not prove deletion is off the critical path.\nFull lifecycle charges one removal per created resource, including orphan snapshots and final cleanup.\nRestore startup is already included. Both panels are additive work estimates, not elapsed RL training time.",
    fontsize=10,
    color="#475569",
)
for ext in ("png", "pdf", "svg"):
    fig.savefig(d / f"lifecycle-comparison.{ext}", dpi=170, bbox_inches="tight")
