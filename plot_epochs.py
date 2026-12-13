"""Data-driven epoch comparison lines with measured sandbox cost accounting."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
d = p.parse_args().directory
life = json.loads((d / "comparison.json").read_text()).get("lifecycle_calibration")
r = json.loads((d / "epoch-metrics.json").read_text())
es = r["epochs"]
ps = r["policies"]
names = {
    "LRU": "LRU",
    "LFU": "LFU",
    "COST": "Cost-aware",
    "SIZE": "Size-aware",
    "TCG": "TCG-aware",
}
colors = {
    "LRU": "#2474b5",
    "LFU": "#e7902a",
    "COST": "#28844b",
    "SIZE": "#9662b0",
    "TCG": "#2a2a2a",
}
styles = {
    "LRU": ("-", "o"),
    "LFU": ("--", "s"),
    "COST": (":", "D"),
    "SIZE": ("-.", "^"),
    "TCG": ("-.", "X"),
}


def vals(p, k):
    return np.array(
        [
            next(x[k] for x in r["rows"] if x["policy"] == p and x["epoch"] == e)
            for e in es
        ]
    )


plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
sets = [
    (
        "epoch-trends",
        "Cache policy performance",
        [
            ("hit_rate", 100, False, "Result hit rate", "Percent of requests"),
            ("hits", 1, True, "Cumulative result hits", "Hits"),
            (
                "modeled_work_excluding_removal_ms"
                if life
                else "modeled_service_work_ms",
                0.001,
                False,
                "Work per epoch",
                "Modeled seconds",
            ),
            (
                "modeled_work_excluding_removal_ms"
                if life
                else "modeled_service_work_ms",
                0.001,
                True,
                "Cumulative work",
                "Modeled seconds",
            ),
        ],
    ),
    (
        "epoch-costs",
        "What drives the work difference?",
        [
            (
                "tool_execution_ms",
                0.001,
                False,
                "Tool execution, including ancestor replay",
                "Modeled seconds",
            ),
            (
                "snapshot_creation_ms",
                0.001,
                False,
                "Snapshot creation and re-creation",
                "Modeled seconds",
            ),
            (
                "snapshot_restore_ms",
                0.001,
                False,
                "Snapshot restoration",
                "Modeled seconds",
            ),
            (
                "savings",
                0.001,
                True,
                "Cumulative work saved versus LRU",
                "Seconds saved · higher is better",
            ),
        ],
    ),
    (
        "epoch-sandboxes",
        "Sandbox lifecycle and state reconstruction",
        [
            (
                "snapshot_creations",
                1,
                False,
                "Snapshots created, including re-creations",
                "Count",
            ),
            ("snapshot_restores", 1, False, "Sandbox restores", "Count"),
            (
                "suffix_replayed_calls",
                1,
                False,
                "Extra ancestor commands to reconstruct state",
                "Count",
            ),
            ("evictions", 1, True, "Cumulative graph nodes evicted", "Nodes"),
        ],
    ),
]
if life:
    sets.append(
        (
            "epoch-lifecycle",
            "Measured lifecycle costs applied across epochs",
            [
                (
                    "fresh_start_ms",
                    0.001,
                    False,
                    "Fresh container startup",
                    "Modeled seconds",
                ),
                (
                    "fixture_setup_ms",
                    0.001,
                    False,
                    "Fresh fixture copying",
                    "Modeled seconds",
                ),
                (
                    "container_teardown_ms",
                    0.001,
                    False,
                    "Container teardown",
                    "Modeled seconds",
                ),
                (
                    "snapshot_deletion_ms",
                    0.001,
                    False,
                    "Snapshot image deletion",
                    "Modeled seconds",
                ),
            ],
        )
    )
for filename, title, panels in sets:
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(top=0.81, bottom=0.22, hspace=0.40, wspace=0.25)
    fig.suptitle(title, fontsize=22, fontweight="bold", y=0.98)
    if filename == "epoch-trends":
        fig.text(
            0.5,
            0.925,
            f"{r['capacity'] / 2**30:g} GiB budget, {len(es)} epochs",
            ha="center",
        )
    else:
        fig.text(
            0.5,
            0.925,
            f"{r['capacity'] / 2**30:g} GiB storage-proxy budget • cache persists • training + evaluation requests",
            ha="center",
        )
    for ax, (key, scale, cum, title, unit) in zip(axs.flat, panels):
        for pol in ps:
            y = (
                (
                    vals(
                        "LRU",
                        "modeled_work_excluding_removal_ms"
                        if life
                        else "modeled_service_work_ms",
                    )
                    - vals(
                        pol,
                        "modeled_work_excluding_removal_ms"
                        if life
                        else "modeled_service_work_ms",
                    )
                )
                if key == "savings"
                else vals(pol, key)
            )
            y = y * scale
            if cum:
                y = np.cumsum(y)
            ls, mark = styles[pol]
            ax.plot(
                es,
                y,
                ls=ls,
                marker=mark,
                color=colors[pol],
                label=names[pol],
                lw=2,
                ms=5,
                fillstyle="none" if pol == "SIZE" else "full",
            )
        ax.set(title=title, xlabel="Epoch", ylabel=unit, xticks=es)
        ax.grid(alpha=0.18)
        if key == "savings":
            ax.axhline(0, color="#555", lw=0.8)
        else:
            ax.set_ylim(bottom=0)
        if unit in ("Count", "Nodes", "Hits"):
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=len(ps),
        frameon=False,
    )
    if filename == "epoch-trends":
        fig.text(
            0.08,
            0.035,
            "Fixed-trace estimate, not elapsed training time.",
            fontsize=10,
            color="#475569",
        )
    else:
        fig.text(
            0.08,
            0.035,
            (
                "Primary work excludes deferred teardown/deletion; startup and fixtures included. Lifecycle panels report removal separately.\n"
                if life
                else ""
            )
            + "485 requests; 18 observed snapshot candidates. Same costs and eligibility for every policy; immediate subtree eviction.\nExecution and snapshot costs included; lifecycle costs added when calibrated. Archive bytes proxy storage, not RAM.\nTwo prefixes with conflicting recorded outputs are excluded throughout; these replay counts differ from live counts.\nFixed-trace estimates, not elapsed RL speedups. Markers show epoch measurements; overlapping lines indicate ties.",
            fontsize=10,
            color="#475569",
        )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(d / f"{filename}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
print("Created epoch-trends, epoch-costs and epoch-sandboxes (PNG/PDF/SVG)")
