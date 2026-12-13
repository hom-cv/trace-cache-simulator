"""Compare the existing budget sweep; no replay or GPU work."""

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
ps = r["policies"]
caps = sorted({s["capacity"] for s in r["summaries"] if s["capacity"] >= 2**27})
x = np.array(caps) / 2**30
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
styles = ["-", "--", ":", "-.", "--"]
markers = ["o", "s", "D", "^", "X"]


def row(p, c):
    return next(s for s in r["summaries"] if s["policy"] == p and s["capacity"] == c)


life = r.get("lifecycle_calibration")
work_field = "modeled_work_excluding_removal_ms" if life else "modeled_service_work_ms"
baseline = row("LRU", 0)[work_field] / 1000
plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
fig, axs = plt.subplots(2, 2, figsize=(14, 9))
fig.subplots_adjust(top=0.81, bottom=0.22, hspace=0.42, wspace=0.25)
fig.suptitle(
    "How much cache capacity is useful?", fontsize=23, fontweight="bold", y=0.98
)
fig.text(
    0.5,
    0.925,
    "Same 485-request trace • cache persists across 10 epochs • measured snapshot/restore cost model",
    ha="center",
)
metrics = [
    ("Result hit rate", "Percent of requests", lambda s: 100 * s["hit_rate"]),
    (
        "Work excluding deferred removal" if life else "Total work · lower is better",
        "Modeled seconds",
        lambda s: s[work_field] / 1000,
    ),
    (
        "Net work saved versus no cache",
        "Percent saved · negative means more work",
        lambda s: 100 * (1 - s[work_field] / 1000 / baseline),
    ),
    (
        "Snapshot overhead as capacity changes",
        "Creation + restore seconds (excludes lifecycle)",
        lambda s: s["snapshot_operation_cost_ms"] / 1000,
    ),
]
for ax, (title, ylabel, fn) in zip(axs.flat, metrics):
    for i, p in enumerate(ps):
        ax.plot(
            x,
            [fn(row(p, c)) for c in caps],
            ls=styles[i],
            marker=markers[i],
            color=colors[p],
            lw=2,
            ms=6,
            label=names[p],
            fillstyle="none" if p == "SIZE" else "full",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.tick_params(axis="x", labelsize=9)
    ax.set(title=title, ylabel=ylabel, xlabel="Cache storage budget (GiB; log scale)")
    ax.grid(alpha=0.18)
    if title.startswith("Net"):
        ax.axhline(0, color="#444", lw=1)
    else:
        ax.set_ylim(bottom=0)
    if title.startswith("Total") or title.startswith("Work excluding"):
        ax.axhline(baseline, color="#444", ls="--", lw=1)
        ax.text(
            0.13, baseline + 35, f"No cache: {baseline:.0f} s", fontsize=9, color="#444"
        )
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(
    h, l, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=len(ps), frameon=False
)
fig.text(
    0.08,
    0.035,
    (
        "Fresh startup and fixtures included. Deferred container/image removal excluded here; measured and reported separately.\n"
        if life
        else ""
    )
    + "Points are tested budgets; connecting lines do not measure the intervals. The 16 KiB result ties 0.125 / 0.25 GiB and is omitted here.\nZero capacity disables caching and is shown as the no-cache reference. Tiny nonzero caches still pay snapshot admission costs.\nBudget charges graph + archive bytes, not RAM. Same 18 observed snapshot candidates; two conflicting-output prefixes excluded.\nModeled work includes execution, snapshots and calibrated lifecycle where supplied; it is not elapsed RL training time.",
    fontsize=10,
    color="#475569",
)
for ext in ("png", "pdf", "svg"):
    fig.savefig(d / f"budget-trends.{ext}", dpi=170, bbox_inches="tight")
plt.close(fig)
fig, axs = plt.subplots(2, 2, figsize=(13, 8))
fig.subplots_adjust(top=0.85, bottom=0.16, hspace=0.35, wspace=0.22)
fig.suptitle(
    "Cost breakdown at four cache budgets", fontsize=21, fontweight="bold", y=0.97
)
components = [
    ("tool_execution_ms", "Execution", "#5f7f9c"),
    ("snapshot_creation_ms", "Snapshot Creation", "#dda052"),
    ("snapshot_restore_ms", "Snapshot Restore", "#51a49a"),
]
if life:
    components += [
        ("fresh_start_ms", "Fresh Startup", "#b184b9"),
        ("fixture_setup_ms", "File Setup", "#bd6d70"),
    ]
max_total = max(
    s[work_field] / 1000
    for s in r["summaries"]
    if s["capacity"] in [2**29, 3 * 2**28, 2**30, 2**31]
)
for ax, c in zip(axs.flat, [2**29, 3 * 2**28, 2**30, 2**31]):
    bottom = np.zeros(len(ps))
    for key, label, color in components:
        v = np.array([row(p, c)["service_work"][key] / 1000 for p in ps])
        ax.bar(range(len(ps)), v, bottom=bottom, label=label, color=color)
        bottom += v
    for i, y in enumerate(bottom):
        ax.text(i, y + 22, f"{y:.0f}", ha="center", fontsize=9)
    ax.axhline(baseline, color="#444", ls="--", lw=1)
    ax.set(
        title=f"{c / 2**30:g} GiB",
        xticks=range(len(ps)),
        xticklabels=[names[p] for p in ps],
        ylabel="Modeled seconds",
        ylim=(0, max_total * 1.14),
    )
    ax.tick_params(axis="x", labelsize=10)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(
    h,
    l,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.91),
    ncol=len(components),
    frameon=False,
    fontsize=8,
)
fig.text(
    0.08,
    0.045,
    f"Dashed line: no-cache work reference ({baseline:.0f} s). All panels use the same vertical scale.\nSnapshot creation includes re-creation after eviction. All policies share the recorded snapshot candidates and apply their own admission rules.\nFull tested sweep and conservative replay assumptions are in comparison.json and README.md.",
    fontsize=10,
    color="#475569",
)
for ext in ("png", "pdf", "svg"):
    fig.savefig(d / f"budget-costs.{ext}", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Created budget-trends and budget-costs in PNG/PDF/SVG")
