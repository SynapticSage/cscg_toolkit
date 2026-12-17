"""Plot the runs saved by compare_parameterizations.py to parameterization/mnist_parameterizations.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "parameterization")
LOOK = {"softmax": "#f47230", "sqrt": "#00b894"}
SEEDS, LRS = (42, 43, 44), (0.001, 0.01, 0.1)
INK, MUTE, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "text.color": INK, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})


def accuracy(tag):
    """Final test accuracy of each seed."""
    runs = [json.load(open(os.path.join(OUT, f"{tag}_{s}.json"))) for s in SEEDS]
    skipped = sum(h["skipped_batches"] for r in runs for h in r["history"])
    if skipped:
        raise ValueError(f"{tag}: {skipped} batches skipped for a non-finite loss")
    return np.array([r["final_test_acc"] for r in runs])


def dots(ax, x, v, col, label=None):
    ax.scatter(x + np.array([-.07, 0, .07]), v, s=70, color=col, edgecolor="white", lw=1.5, zorder=3, label=label)
    ax.annotate(f"{v.mean():.0f}", (x, v.max()), (0, 9), textcoords="offset points", ha="center")


march = {r["name"]: r["final_test_acc"] for r in json.load(open(os.path.join(HERE, "comparison_results.json")))}
fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.2), layout="constrained", sharey=True)

groups = [("Spatial", "spatial_{}_lr0.001", "CHMM Spatial (hard)"), ("Sensory", "sensory_{}_lr0.001", "CHMM Sensory (hard)"),
          ("Soft", "soft_{}_lr0.001", "CHMM Soft (e2e)"), ("Soft, normalized\nemissions", "soft_{}_lr0.001_norm", None)]
table = {}
for i, (name, tag, old) in enumerate(groups):
    if old:
        left.plot([i - .36, i + .36], [march[old]] * 2, color=INK, lw=1.5, ls="--", label="March 2026 run" if i == 0 else None)
    for k, (p, col) in enumerate(LOOK.items()):
        table[tag.format(p)] = accuracy(tag.format(p)).tolist()
        dots(left, i + (k - .5) * .36, accuracy(tag.format(p)), col, p if i == 0 else None)
left.set_xticks(range(len(groups)), [g[0] for g in groups])
left.set_title("Each model at the original learning rate (0.001)")
left.set_ylabel("test accuracy after 3 epochs (%)")
left.legend(frameon=False, loc="upper right")

for k, (p, col) in enumerate(LOOK.items()):
    for i, lr in enumerate(LRS):
        table[f"spatial_{p}_lr{lr}"] = accuracy(f"spatial_{p}_lr{lr}").tolist()
        dots(right, i + (k - .5) * .3, accuracy(f"spatial_{p}_lr{lr}"), col)
right.set_xticks(range(len(LRS)), LRS)
right.set_xlabel("learning rate of the CHMM's own parameters")
right.set_title("Spatial model, tuning the CHMM learning rate for both")
for a in (left, right):
    a.axhline(10, color=MUTE, lw=1, ls=":")
    a.grid(axis="y", color=GRID, lw=.8)
    a.set_ylim(0, 105)
right.text(2.12, 11.5, "chance", color=MUTE, ha="right")
fig.suptitle("MNIST through a CHMM layer: 3 seeds each, numbers are means", x=.01, ha="left", fontsize=14)
fig.savefig(os.path.join(OUT, "mnist_parameterizations.png"), dpi=140)
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(table, f, indent=2)
print(json.dumps(table, indent=1))
