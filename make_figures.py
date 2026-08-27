"""Figure: per-segment accuracy along a recurring stream.

Shows the paper's central claim directly -- a global estimator loses
accuracy on every revisit of a strongly shifted domain, while the
prototype cache retrieves warm statistics and holds its first-visit level.

Usage: python make_figures.py --out paper/fig_revisit.pdf
"""
import argparse
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from collect_results import parse_log

# Colorblind-safe, distinguishable in grayscale by marker as well.
SERIES = [
    ("b3_c10_rec4x5_source", "Source (no adaptation)", "#767676", "o", "--"),
    ("b4_c10_rec4x5_neo", "NEO (single global mean)", "#D55E00", "s", "-"),
    ("b5_c10_rec4x5_protofreq", "ProtoNEO (cached per domain)", "#0072B2", "^", "-"),
]


def seed_mean_segments(root, prefix):
    """Mean per-segment accuracy across seeds, in stream order."""
    runs, names = [], []
    for name in sorted(os.listdir(root)):
        if not name.startswith(prefix + "_s"):
            continue
        domains, _ = parse_log(os.path.join(root, name, "log.txt"))
        if domains:
            runs.append([acc for _, acc in domains])
            if not names:
                names = [d for d, _ in domains]
    if not runs:
        return [], []
    n = min(len(r) for r in runs)
    means = [st.mean(r[i] for r in runs) for i in range(n)]
    return means, names[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="output/protoneo")
    ap.add_argument("--out", default="paper/fig_revisit.pdf")
    args = ap.parse_args()

    labels = None
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    for prefix, label, color, marker, ls in SERIES:
        means, names = seed_mean_segments(args.root, prefix)
        if not means:
            print(f"skip (no runs): {prefix}")
            continue
        if labels is None:
            labels = names
        xs = range(1, len(means) + 1)
        ax.plot(xs, means, marker=marker, color=color, linestyle=ls,
                label=label, markersize=4.5, linewidth=1.6)

    if labels:
        # Mark each visit of the most-shifted domain.
        gauss = [i + 1 for i, n in enumerate(labels) if n.startswith("gaussian")]
        for j, g in enumerate(gauss):
            ax.axvline(g, color="#999999", linewidth=0.7, alpha=0.45, zorder=0)
        ax.set_xticks(list(range(1, len(labels) + 1)))
        ax.set_xticklabels([n.replace("_5", "").replace("_", " ")[:8]
                            for n in labels], rotation=60, ha="right", fontsize=6.5)

    ax.set_ylabel("segment accuracy (%)", fontsize=9)
    ax.set_xlabel("stream position (domain segments, 5 visits per domain)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right", ncol=3,
              bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
