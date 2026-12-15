"""Measure the overlap of two Ramanujan subspaces as the record grows."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import subspace_angles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ramanujan.core import subspace_basis


def overlap(length):
    angles = subspace_angles(subspace_basis(7, length), subspace_basis(12, length))
    # All pairs must be orthogonal, including the closest pair of directions.
    return np.cos(angles).max()


def main():
    lengths = range(20, 169)
    values = [overlap(length) for length in lengths]

    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    ax.plot(lengths, values, color="#155a86", linewidth=2)
    for length in (84, 168):
        ax.axvline(length, color="#bc4c28", linestyle="--", linewidth=1.2)
        ax.scatter(length, values[length - 20], color="#bc4c28", zorder=3)
    ax.set(title="Overlap of period-7 and period-12 Ramanujan subspaces",
           xlabel="Record length L (samples)", ylabel="Cosine of smallest principal angle",
           xticks=[20, 42, 60, 84, 100, 120, 144, 168], ylim=(-0.03, 1))
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(ROOT / "figures" / "subspace_overlap.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
