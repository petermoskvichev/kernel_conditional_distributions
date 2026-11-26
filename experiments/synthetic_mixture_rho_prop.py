"""Power of CMMD levels 0, 1 and 2 across sample allocation and reference weight."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from experiments.synthetic_mixture_prop import run_mixture_power_experiment
from experiments.synthetic_mixture_rho import run_rho_power_experiment


GRID = np.arange(1, 10) / 10
TOTAL_SAMPLE_SIZE = 200


def run_power_grid(n_trials=200, B=200):
    """Estimate power with rows indexed by rho and columns by n/(n+m)."""
    # CMMD0 is independent of rho, and the experiments use the same trial seeds.
    allocation_power = run_mixture_power_experiment(
        GRID, total_sample_size=TOTAL_SAMPLE_SIZE, n_trials=n_trials, B=B,
        cmmd_levels=(0,),
    )
    shape = (GRID.size, GRID.size)
    power = {
        "cmmd0": np.tile(allocation_power["cmmd0"], (GRID.size, 1)),
        "cmmd1": np.empty(shape),
        "cmmd2": np.empty(shape),
    }
    for column, allocation in enumerate(GRID):
        n_p = round(allocation * TOTAL_SAMPLE_SIZE)
        rho_power = run_rho_power_experiment(
            GRID, n_p=n_p, n_q=TOTAL_SAMPLE_SIZE - n_p, n_trials=n_trials, B=B,
            cmmd_levels=(1, 2),
        )
        for name, values in rho_power.items():
            power[name][:, column] = values
    return power


def plot_power_heatmaps(power):
    """Draw one cell per tested pair, with a common power scale across panels."""
    tick_label_size = 20
    fig, axes = plt.subplots(1, 3, figsize=(24, 6), sharey=True, layout="constrained")
    for level, ax in enumerate(axes):
        mesh = ax.pcolormesh(
            GRID, GRID, power[f"cmmd{level}"], shading="nearest",
            cmap="viridis", vmin=0, vmax=1,
        )
        ax.set_title(f"CMMD$_{{{level}}}$", fontsize=35)
        ax.set_xlabel(r"$n/(n+m)$", fontsize=29)
        ax.set_ylabel(r"$\rho$", fontsize=29)
        ax.set_xticks(GRID[::2])
        ax.set_yticks(GRID[::2])
        ax.tick_params(axis="both", which="major", labelsize=tick_label_size, labelleft=True)
        ax.set_aspect("equal")
    colorbar = fig.colorbar(mesh, ax=axes, shrink=0.8)
    colorbar.set_label("Power", fontsize=29)
    colorbar.ax.tick_params(axis="y", which="major", labelsize=tick_label_size)
    return fig, axes


if __name__ == "__main__":
    fig, _ = plot_power_heatmaps(run_power_grid())
    fig_path = project_root / "figs/synthetic/power_vs_rho_prop.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {fig_path}")
    plt.show()
