"""Reproduce the LR-QAOA figure from the archived per-instance probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np

from phasecraft.experiments.lr_scaling.bm24_style_bootstrap_exponents import (
    _load_success_rows,
    _summarize_depth,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phasecraft"
REFERENCE = (
    PACKAGE / "results/bm24_runs/analysis/bm24_style_bootstrap"
    / "bm24_style_exponents_train12_mean_p_n12-20_all_depths_raw_N500_from_run1_fastdiag.json"
)


def reproduce():
    """Repeat the fits and seeded half-sample draws in the original depth order."""
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    raw = _load_success_rows(
        PACKAGE / reference["source_csv"],
        objective=reference["objective"],
        train_n=reference["train_n"],
        depths=reference["depths"],
        n_values=reference["n_values"],
    )
    rng = np.random.default_rng(reference["seed"])
    rows = []
    for depth, expected in zip(reference["depths"], reference["depth_rows"], strict=True):
        row, _ = _summarize_depth(
            raw, depth=depth, n_values=reference["n_values"], rng=rng,
            bootstrap_reps=reference["bootstrap_reps"],
        )
        for key in ("p", "instances_per_n", "c_sp", "c_rt",
                    "c_sp_error_bm24_half_sample", "c_rt_error_bm24_half_sample"):
            np.testing.assert_allclose(
                row[key], expected[key], rtol=1e-8, atol=1e-12,
                err_msg=f"Depth {depth}, {key} differs from the archived fit",
            )
        rows.append(row)
    return rows


def plot(rows, path):
    import matplotlib.pyplot as plt

    ink, muted = "#142e47", "#496078"
    fig, ax = plt.subplots(figsize=(10, 4.35), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.76, bottom=0.18, top=0.83)
    fig.text(0.045, 0.90, "Scaling exponents for random 8-SAT", color=ink,
             fontsize=17, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae3ec", linewidth=0.85)
    ax.spines[:].set_visible(False)
    depths = [row["p"] for row in rows]
    for key, label, color, marker, style in (
        ("c_rt", "Median shots", "#aa4713", "s", "--"),
        ("c_sp", "Mean success", "#006c84", "o", "-"),
    ):
        values = [row[key] for row in rows]
        errors = [row[f"{key}_error_bm24_half_sample"] for row in rows]
        ax.errorbar(depths, values, yerr=errors, color=color, marker=marker,
                    lw=2.2, elinewidth=1.2, ls=style, ms=5.5, capsize=3)
        ax.text(52, values[-1], f"{label}   {values[-1]:.3f}", va="center",
                color=color, fontsize=11, weight="bold")
    ax.set_ylim(0.245, 0.72)
    ax.set_xlim(0, 51)
    ax.set_xticks(depths)
    ax.tick_params(axis="both", colors=muted, labelsize=10, length=0, pad=6)
    ax.set_xlabel("Circuit depth  p", color=ink, fontsize=11, labelpad=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output figure, e.g. scaling.png")
    args = parser.parse_args()
    rows = reproduce()
    print("Depth    Mean success exponent    Median shots exponent")
    for row in rows:
        print(f"{row['p']:5d}    {row['c_sp']:21.3f}    {row['c_rt']:21.3f}")
    count = sum(sum(row["instances_per_n"]) for row in rows)
    print(f"Verified fits and resampling errors from {count:,} probabilities.")
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
