# Hessian and covariance heatmaps

The [study script](../studies/run_8sat_block_decay.py) groups entries by
subset sizes and plots the fraction of block energy in each group.
Run the [reduced sweep](../studies/README.md) to generate two files.

| File | Content |
| --- | --- |
| `8sat_universality_summary_layers.png` | Small-angle $q=3$ Hessians, larger-angle $q=1$ Hessians, and the isolated covariance contribution. |
| `8sat_universality_summary.png` | Covariance block energies at depths 2, 3 and 4 and angles π/4, π and 2π. |

Quick mode restricts the first calculation to depths 2 and 3 and angles
0.001 and 0.005. The broader grid uses the $q=1$ solver. The figures let
readers compare block structure across angles at fixed depth. Similar
patterns are numerical evidence only. See [solver limitations](saddle-solver.md)
before interpreting a panel with a large residual.
