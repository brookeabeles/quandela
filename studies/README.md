# Supporting numerical studies

These scripts explore the saddle equations independently of the main
[Phasecraft workflows](../phasecraft/). They share imports and data paths.
If an older command starts in the repository root, run `cd studies` first.
The former `optimal angles/` directory is now `optimal_angles/`.

| Topic | Starting point |
| --- | --- |
| One-variable saddles, singularities and large angles | [Core equations](qaoa_core.py) · [Singularities](saddle_singularity/) · [Large-γ experiments](large-gamma/) |
| Multivariable roots and local certification | [8-SAT notes](multivariable/KRAWCZYK_P1_Q3_8SAT.md) · [Export an anchor](export_anchor.py) · [Julia certifier](certify_8sat_saddle.jl) |
| Hessian structure and convergence | [Symmetry reduction](symmetry_reduction/) · [Covariance plots](../docs/covariance.md) · [Solver limits](../docs/saddle-solver.md) |
| Angle optimization | [Workflow and examples](optimal_angles/README_BM24_WORKFLOW.md) |

With the Python environment active, inspect the export options or run a
reduced heatmap sweep. This example saves plots outside the archived figures.

```bash
cd studies
python export_anchor.py --help
QUANDELA_QUICK=1 QUANDELA_8SAT_OUT_DIR=figures/check python run_8sat_block_decay.py
```

Check residuals before interpreting the heatmaps. A completed plotting run
can include panels where the numerical solver missed its convergence target.
The Julia scripts require a separate Julia environment.
