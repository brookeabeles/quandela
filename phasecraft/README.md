# Phasecraft Research

Research software for studying random k-SAT with the quantum approximate
optimization algorithm (QAOA). Phasecraft revisits the analysis of Boulebnane
and Montanaro (BM24) through finite-size simulation and certified saddle-point
calculations. The scaling experiments use linear-ramp QAOA (LR-QAOA).

## Quick start

From this directory, use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

The installed commands provide entry points to the experiment pipelines.

```bash
phasecraft-lr --help
phasecraft-z-saddle --help
phasecraft-w-saddle --help
```

## Explore the research

| Area | Start here |
| --- | --- |
| LR-QAOA training and scaling | [Experiment code](experiments/lr_scaling/) · [Benchmark notebook](experiments/lr_scaling/notebooks/LR_QAOA_benchmark.ipynb) |
| Depth-one z-saddle audit | [Audit guide](experiments/bm24_saddle_audit_p1/README.md) · [Run index](results/bm24_saddle_audit_p1/RUN_INDEX.md) |
| Saddle certification in (u, w) coordinates | [Workflow guide](experiments/w_saddle/README.md) |
| Simulation and numerical methods | [Reusable library](lib/) |
| Reading notes and thesis evidence | [BM24 reading notes](docs/bm24_reading_notes.md) · [Thesis claim ledger](docs/thesis_claim_ledger.md) |

This is an active research workspace. The [results guide](results/README.md)
indexes experiment outputs, and the [curation notes](docs/result_curation.md)
explain how figures are selected as thesis evidence. Use the claim ledger to
check which conclusions the results support.

See [Contributing](CONTRIBUTING.md) for development and reproducibility guidance.
