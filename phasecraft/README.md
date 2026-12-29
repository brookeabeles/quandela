# Phasecraft experiments

[Repository overview](../README.md) · [Results](results/) · [Evidence and limitations](docs/thesis_claim_ledger.md)

This Python package contains the simulator, angle training code and saddle-point
calculations used in the random k-SAT studies. The name follows the existing
Python imports. See [source credits](../docs/references/README.md) for the
Phasecraft Ltd. code used here.

## Run a study

After [installation](../README.md#reproduce-the-figure), use the following
commands from the repository root to inspect parameters and defaults.

| Command | Purpose | Source and data |
| --- | --- | --- |
| `phasecraft-lr --help` | Inspect the historical linear-ramp training protocol | [Trainer](experiments/lr_scaling/train_lr_notebook_protocol.py) · [Benchmark runs](results/bm24_runs/) |
| `phasecraft-z-saddle --help` | Compare finite-size exponents with saddle actions at depth one | [Audit](experiments/bm24_saddle_audit_p1/) · [Sweep index](results/bm24_saddle_audit_p1/RUN_INDEX.md) |
| `phasecraft-w-saddle --help` | Find and track locally certified roots in a second coordinate system | [Workflow](experiments/w_saddle/) · [Saved runs](results/w_saddle_runs/) |

For the fixed-size training protocol, start with the
[benchmark notebook](experiments/lr_scaling/notebooks/LR_QAOA_benchmark.ipynb)
and [fixed-size trainer](experiments/lr_scaling/train_lr_fixed_n.py).
The [front-page example](../examples/scaling.py) reproduces the analysis
directly from existing probabilities.

## Read the implementation

- [Simulator](lib/sim/bm24_qaoa_sim.py) generates instances, evolves the state and computes success probabilities.
- [Saddle routines](lib/saddles/) and [certificate wording](lib/certificates/) separate numerical searches from local certification.
- [Reading notes](docs/bm24_reading_notes.md) map paper equations to implementations and prefactor conventions.
- [Open questions](docs/open_questions.md) describe which conclusions still need evidence.

The optional GPU environment is available with
`python -m pip install "./phasecraft[gpu]"` from the repository root.
The CUDA backend also requires CuPy. See the [GPU workflow](experiments/lr_scaling/gpu/) for hardware requirements.
