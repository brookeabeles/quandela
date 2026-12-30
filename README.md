# QAOA on random 8-SAT

[![Python tests and figure reproduction](https://github.com/brookeabeles/quandela/actions/workflows/phasecraft-ci.yml/badge.svg?branch=main)](https://github.com/brookeabeles/quandela/actions/workflows/phasecraft-ci.yml)
[Experiment guide](phasecraft/README.md) · [Data and methods](phasecraft/docs/thesis_claim_ledger.md) · [Interactive visualization](argument-principle-viz/)

**How does circuit depth change the cost of finding a satisfying assignment?**
This repository studies the quantum approximate optimization algorithm (QAOA)
through finite-size simulation and saddle-point calculations, building on
[Boulebnane and Montanaro (2024)](https://doi.org/10.1103/PRXQuantum.5.030348).

## Two ways to measure success

For each problem, a single circuit measurement has probability $P$ of returning
a solution. We can average $P$ across problems, or ask how many shots a typical
problem takes. These choices give different answers even on the same data.

![Both fitted exponents fall as depth increases from 2 to 50. At depth 50 the median shot exponent is 0.361 and the mean success exponent is 0.288.](docs/figures/scaling.png)

Linear-ramp QAOA trained at 12 variables and evaluated at 12–20 variables,
with 500 instances per size and depth. Bars show one standard deviation across
100 half-sample fits.

At depth 50, mean success falls roughly as $2^{-0.288n}$ while the median
expected shot count grows as $2^{0.361n}$ over this range. Inverting the mean
success probability would underestimate the fitted growth rate of typical shot
cost. These finite-size fits exclude the cost of each circuit and do not
establish an asymptotic speedup.

## Reproduce the figure

Use Python 3.10+ from the repository root. The example runs on a CPU using
the saved per-instance probabilities. It skips training and circuit simulation.

```bash
git clone --depth 1 https://github.com/brookeabeles/quandela.git
cd quandela
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "./phasecraft[dev]"
python -m examples.scaling --plot scaling.png
```

The [example](examples/scaling.py) checks all 18 fitted exponents and their
resampling errors against the archived analysis. A successful run ends with
`Verified fits and resampling errors from 40,500 probabilities.`

## Explore the research

| Question | Where to start |
| --- | --- |
| How are angles trained and evaluated? | [Scaling experiments](phasecraft/experiments/lr_scaling/) · [Benchmark notebook](phasecraft/experiments/lr_scaling/notebooks/LR_QAOA_benchmark.ipynb) |
| Which saddle points can be certified at depth one? | [Audit method](phasecraft/experiments/bm24_saddle_audit_p1/README.md) · [Recorded sweeps](phasecraft/results/bm24_saddle_audit_p1/RUN_INDEX.md) |
| How does a contour reveal saddle points? | [Interactive argument principle demo](argument-principle-viz/) |
| How do the Hessian and angle studies fit in? | [Supporting studies](studies/) · [Solver notes](docs/saddle-solver.md) |

For development, run `python -m pytest` from this directory.
See [Contributing](CONTRIBUTING.md) and [source credits](docs/references/README.md).
