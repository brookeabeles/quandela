# Contributing

For Python development, use a virtual environment at the repository root.

```bash
python -m pip install -e "./phasecraft[dev]"
python -m pytest
python -m examples.scaling --plot scaling.png
```

Tests cover both the package and the root regression fixtures. The example
checks the published fits against saved data. To check the browser demo, see
[its setup instructions](argument-principle-viz/README.md).

Keep reusable routines in [phasecraft/lib](phasecraft/lib/), individual
pipelines in [experiments](phasecraft/experiments/), and standalone numerical
studies in [studies](studies/). Use relative paths in shared examples.

For a change to a research result, include the command, parameters, seeds,
input data, and affected figure or conclusion. Report failed convergence and
any excluded cases. See the [curation guide](phasecraft/docs/result_curation.md)
before adding generated files.
