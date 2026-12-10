# Contributing to Phasecraft

From this directory, install the development dependencies and run the checks.

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m compileall -q lib experiments tests
```

Put reusable code in `lib/` and study-specific scripts and notebooks in
`experiments/`. Keep caches, temporary renders, and bulk generated output out
of commits.

When a change affects a research result, record the command, parameters, seeds,
source run, and affected figure or claim. Follow the
[result curation guide](docs/result_curation.md) when updating thesis evidence.
