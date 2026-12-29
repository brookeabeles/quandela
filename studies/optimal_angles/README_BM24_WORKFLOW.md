# Angle optimization

[run_qaoa_angles.py](run_qaoa_angles.py) exposes the toy model, depth-one
k-SAT and higher-depth calculations in [qaoa_angles_core.py](qaoa_angles_core.py).
From `studies/`, inspect the modes and validate a toy point.

```bash
python optimal_angles/run_qaoa_angles.py --help
python optimal_angles/run_qaoa_angles.py --mode toy-validate \
  --beta -1.57079632679 --gamma 3.14159265359 \
  --out ../tmp/toy.json --history ../tmp/angle-history.jsonl
```

For optimization, use `--mode p1-opt --k 8 --r 176.54 --n-eval 30` or
`--mode general-opt --k 8 --p 2 --r 176.54`. Set both output paths to
keep new runs separate from the historical JSONL log.

These scripts use a signed log-success rate. The
[scaling example](../../examples/scaling.py) reports the negative of a
fitted base-two slope instead. The [prototype notebook](bm24_exponent_prototype.ipynb)
is retained for development history and may not run end to end.
