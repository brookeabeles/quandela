# Result Curation

The [selected plots](../results/best/) include historical comparisons.
Use the [evidence guide](thesis_claim_ledger.md) for the front-page data and fits.

## Promotion Rule

Promote a file into `results/best/` only when it has:

1. A source run folder.
2. A generating script or notebook.
3. A short interpretation.
4. A known thesis claim or open question it supports.

## Keeping Curated Train Plots Fresh

From the `phasecraft/` directory, the managed LR-scaling train plots in `results/best/` should be regenerated
from their source JSONs whenever the original run or shared classical baseline
changes:

```bash
python experiments/lr_scaling/sync_best.py
```

To check without rewriting files:

```bash
python experiments/lr_scaling/sync_best.py --check
```

The script currently manages:

- `train12-tr100-te200-n12-18-seed0.png`
- `train12-tr100-te200-n12-18-seed42.png`
- `train16-tr100-te200-n12-18.png`
- `train16-tr100-te200-n14-18.png`

For the first three files, the WalkSAT / WalkSATlm lines are the same because
the eval window is `n=12-18`. The `train16...n14-18` plot intentionally refits
both LR and classical slopes on `n=14-18`, so its lines differ.

## Source runs

The [plot synchronization script](../experiments/lr_scaling/sync_best.py)
maps the first two figures to [seed 0](../results/bm24_runs/multi_seed_ctyp_cann/06-24/run1/)
and [seed 42](../results/bm24_runs/multi_seed_ctyp_cann/06-24/run2/).
The other two use the [16-variable training run](../results/bm24_runs/06-09/run4/).
All four use the [shared classical baseline](../results/bm24_runs/06-10/run1/scaling-tn14.json).
The script only manages these four plots. Check other files against their
source runs before using them as evidence.
