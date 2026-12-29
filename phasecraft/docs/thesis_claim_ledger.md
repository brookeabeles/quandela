# Evidence and limitations

## Finite-size scaling

The [figure](../../docs/figures/scaling.png) summarizes 40,500 probabilities
from nine circuit depths and nine problem sizes. Each depth and size contributes
500 evaluations. The angles were trained to maximize mean success at $n=12$.

For each depth, let $P_i$ be the success probability of instance $i$. One
independent shot succeeds with probability $P_i$, so the expected number of
shots until the first success on that instance is $1/P_i$.

| Quantity | Fit over $n=12,\ldots,20$ | Depth 2 | Depth 20 | Depth 50 |
| --- | --- | ---: | ---: | ---: |
| Mean success exponent | Negative slope of $\log_2(\mathrm{mean}_i\,P_i)$ | 0.672 | 0.378 | 0.288 |
| Median shots exponent | Slope of $\log_2(\mathrm{median}_i\,(1/P_i))$ | 0.665 | 0.428 | 0.361 |

Both fits use ordinary least squares with an intercept. At depth 50 the
exponents differ by 0.073. Taking a reciprocal after averaging gives a
different statistic from taking the median of the individual reciprocals.

The error bars measure sensitivity to sampling. Each of 100 repeats draws
250 instances per size without replacement, then refits the slope. The bars
show the sample standard deviation of those fits. They exclude training
variation, the choice of size window, and extrapolation to larger systems.

[Per-instance CSV](../results/bm24_runs/bm24_gap_audit/N500_all_depths_p2-5-8-10-15-20-30-40-50_n12-20_mean_p_train12_from_run1_fastdiag.csv) ·
[Reference fits and seed](../results/bm24_runs/analysis/bm24_style_bootstrap/bm24_style_exponents_train12_mean_p_n12-20_all_depths_raw_N500_from_run1_fastdiag.json) ·
[Analysis code](../experiments/lr_scaling/bm24_style_bootstrap_exponents.py) ·
[Reproduction instructions](../../README.md#reproduce-the-figure)

## Depth-one saddle continuation

The [extended sweep](../results/bm24_saddle_audit_p1/run_seed_branch_g-2pi/seed_branch_continuation.csv)
records 630 points from $\gamma=-0.001$ to $-2\pi$. Every row reports
`certified=True` and `failed=False`. The [run metadata](../results/bm24_saddle_audit_p1/run_seed_branch_g-2pi/seed_branch_continuation.json)
specify $k=8$, $r=176.54$ and $\beta\approx0.5434$.

These flags describe local checks at sampled points. They leave open what
happens between points and which saddles contribute to the original integral.
The [continuation code](../experiments/bm24_saddle_audit_p1/continue_seed_branch_certified.py)
and [contour diagnostics](../results/bm24_saddle_audit_p1/physically_possible_refined/diagnostics.md)
address separate parts of that question.
