# Solving the 8-SAT saddle equations

The [Newton solver](../studies/symmetry_reduction/newton_saddle_q.py)
works in the variables $u_\alpha$ and uses continuation in γ. It keeps
indices with $|\alpha|\geq 2$ active. The remaining terms are constant
in the structure matrix. A previous solution supplies the initial guess
for the next step, with backtracking when a step fails.

At $q=3$ and $r=176.54$, the original fixed-point map contains the factor
$r^{2q-1}=r^5$. Direct iteration can stall or diverge. The Newton formulation
allows a small-angle sweep, though some panels still exceed the target residual.
A warm start alone gives no certificate of existence.

## Reading the heatmaps

The [block analysis](../studies/symmetry_reduction/saddle_hessian_research/direction2_block_structure.py)
computes the Hessian of the logarithmic term $F$ at the candidate saddle.
The full action also contains other terms. Check the convergence flag and
residual before comparing panels, especially at larger angles.

The [plotting workflow](covariance.md) separates the small-γ calculation at
$q=3$ from a wider sweep at $q=1$. The wider sweep tests the covariance
structure and cannot establish convergence of the $q=3$ solver at those angles.
