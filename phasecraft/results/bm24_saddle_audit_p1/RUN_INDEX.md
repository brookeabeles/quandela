# Depth-one saddle audit

The [continuation code](../../experiments/bm24_saddle_audit_p1/continue_seed_branch_certified.py)
follows the seed saddle as γ decreases. These are the two complete sweeps
available in this checkout.

| Sweep | Sampled γ range | Recorded local certifications | Data |
| --- | --- | ---: | --- |
| [Small angles](run_seed_branch_small_gamma/) | −0.001 to −0.75 | 76 of 76 | [CSV](run_seed_branch_small_gamma/seed_branch_continuation.csv) |
| [Extended](run_seed_branch_g-2pi/) | −0.001 to −2π | 630 of 630 | [CSV](run_seed_branch_g-2pi/seed_branch_continuation.csv) |

The flags apply at the sampled values. See the [interpretation](../../docs/thesis_claim_ledger.md)
and [contour diagnostics](physically_possible_refined/diagnostics.md) for the
limits of these checks. [Partial runs](_archive_partial/) contain incomplete outputs.

## Historical run log

The following identifiers document earlier experiments. The full timestamped
directories are absent from this checkout. Use the linked sweeps above for inspection.

### Small-γ certification sweep (lean outputs, no plots)

- `run_05-27_15-06-27Z_g+0.001` — γ = +1e-3, `num_certified=3`
- `run_05-27_15-06-33Z_g-0.001` — γ = -1e-3, `num_certified=1`
- `run_05-27_15-06-38Z_g+0.01` — γ = +1e-2, `num_certified=7`
- `run_05-27_15-06-47Z_g-0.01` — γ = -1e-2, `num_certified=5`
- `run_05-27_15-06-54Z_g+0.05` — γ = +5e-2, `num_certified=14`
- `run_05-27_15-07-05Z_g-0.05` — γ = -5e-2, `num_certified=17`

Each keeps: `summary.json`, `finite_n_exponents.json`, `saddle_table.json`, `object_comparison_table.json`.

### Older full runs

- `run_05-27_13-13-28Z`
  - Most complete and up-to-date output schema
  - Includes:
    - `summary.json`
    - `saddle_table.json` / `.csv`
    - `object_comparison_table.json` / `.csv`
    - `finite_n_exponents.json`
    - `gamma_scan.json`
    - `sanity_checks.json`
    - plots (`exponent_vs_saddles.png`, `gamma_stokes_scan.png`)

### Relevant Past Runs

- `run_05-27_11-10-19Z`
  - First run clearly showing BM24 iterate matching Conv1 finite-n exponent while not necessarily satisfying `G(z)=0`.
  - Good baseline for comparison with newer labeling.

- `run_05-27_13-06-13Z`
  - Transitional run with explicit Conv1/Conv2 split and q=1 sanity metadata in `summary.json`.
  - Uses a slightly different finite-n file naming style (`finite_n_exponents_conv1.json`, `finite_n_exponents_conv2.json`).

  - (Archived as partial) `run_05-27_13-12-29Z` contains only sanity preflight output.
