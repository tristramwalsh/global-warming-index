# The paper's recipes

One set per study in `PAPER_NARRATIVE.md`, each written when its phase
lands. Run each recipe with `bash run-gwi.sh <recipe> slurm`, then the
combine script on its output tag.

## sampling-sensitivity (figures 0-4: the default design and N)

Six recipes, one output tag (`sampling-study`), split by the resources each
size needs. CPU counts are multiples of 6 (one year of each of the six
output variables per thread; see summaries.years_per_block). Submit the
largest first, so the long jobs get whole nodes before small ones spread
over them:

| Recipe | Runs | CPUs | Memory | Time limit |
|---|---|---|---|---|
| 1-all | 1 (`all`) | 30 (5 years per block) | 240 GB | 36 h, on Medium |
| 2-1e8 | latin, mc × 5 seeds | 78 | 234 GB | 4 h |
| 3-3e7 | latin, mc × 5 | 48 | 96 GB | 1.5 h |
| 4-1e7 | latin, mc × 20; cube × 5 | 48 | 96 GB | 1 h |
| 5-1e6-3e6 | latin, mc × 20; cube × 5 | 24 | 48 GB | 45 min |
| 6-1e3-3e5 | latin, mc × 20; cube × 5 | 6 | 12 GB | 30 min |

    SBATCH_PARTITION=Medium bash run-gwi.sh recipes/paper/sampling-sensitivity/1-all.sh slurm
    for r in 2-1e8 3-3e7 4-1e7 5-1e6-3e6 6-1e3-3e5; do
        bash run-gwi.sh recipes/paper/sampling-sensitivity/$r.sh slurm
    done

Then: python combine_results_iterations.py --output-tag=sampling-study

Every run is measured against `all`, the exact answer.

## release-fidelity (figure 5: the release's default M and method)

Three recipes, one output tag (`release-fidelity`), each with its own seeds:

| Recipe | Runs | Release | CPUs | Memory | Time limit |
|---|---|---|---|---|---|
| 1-stratified | latin-1e6 × 20 seeds | M = 100, 300, 1000, 3000, 10,000, stratified on Ant in 2025 | 24 | 48 GB | 45 min |
| 2-random | latin-1e6 × 20 seeds | the same M, drawn at random | 24 | 48 GB | 45 min |
| 3-direct-latin | latin at each M × 20 seeds | none (the baseline a release must beat) | 6 | 12 GB | 30 min |

    for r in 1-stratified 2-random 3-direct-latin; do
        bash run-gwi.sh recipes/paper/release-fidelity/$r.sh slurm
    done

Then: python combine_results_iterations.py --output-tag=release-fidelity

Each release is measured against its own parent (its fidelity table), so
the parent's own error doesn't enter it. The direct runs are measured
against the mean of the 40 parents.
