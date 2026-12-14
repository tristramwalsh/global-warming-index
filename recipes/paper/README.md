# The paper's recipes

One set per study in `PAPER_NARRATIVE.md`, each written when its phase
lands. Run each recipe with `bash run-gwi.sh <recipe> slurm`, then the
combine script on its output tag.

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
