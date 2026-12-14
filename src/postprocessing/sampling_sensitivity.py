"""The sampling sensitivity protocol, for combine_results_iterations.py: how
far each sampling design's distribution is from the true one, the
complete ensemble's (every combination of the sources' members), as the
ensemble size grows.

The following docstring examples for values, years, and sampling, is based on
the IGCC 2025 GWI scenario runs.

WHY
---
The attribution's distribution is, strictly, that of the complete
ensemble, every combination of the sources' members (FaIR parameter sets x
ERF members x observed members x piControl segments: 28 x 1000 x 200 x 141,
A = about 7.9e8 members). A run draws N of
them (--ensemble-size, by a --sampling-design: mc, latin, or cube), so its
percentiles are estimates, each off from the true one by a random amount
that shrinks as N grows. This protocol measures that error, for each design
and size, so we can choose the design and N whose percentiles are close
enough (e.g. 95% of runs within +/-0.005 K) to publish.

It is the first of three stages, each with its own figures:
    A. the parent run: how close N members get to the runs of every member
       (this module, figures 1-4 in src/plotting/figures_sampling.py), measured
       against the `all` run;
    B. the release: how well M chosen members represent the parent (N) (the
       fidelity table, gwi.release_fidelity; figure 5), measured against
       the parent;
    C. the first L of a release: how well a user's first L members do
       (figure 5a), measured against the parent.
Each stage takes a subsample of the last: L <= M <= N <= A (see HOW THE
ERROR FALLS for the letters).

How the errors combine: at one percentile, the signed errors add exactly,
    Q_release - Q_truth = (Q_release - Q_parent) + (Q_parent - Q_truth).
The sizes reported (|error|, its 95th percentile across seeds, W1) do not
add exactly, but they are at most the sum (the triangle inequality), and
independent noise adds in quadrature (RMS^2 = RMS_1^2 + RMS_2^2). So a
release's error against the truth is at most its error against the parent
plus the parent's own error against the run using all members. The sampling in
Stage A determines the sampling scale at which the parent's error (N -> all)
is small, so B and C need only the first error (M -> N).


TWO KINDS OF PERCENTILE (keep them mentally apart)
-----------------------------------------
- A TEMPERATURE PERCENTILE, p, written Q(p): a value of the attribution's
  distribution, in K, e.g. Q(95) = the 95th percentile of Ant's warming in
  2025, about 1.5 K. Each run writes them at every QUANTILE_STEP level (the
  `percentile` axis of its GWI_timeseries-quantiles file, and of every
  array here).
- A PERCENTILE OF THE ERROR, ACROSS SEEDS: a summary of how far the runs of
  one (design, N) land from the truth, in K. E.g. abs_error_95 = the 95th
  percentile, across the seeds, of |error| at one temperature percentile:
  "of these seeds, 95% had their Q(p) within this K of the true Q(p)".
  Always 95, whatever p is.
So "abs_error_95 at percentile 5" reads: of the seeds of this design and
size, 95% had their 5th temperature percentile within this many K of the
true 5th percentile.


THE ERROR
---------
For each run (one design, one N, one seed), at each temperature percentile
p, each variable and each definition's study year (e.g. 2025):

    error(p) = Q_run(p) - Q_reference(p)                      in K

that is, the gap, at the same percentile level, between the run's value and
the true one. At p = 50 it's the run's median less the true median.

What "true" means, here and throughout: the TRUE Q(p) is the complete
ensemble's pth percentile, the value a run of every member gives. It
belongs to the complete ensemble, not to any run, so it is the same for
every design, N and seed. The REFERENCE, Q_reference, is what the code
uses for it: the `all` run when the study has one (then exactly the true
Q(p)); otherwise the mean of the runs at the largest N, a stand-in close
to it (see WHY `all`). So "the truth" below means the true Q(p), and
"the reference" the values it is computed from.

On a
Q-Q plot of the run against the reference, it's how far the curve sits
above (+) or below (-) the 1:1 line at that level.

Every run of a size study gives one array of these errors, error[design, N,
seed, variable, p] (per definition), and figures 1-4 are four views of that
one array.


WHY SEVERAL SEEDS OF EACH (design, N)
-------------------------------------
One run's error is a single random draw: e.g. at N = 1e4, one seed's Q(95) may
land 0.001 K from the truth and the next seed's 0.008 K. A single seed per
size would draw a zigzag line that depends on luck. The question is "how
big can the error of one run of this design and size be?", which is a
property of the spread of errors across seeds. So each (design, N) is run
with several seeds (RECIPE_SEED set, so each repeat gets its own), and its
errors are summarised across them:
    - bias: the mean error (0 for an unbiased design, given the truth);
    - spread: the standard deviation of the errors (the sampling noise);
    - rms: the root mean square error, sqrt(bias^2 + spread^2);
    - abs_error_95: the 95th percentile of |error| (the size the criterion
      is judged on).
abs_error_95 describes the seeds we ran; it is not a guarantee about
future runs. With 20 seeds it is set by the largest one or two |errors|
(it lies between the largest and the next largest), so it is noisy; with 3
it's in effect the largest of the three, fine for building and checking.
The RMS is much steadier (its relative error is about 1/sqrt(2 x seeds),
16% for 20), and for mc and latin, whose errors are close to normal and
unbiased, 1.96 x RMS estimates the same cutoff as abs_error_95. So the
figures show both, and the criterion is judged on 1.96 x RMS, with
abs_error_95 as the check (the two disagree for a biased design, e.g.
cube, which is itself worth seeing).


HOW THE ERROR FALLS AS N GROWS (the law figure 1 fits)
------------------------------------------------------
The symbols, each with one meaning throughout this module:
    N  the members a run draws (its --ensemble-size)
    A  the members of the complete ensemble, every combination of the
       sources' members (about 7.9e8; the `all` run's). (M is kept for a
       release's members, as in stages B and C, and L for the first of
       them a user takes, as in stage C.)
    Q(p)  the true pth percentile: the complete ensemble's (see THE
       ERROR), the value every run's pth percentile estimates
    c  a design's error at N = 1, in K (steps 1 and 4)
In order, each step building on the last:
1. Random draws (mc). The pth percentile of N members drawn at random is
   off from the true Q(p) because, by chance, a few more or fewer than
   p% of them fall below it. That share scatters like any average of
   random draws, as 1/sqrt(N), and the percentile moves with it. So 95%
   of mc runs are within
       error = c / sqrt(N),
   c being the error at N = 1: four times the members halve the error.
   c depends on the variable and the percentile (it's larger in the
   tails, where the members are spread out, so a few more or fewer below
   Q(p) move the percentile further), so it is measured (step 4).
2. Drawn with or without replacement. mc draws with replacement, so at
   N = A it still has the error of A random draws. A design that draws
   without replacement (latin) can't repeat a member, so its error
   shrinks a little faster, by the finite-population correction,
       error = c sqrt(1/N - 1/A),
   reaching zero at N = A, where the sample is the complete ensemble.
   Step 1 is this with A infinite. At the sizes studied (N <= 1e8,
   A = 7.9e8) the correction matters only at the largest.
3. Other designs. latin uses every member of each source equally often,
   which removes the part of the scatter that comes from each source on
   its own; what's left (the sources' interactions) still averages out
   as 1/sqrt(N), so latin follows step 2's law with a smaller c. cube
   reuses only N^1/4 different members of each source, so its error
   falls far slower (about N^-1/8) and follows no such law.
4. c, from the data. For mc and latin, c is fitted, not assumed: each
   size studied gives an estimate, error / sqrt(1/N - 1/A), and their
   geometric mean is the fit (a line of slope -1/2 on log-log axes; see
   root_n_scale). The dots lying along the fitted line, at every size,
   is the check that the design's error falls as the law says.
5. Comparing two designs. With both errors falling as 1/sqrt(N), one
   number compares them at every size: the ratio of their c's. mc's error
   at the same N is c_mc / c_latin times latin's (↕ in figure 1), and the
   members it needs for the same error are that ratio squared (↔).
6. The members needed. A design reaches an error t at
       N = 1 / ((t / c)^2 + 1 / A).
   Each extra decimal place reported divides t by 10, so needs about 100
   times the members.


WHEN THE ERROR IS SMALL ENOUGH (the reporting tolerance)
--------------------------------------------------------
A value reported to d decimal places is stable when 95% of runs are
within half its last digit, ½ x 10^-d K, of the truth: 1.96 x RMS <=
0.005 K for reporting to 2 decimal places. That's the numerical
tolerance of the GUM's Monte Carlo supplement (JCGM 101:2008, §7.9,
https://doi.org/10.59161/JCGM101-2008); see reporting_tolerance for its
steps and why half the digit.

WHY `all` (ideally)
-------------------
`all` (--sampling-design=all) runs every member of the complete ensemble
once, so its percentiles ARE the true ones, based on the input
ensembles. It is used
as the reference when it's present.
- With it, the errors are "real", i.e. not sampling artefacts: they include any
  bias (e.g. cube's, which uses only a few ERF members; or the small-N bias of
  the percentile estimate itself).
- Without `all`, the reference is instead taken to be the mean of the runs at
  the largest N (pooled across designs, so each design weighs by its number of
  runs there), as this is the best estimate there is based on the available
  runs. The errors are then relative: a bias common to every run can't be seen,
  and the largest N's own errors are too small (they are part of their
  reference). Every output says which reference it used.
- The spread across seeds needs no reference at all (it's the scatter of
  the runs about their own mean), so the noise is right either way.
- `all` writes quantiles only (its members would be about 25 GB a year),
  needs a big node, and is one run, not one per seed.


THE RECIPE IT NEEDS
-------------------
One output tag whose RECIPE_SAMPLING_ITERATIONS lists every design x size x
seed, with RECIPE_SEED set and QUANTILE_STEP not none, e.g. (recipes/paper/
sampling-sensitivity.sh):
    designs: mc and latin (cube with fewer seeds);
    sizes:   1e3, 3e3, 1e4, ... (half-decade steps);
    seeds:   about 20 of each (design, size);
    plus:    one `all` run.
The development version, recipes/dev-baseline/
sensitivity-igcc2025-hadcrut2025-latin-mc.sh, runs latin and mc at 3e3 to
1e5, 3 seeds each, with no `all` (about 20 minutes on 8 CPUs).


IN PLAIN WORDS, WHAT THE CODE DOES
----------------------------------
1. Find the runs: each regressed-years folder's quantile files, and each
   one's design, N and seed (from its attributes). A folder with fewer
   than two (design, N) groups (e.g. plain repeats, all the same design
   and the same size) has nothing to compare, and is skipped with a note.
   One design at several sizes, several designs at one size, or one size
   with `all`, are each studied.
2. Take each run's quantiles in each definition's study year: the end of
   the regressed years (e.g. 2025), or, for a definition whose window
   reaches beyond the years with values (CGWL, which needs the 9 years
   after), its last year with values; in either case a year that every
   run has a value for (a definition with none is left out, with a note).
   Check that the headline percentiles are there (QUANTILE_STEP 0.1 or 1
   has them; 2 or 5 doesn't), and that every value is finite, so each
   statistic uses every seed it reports.
3. The reference: the `all` run's quantiles if there is one, else the mean
   of the runs at the largest N (see WHY `all`).
4. Each run's error at every temperature percentile (see THE ERROR).
5. For each (design, N), across its seeds, at every temperature
   percentile: bias, spread, rms and abs_error_95 (see WHY SEVERAL SEEDS).

STAGE C, A USER'S FIRST L (figure 5a)
------------------------------------
A release's members are in nested order (src/method/release.py), so a
user who takes its first L members (e.g. 100 of 1000) takes a sample of
the parent that is itself spread across the stratification target's
distribution. How far is that sample's distribution from the parent's?

1. The sizes: L from FIRST_L (10) to M, FIRST_L_SIZES_PER_DECADE to
   each factor of ten (first_sizes).
2. For each L, definition (in its study year, as in stage A) and
   variable: the first L members' quantiles at the parent's levels from
   0.5 to 99.5, minus the parent's (from its quantile file, the run's N
   members, every 0.1 percent): the error at each temperature percentile.
3. Two numbers from it: W1, the mean |error| over those levels (as
   distribution_distance), and the largest |error| over the 5th to 95th
   (GAP_LEVELS), the worst a headline value is off.
4. A guide: what L members drawn at random would give, on average (see
   random_draw_scale). Where a line is below its guide, the release's
   order beats a random draw; for the target it should, by far; for the
   other variables only as far as they go with the target.

STAGE B, RELEASE FIDELITY (figure 5)
------------------------------------
Which release size M and method to ship, from a study tag whose folder
holds many parents' releases (e.g. recipes/paper/release-fidelity: 20
latin-1e6 parents, each releasing M = 100 to 10,000 members, stratified
and at random), plus direct latin runs of M members as the baseline a
release must beat.

1. Each release's W1 and largest gap over GAP_LEVELS at L = M (its whole
   self), against its own parent, from its guide (stage C), so the
   parent's own error doesn't enter it.
2. Each direct run of M members, the same two numbers against the
   study's reference (stage A: the `all` run if the folder has one, else
   the mean of the runs at the largest N, e.g. the parents, whose own
   error is far below an M-member run's), named in the table's reference
   column, which the figure quotes.
3. One table, a row for each (route, M, run, definition, variable):
   route 'stratified', 'random' (the release method) or 'direct latin'.
   Figure 5 draws each route's mean across its runs, against M.

Only for a folder with releases of two or more (method, M): a single
release (a production run) gets figure 5a, not this.

Why the parent and not the truth: stage C's error is the release's own,
the part a user can choose by taking more members; the parent's own error
against the truth is stage A's (see How the errors combine, above).

How the functions connect:
    calculate_sampling_sensitivity   the step: every regressed-years folder
                                     of every configuration, its study, and
                                     its CSV
    folder_study                     one folder's study, or None (skipped)
    read_samples                     step 1: each run's design, N and seed
    study_quantiles                  step 2: the runs' quantiles in each
                                     definition's study year
    reference_quantiles              step 3
    error_statistics                 steps 4 and 5
    compared_groups                  the (design, N) groups compared: all
                                     but the reference's own
    complete_ensemble_size           A, the `all` run's size
    fit_population                   the population a fitted design draws
                                     from
    distribution_distance            each run's W1, for the figures
    fitted_members_needed            the N a fitted design needs for an
                                     error, from its c (root_n_scale)
    members_needed                   ... and for any other design, read
                                     off the sizes studied
    design_members_needed            ... whichever the design takes (for
                                     figure 4)
    statistics_table                 the CSV's table, at the headline
                                     temperature percentiles
    configuration_folders            every regressed-years folder, with its
                                     configuration
  Stage C (figure 5a):
    calculate_release_guides         the step: every release's first-L
                                     errors
    release_guide                    one release's
    first_sizes                      the Ls measured
    random_draw_scale                the random-draw guide's c, from the
                                     parent's quantiles
  Stage B (figure 5):
    calculate_release_fidelity       the step: every folder with releases
                                     of two or more (method, M)
    release_fidelity                 one folder's table

The study of each folder is kept (returned) for the figures
(src/plotting/figures_sampling.py), which need every run's errors at every
level; the CSV gives the statistics at the headline temperature
percentiles, one table per folder:
GWI_headlines-sampling-error_<configuration>.csv, beside the folder's
averages, with columns design, N, definition, year, variable,
temperature_percentile, seeds, bias, spread, rms, abs_error_95 (in K, or
K year-1 for rates) and reference. The N a design needs for a tolerance
isn't written: it follows from these (design_members_needed), and figure
4 (b) shows it.
"""
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import gmean

import src.postprocessing.results_layout as results_layout
import src.outputs.summaries as summaries


# The design whose run is the exact answer: every member of the complete
# ensemble
REFERENCE_DESIGN = 'all'

# The percentiles the CSV gives the statistics at: the headline ones, those
# of the summary CSVs (gwi.py's SIGMAS)
HEADLINE_PERCENTILES = (5, 17, 50, 83, 95)

# The start of a quantile file's name (see OUTPUT NAMES in results_layout)
QUANTILE_FILE_START = 'GWI_timeseries-quantiles_'
# ... and of a release's members file, whose name is its parent's quantile
# file's, but for the start and its RELEASE--<release> field
MEMBERS_FILE_START = 'GWI_timeseries-members_'
RELEASE_FIELD = re.compile(r'_RELEASE--([^_]+)')

# Stage C: the smallest first L measured, and how many Ls to each factor of
# ten from it up to M (e.g. 10, 13, 18, 24, ..., 1000)
FIRST_L = 10
FIRST_L_SIZES_PER_DECADE = 8
# ... and the temperature percentiles the largest gap is taken over: the
# headline ones' span
GAP_LEVELS = (5, 95)

# The decimal places a value might be reported to, each with its own
# tolerance (see reporting_tolerance), drawn as a line on every error axis
# of the sampling figures: 0 (whole K) to 5 (0.00001 K)
REPORTED_DECIMALS = range(6)

# The designs whose error falls as 1/sqrt(N), fitted as c sqrt(1/N - 1/A)
# (see HOW THE ERROR FALLS and root_n_scale), and how each draws its
# members, which sets A: without replacement, A is the complete ensemble,
# where the error reaches zero (latin); with it, A is infinite (mc). Any
# other design (cube, whose error falls far slower) has no fit: the N it
# needs is read off the sizes studied (members_needed)
ROOT_N_DESIGNS = {'latin': 'without replacement', 'mc': 'with replacement'}

# The decimal places the headline values are reported to: 2, from the step
# they're rounded to (summaries.HEADLINE_ROUNDING, 0.01 K)
HEADLINE_DECIMALS = round(-np.log10(summaries.HEADLINE_ROUNDING))


def reporting_tolerance(decimals):
    """The error a value reported to a number of decimal places can bear
    and still be stable: half its last digit, in K.

    decimals: the decimal places reported, e.g. 2 for 1.36 K
    Returns ½ × 10^-decimals, e.g. 0.005 K for 2.

    WHERE IT COMES FROM: the numerical tolerance of the Monte Carlo
    supplement to the Guide to the Expression of Uncertainty in
    Measurement (JCGM 101:2008, https://doi.org/10.59161/JCGM101-2008,
    pp. 31-32):
    1. write the value as c x 10^l, c holding the digits reported
       (§7.9.2): 1.36 K is 136 x 10^-2, so l = -2;
    2. its tolerance is half that last digit, δ = ½ x 10^l (eq. 18):
       0.005 K;
    3. a Monte Carlo result is stable once twice its standard deviation
       is within δ (§7.9.1; §7.9.4 step k), the 2 being a 95% coverage
       for normal errors (note 6). The rule covers a coverage interval's
       endpoints too (§7.9.3), which are percentiles, as ours are.
    Here twice the standard deviation is 1.96 x RMS of the error across
    the seeds, against the exact answer: so a design and size are stable
    for the headlines' 2 decimal places once 1.96 x RMS <= 0.005 K. RMS
    includes any bias, so this is a little stricter than the supplement's
    scatter alone.

    WHY HALF THE DIGIT: a run whose error is e changes the rounded value
    only when a rounding boundary lies between the true value and the
    run's, which (the true value being anywhere within its step) happens
    with probability |e| / step. A run at half the digit changes it half
    the time; a typical run of a design whose 1.96 x RMS is at it (mean
    |error| about 0.41 x that, sqrt(2/pi) / 1.96, for unbiased, normal
    errors) about 1 time in 5. Each further place takes 100 times the
    members, for errors that shrink like 1/sqrt(N).
    """
    return 0.5 * 10.0 ** -decimals


def root_n_scale(n_members, error, population=np.inf):
    """The one number that sets a design's error at every size, for a
    design whose error falls as 1/sqrt(N): its error at N = 1 (c, below).

    n_members:
        the sizes studied, N, (sizes,)
    error:
        the design's error at each, e.g. 1.96 x RMS, in K: (sizes,), or
        (sizes, ...) for a fit at each of the rest (e.g. every temperature
        percentile, as figure 3 fits)
    population:
        A, the members of the complete ensemble, for a design that draws
        them without replacement (latin), whose error reaches zero at
        N = A; infinite (the default) for one that draws with replacement
        (mc), whose error at N = A is still that of A random draws
    Returns c, in K, (...) (a single number for errors (sizes,)): the
    fitted error is c sqrt(1/N - 1/A) at any N.

    IN PLAIN WORDS (steps 2 and 4 of HOW THE ERROR FALLS AS N GROWS, in
    the module's docstring):
    1. A design whose members are drawn at random has an error that
       shrinks like 1/sqrt(N): four times the members halve it. Drawn
       without replacement, from a complete ensemble of A, it shrinks a
       little faster, as sqrt(1/N - 1/A) (the finite-population
       correction), and is zero at N = A, the complete ensemble itself.
    2. So error / sqrt(1/N - 1/A) should be the same number, c, at every
       N. Each size gives an estimate of it; their geometric mean (the mean
       of their logs) is the best fit of a line of that slope on log-log
       axes, so no one size, nor a jump between two, sways it much.

    WORKED EXAMPLE (Ant, the single year 2025, the 50th percentile, latin):
    1.96 x RMS is 0.0032 K at N = 1000 and 0.0009 K at N = 10,000, giving
    c = 0.0032 sqrt(1000) = 0.10 K and 0.0009 sqrt(10,000) = 0.09 K (A =
    790 million barely matters at these sizes); over all its sizes, c =
    twice latin's, and it needs 2.0² = 4 times latin's members for the same
    error.

    WHY: with c for two designs, their comparison is one number at every
    size, and the members a design needs for a tolerance t follows, N = 1
    / ((t / c)² + 1 / A).

    COST: negligible.
    """
    # The sizes, and the errors: (sizes,) and (sizes, ...)
    n_members = np.asarray(n_members, dtype=float)
    error = np.asarray(error, dtype=float)
    # The finite-population factor at each size, lined up with the
    # errors' first axis: (sizes, 1, ...)
    factor = (1 / n_members - 1 / population).reshape(
        (-1,) + (1,) * (error.ndim - 1))
    # Each size's estimate of c, error / sqrt(1/N - 1/A): (sizes, ...)
    estimates = error / np.sqrt(factor)
    # Their geometric mean, across the sizes: (...)
    return gmean(estimates, axis=0)


# The temperature percentiles the whole-distribution distance (W1) averages
# over: the extreme levels (0 and 100, a run's lowest and highest member)
# are left out, being far noisier than the rest and of no use to anyone
W1_LEVELS = (0.5, 99.5)

# The two-sided 95% point of the normal distribution: 95% of a normal
# error lies within this many standard deviations of its mean
NORMAL_95 = 1.96


def read_samples(folder):
    """Step 1: the runs in one regressed-years folder, and each one's sample.

    folder:
        the folder, e.g. results/<tag>/iterations/<inputs>/
        ENSEMBLE-MEMBER--.../VARIABLES--.../REGRESSED-YEARS--1850-2025/
    Returns a DataFrame, a row for each quantile file (by name), sorted by
    design, N and seed; columns: design, n_members (N) and seed, from the
    file's attributes (which only open the file, not read its data). Empty
    if the folder has no quantile files (e.g. runs with QUANTILE_STEP
    none).
    """
    # The folder's quantile files, by name
    names = sorted(name for name in os.listdir(folder)
                   if name.startswith(QUANTILE_FILE_START))
    rows = []
    for name in names:
        # The file's sample, from its attributes
        with xr.open_dataset(os.path.join(folder, name)) as dataset:
            rows.append((name, dataset.attrs['sampling_design'],
                         int(dataset.attrs['ensemble_size']),
                         dataset.attrs['seed']))
    # The table, in the order the figures and the CSV list the runs
    return (pd.DataFrame(rows, columns=['file', 'design', 'n_members',
                                        'seed'])
            .set_index('file')
            .sort_values(['design', 'n_members', 'seed']))


def study_year(quantiles, last_regressed_year):
    """Step 2: a definition's study year, the same in every run.

    quantiles:
        the definition's quantiles in each run, a list of DataArrays (year,
        percentile, output_variable)
    last_regressed_year:
        the end of the regressed years, e.g. 2025
    Returns the end of the regressed years if every run has a value for it
    (finite at every percentile and variable), else the last year before it
    that every run has a value for (e.g. CGWL, whose window takes the 9
    years after each year); None if there is no such year (a run too short
    for the definition's window).

    Every run in one folder has the same regressed years, so they usually
    agree; taking the years they all have makes sure no run is compared at
    a year it has no value for (e.g. runs truncated at different ends).
    """
    # The years each run has a value for: finite at every level and
    # variable
    years_by_run = []
    for run_quantiles in quantiles:
        complete = np.isfinite(run_quantiles).all(['percentile',
                                                   'output_variable'])
        years_by_run.append(set(run_quantiles['year'].values[complete.values]
                                .tolist()))
    # ... those every run has, up to the end of the regressed years
    years = [year for year in set.intersection(*years_by_run)
             if year <= last_regressed_year]
    # None: no year to compare the runs at
    if not years:
        return None
    # The end of the regressed years, or the last year before it
    return int(max(years))


def study_quantiles(folder, samples, last_regressed_year):
    """Step 2: every run's quantiles in each definition's study year.

    folder:
        the regressed-years folder
    samples:
        its runs (see read_samples)
    last_regressed_year:
        the end of the regressed years, e.g. 2025
    Returns a DataArray (run, definition, output_variable, percentile) in
    float64, with coordinates:
    - run: the file names, with design, n_members and seed along them;
    - definition: those every run has (e.g. ANNUAL, SR15) with a year that
      every run has a value for, with year along it, each one's study year
      (see study_year);
    - percentile: the levels every run has (all of them if the runs share a
      QUANTILE_STEP).
    Returns None if no definition has a year that every run has a value
    for. Raises ValueError if the headline percentiles are not all there,
    or a value at the study years is missing or infinite.
    """
    # Each run's quantiles: one Dataset (one variable per definition) each
    runs = [xr.open_dataset(os.path.join(folder, name))
            for name in samples.index]
    # The definitions every run has, in the first run's order
    definitions = [name for name in runs[0].data_vars
                   if all(name in run.data_vars for run in runs)]
    # Each definition's study year, one that every run has a value for
    years = [study_year([run[name] for run in runs], last_regressed_year)
             for name in definitions]
    # ... leaving out, with a note, a definition with no such year
    for name, year in zip(definitions, years):
        if year is None:
            print(f'Sampling sensitivity: leaving out {name}, which has no '
                  f'year up to {last_regressed_year} with a value in every '
                  'run')
    kept = [(name, year) for name, year in zip(definitions, years)
            if year is not None]
    # None if no definition is left (the files closed first)
    if not kept:
        for run in runs:
            run.close()
        return None
    definitions = [name for name, _ in kept]
    years = [year for _, year in kept]

    # Each run's quantiles at the study years: (definition, percentile,
    # output_variable), the definitions stacked along a new axis
    selected = []
    for run in runs:
        selected.append(xr.concat(
            [run[name].sel(year=year, drop=True)
             for name, year in zip(definitions, years)],
            dim=pd.Index(definitions, name='definition')))
    # ... on the levels and variables every run has (inner join), (run,
    # definition, percentile, output_variable)
    quantiles = xr.concat(xr.align(*selected, join='inner'),
                          dim=pd.Index(list(samples.index), name='run'))
    # Close the files: the selection is now in memory
    quantiles = quantiles.load()
    for run in runs:
        run.close()

    # Check: the headline percentiles survived the join (a QUANTILE_STEP
    # that skips one, e.g. 5, which has no 17th, can't give the CSV)
    missing = [level for level in HEADLINE_PERCENTILES
               if level not in quantiles['percentile'].values]
    if missing:
        raise ValueError(
            f'Sampling sensitivity in {folder}: the runs do not all have the '
            f'headline percentiles {missing}; their quantile steps: '
            f'{sorted(set(run.attrs.get("quantile_step") for run in runs))}. '
            'Rerun with a QUANTILE_STEP that has them (e.g. 0.1).')
    # Check: every value is finite, so each statistic uses every seed it
    # reports (study_year chose years with values in every run, so this
    # only guards against a surprise)
    finite = np.isfinite(quantiles).all(['definition', 'percentile',
                                         'output_variable'])
    if not finite.all():
        raise ValueError(
            f'Sampling sensitivity in {folder}: missing or infinite '
            'quantiles at the study years in '
            f'{list(quantiles["run"].values[~finite.values])}')

    # The runs' samples, and the definitions' study years, as coordinates
    quantiles = quantiles.assign_coords(
        design=('run', samples['design'].to_numpy()),
        n_members=('run', samples['n_members'].to_numpy()),
        seed=('run', samples['seed'].to_numpy()),
        year=('definition', years))
    # In float64, so the errors are taken without float32's rounding, and
    # the axes in the order the statistics use: (run, definition,
    # output_variable, percentile)
    return (quantiles.astype(np.float64)
            .transpose('run', 'definition', 'output_variable', 'percentile'))


def reference_quantiles(quantiles):
    """Step 3: the reference the runs are compared with.

    quantiles:
        every run's quantiles (see study_quantiles)
    Returns (reference, label, exact):
        reference: DataArray (definition, output_variable, percentile)
        label: what it is, for the CSV and the figures, e.g. 'all (every
            member)' or 'mean of the largest N (latin-100000 × 3, ...)'
        exact: whether it is the exact answer (the `all` run)
    """
    # The `all` run, if there is one: the exact answer (every `all` run is
    # the same, so their mean is any one of them)
    is_all = quantiles['design'] == REFERENCE_DESIGN
    if is_all.any():
        return (quantiles.sel(run=is_all).mean('run'),
                f'{REFERENCE_DESIGN} (every member)', True)

    # ... otherwise the mean of the runs at the largest N, of any design
    largest = quantiles['n_members'].max().item()
    at_largest = quantiles.sel(run=quantiles['n_members'] == largest)
    # Which runs those are, e.g. 'latin-100000 × 3, mc-100000 × 3'
    designs = list(at_largest['design'].values)
    runs_said = ', '.join(f'{design}-{largest} × {designs.count(design)}'
                          for design in sorted(set(designs)))
    return (at_largest.mean('run'),
            f'mean of the largest N ({runs_said}); errors relative to it',
            False)


def error_statistics(quantiles, reference):
    """Steps 4 and 5: each run's error, and each (design, N)'s statistics
    across its seeds.

    quantiles:
        every run's quantiles (see study_quantiles), (run, definition,
        output_variable, percentile)
    reference:
        the reference (see reference_quantiles), (definition,
        output_variable, percentile)
    Returns (errors, statistics):
        errors: DataArray like quantiles, each run's quantiles less the
            reference's, in the variables' units (K, or K year-1 for
            rates)
        statistics: Dataset with a group axis, one for each (design, N),
            labelled e.g. 'latin-10000', with design, n_members and n_seeds
            along it; variables bias, spread, rms and abs_error_95 (see
            WHY SEVERAL SEEDS in the module's docstring), each (group,
            definition, output_variable, percentile)
    """
    # Step 4: each run's error, at every level: (run, definition,
    # output_variable, percentile)
    errors = quantiles - reference

    # The (design, N) groups, in the runs' order (by design, then N)
    groups = list(dict.fromkeys(
        zip(errors['design'].values, errors['n_members'].values)))
    # Step 5: each group's statistics across its runs (its seeds)
    by_group = []
    for design, n_members in groups:
        # The group's errors: (seeds, definition, output_variable,
        # percentile)
        in_group = ((errors['design'] == design)
                    & (errors['n_members'] == n_members))
        group_errors = errors.sel(run=in_group)
        # Its statistics, each (definition, output_variable, percentile)
        by_group.append(xr.Dataset({
            # The mean error: the bias (0 for an unbiased design, given an
            # exact reference)
            'bias': group_errors.mean('run'),
            # The errors' standard deviation across seeds (0 for one seed)
            'spread': group_errors.std('run'),
            # The root mean square error: bias and spread together
            'rms': np.sqrt((group_errors ** 2).mean('run')),
            # The 95th percentile, across the seeds, of the absolute errors
            # (not a temperature percentile): 95% of seeds have their
            # quantile at this level within it of the reference's
            'abs_error_95': abs(group_errors).quantile(0.95, 'run',
                                                       skipna=False)
                            .drop_vars('quantile'),
        }))
    # The groups stacked along a group axis, labelled and described
    statistics = xr.concat(
        by_group, dim=pd.Index([f'{design}-{n_members}'
                                for design, n_members in groups],
                               name='group'))
    return errors, statistics.assign_coords(
        design=('group', [design for design, _ in groups]),
        n_members=('group', [int(n) for _, n in groups]),
        n_seeds=('group', [int(((errors['design'] == design)
                                & (errors['n_members'] == n)).sum())
                           for design, n in groups]))


def compared_groups(statistics, exact):
    """The (design, N) groups compared with the reference: every group but
    the reference's own.

    statistics: each group's statistics (see error_statistics)
    exact: whether the reference is the `all` run (see
        reference_quantiles)
    Returns (compared, left_out):
        compared: the statistics of every group but the `all` run, and, if
            the reference is relative (the mean of the runs at the largest
            N), but the groups at that N, which are part of it and so look
            closer to it than they are
        left_out: that largest N if its groups were left out, else None
    """
    # Not the `all` run, the reference: a boolean along group
    is_compared = statistics['design'] != REFERENCE_DESIGN
    left_out = None
    # ... nor, with a relative reference, the groups it's made of
    if not exact:
        left_out = int(statistics['n_members'].max())
        is_compared = is_compared & (statistics['n_members'] < left_out)
    return statistics.isel(group=is_compared.values), left_out


def complete_ensemble_size(statistics, exact):
    """A, the complete ensemble's members: the size of the `all` run;
    infinite without one (the errors are then relative, and no design
    reaches zero).

    statistics: each group's statistics (see error_statistics)
    exact: whether the reference is the `all` run
    """
    if not exact:
        return np.inf
    # The `all` run's group: a boolean along group
    is_all = statistics['design'].values == REFERENCE_DESIGN
    return float(statistics['n_members'].values[is_all][0])


def fit_population(design, population):
    """The population a fitted design (ROOT_N_DESIGNS) draws from, for
    root_n_scale and fitted_members_needed: the complete ensemble, A, if it
    draws without replacement (its error reaches zero there); infinite if
    with (its error at N = A is still that of A random draws).

    design: one of ROOT_N_DESIGNS
    population: A (see complete_ensemble_size)
    """
    if ROOT_N_DESIGNS[design] == 'without replacement':
        return population
    return np.inf


def distribution_distance(errors):
    """Each run's whole-distribution distance from the reference: one
    number, in K, for how far its whole distribution is off.

    errors:
        each run's errors (see error_statistics), (run, definition,
        output_variable, percentile)
    Returns a DataArray (run, definition, output_variable): the mean of
    |error| over the temperature percentiles from 0.5 to 99.5 (W1_LEVELS).

    In plain words: at each temperature percentile p, take how far the
    run's value is from the reference's, ignoring the sign; then average
    over p. On a plot of the run's error against p, it's the area between
    the curve and zero, divided by the width. It is the Wasserstein-1
    distance between the two distributions (the area between their
    cumulative distribution functions), leaving out the extreme 0.5% at
    each end. Unlike the error at one percentile, it can't be small just
    because the run happens to cross the reference at that level.
    """
    # The levels averaged over: (run, definition, output_variable, levels)
    low, high = W1_LEVELS
    within = errors.sel(percentile=slice(low, high))
    # The mean |error| over them (the levels are evenly spaced, so the mean
    # is the area divided by the width): (run, definition, output_variable)
    return abs(within).mean('percentile')


def fitted_members_needed(scale, tolerance, population=np.inf):
    """The members a design whose error falls as 1/sqrt(N) needs for its
    error to fall to a tolerance, from its fit (see root_n_scale).

    scale: the design's c, in K, a number or an array (e.g. one at every
        temperature percentile)
    tolerance: the error to reach, in K, e.g. 0.0005 (see
        reporting_tolerance)
    population: A, as in root_n_scale: the complete ensemble's members for
        a design drawn without replacement, infinite for one drawn with
    Returns the N needed, like scale.

    In plain words: the fit says the error at N is c sqrt(1/N - 1/A); set
    that equal to the tolerance t and solve for N: N = 1 / ((t / c)² +
    1 / A). E.g. c = 0.10 K, t = 0.0005 K, A = 7.9e8: (t / c)² = 2.5e-5,
    so N = 1 / (2.5e-5 + 1.3e-9), about 40,000 (with replacement, 1 /
    2.5e-5 = 40,000 exactly: A barely matters until N nears it).

    WHY THE FIT, not the sizes either side (members_needed): it pools
    every size studied, so c is known to a few per cent rather than each
    size's error to ~16% (20 seeds), and the N to about 10% rather than
    30%; it is the line drawn in figures 1 and 4 (a); and it gives an N
    beyond the sizes studied, too (an extrapolation, to be marked so).
    """
    return 1 / ((tolerance / np.asarray(scale)) ** 2 + 1 / population)


def members_needed(n_members, error, tolerance):
    """The members a design needs for its error to fall to a tolerance,
    read off the sizes studied: where the error first falls to it, between
    the two sizes either side, on log-log axes.

    n_members:
        the sizes studied, N, smallest first, (sizes,)
    error:
        the design's error at each, e.g. 1.96 x RMS, in K, (sizes,)
    tolerance:
        the error to reach, in K, e.g. 0.005 (see reporting_tolerance)
    Returns the N needed: 0 if the smallest size already meets it, inf if
    no size does.

    In plain words:
    1. find the first size whose error is within the tolerance;
    2. if it's the smallest, the design needs no more than that: 0;
       if there is none, it needs more than the largest: inf;
    3. otherwise draw a straight line, on log-log axes, from the size
       before it to it, and read off the N where that line meets the
       tolerance.
    E.g. errors 0.008 K at N = 1,000 and 0.002 K at 10,000, tolerance
    0.005 K: the line falls by log(4) over one decade, and reaches 0.005 K
    after log(1.6) / log(4) = 0.34 of it, at N = 10^3.34, about 2,200.

    WHEN: for a design with no fit (cube); a design whose error falls as
    1/sqrt(N) uses its fit (fitted_members_needed), which is steadier.

    WHY ON LOG-LOG AXES: whatever power of N an error falls as, it is a
    straight line there, so the reading needs no law chosen. Its cost is
    the noise of the errors themselves (with 20 seeds, 1.96 x RMS is known
    to about 16%, so the N read off to about 30%).
    """
    # The sizes within the tolerance: a boolean along sizes
    met = error <= tolerance
    # None of them: more than the largest
    if not met.any():
        return np.inf
    # The first of them
    first = int(np.argmax(met))
    # The smallest: no more than it
    if first == 0:
        return 0.0
    # The straight line on log-log axes from the size before it, and where
    # it meets the tolerance, as a share of the way between the two
    log_sizes = np.log(n_members[first - 1:first + 1])
    log_errors = np.log(error[first - 1:first + 1])
    share = ((np.log(tolerance) - log_errors[0])
             / (log_errors[1] - log_errors[0]))
    return float(np.exp(log_sizes[0] + share * (log_sizes[1]
                                                 - log_sizes[0])))


def design_members_needed(n_members, error, design, tolerance, population):
    """The members a design needs for its error to fall to a tolerance:
    from its fit if its error falls as 1/sqrt(N) (ROOT_N_DESIGNS;
    fitted_members_needed), read off the sizes studied otherwise
    (members_needed). The same rule as figure 1, which draws the fits and
    joins the other designs' dots.

    n_members: the design's sizes, N, in any order, (sizes,)
    error: its error at each, e.g. 1.96 x RMS, in K: (sizes, ...), e.g.
        (sizes, percentile) for every temperature percentile
    design: the design
    tolerance: the error to reach, in K
    population: A (see complete_ensemble_size)
    Returns the N needed, (...); for a design read off, 0 where the
    smallest size meets it, inf where the largest doesn't.
    """
    # The sizes and errors, smallest N first: (sizes,) and (sizes, ...)
    order = np.argsort(n_members)
    n_members = np.asarray(n_members)[order]
    error = np.asarray(error)[order]
    # A fitted design: its c, and the N it gives
    if design in ROOT_N_DESIGNS:
        drawn_from = fit_population(design, population)
        scale = root_n_scale(n_members, error, drawn_from)
        return fitted_members_needed(scale, tolerance, drawn_from)
    # Any other: read off for each of the rest in turn: (sizes, rest),
    # then back to (...)
    columns = error.reshape(len(n_members), -1).T
    return np.array([members_needed(n_members, column, tolerance)
                     for column in columns]).reshape(error.shape[1:])


def statistics_table(statistics, years, reference_label):
    """The CSV's table: each (design, N)'s statistics at the headline
    percentiles.

    statistics:
        the statistics (see error_statistics)
    years:
        each definition's study year, DataArray along definition
    reference_label:
        what the errors are against (see reference_quantiles)
    Returns a DataFrame indexed (design, N, definition, year, variable,
    temperature_percentile); columns: seeds, bias, spread, rms,
    abs_error_95 (in the variables' units) and reference.
    """
    # The statistics at the headline percentiles, as a long table: a row
    # for each (group, definition, output_variable, percentile)
    table = (statistics.sel(percentile=list(HEADLINE_PERCENTILES))
             .to_dataframe()[['bias', 'spread', 'rms', 'abs_error_95']]
             .reset_index())
    # Each group's design, N and seeds, and each definition's study year,
    # in columns of their own
    groups = statistics['group'].to_index()
    table['design'] = table['group'].map(
        dict(zip(groups, statistics['design'].values)))
    table['N'] = table['group'].map(
        dict(zip(groups, statistics['n_members'].values)))
    table['seeds'] = table['group'].map(
        dict(zip(groups, statistics['n_seeds'].values)))
    table['year'] = table['definition'].map(
        dict(zip(years['definition'].values, years.values)))
    # What the errors are against, on every row (the CSV stands alone)
    table['reference'] = reference_label
    # The percentiles as the headline CSVs write them, e.g. 5, not 5.0
    table['percentile'] = table['percentile'].astype(int)
    # The columns, named so a temperature percentile (a level of the
    # distribution) can't be mistaken for the 95th percentile across seeds
    # (abs_error_95), and the index
    return (table.rename(columns={'output_variable': 'variable',
                                  'percentile': 'temperature_percentile'})
            .set_index(['design', 'N', 'definition', 'year', 'variable',
                        'temperature_percentile'])
            [['seeds', 'bias', 'spread', 'rms', 'abs_error_95',
              'reference']])


def folder_study(folder, configuration):
    """One regressed-years folder's study, or None if it has nothing to
    compare.

    folder:
        the regressed-years folder (see read_samples)
    configuration:
        its configuration, for the notes, e.g. '<inputs>,
        ENSEMBLE-MEMBER--ERF-all_GMT-all, VARIABLES--GHG-Nat-OHF,
        REGRESSED-YEARS--1850-2025'
    Returns a dict, or None (with a note) if the folder's runs are all the
    same design and the same size (plain repeats), or it has no quantile
    files:
    - samples: the runs (see read_samples)
    - quantiles, errors: every run's quantiles and errors (see
      study_quantiles, error_statistics)
    - reference, reference_label, exact: the reference (see
      reference_quantiles)
    - statistics: each (design, N)'s statistics (see error_statistics)
    - compared_statistics, left_out_size: the groups compared, and the
      largest N if left out (see compared_groups)
    - population: A (see complete_ensemble_size)
    - table: the CSV's table (see statistics_table)
    """
    # Step 1: the runs, and their samples
    samples = read_samples(folder)
    if samples.empty:
        print(f'Skipping sampling sensitivity for {configuration}: no '
              'quantile files (QUANTILE_STEP none)')
        return None
    # The (design, N) groups: two at least, or there is nothing to compare
    groups = sorted(set(zip(samples['design'], samples['n_members'])))
    if len(groups) < 2:
        design, n_members = groups[0]
        print(f'Skipping sampling sensitivity for {configuration}: only '
              f'one design and size, all {design}-{n_members} '
              f'({len(samples)} run(s))')
        return None

    # The end of the regressed years, from the folder's name,
    # REGRESSED-YEARS--<first>-<last>
    last_regressed_year = int(os.path.basename(os.path.normpath(folder))
                              .rsplit('-', 1)[-1])
    # Step 2: every run's quantiles in each definition's study year
    quantiles = study_quantiles(folder, samples, last_regressed_year)
    if quantiles is None:
        print(f'Skipping sampling sensitivity for {configuration}: no '
              'definition has a year with a value in every run')
        return None
    # Step 3: the reference
    reference, reference_label, exact = reference_quantiles(quantiles)
    # Steps 4 and 5: the errors, and each (design, N)'s statistics
    errors, statistics = error_statistics(quantiles, reference)
    # The groups compared, and A
    compared, left_out = compared_groups(statistics, exact)
    population = complete_ensemble_size(statistics, exact)
    # The CSV's table
    table = statistics_table(statistics, quantiles['year'], reference_label)

    print(f'Sampling sensitivity for {configuration}: {len(samples)} runs, '
          f'{len(groups)} (design, N) groups, against {reference_label}')
    return {'samples': samples, 'quantiles': quantiles, 'errors': errors,
            'reference': reference, 'reference_label': reference_label,
            'exact': exact, 'statistics': statistics,
            'compared_statistics': compared, 'left_out_size': left_out,
            'population': population, 'table': table}


def configuration_folders():
    """Every regressed-years folder under ITERATIONS_FOLDER, walked as
    calculate_iteration_averages does (inputs, ensemble selection,
    regressed variables, regressed years).

    Yields (key, configuration, folder):
        key: (inputs, ensemble, variables, years), the labels, e.g.
            ('ERF--IGCC-2025_...', 'ERF-all_GMT-all', 'GHG-Nat-OHF',
            '1850-2025')
        configuration: the same as the folders and file names give it,
            '<inputs>_ENSEMBLE-MEMBER--<ensemble>_VARIABLES--<variables>_
            REGRESSED-YEARS--<years>'
        folder: its path, ending in '/'
    """
    for inputs in results_layout.get_input_labels(
            results_layout.ITERATIONS_FOLDER):
        inputs_folder = f'{results_layout.ITERATIONS_FOLDER}/{inputs}'
        for ensemble in results_layout.get_subdirs(inputs_folder,
                                                   'ENSEMBLE-MEMBER--'):
            ensemble_folder = f'{inputs_folder}/ENSEMBLE-MEMBER--{ensemble}'
            for variables in results_layout.get_subdirs(ensemble_folder,
                                                        'VARIABLES--'):
                variables_folder = f'{ensemble_folder}/VARIABLES--{variables}'
                for years in results_layout.get_subdirs(variables_folder,
                                                        'REGRESSED-YEARS--'):
                    # The configuration, as the folders and names give it
                    configuration = (
                        f'{inputs}_ENSEMBLE-MEMBER--{ensemble}_'
                        f'VARIABLES--{variables}_REGRESSED-YEARS--{years}')
                    # ... and its folder
                    folder = f'{variables_folder}/REGRESSED-YEARS--{years}/'
                    yield ((inputs, ensemble, variables, years),
                           configuration, folder)


def calculate_sampling_sensitivity():
    """The step: the study of every regressed-years folder of every
    configuration that is a size study, and its CSV.

    Runs folder_study on each folder (configuration_folders), and writes
    each study's table to AGGREGATED_FOLDER, beside the folder's averages,
    as
    GWI_headlines-sampling-error_<configuration>.csv.

    Returns a dict mapping each studied folder's (inputs, ensemble
    selection, regressed variables, regressed years) to its study (see
    folder_study), for the figures; empty if none is a size study.
    """
    studies = {}
    for key, configuration, folder in configuration_folders():
        # Its study, if it is a size study
        study = folder_study(folder, configuration)
        if study is None:
            continue
        # Its CSV, beside the configuration's averages
        out_folder = folder.replace(results_layout.ITERATIONS_FOLDER,
                                    results_layout.AGGREGATED_FOLDER)
        os.makedirs(out_folder, exist_ok=True)
        results_layout.write_csv(
            study['table'],
            f'{out_folder}GWI_headlines-sampling-error_{configuration}.csv')
        studies[key] = study
    return studies


def first_sizes(n_release):
    """Stage C, step 1: the first Ls measured, from FIRST_L to M,
    evenly spaced on a log axis, FIRST_L_SIZES_PER_DECADE to each factor of
    ten, as whole members (int, ascending, each once, M last).

    n_release: M, the release's members
    E.g. M = 1000: 10, 13, 18, 24, 32, 42, 56, 75, 100, ..., 750, 1000.
    """
    # How many factors of ten from the smallest to M, and so how many sizes
    n_decades = np.log10(n_release / FIRST_L)
    n_sizes = int(np.ceil(n_decades * FIRST_L_SIZES_PER_DECADE)) + 1
    # Evenly spaced on a log axis, rounded to whole members: (sizes,)
    return np.unique(np.round(
        np.geomspace(FIRST_L, n_release, n_sizes)).astype(int))


def random_draw_scale(parent):
    """Stage C's guide: what L members drawn at random from the parent would
    give for W1, on average, as c / sqrt(L); returns c, in K (or K year-1).

    parent:
        the parent's quantiles at every 0.1 percent, (percentile, ...)
    Returns c, (...).

    In plain words: the pth percentile of L random members is off from
    the parent's by a random amount whose standard deviation is
        sqrt(p (1 - p) / L) / f,
    where f is the distribution's density at that percentile (the
    sample's pth percentile is off by about as much as the fraction of
    members below it is, sqrt(p (1 - p) / L), divided by how many members
    there are per kelvin there). Its mean |error| is sqrt(2 / pi) of
    that, if normal. W1 is the mean |error| over the levels from 0.5 to
    99.5, so averaging over them:
        c = sqrt(2 / pi) x mean over p of sqrt(p (1 - p)) / f(p).
    1 / f is the slope of the parent's quantiles, dQ/dp (p as a fraction),
    which its quantile file gives, so nothing is assumed about the
    distribution's shape.

    Worked example: a normal distribution of standard deviation s has
    c = 1.24 s. For Ant in 2025, s is about 0.07 K, so c is about 0.087
    K: the first 100 random members' W1 is about 0.0087 K, the first 1000's
    about 0.0027 K.

    Why: it's the line a release's order should beat. Its error falls as
    1/sqrt(L), like mc's in stage A (sampling a release's first L is
    sampling L members of the parent).
    """
    # The levels as fractions, and the slope of the quantiles there:
    # (percentile,) and (percentile, ...)
    fractions = parent['percentile'] / 100
    slope = parent.differentiate('percentile') * 100
    # Each level's standard deviation for one member, sqrt(p (1 - p)) dQ/dp,
    # over W1's levels: (percentile, ...)
    low, high = W1_LEVELS
    spread = (np.sqrt(fractions * (1 - fractions)) * slope).sel(
        percentile=slice(low, high))
    # Its mean |error| (sqrt(2 / pi) of it), averaged over them: (...)
    return np.sqrt(2 / np.pi) * spread.mean('percentile')


def release_guide(folder, members_name, last_regressed_year):
    """Stage C: how far a release's first L members are from its parent,
    for each L (first_sizes), definition (in its study year) and variable.

    folder:
        the regressed-years folder (see read_samples)
    members_name:
        the release's members file in it, named as its parent's quantile
        file, with a RELEASE--<release> field
    last_regressed_year:
        the end of the regressed years, e.g. 2025
    Returns a dict, or None if the parent has no quantile file
    (QUANTILE_STEP none) or no definition has a study year:
    - release: the release field, e.g. 'stratified-Ant2025-1000'
    - parent: the parent's design, N and seed, e.g. 'latin-6000000-seed42'
    - method, target: how its members were chosen, and the target, e.g.
      'stratified', ('Ant', 2025) (None for a random release); the target
      is an ANNUAL value
    - n_release: M
    - years: each definition's study year, along definition
    - sizes: the Ls, (sizes,)
    - distance: W1 of each first L, (size, definition, output_variable)
    - largest_gap: its largest |error| over GAP_LEVELS, the same dims
    - random_scale: the random-draw guide's c (random_draw_scale),
      (definition, output_variable)
    """
    # The release's field, and the parent's quantile file
    release = RELEASE_FIELD.search(members_name).group(1)
    quantile_name = (QUANTILE_FILE_START
                     + RELEASE_FIELD.sub('', members_name)
                     [len(MEMBERS_FILE_START):])
    if not os.path.exists(os.path.join(folder, quantile_name)):
        return None
    members = xr.open_dataset(os.path.join(folder, members_name))
    parent = xr.open_dataset(os.path.join(folder, quantile_name))
    # The sizes measured
    n_release = members.sizes['member']
    sizes = first_sizes(n_release)

    distances, gaps, scales, years = [], [], [], {}
    for definition in members.data_vars:
        # The definition's study year, as in stage A
        year = study_year([parent[definition]], last_regressed_year)
        if year is None:
            continue
        years[definition] = year
        # The parent's quantiles that year: (percentile, output_variable)
        parent_year = parent[definition].sel(year=year).astype(float)
        scales.append(random_draw_scale(parent_year))
        # ... at W1's levels: (levels, output_variable)
        low, high = W1_LEVELS
        parent_levels = parent_year.sel(percentile=slice(low, high))
        levels = parent_levels['percentile'].values
        # The release's members that year, in nested order: (member,
        # output_variable)
        release_year = (members[definition].sel(year=year).astype(float)
                        .transpose('member', 'output_variable'))
        # Each first L's quantiles at those levels: (size, levels,
        # output_variable)
        first = np.stack([np.percentile(release_year.values[:size], levels,
                                        axis=0)
                          for size in sizes])
        # ... and their errors against the parent's: (size, percentile,
        # output_variable)
        errors = xr.DataArray(first, coords=[('size', sizes),
                                             parent_levels['percentile'],
                                             parent_levels['output_variable']]
                              ) - parent_levels
        # W1, and the largest gap over GAP_LEVELS: (size, output_variable)
        distances.append(distribution_distance(errors))
        gap_low, gap_high = GAP_LEVELS
        gaps.append(abs(errors.sel(percentile=slice(gap_low, gap_high)))
                    .max('percentile'))
    if not years:
        return None

    # The target, from the file's attributes, e.g. 'Ant in 2025'
    method = members.attrs['release_method']
    target = None
    if method == 'stratified':
        variable, year = members.attrs['release_target'].split(' in ')
        target = (variable, int(year))
    definitions = xr.DataArray(list(years), dims='definition',
                               name='definition')
    return {
        'release': release,
        'parent': (f'{parent.attrs["sampling_design"]}-'
                   f'{parent.attrs["ensemble_size"]}-'
                   f'seed{parent.attrs["seed"]}'),
        'method': method, 'target': target, 'n_release': n_release,
        'years': xr.DataArray(list(years.values()), coords=[definitions]),
        'sizes': sizes,
        'distance': xr.concat(distances, definitions).transpose(
            'size', 'definition', 'output_variable'),
        'largest_gap': xr.concat(gaps, definitions).transpose(
            'size', 'definition', 'output_variable'),
        'random_scale': xr.concat(scales, definitions)}


def calculate_release_guides():
    """Stage C's step: every release's guide (release_guide), in every
    regressed-years folder (configuration_folders).

    Returns a dict mapping each folder's (inputs, ensemble selection,
    regressed variables, regressed years) to its releases' guides, a list;
    empty if no folder has a release with its parent's quantiles.
    """
    guides = {}
    for key, configuration, folder in configuration_folders():
        # The end of the regressed years, from the folder's name
        last_regressed_year = int(key[-1].rsplit('-', 1)[-1])
        # The folder's releases, by name
        names = sorted(name for name in os.listdir(folder)
                       if name.startswith(MEMBERS_FILE_START)
                       and RELEASE_FIELD.search(name))
        folder_guides = [release_guide(folder, name, last_regressed_year)
                         for name in names]
        folder_guides = [guide for guide in folder_guides
                         if guide is not None]
        if folder_guides:
            print(f'Release guidance for {configuration}: '
                  f'{len(folder_guides)} release(s)')
            guides[key] = folder_guides
    return guides


def release_fidelity(guides, study):
    """Stage B: how far each release, and each direct run of as many
    members, is from the distribution it stands for, in one folder.

    guides:
        the folder's releases' guides (see release_guide)
    study:
        the folder's stage A study (see folder_study), or None if it has
        none (then the table has no direct runs)
    Returns a DataFrame, a row for each (route, M, run, definition,
    output_variable), with columns route ('stratified', 'random' or
    'direct latin'), n_members (M), run (e.g. 'seed3000'), definition,
    year, output_variable, distance (W1) and largest_gap, in K (K year-1
    for rates), and reference: what the row is measured against, 'its own
    parent' for a release, the study's reference_label for a direct run
    (e.g. 'mean of the largest N (latin-1000000 × 40); errors relative to
    it', or the `all` run's), so a figure can say which.

    Worked example: for recipes/paper/release-fidelity, 20 parents x 5 M
    x 2 methods give 200 releases, and 20 seeds x 5 M the 100 direct
    runs: 300 runs, each with a row per definition and variable.
    """
    tables = []
    # Step 1: each release, whole (L = M), against its own parent:
    # (definition, output_variable) each
    for guide in guides:
        distance = guide['distance'].isel(size=-1, drop=True)
        largest_gap = guide['largest_gap'].isel(size=-1, drop=True)
        table = xr.Dataset({'distance': distance,
                            'largest_gap': largest_gap,
                            'year': guide['years']}).to_dataframe()
        table['route'] = guide['method']
        table['n_members'] = guide['n_release']
        table['run'] = guide['parent'].rsplit('-', 1)[-1]
        table['reference'] = 'its own parent'
        tables.append(table.reset_index())
    # Step 2: each direct latin run of a release's size, against the
    # study's reference
    release_sizes = sorted({guide['n_release'] for guide in guides})
    if study is not None:
        # The runs: latin, at a release's size
        errors = study['errors']
        is_direct = ((errors['design'] == 'latin')
                     & errors['n_members'].isin(release_sizes))
        errors = errors.sel(run=is_direct)
        # Their W1, and largest gap over GAP_LEVELS: (run, definition,
        # output_variable) each
        gap_low, gap_high = GAP_LEVELS
        direct = xr.Dataset({
            'distance': distribution_distance(errors),
            'largest_gap': abs(errors.sel(percentile=slice(gap_low,
                                                           gap_high)))
            .max('percentile')})
        table = direct.drop_vars(['design', 'seed', 'n_members'],
                                 errors='ignore').to_dataframe()
        table = table.reset_index()
        # Each row's route, size, seed and year
        table['route'] = 'direct latin'
        table['n_members'] = errors['n_members'].sel(
            run=table['run'].values).values
        table['run'] = [f'seed{seed}' for seed in errors['seed'].sel(
            run=table['run'].values).values]
        table['year'] = study['quantiles']['year'].sel(
            definition=table['definition'].values).values
        table['reference'] = study['reference_label']
        tables.append(table)
    columns = ['route', 'n_members', 'run', 'definition', 'year',
               'output_variable', 'distance', 'largest_gap', 'reference']
    return pd.concat(tables)[columns].reset_index(drop=True)


def calculate_release_fidelity(release_guides, studies):
    """Stage B's step: the table (release_fidelity) of every folder with
    releases of two or more (method, M).

    release_guides:
        every folder's releases' guides (see calculate_release_guides)
    studies:
        every folder's stage A study (see calculate_sampling_sensitivity)
    Returns a dict mapping each such folder's (inputs, ensemble
    selection, regressed variables, regressed years) to its table; empty
    if no folder has releases of two or more (method, M).
    """
    tables = {}
    for key, guides in release_guides.items():
        # Releases of only one (method, M), e.g. a production run: figure
        # 5a's alone
        kinds = {(guide['method'], guide['n_release']) for guide in guides}
        if len(kinds) < 2:
            continue
        tables[key] = release_fidelity(guides, studies.get(key))
    return tables
