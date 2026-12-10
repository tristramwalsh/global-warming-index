"""The sampling sensitivity protocol, for combine_results_iterations.py: how
far each sampling design's distribution is from the true one, the
distribution of every member of the grid, as the ensemble size grows.


WHY
---
The attribution's distribution is, strictly, that of every member of the
grid (FaIR parameter sets x ERF members x observed members x piControl
segments: 28 x 1000 x 200 x 141, about 7.9e8 members). A run draws N of
them (--ensemble-size, by a --sampling-design: mc, latin or cube), so its
percentiles are estimates, each off from the true one by a random amount
that shrinks as N grows. This protocol measures that error, for each design
and size, so we can choose the design and N whose percentiles are close
enough (e.g. 95% of runs within +/-0.005 K) to publish.

It is the first of three stages, each with its own figures:
    A. the parent run: how close N members get to every member (this
       module, figures 1-4 in src/plotting/figures_sampling.py), measured
       against the `all` run;
    B. the release: how well M chosen members represent the parent (the
       fidelity table, gwi.release_fidelity; figure 5), measured against
       the parent;
    C. the first k of a release: how well a user's first k members do
       (figure 5a), measured against the parent.
How the errors combine: at one percentile, the signed errors add exactly,
    Q_release - Q_truth = (Q_release - Q_parent) + (Q_parent - Q_truth).
The sizes reported (|error|, its 95th percentile across seeds, W1) do not
add exactly, but they are at most the sum (the triangle inequality), and
independent noise adds in quadrature (RMS^2 = RMS_1^2 + RMS_2^2). So a
release's error against the truth is at most its error against the parent
plus the parent's own. Stage A makes the parent's small, so B and C need
only the first.


TWO KINDS OF PERCENTILE (keep them apart)
-----------------------------------------
- A TEMPERATURE PERCENTILE, p, written Q(p): a value of the attribution's
  distribution, in K, e.g. Q(95) = the 95th percentile of Ant's warming in
  2025, about 1.5 K. Each run writes them at every QUANTILE_STEP level (the
  `percentile` axis of its GWI_timeseries-quantiles file, and of every
  array here).
- A PERCENTILE OF THE ERROR, ACROSS SEEDS: a summary of how far the runs of
  one (design, N) land from the truth, in K. E.g. abs_error_95 = the 95th
  percentile, across the seeds, of |error| at one temperature percentile:
  "of these seeds, 95% had their Q(p) within this of the true Q(p)".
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
the true one. At p = 50 it's the run's median less the true median. On a
Q-Q plot of the run against the reference, it's how far the curve sits
above (+) or below (-) the 1:1 line at that level.

Every run of a size study gives one array of these errors, error[design, N,
seed, variable, p] (per definition), and figures 1-4 are four views of that
one array.


WHY SEVERAL SEEDS OF EACH (design, N)
-------------------------------------
One run's error is a single random draw: at N = 1e4, one seed's Q(95) may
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


WHY `all` (ideally)
-------------------
`all` (--sampling-design=all) runs every member of the grid once, so its
percentiles ARE the true ones, and it is the reference when it's present.
- With it, the errors are real: they include any bias (e.g. cube's, which
  reuses a few ERF members; or the small-N bias of the percentile estimate
  itself), and the paper can say the errors are against the full grid.
- Without it, the reference is the mean of the runs at the largest N
  (pooled across designs, so each design weighs by its number of runs
  there), the best estimate there is. The errors are then
  relative: a bias common to every run can't be seen, and the largest N's
  own errors are too small (they are part of their reference). Every
  output says which reference it used.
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
    distribution_distance            each run's W1, for the figures
    statistics_table                 the CSV's table, at the headline
                                     temperature percentiles

The study of each folder is kept (returned) for the figures
(src/plotting/figures_sampling.py), which need every run's errors at every
level; the CSV gives the statistics at the headline temperature
percentiles, one table per folder:
GWI_headlines-sampling-error_<configuration>.csv, beside the folder's
averages, with columns design, N, definition, year, variable,
temperature_percentile, seeds, bias, spread, rms, abs_error_95 (in K, or
K year-1 for rates) and reference.
"""
import os
import types

import numpy as np
import pandas as pd
import xarray as xr

import src.postprocessing.results_layout as results_layout
import src.outputs.summaries as summaries


# The design whose run is the exact answer: every member of the grid
REFERENCE_DESIGN = 'all'

# The percentiles the CSV gives the statistics at: the headline ones, those
# of the summary CSVs (gwi.py's SIGMAS)
HEADLINE_PERCENTILES = (5, 17, 50, 83, 95)

# The start of a quantile file's name (see OUTPUT NAMES in results_layout)
QUANTILE_FILE_START = 'GWI_timeseries-quantiles_'

# The tolerances a design and size are judged on, in K, derived from the
# step the headline values are reported to (summaries.HEADLINE_ROUNDING,
# 0.01 K), because what matters is whether sampling can change a published,
# rounded value.
#
# Why a fraction of the rounding step: if a run's error is e, the rounded
# value changes only when a rounding boundary lies between the true value
# and the run's, which (the true value being anywhere within its step)
# happens with probability |e| / HEADLINE_ROUNDING. So:
#   - a run whose error is at the tolerance changes the rounded headline
#     with probability TOLERANCE / HEADLINE_ROUNDING;
#   - a typical run does so less often: for unbiased, near-normal errors
#     whose 95th percentile across seeds is at the tolerance, the mean
#     |error| is about 0.41 x the tolerance (sqrt(2/pi) / 1.96), so the
#     chance is about 0.41 x TOLERANCE / HEADLINE_ROUNDING.
# TOLERANCE, half the step (0.005 K), the criterion: a run at the tolerance
# changes the rounded value half the time, a typical run about 1 time in 5.
TOLERANCE = summaries.HEADLINE_ROUNDING / 2
# TOLERANCE_STRICT, a fifth of the step (0.002 K), a stricter guide drawn
# beside it: a run at it changes the rounded value 1 time in 5, a typical
# run about 1 time in 12. Meeting it takes about (5/2)^2 = 6 times the
# members of TOLERANCE, for errors that shrink like 1/sqrt(N).
TOLERANCE_STRICT = summaries.HEADLINE_ROUNDING / 5

# The temperature percentiles the whole-distribution distance (W1) averages
# over: the extreme levels (0 and 100, a run's lowest and highest member)
# are left out, being far noisier than the rest and of no use to anyone
W1_LEVELS = (0.5, 99.5)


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
            WHY SEVERAL SEEDS in the module's docstring), each (group, definition, output_variable,
            percentile)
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
    Returns a SimpleNamespace, or None (with a note) if the folder's runs
    are all the same design and the same size (plain repeats), or it has no
    quantile files:
    - samples: the runs (see read_samples)
    - quantiles, errors: every run's quantiles and errors (see
      study_quantiles, error_statistics)
    - reference, reference_label, exact: the reference (see
      reference_quantiles)
    - statistics: each (design, N)'s statistics (see error_statistics)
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
    # The CSV's table
    table = statistics_table(statistics, quantiles['year'], reference_label)

    print(f'Sampling sensitivity for {configuration}: {len(samples)} runs, '
          f'{len(groups)} (design, N) groups, against {reference_label}')
    return types.SimpleNamespace(
        samples=samples, quantiles=quantiles, errors=errors,
        reference=reference, reference_label=reference_label, exact=exact,
        statistics=statistics, table=table)


def calculate_sampling_sensitivity():
    """The step: the study of every regressed-years folder of every
    configuration that is a size study, and its CSV.

    Walks ITERATIONS_FOLDER as calculate_iteration_averages does (inputs,
    ensemble selection, regressed variables, regressed years), runs
    folder_study on each folder, and writes each study's table to
    AGGREGATED_FOLDER, beside the folder's averages, as
    GWI_headlines-sampling-error_<configuration>.csv.

    Returns a dict mapping each studied folder's (inputs, ensemble
    selection, regressed variables, regressed years) to its study (see
    folder_study), for the figures; empty if none is a size study.
    """
    studies = {}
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
                    # Its study, if it is a size study
                    folder = f'{variables_folder}/REGRESSED-YEARS--{years}/'
                    study = folder_study(folder, configuration)
                    if study is None:
                        continue
                    # Its CSV, beside the configuration's averages
                    out_folder = folder.replace(
                        results_layout.ITERATIONS_FOLDER,
                        results_layout.AGGREGATED_FOLDER)
                    os.makedirs(out_folder, exist_ok=True)
                    results_layout.write_csv(
                        study.table,
                        f'{out_folder}GWI_headlines-sampling-error_'
                        f'{configuration}.csv')
                    studies[(inputs, ensemble, variables, years)] = study
    return studies
