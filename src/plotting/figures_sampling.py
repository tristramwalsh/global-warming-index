"""The sampling-sensitivity figures drawn by combine_results_iterations.py:
how far a run's distribution is from the true one, by sampling design and
ensemble size (stage A), and how well a release represents its parent
(stages B and C). See src/postprocessing/sampling_sensitivity.py for the
protocol, the error, and why several seeds and an `all` run are needed.

TWO KINDS OF PERCENTILE, named in full on every figure:
- a TEMPERATURE PERCENTILE, p: a level of the warming distribution, in K
  (e.g. the 95th percentile of Ant's warming in 2025, about 1.5 K);
- the 95TH PERCENTILE ACROSS SEEDS of |error|: a summary of how far the
  seeds of one (design, N) land from the truth, in K; always 95, whatever p
  is.

THE FIGURES, AND WHAT EACH NEEDS

| Figure | Seeds per cell | `all` | Release | Decides or shows |
|---|---|---|---|---|
| 0 | (any study) | best | no | how to read the rest |
| 1 | ~20 | yes (or relative) | no | rate of convergence per design |
| 2 | several | yes (bias) | no | bias against noise; tails settle last |
| 3 | ~20 | yes (or relative) | no | where in the distribution the error lives |
| 4 | ~20 | yes | no | design and N (Stage 1) |
| 5a | 1 run | no | one M | how many of a release to take |
| 5 | ~20 parents | no | M list x method | release M and method (Stage 2) |
| (h) | many, small n | yes | yes | the end-to-end answer |

Figures 0-4 are views of one array, each run's error at every temperature
percentile, from one recipe (designs x sizes x ~20 seeds, plus one `all`
run). Figures 5a and 5 are about the release, measured against its parent.
Each figure is drawn per configuration (inputs, ensemble selection,
regressed variables, regressed years), into
plots/<tag>/sampling/<inputs>/ENSEMBLE-MEMBER--.../VARIABLES--.../
REGRESSED-YEARS--.../, named Sampling-<Figure>_<configuration>.png.

THE VISUAL LANGUAGE, the same in every sampling figure, so each kind of
thing is recognisable at a glance (the colours are constants below, and a
key under each figure's panels repeats them):
- the reference (the truth, or the best estimate): dark ink, solid, and
  nothing else that is data in dark ink;
- the run picked out: its variable's colour (plot_style.VAR_COLOURS);
- every other seed: pale grey (the picked-out run is drawn bolder);
- an area under a seed's curve (what W1 measures): the curve's colour,
  translucent, edged by the curve's line;
- a statistic across the seeds (bias, spread, a 95th percentile across
  seeds, 1.96 x RMS): one muted blue, as thin bars, capped brackets or
  lines;
- the prescribed tolerances (chosen beforehand, not measured; see
  sampling_sensitivity.TOLERANCE): two nested grey bands drawn alike, very
  light out to the tolerance, a shade darker out to the stricter guide
  (draw_tolerances);
- guides that are neither (a zoom's frame, marked percentiles): thin grey;
- notes in dark ink, regular weight; no panel has a legend of its own.

How the functions connect:
    draw_sampling_figures    the step: every studied configuration's figures
    figure_reading_guide     figure 0: lays out the panels, links them, adds
                             the header and key, and saves it
      guide_data, GuideData    what figure 0 draws, taken from a study
      guide_group              the (design, N) it shows
      draw_quantile_panel      (a)
      draw_error_panel         (b)
      draw_slice_panel         (c)
      draw_distance_panel      (d)
    Shared by every sampling figure, so they look and read alike:
      seed_styles              how each seed is drawn (picked out, or grey)
      draw_seed_dot            one seed's error at one percentile, as a dot
      draw_tolerances          the tolerances, as two nested bands
      draw_truth_line          zero error, the truth
      draw_marked_percentiles  the 5th, 50th and 95th, as dotted guides
      link_points              a dotted line joining one thing across panels
      add_header               the title and its plain-words summary
      add_visual_key           the key to the visual language, under the
                               panels
      save_sampling_figure     the configuration's folder and file name
"""
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch

import src.plotting.graphing as gr
import src.plotting.plot_style as plot_style
import src.postprocessing.results_layout as results_layout
import src.postprocessing.sampling_sensitivity as sampling_sensitivity


# The folder under PLOT_FOLDER the sampling figures go in
SAMPLING_PLOT_FOLDER = 'sampling'

# What figure 0 shows: the headline definition and variable (the single
# year's value of the anthropogenic warming), if the study has them
GUIDE_DEFINITION = 'ANNUAL'
GUIDE_VARIABLE = 'Ant'
# ... and the temperature percentile its panels (a) and (c) pick out: the
# upper end of the very likely range, where the error is larger than at
# the median, so the gap is easy to see
GUIDE_PERCENTILE = 95
# ... and the half-width of the zoom on it in (a), in percentile levels:
# narrow enough that the gap between the curves (a few thousandths of a K)
# shows against the rise of the distribution across the window
ZOOM_HALF_WIDTH = 0.3
# The headline temperature percentiles marked in (b): the median and the
# ends of the very likely range
MARKED_PERCENTILES = (5, 50, 95)

# The design figure 0 prefers to show (the one the study is likely to
# choose), if the study has it
GUIDE_DESIGN = 'latin'

# THE VISUAL LANGUAGE, the same in every sampling figure (see the module's
# docstring), so each kind of thing is recognisable at a glance:
# - the reference (the truth, or the best estimate): dark ink, solid; used
#   for nothing else that is data
TRUTH_COLOUR = '#26233a'
#   ... one width wherever it's drawn: its curve, and zero error
TRUTH_WIDTH = 1.5
# - the run picked out: its variable's colour (plot_style.VAR_COLOURS),
#   drawn bolder than the other seeds (see seed_styles)
# - every other seed: pale grey, thin lines or small dots
OTHER_SEEDS_COLOUR = '#a8a4b4'
# - an area under a seed's curve (the area W1 measures): the curve's own
#   colour, this translucent, with the curve along its edge
AREA_ALPHA = 0.2
# - a statistic across the seeds (bias, spread, a 95th percentile across
#   seeds, 1.96 x RMS): one muted blue, as thin bars, capped brackets or
#   lines; checked against the variables' colours for colour-blind
#   separation (dataviz validate_palette.js: CVD ΔE 10.7 against Ant's)
STATISTIC_COLOUR = '#5a7fbf'
#   ... one line width for every statistic, and one cap size (half the
#   cap's width, in points) for every bracket and whisker; the caps drawn
#   as thick as the lines (matplotlib otherwise takes their thickness from
#   the marker's edge, so it would differ from bracket to bracket)
STATISTIC_WIDTH = 1.8
STATISTIC_CAP = 7
# - the prescribed tolerances (sampling_sensitivity.TOLERANCE and
#   TOLERANCE_STRICT), chosen beforehand, not measured: two nested grey
#   bands drawn the same way, so they read as the same kind of thing, the
#   tolerance very light and the stricter guide inside it a shade darker
TOLERANCE_BAND_COLOUR = '#f4f3f6'
STRICT_BAND_COLOUR = '#e4e2e9'
# - guides that are neither data nor statistics (the zoom's frame, the
#   marked percentiles): a thin mid-grey
GUIDE_COLOUR = '#908caa'
# - the explanatory text: dark ink, a regular weight (the figure style's
#   light weight is too faint for small notes)
NOTE = {'color': TRUTH_COLOUR, 'fontweight': 'normal', 'fontsize': 'small'}


def seed_styles(run_colour, n_seeds):
    """How each seed of a group is drawn, in the runs' order: the
    picked-out run (the first) in its variable's colour, bolder and on top;
    every other seed in pale grey.

    run_colour: the picked-out run's colour
    n_seeds: how many seeds the group has
    Returns a list, one dict per seed, of
        'colour': its colour
        'line': its line width, for curves and outlines
        'dot': its dot size, for scatter (points squared)
    """
    # The picked-out run, then the others
    picked = {'colour': run_colour, 'line': 1.8, 'dot': 70}
    other = {'colour': OTHER_SEEDS_COLOUR, 'line': 0.8, 'dot': 40}
    return [picked] + [other] * (n_seeds - 1)


def draw_seed_dot(ax, x, y, style):
    """Draw one seed's error at one temperature percentile as a dot, the
    same way in every panel: in its colour and size (see seed_styles), with
    a thin white edge so overlapping dots stay distinct.

    ax: the axes
    x, y: the dot's place, in data coordinates
    style: the seed's dict from seed_styles
    """
    ax.scatter(x, y, color=style['colour'], s=style['dot'],
               edgecolors='white', linewidths=1, zorder=5)


def draw_tolerances(ax, from_zero=False):
    """Draw the prescribed tolerances on an axes whose y-axis is an error,
    the same way everywhere: two nested grey bands, a very light one out to
    TOLERANCE and a darker one inside it out to TOLERANCE_STRICT. The axis
    is marked only at zero and the tolerances, with no gridlines, so every
    error axis in every figure reads alike and the only horizontal lines
    are the bands' edges and what is drawn on them.

    ax: the axes
    from_zero: True for sizes that can't be negative (|error|, W1): the
        bands run from 0 up; False for signed errors: they run from -t to +t
    """
    # The two tolerances, the wider first, in K
    sizes = (sampling_sensitivity.TOLERANCE,
             sampling_sensitivity.TOLERANCE_STRICT)
    # Each band, the wider first so the narrower sits on top, both behind
    # everything
    for size, colour in zip(sizes, (TOLERANCE_BAND_COLOUR,
                                    STRICT_BAND_COLOUR)):
        ax.axhspan(0 if from_zero else -size, size, color=colour, lw=0,
                   zorder=0)
    # The axis's marks: zero and the tolerances (both signs, if signed)
    marks = [0, *sizes] if from_zero else [0, *sizes, *(-s for s in sizes)]
    ax.set_yticks(sorted(marks))
    # No gridlines
    ax.grid(False)


def draw_truth_line(ax):
    """Draw zero error (the truth) across an axes whose y-axis is a signed
    error: a thin line in the reference's ink.
    """
    ax.axhline(0, color=TRUTH_COLOUR, lw=TRUTH_WIDTH, zorder=2)


def link_points(fig, start, end, colour):
    """Join one thing drawn in two panels with a dotted line in its colour,
    across the figure (e.g. the picked-out run's error at p = 95 in (a),
    (b) and (c)).

    fig: the figure
    start, end: each (axes, (x, y)), a point in that axes' data coordinates
    colour: the line's colour (the thing's own)
    """
    # The two ends' axes, and their points
    (start_axes, start_point), (end_axes, end_point) = start, end
    # The dotted line, over the panels
    fig.add_artist(ConnectionPatch(
        xyA=start_point, coordsA=start_axes.transData, xyB=end_point,
        coordsB=end_axes.transData, color=colour, lw=1, ls=':', zorder=6))


def add_header(fig, left, title, summary):
    """A sampling figure's title, and its plain-words summary under it.

    fig: the figure
    left: the left edge of both, in figure coordinates (the panels' edge)
    title: one line, e.g. 'How to read the sampling figures'
    summary: a few lines of plain words, with explicit line breaks
    """
    # The title
    fig.text(left, 0.965, title, fontsize=plt.rcParams['figure.titlesize'],
             fontweight='bold')
    # The summary, just under it
    fig.text(left, 0.952, summary, va='top', fontsize='medium',
             color=TRUTH_COLOUR, fontweight='normal', linespacing=1.5)


def add_visual_key(fig, run_colour, run_label, y):
    """The key to the visual language, in two rows centred under the
    panels, so no panel needs a legend of its own. (Not graphing's
    overall_legend, which gathers the panels' labelled artists: this key
    names kinds of thing, e.g. a tolerance band, with a stand-in mark each.)

    fig: the figure
    run_colour, run_label: the picked-out run's colour and name
    y: the rows' middle height, in figure coordinates
    """
    # One stand-in mark for each kind of thing, with its name
    entries = [
        (plt.Line2D([], [], color=TRUTH_COLOUR, lw=TRUTH_WIDTH),
         'Reference (the truth)'),
        (plt.Line2D([], [], color=run_colour,
                    lw=seed_styles(run_colour, 1)[0]['line']),
         run_label),
        (plt.Line2D([], [], color=OTHER_SEEDS_COLOUR, lw=1, marker='o',
                    ms=5),
         'The other seeds'),
        (plt.Line2D([], [], color=STATISTIC_COLOUR, lw=STATISTIC_WIDTH),
         'A statistic across the seeds'),
        (Patch(color=TOLERANCE_BAND_COLOUR),
         f'Tolerance, ±{sampling_sensitivity.TOLERANCE} K (prescribed)'),
        (Patch(color=STRICT_BAND_COLOUR),
         f'Stricter guide, ±{sampling_sensitivity.TOLERANCE_STRICT} K '
         '(prescribed)'),
    ]
    # Three columns, so two rows, centred across the figure
    handles, labels = zip(*entries)
    fig.legend(handles, labels, loc='center', ncol=3,
               bbox_to_anchor=(0.5, y), frameon=False, handlelength=2.2,
               columnspacing=2.5, prop={'weight': 'normal'})


def save_sampling_figure(fig, figure_name, inputs, ensemble, variables,
                         years):
    """Save a sampling figure in its configuration's folder, and close it.

    fig: the figure
    figure_name: its name in the file, e.g. 'Guide' for
        Sampling-Guide_<configuration>.png
    inputs, ensemble, variables, years: the configuration's labels
    Returns the saved file's path.
    """
    # plots/<tag>/sampling/<inputs>/ENSEMBLE-MEMBER--.../VARIABLES--.../
    # REGRESSED-YEARS--.../
    folder = (f'{results_layout.PLOT_FOLDER}{SAMPLING_PLOT_FOLDER}/'
              f'{inputs}/ENSEMBLE-MEMBER--{ensemble}/'
              f'VARIABLES--{variables}/REGRESSED-YEARS--{years}/')
    # Sampling-<figure>_<configuration>.png
    file_name = (f'Sampling-{figure_name}_{inputs}_ENSEMBLE-MEMBER--'
                 f'{ensemble}_VARIABLES--{variables}_REGRESSED-YEARS--'
                 f'{years}.png')
    return gr.save_and_close_figure(fig, folder, file_name)


def guide_group(statistics):
    """The (design, N) figure 0 shows.

    statistics:
        the study's statistics (see sampling_sensitivity.error_statistics),
        along a group axis with design and n_members
    Returns (design, n_members): GUIDE_DESIGN if the study has it (else the
    first design that isn't the reference), at its smallest N, where the
    errors are largest and so easiest to see.
    """
    # The designs the study compares (the `all` run is the reference, not a
    # design to read)
    designs = [design for design in dict.fromkeys(statistics['design'].values)
               if design != sampling_sensitivity.REFERENCE_DESIGN]
    # GUIDE_DESIGN if there, else the first
    design = GUIDE_DESIGN if GUIDE_DESIGN in designs else designs[0]
    # Its smallest N
    sizes = statistics['n_members'].values[statistics['design'].values
                                           == design]
    return design, int(sizes.min())


@dataclass(frozen=True)
class GuideData:
    """Everything figure 0 draws, taken from one study by guide_data, as
    plain numbers and numpy arrays (seeds in the runs' order, the
    picked-out run first).

    variable, definition, year: what is shown, e.g. 'Ant', 'ANNUAL', 2025
    group: the design and size, e.g. 'latin-3000'
    reference_label: what the errors are measured against (see
        sampling_sensitivity.folder_study), e.g. 'all'
    seeds: the group's seeds, e.g. [42, 43, 44]
    levels: the temperature percentiles, (percentile,)
    reference: the reference's quantiles, Q_ref(p), in K, (percentile,)
    quantiles: each seed's quantiles, Q_run(p), in K, (seeds, percentile)
    errors: each seed's error, Q_run(p) - Q_ref(p), in K,
        (seeds, percentile)
    bias, spread, rms, abs_error_95: the group's statistics across the
        seeds at GUIDE_PERCENTILE, in K, from the study (as in the CSV)
    distances: each seed's W1, in K, (seeds,)
    distance_95: the 95th percentile across the seeds of W1, in K
    """
    variable: str
    definition: str
    year: int
    group: str
    reference_label: str
    seeds: list
    levels: np.ndarray
    reference: np.ndarray
    quantiles: np.ndarray
    errors: np.ndarray
    bias: float
    spread: float
    rms: float
    abs_error_95: float
    distances: np.ndarray
    distance_95: float

    @property
    def at_guide(self):
        """Each seed's error at GUIDE_PERCENTILE, in K: (seeds,)."""
        # The guide percentile's place along levels
        place = int(np.flatnonzero(self.levels == GUIDE_PERCENTILE)[0])
        return self.errors[:, place]


def guide_data(study):
    """Take what figure 0 draws from one study (see GuideData).

    study: one configuration's study (see sampling_sensitivity.folder_study)
    Returns a GuideData: GUIDE_VARIABLE in GUIDE_DEFINITION if the study has
    them (else the first of each), at its study year, for guide_group's
    design and size.
    """
    # The variable and definition shown: Ant and ANNUAL if the study has
    # them, else the first of each
    definitions = list(study.errors['definition'].values)
    definition = (GUIDE_DEFINITION if GUIDE_DEFINITION in definitions
                  else definitions[0])
    variables = list(study.errors['output_variable'].values)
    variable = (GUIDE_VARIABLE if GUIDE_VARIABLE in variables
                else variables[0])
    # ... and the design and size
    design, n_members = guide_group(study.statistics)
    group = f'{design}-{n_members}'

    # The group's runs: a boolean along run
    in_group = ((study.errors['design'] == design)
                & (study.errors['n_members'] == n_members)).values
    # One variable and definition's slice of an array along run, for the
    # group's runs
    def shown(array):
        return (array.sel(definition=definition, output_variable=variable)
                .isel(run=in_group))
    # Each seed's quantiles and errors: (seeds, percentile)
    quantiles = shown(study.quantiles)
    errors = shown(study.errors)
    # Each seed's W1: (seeds,)
    distances = shown(
        sampling_sensitivity.distribution_distance(study.errors)).values
    # The group's statistics at the guide percentile, from the study
    statistics = study.statistics.sel(group=group, definition=definition,
                                      output_variable=variable,
                                      percentile=GUIDE_PERCENTILE)

    return GuideData(
        variable=variable,
        definition=definition,
        # The study year, e.g. 2025
        year=int(study.quantiles['year'].sel(definition=definition)),
        group=group,
        reference_label=study.reference_label,
        seeds=list(errors['seed'].values),
        levels=errors['percentile'].values,
        reference=study.reference.sel(definition=definition,
                                      output_variable=variable).values,
        quantiles=quantiles.values,
        errors=errors.values,
        bias=float(statistics['bias']),
        spread=float(statistics['spread']),
        rms=float(statistics['rms']),
        abs_error_95=float(statistics['abs_error_95']),
        distances=distances,
        # The same quantile rule as the study's abs_error_95 (linear)
        distance_95=float(np.quantile(distances, 0.95)),
    )


def draw_marked_percentiles(axes, named_on):
    """The marked headline temperature percentiles (MARKED_PERCENTILES):
    thin dotted guides through each axes, named once, above one of them.

    axes: the axes whose x-axis is the temperature percentile
    named_on: the axes to name them above (the top one)
    """
    for level in MARKED_PERCENTILES:
        # The guide through every axes
        for ax in axes:
            ax.axvline(level, color=GUIDE_COLOUR, lw=0.8, ls=':', zorder=1)
        # Its name, just above the top axes
        named_on.text(level, 1.01, f'{level}th',
                      transform=named_on.get_xaxis_transform(),
                      ha='center', va='bottom', **NOTE)


def draw_quantile_panel(ax, guide, picked):
    """Figure 0 (a): the picked-out run's quantile function against the
    reference's, with a framed zoom on GUIDE_PERCENTILE whose arrow is the
    run's error there.

    ax: the axes
    guide: the GuideData
    picked: the picked-out run's style (seed_styles' first)
    Returns the middle of the zoom's arrow, (inset, (x, y)), for the link
    on to (b).
    """
    # The reference, solid, and the run, dashed so the reference shows
    # beneath it
    ax.plot(guide.levels, guide.reference, color=TRUTH_COLOUR,
            lw=TRUTH_WIDTH)
    ax.plot(guide.levels, guide.quantiles[0], color=picked['colour'],
            lw=picked['line'], ls='--')
    ax.set_xlim(0, 100)
    # No gridlines, like the error panels
    ax.grid(False)
    ax.set_xlabel('Temperature percentile, p')
    ax.set_ylabel('Warming at that percentile, Q(p) (K)')
    ax.set_title('(a) One run against the reference', loc='left', pad=18)

    # The zoom: the same two curves, within ZOOM_HALF_WIDTH of the guide
    # percentile
    window = np.abs(guide.levels - GUIDE_PERCENTILE) <= ZOOM_HALF_WIDTH
    inset = ax.inset_axes([0.40, 0.07, 0.42, 0.40])
    inset.plot(guide.levels[window], guide.reference[window],
               color=TRUTH_COLOUR, lw=TRUTH_WIDTH)
    inset.plot(guide.levels[window], guide.quantiles[0][window],
               color=picked['colour'], lw=picked['line'], ls='--')
    # ... framed on every side in the grey of the frame it enlarges (the
    # figure style hides the top, left and right spines), on white
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(GUIDE_COLOUR)
        spine.set_linewidth(1.2)
    inset.set_facecolor('white')
    inset.grid(False)
    inset.tick_params(labelsize='x-small')
    inset.set_title(f'Zoom on p = {GUIDE_PERCENTILE}', fontsize='small',
                    fontweight='normal', color=TRUTH_COLOUR)

    # The two values at the guide percentile, and the arrow between them
    # (the run's error there, in its colour)
    place = guide.levels == GUIDE_PERCENTILE
    q_ref = float(guide.reference[place][0])
    q_run = float(guide.quantiles[0][place][0])
    inset.annotate('', xy=(GUIDE_PERCENTILE, q_run),
                   xytext=(GUIDE_PERCENTILE, q_ref),
                   arrowprops={'arrowstyle': '<->',
                               'color': picked['colour'],
                               'lw': picked['line'], 'shrinkA': 0,
                               'shrinkB': 0})
    inset.text(0.04, 0.95,
               f'error({GUIDE_PERCENTILE}) = Q_run({GUIDE_PERCENTILE}) - '
               f'Q_ref({GUIDE_PERCENTILE})\n= {q_run - q_ref:+.4f} K '
               '(the arrow)',
               transform=inset.transAxes, va='top', **NOTE)
    # The small frame on the main curve that the zoom enlarges, with its
    # connecting lines
    ax.indicate_inset_zoom(inset, edgecolor=GUIDE_COLOUR, alpha=1, lw=1.2)
    return inset, (GUIDE_PERCENTILE, (q_ref + q_run) / 2)


def draw_error_panel(ax, guide, styles):
    """Figure 0 (b): every seed's error at every temperature percentile
    from W1_LEVELS' low to high, the picked-out run's area to zero shaded
    (the area its W1 measures), and a dot at its error at GUIDE_PERCENTILE.

    ax: the axes (its y-limits are set by the caller, shared with (c))
    guide: the GuideData
    styles: seed_styles' list
    Returns (ax, (x, y)) for two links: the dot (from (a), on to (c)), and
    the middle of the shading (on to (d)).
    """
    # The temperature percentiles W1 spans: a boolean along percentile
    low, high = sampling_sensitivity.W1_LEVELS
    span = (guide.levels >= low) & (guide.levels <= high)
    levels = guide.levels[span]
    # The tolerances, and the truth
    draw_tolerances(ax)
    draw_truth_line(ax)
    # Each seed's curve, the picked-out run last (on top)
    for errors, style in reversed(list(zip(guide.errors[:, span], styles))):
        ax.plot(levels, errors, color=style['colour'], lw=style['line'],
                zorder=4)
    # The picked-out run's area to zero, in its colour
    picked = guide.errors[0, span]
    ax.fill_between(levels, 0, picked, color=styles[0]['colour'],
                    alpha=AREA_ALPHA, lw=0, zorder=3)
    # Its error at the guide percentile, the one from (a)
    error = float(guide.at_guide[0])
    draw_seed_dot(ax, GUIDE_PERCENTILE, error, styles[0])
    ax.set_xlabel('Temperature percentile, p')
    ax.set_ylabel('Error at that percentile, Q_run(p) - Q_ref(p) (K)')
    ax.set_title('(b) Its error at every temperature percentile '
                 '(the dot: the error from (a))', loc='left')

    # A point in the middle of the shading, for the link to (d): where,
    # between the 20th and 80th percentiles, the run's error is largest,
    # halfway to zero
    middle = (levels >= 20) & (levels <= 80)
    widest = np.argmax(np.where(middle, np.abs(picked), -np.inf))
    return ((ax, (GUIDE_PERCENTILE, error)),
            (ax, (levels[widest], picked[widest] / 2)))


def draw_slice_panel(ax, guide, styles):
    """Figure 0 (c): the slice of (b) at GUIDE_PERCENTILE, a column for
    each seed's error and for each of its summaries across the seeds, with
    each column's definition beneath it and each statistic's value (its
    result) just above its mark.

    ax: the axes (sharing (b)'s error axis)
    guide: the GuideData
    styles: seed_styles' list
    Returns the picked-out run's dot, (ax, (x, y)), for the link from (b).
    """
    # The columns, left to right
    seeds_at, bias_at, window_at, rms_at = range(4)
    # The tolerances, and the truth, across every column
    draw_tolerances(ax)
    draw_truth_line(ax)

    # Each seed's error: a dot each, spread a little left to right so seeds
    # with equal errors don't hide each other, the picked-out run on top
    offsets = np.linspace(-0.15, 0.15, len(guide.seeds))
    for offset, error, style in reversed(list(zip(offsets, guide.at_guide,
                                                  styles))):
        draw_seed_dot(ax, seeds_at + offset, error, style)
    # Every statistic's bracket drawn alike: one colour, line width and
    # cap
    bracket = {'color': STATISTIC_COLOUR, 'lw': STATISTIC_WIDTH,
               'capsize': STATISTIC_CAP, 'capthick': STATISTIC_WIDTH,
               'zorder': 4}
    # The bias, a thin bar three caps wide (so it reads as the centre, not
    # a third cap), with whiskers out to +/-1 spread about it
    ax.errorbar(bias_at, guide.bias, yerr=guide.spread, fmt='_',
                ms=3 * STATISTIC_CAP, mew=STATISTIC_WIDTH, **bracket)
    # The window around the truth holding 95% of the seeds: +/-abs_error_95,
    # from the seeds' errors
    ax.errorbar(window_at, 0, yerr=guide.abs_error_95, fmt='none',
                **bracket)
    # ... and the same window from RMS, dashed: +/-1.96 x RMS
    rms_window = ax.errorbar(rms_at, 0, yerr=1.96 * guide.rms, fmt='none',
                             **bracket)
    rms_window.lines[2][0].set_linestyle('--')

    # Each statistic's value (its result), just above its mark
    for column, top, value in (
            (bias_at, guide.bias + guide.spread,
             f'{guide.bias:+.4f}\n± {guide.spread:.4f} K'),
            (window_at, guide.abs_error_95, f'±{guide.abs_error_95:.4f} K'),
            (rms_at, 1.96 * guide.rms, f'±{1.96 * guide.rms:.4f} K')):
        ax.annotate(value, xy=(column, top), xytext=(0, 7),
                    textcoords='offset points', ha='center', va='bottom',
                    **NOTE)
    # Each column's definition, beneath it (what is drawn, not its value)
    ax.set_xticks(
        [seeds_at, bias_at, window_at, rms_at],
        [f'Each seed\'s\nerror\n({len(guide.seeds)} seeds)',
         'Bias ± spread\n(mean\n± 1 s.d.)',
         '95% of seeds\nwithin: the\n95th percentile\nacross seeds\n'
         'of |error|\n(figure 1)',
         'The same\nwindow from\nRMS, if errors\nare normal:\n'
         '±1.96 × RMS'],
        fontweight='normal', fontsize='small')
    ax.tick_params(axis='x', length=0)
    # Its own error labels (sharing (b)'s axis hides them by default)
    ax.tick_params(axis='y', labelleft=True)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel(f'Error at p = {GUIDE_PERCENTILE} (K)')
    ax.set_title(f'(c) The slice of (b) at p = {GUIDE_PERCENTILE}: every '
                 'seed\'s error, summarised', loc='left', pad=18)
    return ax, (seeds_at + offsets[0], float(guide.at_guide[0]))


def draw_distance_panel(ax, guide, styles):
    """Figure 0 (d): each seed's W1 as a bar, drawn like its area in (b)
    (filled in its colour, translucent, outlined with its curve's line, an
    area, not an error at one percentile, so not a dot), and the 95th
    percentile across the seeds of W1.

    ax: the axes
    guide: the GuideData
    styles: seed_styles' list
    Returns the top of the picked-out run's bar, (ax, (x, y)), for the link
    from (b).
    """
    # The bars' places, one per seed, and their width
    positions = np.arange(1, len(guide.seeds) + 1)
    width = 0.55
    # The tolerances, from zero
    draw_tolerances(ax, from_zero=True)
    for position, distance, style in zip(positions, guide.distances, styles):
        # The bar's fill, as the area in (b)
        ax.bar(position, distance, width=width, color=style['colour'],
               alpha=AREA_ALPHA, lw=0, zorder=4)
        # ... and its left, top and right edges, as the curve in (b)
        left, right = position - width / 2, position + width / 2
        ax.plot([left, left, right, right], [0, distance, distance, 0],
                color=style['colour'], lw=style['line'], zorder=4)
    # The 95th percentile across the seeds, and its value
    ax.axhline(guide.distance_95, color=STATISTIC_COLOUR,
               lw=STATISTIC_WIDTH, zorder=3)
    ax.text(positions[-1] + 0.35, guide.distance_95,
            f'95th percentile\nacross seeds of W1\n= '
            f'{guide.distance_95:.4f} K (figure 4 (a))',
            va='bottom', **NOTE)
    # What W1 is, in words
    low, high = sampling_sensitivity.W1_LEVELS
    ax.text(0.02, 0.97,
            'W1, one number for a whole distribution: the area shaded in '
            '(b)\n(below zero counted as positive) ÷ '
            f'{high - low:g}, the width of p from {low:g} to {high:g}; '
            'i.e. the\nmean |error| over p. A bar, as it\'s an area.',
            transform=ax.transAxes, va='top', **NOTE)
    ax.set_xticks(positions, [str(seed) for seed in guide.seeds])
    # Room on the right for the 95th percentile's value
    ax.set_xlim(0.4, len(guide.seeds) + 2.6)
    # Room above for the words
    ax.set_ylim(0, 1.45 * max(guide.distances.max(),
                              sampling_sensitivity.TOLERANCE))
    ax.set_xlabel('Seed')
    ax.set_ylabel(f'W1: mean |error| over p from {low:g} to {high:g} (K)')
    ax.set_title(f'(d) Each seed\'s W1: its shaded area in (b), '
                 f'÷ {high - low:g}', loc='left')
    return ax, (positions[0], float(guide.distances[0]))


def figure_reading_guide(study, inputs, ensemble, variables, years):
    """Figure 0: how to read the sampling figures, drawn from the study's
    own runs.

    study:
        one configuration's study (see sampling_sensitivity.folder_study)
    inputs, ensemble, variables, years:
        the configuration's labels, e.g. 'ERF--IGCC-2025_GMT--...',
        'ERF-all_GMT-all', 'GHG-Nat-OHF', '1850-2025'
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every configuration that is a size study (two or
    more (design, N) groups; see sampling_sensitivity.folder_study), like
    figures 1-4. Not for a single run, or a single run with a release: there
    are no seeds to summarise (the release has its own figure, 5a).

    WHAT IT IS FOR: the vocabulary of figures 1-4. Which percentile is
    which, what one run's error is, and what each number those figures plot
    summarises. Read it first.

    WHAT IT SHOWS: one variable (Ant) in one definition (the single year's
    value, ANNUAL) at its study year (e.g. 2025), for one design and size
    (latin at its smallest N, if there; see guide_group), with one of its
    seeds (the first) picked out in its variable's colour. The key under
    the panels gives the visual language (see the module's docstring).
    LAYOUT: (a) above (b), sharing the temperature-percentile axis, with
    the 5th, 50th and 95th marked through both; (c) beside (a), on (b)'s
    error axis, as the slice of (b) at p = 95; (d) beside (b), as the area
    shaded in (b). Red dotted lines follow the picked-out run: its error at
    p = 95 from the arrow in (a)'s inset to its dot in (b) and on to its
    dot in (c); its shaded area in (b) to its bar in (d).
    (a) One run against the reference.
        x: temperature percentile, p (0-100).
        y: the warming at that percentile, Q(p), in K: the run's (dashed,
           so the reference shows beneath it) and the reference's, i.e.
           each distribution's quantile function.
        The framed inset zooms in on p = 95 (the small frame on the curve
        is the part it enlarges). The vertical gap between the two curves
        there, marked by the arrow, is the run's error at that temperature
        percentile, error(95) = Q_run(95) - Q_ref(95). It's small next to
        the width of the distribution, which is why it needs a zoom.
    (b) That run's error at every temperature percentile.
        x: temperature percentile, p (0.5-99.5).
        y: error(p) = Q_run(p) - Q_ref(p), in K, the same axis as (c); the
           noisiest tails (near 0.5 and 99.5) may run off it.
        The picked-out run, the other seeds of the same design and size,
        the tolerances. The dot is the error from (a). The shading between
        the picked-out run's curve and zero is the area its W1 measures
        (see (d)).
    (c) The slice of (b) at p = 95: every seed's error there, and how
        they're summarised across the seeds.
        y: the signed error at the 95th temperature percentile, in K (0 is
           the truth), shared with (b).
        x: one column for each thing drawn, defined beneath it; each
           statistic's value (its result) written just above its mark:
        - each seed's error: one dot per seed;
        - bias +/- spread: a thin bar at the bias (the mean of the errors)
          with whiskers out to +/-1 standard deviation (the spread) about
          it: where the seeds are centred, and how scattered;
        - 95% of seeds within: a capped bracket from -abs_error_95 to
          +abs_error_95, centred on the truth: the window around the truth
          that holds 95% of the seeds. It comes from the seeds' errors, not
          from a tolerance: abs_error_95 is the 95th percentile across the
          seeds of |error| (with 3 seeds, in effect the largest |error|, so
          the bracket ends level with the farthest dot). It's the number
          figure 1 plots, one point per design and size;
        - the same, from RMS: a dashed bracket out to +/-1.96 x RMS. If
          the errors are normal, 95% of them lie within 1.96 x RMS of the
          truth (RMS^2 = bias^2 + spread^2), so this estimates the same
          window from every seed at once, which is steadier than the 95th
          percentile when there are few seeds (the criterion uses it; see
          sampling_sensitivity's WHY SEVERAL SEEDS).
        The design and size meet a tolerance at this percentile when a
        window fits inside its band. The values are the study's own (as in
        the CSV).
    (d) One number for each seed's whole distribution, as a bar drawn
        like its area in (b): filled in its colour, translucent, and edged
        on the left, top and right with its curve's line. A bar, as it's an
        area; not a dot, which is an error at one percentile.
        x: the seeds.
        y: each seed's W1, in K, with the tolerances: the area between its
           error curve in (b) and zero (below zero counted as positive),
           divided by 99, the width of p from 0.5 to 99.5; i.e. its mean
           |error| over p.
        The line is the 95th percentile across the seeds of W1: the number
        figure 4 (a) plots, one point per design and size.
    With few seeds (e.g. 3 in development), each 95th percentile across
    the seeds is in effect the largest of them; the footer gives the count.
    """
    # What is drawn, from the study
    guide = guide_data(study)
    # The picked-out run's colour (its variable's), and every seed's style
    run_colour = plot_style.VAR_COLOURS.get(guide.variable, STATISTIC_COLOUR)
    styles = seed_styles(run_colour, len(guide.seeds))

    # The panels: (a) above (b), sharing the temperature-percentile axis;
    # (c) beside (a), sharing (b)'s error axis; (d) beside (b). Room above
    # for the title and the summary, and below for the key and the footer
    fig = plt.figure(figsize=(15, 13))
    grid = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.5], left=0.07,
                            right=0.97, top=0.845, bottom=0.14, hspace=0.38,
                            wspace=0.18)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0], sharex=ax_a)
    ax_c = fig.add_subplot(grid[0, 1], sharey=ax_b)
    ax_d = fig.add_subplot(grid[1, 1])

    # The headline temperature percentiles, through (a) and (b)
    draw_marked_percentiles((ax_a, ax_b), named_on=ax_a)
    # Each panel, keeping the points the links join
    arrow = draw_quantile_panel(ax_a, guide, styles[0])
    dot_b, shading = draw_error_panel(ax_b, guide, styles)
    dot_c = draw_slice_panel(ax_c, guide, styles)
    bar = draw_distance_panel(ax_d, guide, styles)
    # The error axis (b) and (c) share: symmetric about the truth, out past
    # the tolerance and every mark in (c); the noisiest tails of (b) (near
    # the 0.5th and 99.5th percentiles) may run off it
    reach = max(1.6 * sampling_sensitivity.TOLERANCE,
                1.15 * max(np.abs(guide.at_guide).max(),
                           abs(guide.bias) + guide.spread,
                           guide.abs_error_95, 1.96 * guide.rms))
    ax_b.set_ylim(-reach, reach)
    # The links, following the picked-out run: its error at the guide
    # percentile from (a) to (b) to (c), and its area in (b) to its bar in
    # (d)
    link_points(fig, arrow, dot_b, run_colour)
    link_points(fig, dot_b, dot_c, run_colour)
    link_points(fig, shading, bar, run_colour)

    # The title, and a plain-words summary under it
    add_header(
        fig, ax_a.get_position().x0, 'How to read the sampling figures',
        f'{guide.variable}, {guide.definition}, {guide.year}: '
        f'{guide.group}, {len(guide.seeds)} seeds, against '
        f'{guide.reference_label}.\n'
        'A temperature percentile p is a level of the warming '
        'distribution, e.g. the 95th percentile of the warming. A run\'s '
        'error at p is its value there less the reference\'s: (a), and at '
        'every p, (b).\n'
        'Across the seeds of one design and size, the errors at one p are '
        'summarised by their bias, their spread and their 95th percentile '
        'across the seeds (always 95, whatever p is): (c),\n'
        'the number figure 1 plots. W1 sums up how far a whole distribution '
        'is off in one number: (d), the number figure 4 plots.')
    # The key, under the panels
    add_visual_key(fig, run_colour,
                   f'One run picked out ({guide.group}, seed '
                   f'{guide.seeds[0]})',
                   y=0.055)
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'{guide.group}: {len(guide.seeds)} '
                                    'seeds')
    return save_sampling_figure(fig, 'Guide', inputs, ensemble, variables,
                                years)


def draw_sampling_figures(studies):
    """The step: every studied configuration's sampling figures.

    studies:
        the studies (see sampling_sensitivity.calculate_sampling_sensitivity),
        a dict mapping (inputs, ensemble, variables, years) to each study
    Prints each figure's path.
    """
    for (inputs, ensemble, variables, years), study in studies.items():
        # Figure 0: how to read the rest
        path = figure_reading_guide(study, inputs, ensemble, variables,
                                    years)
        print(f'  Figure 0, how to read the sampling figures: {path}')
