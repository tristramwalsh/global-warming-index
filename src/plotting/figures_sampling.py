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
  seeds, 1.96 x RMS): one deep violet, as thin bars, capped brackets or
  lines; where designs are compared (figures 1-4), the design's colour
  instead (DESIGN_COLOURS, none of them the violet, so figure 0's
  statistic isn't read as a design), a dot for each size measured and a
  dashed line through them (1.96 x RMS is dashed in figure 0 too); where
  sizes are drawn as lines of one design (figure 3), its colour from pale
  (the smallest N) to full (the largest); a release method (figure 5),
  its own colour, solid, beside the direct latin runs' dashed blue;
- the reporting tolerances (chosen beforehand, not measured; see
  sampling_sensitivity.reporting_tolerance): a thin grey line for each
  number of decimal places a value might be reported to, at half its last
  digit (0.005 K for 2) (draw_reporting_lines);
- guides that are neither (a zoom's frame, marked percentiles, the
  reporting tolerances' lines): thin grey;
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
    figure_convergence       figure 1
      shown_definition         the definition and year figures 1 and 3 show
      shown_variables          ... and their variables
      draw_convergence_panel   one variable's error against N (figures 1, 4)
      write_fit_comparison     mc against latin, from the fits
      size_label               an ensemble size, as a label
    figure_error_profiles    figure 2
      draw_seed_errors_panel   one design and size, each seed and the bias
    figure_error_by_percentile  figure 3
      draw_rms_by_percentile_panel
                               one design and variable, a line per size
      size_colours             a design's colour, pale to full, per size
      members_ratio_by_percentile
                               latin's gain over mc at every percentile
      draw_gain_panel          ... drawn, with its average
      fitted_scale_by_percentile
                               a fitted design's c at every percentile
    figure_design_comparison  figure 4
      mean_distances           (a): each group's mean across seeds of W1
    draw_release_figures     the release step: every release's figure 5a
    figure_release_guidance  figure 5a
    draw_release_fidelity_figures
                             the release-fidelity step: every study's
                             figure 5
    figure_release_fidelity  figure 5
    Shared by every sampling figure, so they look and read alike:
      seed_styles              how each seed is drawn (picked out, or grey)
      draw_seed_dot            one seed's error at one percentile, as a dot
      draw_reporting_lines     the reporting tolerances, a line per decimal
                               place, with the axis's marks
      draw_truth_line          zero error, the truth
      draw_marked_percentiles  the 5th, 50th and 95th, as dotted guides
      link_points              a dotted line joining one thing across panels
      add_header               the title and its plain-words summary
      add_key                  a key, centred under the panels
      reporting_entry          the key's entry for them
      add_visual_key           figure 0's key to the visual language
      save_sampling_figure     the configuration's folder and file name
"""
from dataclasses import dataclass

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import LogLocator, NullLocator
from scipy.stats import gaussian_kde

import src.plotting.graphing as gr
import src.plotting.plot_style as plot_style
import src.postprocessing.results_layout as results_layout
import src.postprocessing.sampling_sensitivity as sampling_sensitivity


# The 95% point of the normal distribution, 1.96 (for 1.96 x RMS)
NORMAL_95 = sampling_sensitivity.NORMAL_95

# The folder under PLOT_FOLDER the sampling figures go in
SAMPLING_PLOT_FOLDER = 'sampling'

# The warming definition the figures show, if the study has it: the single
# year's value (the tolerances are in K, so they suit a level of warming,
# not a rate)
SHOWN_DEFINITION = 'ANNUAL'
# The error a value can bear when reported to the headlines' 2 decimal
# places (0.005 K): the least an error axis reaches, so its line always
# shows
HEADLINE_TOLERANCE = sampling_sensitivity.reporting_tolerance(
    sampling_sensitivity.HEADLINE_DECIMALS)
# What figures 0 and 2 show: the anthropogenic warming
GUIDE_VARIABLE = 'Ant'
# ... and the temperature percentile its panels (a) and (c) pick out: the
# upper end of the very likely range, where the error is larger than at
# the median, so the gap is easy to see
GUIDE_PERCENTILE = 95
# ... and the half-width of the zoom on it in (a), in percentile levels:
# narrow enough that the gap between the curves (a few thousandths of a K)
# shows against the rise of the distribution across the window
ZOOM_HALF_WIDTH = 0.3
# The temperature percentiles marked in (b), and figure 1's rows: three of
# the headlines' (sampling_sensitivity.HEADLINE_PERCENTILES), the median
# and the ends of the very likely range
MARKED_PERCENTILES = (5, 50, 95)

# The design figure 0 prefers to show (the one the study is likely to
# choose), if the study has it
GUIDE_DESIGN = 'latin'

# The columns of figures 1 and 3, the variables, in this order (those the
# study has): the anthropogenic warming, then its parts
SHOWN_VARIABLES = ('Ant', 'GHG', 'OHF', 'Nat', 'Res')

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
#   seeds, 1.96 x RMS): one deep violet, as thin bars, capped brackets or
#   lines, a hue no design takes (below), so that figure 0's statistic
#   isn't read as a design; checked for colour-blind separation against
#   the designs' and variables' colours (Machado et al. 2009 simulation,
#   CIELAB ΔE 16 at worst, against latin's blue under deuteranopia)
STATISTIC_COLOUR = '#6a3d9a'
#   ... one line width for every statistic, and one cap size (half the
#   cap's width, in points) for every bracket and whisker; the caps drawn
#   as thick as the lines (matplotlib otherwise takes their thickness from
#   the marker's edge, so it would differ from bracket to bracket)
STATISTIC_WIDTH = 1.8
STATISTIC_CAP = 7
#   ... and where designs are compared (figures 1-4), a statistic takes its
#   design's colour, the same in every figure. Checked together for
#   colour-blind separation (CVD ΔE 8.7 at worst, mc against cube), and
#   named in the key
DESIGN_COLOURS = {'latin': '#5a7fbf', 'mc': '#c4703c', 'cube': '#3f9a78'}
#   ... the line through a design's dots (a fit, or its dots joined):
#   dashed, like figure 0's 1.96 x RMS window
DESIGN_LINE = '--'
#   ... a design not listed: the guides' grey
#   ... the designs whose error falls as 1/sqrt(N), each drawn in figures
#   1 and 4 as a fitted line, c sqrt(1/N - 1/A); others (cube) have their
#   dots joined instead (see sampling_sensitivity.ROOT_N_DESIGNS)
ROOT_N_DESIGNS = sampling_sensitivity.ROOT_N_DESIGNS
#   ... the two compared in each panel of figure 1, the second's fitted
#   error as a multiple of the first's
COMPARED_DESIGNS = ('latin', 'mc')
#   ... in figure 3, a line for each size, in the design's colour, from
#   pale (the smallest N) to full (the largest): the smallest N's share of
#   the colour, the rest white, so it stays visible on white
SIZE_RAMP_PALEST = 0.25
#   ... and the span of temperature percentiles its gain is averaged over,
#   the very likely range, as the tails beyond are noisy
GAIN_SPAN = (5, 95)
#   ... in figure 2, each seed a thin line in its design's colour, this
#   transparent, under their mean, the bias, in the full colour
SEED_ALPHA = 0.4
#   ... and the sizes it shows of each design: every second one it ran,
#   smallest first (latin and mc, run at 1, 3, 10, 30 ... thousand, show
#   the powers of ten)
PROFILE_STEP = 2
#   ... in figure 4 (b), the faint curve of the N each design needs at
#   every temperature percentile: this transparent, under the headline
#   percentiles' dots
NEEDED_CURVE_ALPHA = 0.35
#   ... and the decimal places it asks each design to report to: 3, one
#   more than the headlines' 2, so the figure leaves headroom (its
#   tolerance 0.0005 K: see sampling_sensitivity.reporting_tolerance)
NEEDED_DECIMALS = 3
NEEDED_TOLERANCE = sampling_sensitivity.reporting_tolerance(NEEDED_DECIMALS)
# - guides that are neither data nor statistics (the zoom's frame, the
#   marked percentiles, the reporting tolerances): a thin mid-grey
GUIDE_COLOUR = '#908caa'
GUIDE_WIDTH = 0.8
# - the reporting tolerances (sampling_sensitivity.reporting_tolerance),
#   chosen beforehand, not measured: a guide line, solid, for each number
#   of decimal places a value might be reported to, at the error it can
#   bear (draw_reporting_lines), so they print as plainly as they show on
#   screen
#   ... on a linear axis, the least gap between a tolerance's line and
#   zero's, as a fraction of the axis's height, for the two to be told
#   apart
MARK_SPACING = 0.08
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


def draw_reporting_lines(ax, named=False, marked=True):
    """Draw the reporting tolerances on an axes whose y-axis is an error,
    once its limits are set, the same way in every sampling figure: for
    each number of decimal places a value might be reported to
    (sampling_sensitivity.REPORTED_DECIMALS), a thin grey line at the error
    it can bear and still be stable (sampling_sensitivity.
    reporting_tolerance: 0.005 K for 2), at +/- that on a signed axis; the
    axis marked there (and at zero, on a linear axis), written in full
    (e.g. 0.0005), and nothing else.

    ax: the axes
    named: True to name each line in view (e.g. '2 dp') just outside the
        axes' right edge, level with it; figure 1 names them in its last
        column
    marked: True to mark the axis at the tolerances (and zero) and nothing
        else; False to leave matplotlib's marks (figure 2, whose panels
        each have their own scale)

    An error under the line for d places is small enough to report to d
    places. On figure 1 the axes read as a map: the N at which a design's
    line falls below the line for d places is about the members it needs.
    On a linear axis a tolerance too close to zero to tell apart from it
    (under MARK_SPACING of the axis's height) is left out.
    """
    low, high = ax.get_ylim()
    is_log = ax.get_yscale() == 'log'
    marks = [] if is_log else [0.0]
    for places in sampling_sensitivity.REPORTED_DECIMALS:
        tolerance = sampling_sensitivity.reporting_tolerance(places)
        # Where it goes (both signs on a signed axis), if in view (an edge
        # counts: figure 5a's axis starts at one) and, on a linear axis,
        # clear of zero
        clear_of_zero = is_log or tolerance >= MARK_SPACING * (high - low)
        marks_in_view = [mark for mark in (tolerance, -tolerance)
                         if low <= mark <= high and clear_of_zero]
        # Its line at each, behind everything
        for mark in marks_in_view:
            ax.axhline(mark, color=GUIDE_COLOUR, lw=GUIDE_WIDTH, zorder=1)
        # Its name, if asked, level with its line
        if named and tolerance in marks_in_view:
            ax.text(1.02, tolerance, f'{places} dp',
                    transform=ax.get_yaxis_transform(), ha='left',
                    va='center', **NOTE)
        marks += marks_in_view
    # The marks, written in full; the limits kept (marks can stretch them)
    if marked:
        marks = sorted(marks)
        ax.set_yticks(marks, [f'{mark:f}'.rstrip('0').rstrip('.') or '0'
                              for mark in marks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(low, high)
    # No gridlines: the tolerances' are the only horizontal lines
    ax.grid(False)


def reporting_entry(unit='K'):
    """The key's entry for the reporting tolerances, (mark, name).

    unit: the unit the tolerances are in, e.g. 'K (K decade⁻¹ for RATES)':
        the rule is the same in any unit, half the last digit reported
    """
    return (plt.Line2D([], [], color=GUIDE_COLOUR, lw=GUIDE_WIDTH),
            f'Stable to d decimal places below it: ½ × 10⁻ᵈ {unit} '
            '(JCGM 101)')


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


def add_key(fig, entries, y, ncol=3):
    """A sampling figure's key, in rows centred under the panels, so no
    panel needs a legend of its own. (Not graphing's overall_legend, which
    gathers the panels' labelled artists: this key names kinds of thing,
    e.g. a tolerance line, with a stand-in mark each.)

    fig: the figure
    entries: (mark, name) pairs, a matplotlib artist each
    y: the rows' middle height, in figure coordinates
    ncol: entries per row
    """
    handles, labels = zip(*entries)
    fig.legend(handles, labels, loc='center', ncol=ncol,
               bbox_to_anchor=(0.5, y), frameon=False, handlelength=2.2,
               columnspacing=2.5, prop={'weight': 'normal'})


def add_visual_key(fig, run_colour, run_label, y):
    """Figure 0's key to the visual language (see add_key).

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
        reporting_entry(),
    ]
    # Three columns, so two rows
    add_key(fig, entries, y)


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
    distance_mean: the mean across the seeds of W1, in K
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
    distance_mean: float

    @property
    def at_guide(self):
        """Each seed's error at GUIDE_PERCENTILE, in K: (seeds,)."""
        # The guide percentile's place along levels
        place = int(np.flatnonzero(self.levels == GUIDE_PERCENTILE)[0])
        return self.errors[:, place]


def guide_data(study):
    """Take what figure 0 draws from one study (see GuideData).

    study: one configuration's study (see sampling_sensitivity.folder_study)
    Returns a GuideData: GUIDE_VARIABLE in SHOWN_DEFINITION if the study
    has them (else the first of each), at its study year, for guide_group's
    design and size.
    """
    # The variable and definition shown: Ant and ANNUAL if the study has
    # them, else the first of each
    definitions = list(study['errors']['definition'].values)
    definition = (SHOWN_DEFINITION if SHOWN_DEFINITION in definitions
                  else definitions[0])
    variables = list(study['errors']['output_variable'].values)
    variable = (GUIDE_VARIABLE if GUIDE_VARIABLE in variables
                else variables[0])
    # ... and the design and size
    design, n_members = guide_group(study['statistics'])
    group = f'{design}-{n_members}'

    # The group's runs: a boolean along run
    in_group = ((study['errors']['design'] == design)
                & (study['errors']['n_members'] == n_members)).values
    # One variable and definition's slice of an array along run, for the
    # group's runs
    def guide_slice(array):
        return (array.sel(definition=definition, output_variable=variable)
                .isel(run=in_group))
    # Each seed's quantiles and errors: (seeds, percentile)
    quantiles = guide_slice(study['quantiles'])
    errors = guide_slice(study['errors'])
    # Each seed's W1: (seeds,)
    distances = guide_slice(
        sampling_sensitivity.distribution_distance(study['errors'])).values
    # The group's statistics at the guide percentile, from the study
    statistics = study['statistics'].sel(group=group,
                                         definition=definition,
                                         output_variable=variable,
                                         percentile=GUIDE_PERCENTILE)

    return GuideData(
        variable=variable,
        definition=definition,
        # The study year, e.g. 2025
        year=int(study['quantiles']['year'].sel(definition=definition)),
        group=group,
        reference_label=study['reference_label'],
        seeds=list(errors['seed'].values),
        levels=errors['percentile'].values,
        reference=study['reference'].sel(definition=definition,
                                      output_variable=variable).values,
        quantiles=quantiles.values,
        errors=errors.values,
        bias=float(statistics['bias']),
        spread=float(statistics['spread']),
        rms=float(statistics['rms']),
        abs_error_95=float(statistics['abs_error_95']),
        distances=distances,
        # The same quantile rule as the study's abs_error_95 (linear)
        distance_mean=float(distances.mean()),
    )


def draw_marked_percentiles(axes, named_on=None):
    """The marked temperature percentiles (MARKED_PERCENTILES):
    thin dotted guides through each axes, named once, above one of them.

    axes: the axes whose x-axis is the temperature percentile
    named_on: the axes to name them above (the top one), or None to
        leave them unnamed (figure 2, whose summary names them)
    """
    for level in MARKED_PERCENTILES:
        # The guide through every axes
        for ax in axes:
            ax.axvline(level, color=GUIDE_COLOUR, lw=GUIDE_WIDTH, ls=':',
                       zorder=1)
        # Its name, just above the top axes, if asked
        if named_on is None:
            continue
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
    in_zoom = np.abs(guide.levels - GUIDE_PERCENTILE) <= ZOOM_HALF_WIDTH
    inset = ax.inset_axes([0.40, 0.07, 0.42, 0.40])
    inset.plot(guide.levels[in_zoom], guide.reference[in_zoom],
               color=TRUTH_COLOUR, lw=TRUTH_WIDTH)
    inset.plot(guide.levels[in_zoom], guide.quantiles[0][in_zoom],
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
    at_guide = guide.levels == GUIDE_PERCENTILE
    q_ref = float(guide.reference[at_guide][0])
    q_run = float(guide.quantiles[0][at_guide][0])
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
    in_w1_span = (guide.levels >= low) & (guide.levels <= high)
    levels = guide.levels[in_w1_span]
    # The truth (the reporting lines go on once the axis is set)
    draw_truth_line(ax)
    # Each seed's curve, the picked-out run last (on top)
    for errors, style in reversed(list(zip(guide.errors[:, in_w1_span],
                                           styles))):
        ax.plot(levels, errors, color=style['colour'], lw=style['line'],
                zorder=4)
    # The picked-out run's area to zero, in its colour
    picked = guide.errors[0, in_w1_span]
    ax.fill_between(levels, 0, picked, color=styles[0]['colour'],
                    alpha=AREA_ALPHA, lw=0, zorder=3)
    # Its error at the guide percentile, the one from (a)
    error = float(guide.at_guide[0])
    draw_seed_dot(ax, GUIDE_PERCENTILE, error, styles[0])
    ax.set_xlim(0, 100)
    ax.set_xlabel('Temperature percentile, p')
    ax.set_ylabel('Error at that percentile, Q_run(p) - Q_ref(p) (K)')
    ax.set_title('(b) Its error at every temperature percentile '
                 '(the dot: the error from (a))', loc='left')

    # A point in the middle of the shading, for the link to (d): where,
    # between the 20th and 80th percentiles, the run's error is largest,
    # halfway to zero
    in_middle = (levels >= 20) & (levels <= 80)
    widest_at = np.argmax(np.where(in_middle, np.abs(picked), -np.inf))
    return ((ax, (GUIDE_PERCENTILE, error)),
            (ax, (levels[widest_at], picked[widest_at] / 2)))


def draw_slice_panel(ax, guide, styles):
    """Figure 0 (c): the slice of (b) at GUIDE_PERCENTILE, a column for
    each seed's error and for each of its summaries across the seeds, with
    each column's definition beneath it and each statistic's value (its
    result) just above its mark.

    ax: the axes (its y-limits are set by the caller, as (b)'s)
    guide: the GuideData
    styles: seed_styles' list
    Returns the picked-out run's dot, (ax, (x, y)), for the link from (b).
    """
    # The columns, left to right
    seeds_at, bias_at, window_at, rms_at = range(4)
    # The truth, across every column (the reporting lines go on once the
    # axis is set)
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
    rms_window = ax.errorbar(rms_at, 0, yerr=NORMAL_95 * guide.rms,
                             fmt='none',
                             **bracket)
    rms_window.lines[2][0].set_linestyle('--')

    # Each statistic's value (its result), just above its mark
    for column, top, value in (
            (bias_at, guide.bias + guide.spread,
             f'{guide.bias:+.4f}\n± {guide.spread:.4f} K'),
            (window_at, guide.abs_error_95, f'±{guide.abs_error_95:.4f} K'),
            (rms_at, NORMAL_95 * guide.rms,
             f'±{NORMAL_95 * guide.rms:.4f} K')):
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
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel(f'Error at p = {GUIDE_PERCENTILE} (K)')
    ax.set_title(f'(c) The slice of (b) at p = {GUIDE_PERCENTILE}: every '
                 'seed\'s error, summarised', loc='left', pad=18)
    return ax, (seeds_at + offsets[0], float(guide.at_guide[0]))


def draw_distance_panel(ax, guide, styles):
    """Figure 0 (d): each seed's W1 as a bar, drawn like its area in (b)
    (filled in its colour, translucent, outlined with its curve's line, an
    area, not an error at one percentile, so not a dot), and the mean
    across the seeds of W1.

    ax: the axes
    guide: the GuideData
    styles: seed_styles' list
    Returns the top of the picked-out run's bar, (ax, (x, y)), for the link
    from (b).
    """
    # The bars' places, one per seed, and their width
    positions = np.arange(1, len(guide.seeds) + 1)
    width = 0.55
    for position, distance, style in zip(positions, guide.distances, styles):
        # The bar's fill, as the area in (b)
        ax.bar(position, distance, width=width, color=style['colour'],
               alpha=AREA_ALPHA, lw=0, zorder=4)
        # ... and its left, top and right edges, as the curve in (b)
        left, right = position - width / 2, position + width / 2
        ax.plot([left, left, right, right], [0, distance, distance, 0],
                color=style['colour'], lw=style['line'], zorder=4)
    # The mean across the seeds, and its value
    ax.axhline(guide.distance_mean, color=STATISTIC_COLOUR,
               lw=STATISTIC_WIDTH, zorder=3)
    ax.text(positions[-1] + 0.35, guide.distance_mean,
            f'Mean across\nseeds of W1\n= '
            f'{guide.distance_mean:.4f} K (figure 4 (a))',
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
    ax.set_ylim(0, 1.45 * max(guide.distances.max(), HEADLINE_TOLERANCE))
    # The reporting lines
    draw_reporting_lines(ax)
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
    LAYOUT: (a) above (b), on the same temperature-percentile axis, with
    the 5th, 50th and 95th marked through both; (c) beside (a), on the
    same error axis as (b), as the slice of (b) at p = 95; (d) beside
    (b), as the area shaded in (b). Red dotted lines follow the
    picked-out run: its error at p = 95 from the arrow in (a)'s inset to
    its dot in (b) and on to its dot in (c); its shaded area in (b) to its
    bar in (d).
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
        the reporting lines. The dot is the error from (a). The shading between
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
        The design and size are stable to d decimal places at this
        percentile when a window fits between the lines for d places. The
        values are the study's own (as in the CSV).
    (d) One number for each seed's whole distribution, as a bar drawn
        like its area in (b): filled in its colour, translucent, and edged
        on the left, top and right with its curve's line. A bar, as it's an
        area; not a dot, which is an error at one percentile.
        x: the seeds.
        y: each seed's W1, in K, with the reporting lines: the area between its
           error curve in (b) and zero (below zero counted as positive),
           divided by 99, the width of p from 0.5 to 99.5; i.e. its mean
           |error| over p.
        The line is the mean across the seeds of W1: the number figure 4
        (a) plots, one point per design and size.
    With few seeds (e.g. 3 in development), each 95th percentile across
    the seeds is in effect the largest of them; the footer gives the count.
    """
    # What is drawn, from the study
    guide = guide_data(study)
    # The picked-out run's colour (its variable's), and every seed's style
    run_colour = plot_style.VAR_COLOURS.get(guide.variable, STATISTIC_COLOUR)
    styles = seed_styles(run_colour, len(guide.seeds))

    # The panels, on a grid 7 columns wide: (a) above (b), 4 columns
    # wide; (c) beside (a) and (d) beside (b), 3 wide. Room above for the
    # title and the summary, and below for the key and the footer
    fig = plt.figure(figsize=(15, 13))
    plt.subplots_adjust(left=0.07, right=0.97, top=0.845, bottom=0.14,
                        hspace=0.38, wspace=1.15)
    ax_a = plt.subplot2grid((2, 7), (0, 0), colspan=4)
    ax_b = plt.subplot2grid((2, 7), (1, 0), colspan=4)
    ax_c = plt.subplot2grid((2, 7), (0, 4), colspan=3)
    ax_d = plt.subplot2grid((2, 7), (1, 4), colspan=3)

    # The marked temperature percentiles, through (a) and (b)
    draw_marked_percentiles((ax_a, ax_b), named_on=ax_a)
    # Each panel, keeping the points the links join
    arrow = draw_quantile_panel(ax_a, guide, styles[0])
    dot_b, shading = draw_error_panel(ax_b, guide, styles)
    dot_c = draw_slice_panel(ax_c, guide, styles)
    bar = draw_distance_panel(ax_d, guide, styles)
    # The error axis (b) and (c) share: symmetric about the truth, out past
    # the line for the headlines' 2 places and every mark in (c); the
    # noisiest tails of (b) (near the 0.5th and 99.5th percentiles) may run
    # off it
    error_half_height = max(1.6 * HEADLINE_TOLERANCE,
                            1.15 * max(np.abs(guide.at_guide).max(),
                                       abs(guide.bias) + guide.spread,
                                       guide.abs_error_95,
                                       NORMAL_95 * guide.rms))
    ax_b.set_ylim(-error_half_height, error_half_height)
    ax_c.set_ylim(-error_half_height, error_half_height)
    # The reporting lines across both
    draw_reporting_lines(ax_b)
    draw_reporting_lines(ax_c)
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


def size_label(n_members):
    """An ensemble size as a label: 3,000 or 30,000 in full, a million or
    more as 1e6."""
    if n_members < 1e6:
        return f'{n_members:,.0f}'
    return f'{n_members:.0e}'.replace('e+0', 'e').replace('e+', 'e')


def shown_definition(study):
    """The warming definition figures 1 and 3 show, SHOWN_DEFINITION if
    the study has it (else its first), and its study year.

    study: one configuration's study (see sampling_sensitivity.folder_study)
    Returns (definition, year), e.g. ('ANNUAL', 2025).
    """
    definitions = list(study['statistics']['definition'].values)
    definition = (SHOWN_DEFINITION if SHOWN_DEFINITION in definitions
                  else definitions[0])
    year = int(study['quantiles']['year'].sel(definition=definition))
    return definition, year


def shown_variables(statistics):
    """The variables figures 1 and 3 show, in SHOWN_VARIABLES' order: those
    the statistics have."""
    return [variable for variable in SHOWN_VARIABLES
            if variable in statistics['output_variable'].values]


def draw_convergence_panel(ax, error, line_sizes, population):
    """One panel of figure 1 or 4 (a): one variable, each design's error
    against N, a dot at each size, with the fits.

    ax: the axes
    error: each group's error, in K, along group, with its design and
        n_members along group: figure 1's 1.96 x RMS at one temperature
        percentile, or figure 4's mean W1
    line_sizes: the sizes the fits are drawn over, (sizes,)
    population: A, the complete ensemble's members (the `all` run's), where a
        design drawn without replacement reaches zero error; infinite if
        the study has no `all` run
    Returns each design's c (see sampling_sensitivity.root_n_scale), for
    the fitted designs it has: {design: c}.
    """
    scales = {}
    for design in dict.fromkeys(error['design'].values):
        # The design's groups, smallest N first: along group
        is_design = (error['design'] == design).values
        design_error = error.isel(group=is_design).sortby('n_members')
        # Its sizes, and its error at each: (sizes,) each
        sizes = design_error['n_members'].values
        values = design_error.values
        colour = DESIGN_COLOURS.get(design, GUIDE_COLOUR)
        # A dot at each size studied
        ax.plot(sizes, values, color=colour, ls='none', marker='o', ms=4.5,
                zorder=4)
        # A design not fitted: its dots joined, thinly, dashed
        if design not in ROOT_N_DESIGNS:
            ax.plot(sizes, values, color=colour, lw=1, ls=DESIGN_LINE,
                    zorder=3)
            continue
        # A fitted design: the population it draws from
        drawn_from = sampling_sensitivity.fit_population(design, population)
        # Its line, c sqrt(1/N - 1/A), over the sizes up to A (where,
        # without replacement, it reaches 0)
        scale = sampling_sensitivity.root_n_scale(sizes, values, drawn_from)
        fit_sizes = line_sizes[line_sizes < drawn_from]
        ax.plot(fit_sizes, scale * np.sqrt(1 / fit_sizes - 1 / drawn_from),
                color=colour, lw=STATISTIC_WIDTH, ls=DESIGN_LINE, zorder=3)
        scales[design] = scale
    return scales


def write_fit_comparison(ax, scales):
    """Write, in a panel's lower left, how the second of COMPARED_DESIGNS
    compares with the first, from their fits: '↔ ×4.1' (the members it
    needs for the same error, as a multiple of the first's) over '↕ ×2.0'
    (its error at the same N, as a multiple of the first's).

    ax: the axes
    scales: each fitted design's c (see draw_convergence_panel)

    The fits fall as 1/sqrt(N), so they're parallel on log-log axes (but
    near the complete ensemble, where latin's falls to zero): the gap between
    them is the same at every size, and the two numbers are one, the
    members' multiple being the square of the error's. Nothing is written
    if the panel lacks either design.
    """
    first, second = COMPARED_DESIGNS
    if first not in scales or second not in scales:
        return
    # The second's error as a multiple of the first's, at any N
    error_ratio = scales[second] / scales[first]
    # On a white backing, so a reporting line behind it doesn't strike
    # through it
    ax.text(0.03, 0.05, f'↔ ×{error_ratio ** 2:.1f}\n↕ ×{error_ratio:.1f}',
            transform=ax.transAxes, ha='left', va='bottom',
            linespacing=1.4, zorder=6,
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5},
            **NOTE)


def figure_convergence(study, inputs, ensemble, variables, years):
    """Figure 1: how fast each design's error at the marked temperature
    percentiles falls as the ensemble grows, and so the members it needs to
    report a value to a given number of decimal places.

    study:
        one configuration's study (see sampling_sensitivity.folder_study)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every size study, like figure 0. It needs about 20
    seeds per (design, N) to be steady, and `all` for errors against the
    truth; without `all` the errors are relative to the mean of the
    largest N, whose groups are then left out (see
    sampling_sensitivity.compared_groups).

    WHAT IT SHOWS: SHOWN_DEFINITION (the single year's value) at its
    study year.
        Rows: the 5th, 50th and 95th temperature percentiles
            (MARKED_PERCENTILES), named once, left of each row, in dark
            ink.
        Columns: the variables (SHOWN_VARIABLES the study has),
            named once, above each column, in the variable's colour
            (plot_style.VAR_COLOURS), as in every GWI figure.
        x: the ensemble size N, log.
        y: 1.96 x RMS of the error at that temperature percentile across
           the seeds, in K, log: if the errors are normal, 95% of runs of
           that design and size are within it of the truth (the dashed
           bracket in figure 0 (c), half its height). Marked at the
           reporting tolerances.
        One colour per design (DESIGN_COLOURS): a dot at each size
        studied; for latin and mc (ROOT_N_DESIGNS), a dashed line fitted
        through the dots that falls as 1/sqrt(N) (latin's reaching zero at
        the complete ensemble, as it draws without replacement; see
        sampling_sensitivity.root_n_scale); for cube, the dots joined,
        dashed (its error falls about as N^-1/8, since a cube of N has only
        N^1/4 different members of each source).
        The thin grey lines: the error a value reported to 0, 1, 2, ...
        decimal places can bear and still be stable, half its last digit
        (see draw_reporting_lines).
        Lower left of each panel: mc against latin from the fits, ↔ the
        members mc needs for the same error and ↕ its error at the same N,
        each as a multiple of latin's (see write_fit_comparison).
    ITS POINT: a map of the members each design needs, for each variable
    and percentile, to report to a given number of decimal places: where
    its line falls below that line; and latin's gain over random sampling (mc),
    ↔ and ↕. The map is for this configuration: other inputs or regressed
    variables move the lines.
    """
    # What is compared, and the definition shown (SHOWN_DEFINITION if the
    # study has it)
    statistics, left_out = (study['compared_statistics'],
                             study['left_out_size'])
    definition, year = shown_definition(study)
    output_variables = shown_variables(statistics)
    population = study['population']
    # The sizes studied, and the lines' sizes, a little beyond them
    sizes = np.unique(statistics['n_members'].values)
    line_sizes = np.geomspace(sizes.min() / 1.5, sizes.max() * 1.5, 200)
    # The seeds per group, e.g. 5 (for the footer)
    n_seeds = int(statistics['n_seeds'].min())

    # The error axis's limits, from just below the smallest error drawn
    # to just above the largest: (groups x variables x percentiles,)
    plotted_errors = NORMAL_95 * statistics['rms'].sel(
        definition=definition, output_variable=output_variables,
        percentile=list(MARKED_PERCENTILES)).values.ravel()
    plotted_errors = plotted_errors[np.isfinite(plotted_errors)
                                    & (plotted_errors > 0)]
    error_limits = (plotted_errors.min() / 2, plotted_errors.max() * 2)

    # A panel for each temperature percentile (row) and variable (column).
    # Room above for the title and the summary, and below for the key and
    # the footer
    n_rows, n_columns = len(MARKED_PERCENTILES), len(output_variables)
    fig = plt.figure(figsize=(16, 11.5))
    plt.subplots_adjust(left=0.1, right=0.955, top=0.82, bottom=0.17,
                        hspace=0.12, wspace=0.10)
    for row, level in enumerate(MARKED_PERCENTILES):
        for column, variable in enumerate(output_variables):
            ax = plt.subplot2grid((n_rows, n_columns), (row, column))
            # This variable's statistics at this temperature percentile:
            # along group
            panel_statistics = statistics.sel(definition=definition,
                                              output_variable=variable,
                                              percentile=level)
            # The designs: dots, and their fits
            scales = draw_convergence_panel(
                ax, NORMAL_95 * panel_statistics['rms'], line_sizes,
                population)
            write_fit_comparison(ax, scales)
            # The axes: log-log, the same in every panel; x marked at the
            # powers of ten
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(line_sizes[0], line_sizes[-1])
            ax.set_ylim(error_limits)
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
            # The reporting lines, named right of the last column
            draw_reporting_lines(ax, named=column == n_columns - 1)
            # Marks written only on the left column and the bottom row
            ax.tick_params(labelleft=column == 0,
                           labelbottom=row == n_rows - 1)
            # The variable above the top row, in its colour
            if row == 0:
                ax.set_title(variable, fontsize='x-large', fontweight='bold',
                             color=plot_style.VAR_COLOURS.get(
                                 variable, TRUTH_COLOUR))
            # The temperature percentile left of the row
            if column == 0:
                ax.set_ylabel(f'{level}th percentile', fontsize='x-large',
                              fontweight='bold', color=TRUTH_COLOUR)
    # The axes' names, once each, across the figure
    fig.text(0.53, 0.125, 'Ensemble size, N (members, log)', ha='center',
             fontweight='normal')
    fig.text(0.018, 0.5, '1.96 × RMS of the error at that temperature '
             'percentile across the seeds (K, log):\n95% of runs are '
             'within it of the truth', rotation=90, va='center',
             ha='center', fontweight='normal')

    # The title, and a plain-words summary under it
    designs = list(dict.fromkeys(statistics['design'].values))
    left_note = (f' The largest N ({size_label(left_out)}) is the '
                 'reference, so isn\'t shown.' if left_out else '')
    first, second = COMPARED_DESIGNS
    unfitted_designs = [design for design in designs
                        if design not in ROOT_N_DESIGNS]
    unfitted_note = (f'Dots joined, dashed: {", ".join(unfitted_designs)}. '
                     if unfitted_designs else '')
    add_header(
        fig, 0.1,
        'The members each design needs, for each number of decimal places '
        'reported',
        f'{definition}, {year}: {", ".join(designs)}, {n_seeds} or more '
        f'seeds per size, against {study["reference_label"]}.{left_note}\n'
        'Dots: how close a run\'s pth temperature percentile gets to the '
        'true one, as 1.96 × RMS of its error across the seeds (95% of '
        'runs are within it). Dashed: fits falling as 1/√N\n'
        f'({first}\'s reaching zero at the complete ensemble). {unfitted_note}'
        'Grey lines: the error a value reported to d decimal places can bear, '
        'half its last digit;\n'
        f'a design needs about the N where its line falls below one. ↔ and '
        f'↕: from the fits, the members {second} needs for the same error, '
        f'and its error at the same N, as multiples of {first}\'s.')
    # The key, under the panels, one row: the designs, the tolerances
    entries = [(plt.Line2D([], [], color=DESIGN_COLOURS.get(
                    design, GUIDE_COLOUR),
                    lw=STATISTIC_WIDTH if design in ROOT_N_DESIGNS else 1,
                    ls=DESIGN_LINE, marker='o', ms=4.5),
                design + (' (fit)' if design in ROOT_N_DESIGNS else ''))
               for design in designs]
    entries.append(reporting_entry())
    add_key(fig, entries, y=0.07, ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'{n_seeds} or more seeds per size')
    return save_sampling_figure(fig, 'Convergence', inputs, ensemble,
                                variables, years)


def draw_seed_errors_panel(ax, errors, colour):
    """One panel of figure 2: each seed's error at every temperature
    percentile, thin and transparent, and their mean (the bias), in full,
    over zero error, the truth.

    ax: the axes
    errors: one design and size's runs' errors, in K, (run, percentile)
    colour: the design's colour
    """
    levels = errors['percentile'].values
    # The truth
    draw_truth_line(ax)
    # Each seed's curve, thin and transparent
    for seed_errors in errors.values:
        ax.plot(levels, seed_errors, color=colour, alpha=SEED_ALPHA, lw=0.8,
                zorder=3)
    # Their mean, the bias, in full
    ax.plot(levels, errors.mean('run').values, color=colour,
            lw=STATISTIC_WIDTH, zorder=4)


def figure_error_profiles(study, inputs, ensemble, variables, years):
    """Figure 2: each seed's error at every temperature percentile, for
    each design and size, so the bias (the seeds' mean) can be told from
    the noise (their scatter about it), and the tails seen to settle last.

    study:
        one configuration's study (see sampling_sensitivity.folder_study)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every size study, like figures 0, 1 and 3, with
    the same groups (see sampling_sensitivity.compared_groups). It needs
    several seeds per (design, N), and `all` to show a bias against the
    truth (with a relative reference, a bias every run shares can't be
    seen).

    WHAT IT SHOWS: GUIDE_VARIABLE (Ant) in SHOWN_DEFINITION (the single
    year's value) at its study year.
        Rows: one per design, named on the left in its colour.
        Panels along a row: every PROFILE_STEP-th size the design ran,
            smallest first, each titled with its N (the designs' sizes
            differ: cube's are k^4).
        x: the temperature percentile, p, from 0.5 to 99.5, as figure 3.
        y: the signed error, Q_run(p) - Q_reference(p), in K, linear,
           each panel from -1.1 to +1.1 times its largest |error| (the
           errors shrink 100-fold across a row), with the reporting
           tolerances in view as thin grey lines.
        Thin, transparent, in the design's colour: each seed's error
        (figure 0 (b)'s grey curves); full: their mean, the bias. The dark
        line: zero error, the truth. The dotted verticals: the 5th, 50th
        and 95th.
    ITS POINT: where the mean sits off zero, the design is biased (cube,
    from its few members of each source); where the seeds scatter evenly
    about zero, the error is noise, which more members shrink. The seeds
    fan out at the tails at every size: the tails settle last.
    """
    # What is compared, and the definition and variable shown
    statistics, left_out = (study['compared_statistics'],
                             study['left_out_size'])
    definition, year = shown_definition(study)
    variable = (GUIDE_VARIABLE if GUIDE_VARIABLE in statistics[
        'output_variable'].values else statistics['output_variable'][0])
    designs = list(dict.fromkeys(statistics['design'].values))
    # Each design's sizes shown, smallest first: {design: [N, ...]}
    shown_sizes = {
        design: sorted(set(statistics['n_members'].values[
            statistics['design'].values == design]))[::PROFILE_STEP]
        for design in designs}
    n_columns = max(len(sizes) for sizes in shown_sizes.values())
    # Every run's errors for that variable and definition, over the
    # percentiles drawn: (run, percentile)
    low, high = sampling_sensitivity.W1_LEVELS
    errors = study['errors'].sel(definition=definition,
                                 output_variable=variable,
                                 percentile=slice(low, high))
    # The seeds per group, e.g. 5 (for the footer)
    n_seeds = int(statistics['n_seeds'].min())

    # A panel for each design (row) and size shown (column)
    fig = plt.figure(figsize=(17, 2.6 * len(designs) + 4))
    for row, design in enumerate(designs):
        colour = DESIGN_COLOURS.get(design, GUIDE_COLOUR)
        for column, size in enumerate(shown_sizes[design]):
            ax = plt.subplot2grid((len(designs), n_columns), (row, column))
            # This design and size's runs' errors: (run, percentile)
            in_panel = ((errors['design'] == design)
                        & (errors['n_members'] == size)).values
            panel_errors = errors.isel(run=in_panel)
            draw_seed_errors_panel(ax, panel_errors, colour)
            # The y-axis: symmetric about zero, a little past the largest
            # error; the reporting tolerances in view
            largest_error = float(np.abs(panel_errors.values).max())
            ax.set_ylim(-1.1 * largest_error, 1.1 * largest_error)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            draw_reporting_lines(ax, marked=False)
            # The x-axis: the temperature percentile, marked every 20,
            # named under the last row
            ax.set_xlim(0, 100)
            ax.set_xticks(range(0, 101, 20))
            draw_marked_percentiles([ax])
            ax.set_title(f'N = {size_label(size)}', loc='left',
                         fontsize='medium', fontweight='bold',
                         color=TRUTH_COLOUR)
            if row == len(designs) - 1:
                ax.set_xlabel('Temperature percentile, p',
                              fontweight='normal')
            # The design, left of its row, in its colour
            if column == 0:
                ax.set_ylabel(design, fontsize='x-large', fontweight='bold',
                              color=colour)
    plt.subplots_adjust(left=0.08, right=0.985,
                        top=1 - 2.2 / (2.6 * len(designs) + 4),
                        bottom=1.7 / (2.6 * len(designs) + 4),
                        hspace=0.35, wspace=0.3)
    fig.text(0.015, 0.5, 'Error at that temperature percentile, '
             'Q_run(p) - Q_ref(p) (K)', rotation=90, va='center',
             fontweight='normal')

    # The title, and a plain-words summary under it
    left_note = (f' The largest N ({size_label(left_out)}) is the '
                 'reference, so isn\'t shown.' if left_out else '')
    add_header(
        fig, 0.08,
        'Bias against noise: each seed\'s error at every temperature '
        'percentile',
        f'{variable}, {definition}, {year}: {", ".join(designs)}, '
        f'{n_seeds} or more seeds per size, against '
        f'{study["reference_label"]}.{left_note}\n'
        'Thin: each seed\'s error, its pth temperature percentile less the '
        'reference\'s, as in figure 0 (b). Thick: their mean, the bias. '
        'Dark: zero error, the truth.\nWhere the mean sits off zero, the '
        'design is biased; where the seeds scatter about zero, the error is '
        'noise, which more members shrink.\nEach panel has its own scale. '
        'Grey lines: the reporting tolerances in view (½ × 10⁻ᵈ K). '
        'Dotted: the 5th, 50th and 95th.')
    # The key, under the panels, one row
    first_colour = DESIGN_COLOURS.get(designs[0], GUIDE_COLOUR)
    entries = [
        (plt.Line2D([], [], color=first_colour, alpha=SEED_ALPHA, lw=0.8),
         'Each seed (in its design\'s colour)'),
        (plt.Line2D([], [], color=first_colour, lw=STATISTIC_WIDTH),
         'Their mean, the bias'),
        (plt.Line2D([], [], color=TRUTH_COLOUR, lw=TRUTH_WIDTH),
         'Zero error, the truth'),
        reporting_entry(),
    ]
    add_key(fig, entries, y=0.6 / (2.6 * len(designs) + 4),
            ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'{n_seeds} or more seeds per size')
    return save_sampling_figure(fig, 'Error-Profiles', inputs, ensemble,
                                variables, years)


def size_colours(colour, n_sizes):
    """A design's colour for each of its sizes in figure 3, from pale (the
    smallest N) to the full colour (the largest), mixed with white.

    colour: the design's colour (DESIGN_COLOURS)
    n_sizes: how many sizes it has
    Returns an array (sizes, 3) of RGB colours, smallest N first.
    """
    # The full colour: (3,)
    full_colour = np.array(to_rgb(colour))
    # Each size's share of it, the rest white, palest first: (sizes, 1)
    shares = np.linspace(SIZE_RAMP_PALEST, 1, n_sizes)[:, None]
    return shares * full_colour + (1 - shares)


def fitted_scale_by_percentile(statistics, design, population):
    """A fitted design's c (see sampling_sensitivity.root_n_scale) at
    every temperature percentile.

    statistics: the groups' statistics for one variable and definition:
        (group, percentile)
    design: one of ROOT_N_DESIGNS
    population: A (see sampling_sensitivity.complete_ensemble_size)
    Returns c at every percentile, in K, (percentile,).
    """
    # The design's groups: along group
    is_design = (statistics['design'] == design).values
    design_groups = statistics.isel(group=is_design)
    # Its sizes, and its 1.96 x RMS at each: (sizes,) and (sizes,
    # percentile)
    sizes = design_groups['n_members'].values
    error = NORMAL_95 * design_groups['rms'].transpose(
        'group', 'percentile').values
    # One fit at each percentile
    return sampling_sensitivity.root_n_scale(
        sizes, error, sampling_sensitivity.fit_population(design, population))


def draw_rms_by_percentile_panel(ax, statistics, design):
    """One panel of figure 3: one design's 1.96 x RMS against temperature
    percentile, for one variable, a line for each size.

    ax: the axes
    statistics: the groups' statistics for one variable and definition:
        (group, percentile)
    design: the design
    Returns its sizes, smallest first, (sizes,).
    """
    # The design's groups, smallest N first: along group
    is_design = (statistics['design'] == design).values
    design_groups = statistics.isel(group=is_design)
    design_groups = design_groups.sortby(design_groups['n_members'])
    # Each size's colour, pale to full: (sizes, 3)
    colours = size_colours(DESIGN_COLOURS.get(design, GUIDE_COLOUR),
                           design_groups.sizes['group'])
    levels = design_groups['percentile'].values
    # A line for each size, the largest on top
    for index, colour in enumerate(colours):
        error = NORMAL_95 * design_groups['rms'].isel(group=index).values
        ax.plot(levels, error, color=colour, lw=1,
                zorder=3 + index / len(colours))
    return design_groups['n_members'].values


def members_ratio_by_percentile(statistics, population):
    """↔: the members the second of COMPARED_DESIGNS needs for the same
    error as the first, as a multiple of the first's, at every temperature
    percentile, for one variable, from their fits.

    statistics: the groups' statistics for one variable and definition:
        (group, percentile)
    population: A (see sampling_sensitivity.complete_ensemble_size)
    Returns the multiple at every percentile, (percentile,), e.g. 3.1.

    At each percentile, each design's c comes from its own fit across the
    sizes (as in figure 1), so ↔ is (c_mc / c_latin)^2 there, and ↕, the
    error's multiple at the same N, its square root. 1 is no gain.
    """
    first, second = COMPARED_DESIGNS
    return (fitted_scale_by_percentile(statistics, second, population)
            / fitted_scale_by_percentile(statistics, first, population)) ** 2


def draw_gain_panel(ax, levels, members, colour):
    """One panel of figure 3's last row: ↔ (see
    members_ratio_by_percentile) at every
    temperature percentile, for one variable.

    ax: the axes
    levels: the temperature percentiles, (percentile,)
    members: ↔ at each, (percentile,)
    colour: the variable's colour
    Returns ↔ averaged over GAIN_SPAN (its geometric mean), e.g. 3.1.
    """
    # No gain, a guide
    ax.axhline(1, color=GUIDE_COLOUR, lw=GUIDE_WIDTH, zorder=1)
    # The multiple at every percentile
    ax.plot(levels, members, color=colour, lw=1.2, zorder=3)
    # Its geometric mean over GAIN_SPAN, dotted across that span
    low, high = GAIN_SPAN
    in_gain_span = (levels >= low) & (levels <= high)
    mean_gain = float(np.exp(np.log(members[in_gain_span]).mean()))
    ax.plot([low, high], [mean_gain, mean_gain], color=colour, lw=1.5, ls=':',
            zorder=4)
    # ... and written in the upper left, on a white backing
    ax.text(0.03, 0.95, f'{low}th-{high}th: ↔ ×{mean_gain:.1f}, '
            f'↕ ×{np.sqrt(mean_gain):.1f}',
            transform=ax.transAxes, ha='left', va='top', zorder=6,
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5},
            **NOTE)
    return mean_gain


def figure_error_by_percentile(study, inputs, ensemble, variables, years):
    """Figure 3: where in the distribution the error lives, for each
    design and size, and how much latin gains over mc at each temperature
    percentile.

    study:
        one configuration's study (see sampling_sensitivity.folder_study)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every size study, like figures 0 and 1, with the
    same groups as figure 1 (see sampling_sensitivity.compared_groups).

    WHAT IT SHOWS: SHOWN_DEFINITION (the single year's value) at its
    study year.
        Rows: one per design (in its colour, named left of the row), then,
            if the study has both COMPARED_DESIGNS, latin's gain over mc.
        Columns: the variables (SHOWN_VARIABLES the study has), named
            once, above each column, in the variable's colour.
        x: the temperature percentile, p, from 0.5 to 99.5 (the extreme
           levels, a run's lowest and highest member, are far noisier and
           of no use; sampling_sensitivity.W1_LEVELS).
        A design's rows, y: 1.96 x RMS of the error at that percentile
           across the seeds, in K, log, as figure 1's y-axis; a line for
           each size, in the design's colour, from pale (the smallest N)
           to full (the largest). The thin grey lines: the reporting
           tolerances, as in figure 1.
        The gain row, y: ↔, the members mc needs for the same error, as a
           multiple of latin's (left, log), and ↕ = sqrt(↔), its error at
           the same N (right), at every percentile, from fits like figure
           1's at each one (see members_ratio_by_percentile), in the variable's
           colour; dotted, its geometric mean over GAIN_SPAN, written in
           the upper left; the grey line at 1, no gain.
        The dotted verticals: the 5th, 50th and 95th, figure 1's rows.
    ITS POINT: figure 1 shows three percentiles; this shows them all. The
    error is largest in the tails, where the members are spread out, so
    the tails set the members a whole distribution needs; and latin's gain
    over random sampling isn't the same everywhere: here, where in the
    distribution, and for which variable, it gains most.

    COST: one fit per design, variable and percentile (about 1000 levels
    at QUANTILE_STEP 0.1), each a mean over ~10 sizes: negligible.
    """
    # What is compared, and the definition shown
    statistics, left_out = (study['compared_statistics'],
                             study['left_out_size'])
    definition, year = shown_definition(study)
    output_variables = shown_variables(statistics)
    population = study['population']
    # The definition, and the temperature percentiles drawn: (group,
    # output_variable, percentile)
    low, high = sampling_sensitivity.W1_LEVELS
    statistics = statistics.sel(definition=definition,
                                percentile=slice(low, high))
    designs = list(dict.fromkeys(statistics['design'].values))
    # The gain row, if the study has both designs it compares
    has_gain_row = all(design in designs for design in COMPARED_DESIGNS)
    # The seeds per group, e.g. 5 (for the footer)
    n_seeds = int(statistics['n_seeds'].min())

    # The designs' error axis's limits, from just below the smallest error
    # to just above the largest: (group x variable x percentile,)
    plotted_errors = NORMAL_95 * statistics['rms'].sel(
        output_variable=output_variables).values.ravel()
    plotted_errors = plotted_errors[np.isfinite(plotted_errors)
                                    & (plotted_errors > 0)]
    error_limits = (plotted_errors.min() / 2, plotted_errors.max() * 2)
    # The gain row's ↔ for each variable, and its axis's marks: doublings,
    # from 1 to above the largest: {variable: (percentile,)}, [1, 2, 4 ...]
    if has_gain_row:
        members_ratio = {variable: members_ratio_by_percentile(
                             statistics.sel(output_variable=variable),
                             population)
                         for variable in output_variables}
        gain_axis_top = 1.3 * max(values.max()
                                  for values in members_ratio.values())
        doublings = [2 ** power
                     for power in range(int(np.log2(gain_axis_top)) + 1)]

    # A panel for each design and the gain row (rows) and variable
    # (column). Room above for the title and the summary, and below for
    # the key and the footer
    n_rows, n_columns = len(designs) + has_gain_row, len(output_variables)
    height = 2.9 * n_rows + 4
    fig = plt.figure(figsize=(16, height))
    plt.subplots_adjust(left=0.1, right=0.945, top=1 - 2.6 / height,
                        bottom=1.7 / height, hspace=0.12, wspace=0.10)
    sizes = {}
    mean_gain = {}
    for column, variable in enumerate(output_variables):
        # This variable's statistics: (group, percentile)
        variable_statistics = statistics.sel(output_variable=variable)
        colour = plot_style.VAR_COLOURS.get(variable, TRUTH_COLOUR)
        for row in range(n_rows):
            ax = plt.subplot2grid((n_rows, n_columns), (row, column))
            if row < len(designs):
                # A design's row: a line for each size, on the designs'
                # error axis, with the reporting lines named right of the
                # last column
                design = designs[row]
                sizes[design] = draw_rms_by_percentile_panel(
                    ax, variable_statistics, design)
                ax.set_yscale('log')
                ax.set_ylim(error_limits)
                draw_reporting_lines(ax, named=column == n_columns - 1)
                if column == 0:
                    ax.set_ylabel(design, fontsize='x-large',
                                  fontweight='bold',
                                  color=DESIGN_COLOURS.get(design,
                                                           GUIDE_COLOUR))
            else:
                # The gain row: ↔ on a log axis marked at doublings, ↕ on
                # the right of the last column
                mean_gain[variable] = draw_gain_panel(
                    ax, variable_statistics['percentile'].values,
                    members_ratio[variable], colour)
                ax.set_yscale('log')
                ax.set_ylim(0.7, gain_axis_top)
                ax.set_yticks(doublings, [f'{mark:g}' for mark in doublings])
                ax.yaxis.set_minor_locator(NullLocator())
                ax.grid(False)
                if column == 0:
                    ax.set_ylabel(f'{COMPARED_DESIGNS[0]}\'s gain',
                                  fontsize='x-large', fontweight='bold',
                                  color=TRUTH_COLOUR)
                if column == n_columns - 1:
                    right_axis = ax.secondary_yaxis(
                        'right', functions=(np.sqrt, np.square))
                    right_marks = [np.sqrt(mark) for mark in doublings]
                    right_axis.set_yticks(right_marks,
                                          [f'{mark:.2g}'
                                           for mark in right_marks])
                    right_axis.yaxis.set_minor_locator(NullLocator())
                    right_axis.set_ylabel(
                        f'↕ {COMPARED_DESIGNS[1]}\'s error at the same N, '
                        f'× {COMPARED_DESIGNS[0]}\'s', fontweight='normal')
            # The x-axis: the temperature percentile, marked every 20; the
            # marked percentiles dotted, named above the top row
            ax.set_xlim(0, 100)
            ax.set_xticks(range(0, 101, 20))
            draw_marked_percentiles([ax], ax if row == 0 else None)
            # Marks written only on the left column and the bottom row
            ax.tick_params(labelleft=column == 0,
                           labelbottom=row == n_rows - 1)
            # The variable above the top row, in its colour
            if row == 0:
                ax.set_title(variable, fontsize='x-large', fontweight='bold',
                             color=colour, pad=18)
            # The positions of the first and last design rows, for the
            # axes' names
            if column == 0 and row == 0:
                first_box = ax.get_position()
            if column == 0 and row == len(designs) - 1:
                last_box = ax.get_position()
            if column == 0 and row == n_rows - 1:
                bottom_box = ax.get_position()
    # The axes' names: the error's across the designs' rows, the gain's
    # beside its row, the temperature percentile under the last row
    fig.text(0.018, (first_box.y1 + last_box.y0) / 2, '1.96 × RMS of the '
             'error at that temperature percentile across the seeds (K, '
             'log):\n95% of runs are within it of the truth', rotation=90,
             va='center', ha='center', fontweight='normal')
    if has_gain_row:
        fig.text(0.018, (bottom_box.y0 + bottom_box.y1) / 2,
                 f'↔ {COMPARED_DESIGNS[1]}\'s members for\nthe same error, '
                 f'× {COMPARED_DESIGNS[0]}\'s', rotation=90, va='center',
                 ha='center', fontweight='normal')
    fig.text(0.53, bottom_box.y0 - 0.028, 'Temperature percentile, p',
             ha='center', va='top', fontweight='normal')

    # The title, and a plain-words summary under it
    left_note = (f' The largest N ({size_label(left_out)}) is the '
                 'reference, so isn\'t shown.' if left_out else '')
    gain_note = ''
    if has_gain_row:
        first, second = COMPARED_DESIGNS
        gain_across_variables = float(np.exp(np.mean(np.log(
            list(mean_gain.values())))))
        gain_note = (
            f'\nLast row: the members {second} needs for the same error, '
            f'↔, as a multiple of {first}\'s, at every p, from fits '
            f'falling as 1/√N at each (as figure 1\'s); ↕ = √↔, its error '
            f'at the same N.\nAcross the variables, {GAIN_SPAN[0]}th-'
            f'{GAIN_SPAN[1]}th: ↔ ×{gain_across_variables:.1f}, '
            f'↕ ×{np.sqrt(gain_across_variables):.1f}.')
    add_header(
        fig, 0.1,
        'Where in the distribution the error lives, by design and size',
        f'{definition}, {year}: {", ".join(designs)}, {n_seeds} or more '
        f'seeds per size, against {study["reference_label"]}.{left_note}\n'
        'Each line: one size, N, from pale (smallest) to full (largest), '
        'its 1.96 × RMS across the seeds at every temperature percentile '
        '(95% of runs are within it).\nGrey lines: the error a value '
        'reported to d decimal places can bear, half its last digit. '
        'Dotted: the 5th, 50th and 95th, figure 1\'s rows.' + gain_note)
    # The key, under the panels, one row: each design's sizes, the
    # tolerances
    entries = [(plt.Line2D([], [], color=DESIGN_COLOURS.get(
                    design, GUIDE_COLOUR), lw=2),
                f'{design}: N from {size_label(sizes[design][0])} (pale) '
                f'to {size_label(sizes[design][-1])}')
               for design in designs]
    entries.append(reporting_entry())
    add_key(fig, entries, y=0.6 / height, ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'{n_seeds} or more seeds per size')
    return save_sampling_figure(fig, 'Error-By-Percentile', inputs,
                                ensemble, variables, years)


def mean_distances(study, statistics, definition):
    """Figure 4 (a)'s numbers: the mean across the seeds of W1, for each
    (design, N) group and variable.

    study: the study (see sampling_sensitivity.folder_study)
    statistics: the groups compared (see sampling_sensitivity.compared_groups)
    definition: the definition shown
    Returns a DataArray (group, output_variable), in K, with each group's
    design and n_members along group, as the statistics'.

    WHY THE MEAN, not the 95th percentile across the seeds: the groups
    have different numbers of seeds (here 20, but 5 at the largest N), and
    the 95th percentile of 5 seeds is in effect their largest, which
    estimates a lower level of the spread than the 95th percentile of 20;
    so the points wouldn't be alike from one size to the next, and a fit
    through them would tilt. The mean is the same quantity whatever the
    seeds (and steadier). Like RMS in figure 1, it falls as 1/sqrt(N) (W1
    averages |error| over the percentiles, and each |error|'s mean falls as
    its spread), so it can be fitted the same way.
    """
    # Each run's W1 in the definition shown: (run, output_variable)
    distances = sampling_sensitivity.distribution_distance(
        study['errors'].sel(definition=definition))
    # Each group's mean across its seeds: (output_variable,) each
    by_group = []
    for design, size in zip(statistics['design'].values,
                            statistics['n_members'].values):
        in_group = ((distances['design'] == design)
                    & (distances['n_members'] == size)).values
        by_group.append(distances.isel(run=in_group).mean('run'))
    # Stacked along group, with each group's design and N
    return xr.concat(by_group, dim=statistics['group']).assign_coords(
        design=statistics['design'], n_members=statistics['n_members'])


def figure_design_comparison(study, inputs, ensemble, variables, years):
    """Figure 4: the decision figure. How far each design's whole
    distribution is from the truth as N grows, and the N each design needs
    for each headline value.

    study:
        one configuration's study (see sampling_sensitivity.folder_study)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every size study, like figures 0-3, with the same
    groups (see sampling_sensitivity.compared_groups). It needs about 20
    seeds per (design, N), and `all` for errors against the truth.

    WHAT IT SHOWS: SHOWN_DEFINITION (the single year's value) at its study
    year. Columns: the variables (SHOWN_VARIABLES the study has), named
    above each column in the variable's colour. Both rows on one x-axis:
    the ensemble size N, log.
    (a) The whole distribution. y: the mean across the seeds of W1 (each
        run's mean |error| over the temperature percentiles from 0.5 to
        99.5; figure 0 (d)), in K, log, with the reporting tolerances.
        Drawn as figure 1: a dot for each design and size; for latin and
        mc, a dashed line fitted through them falling as 1/sqrt(N); for
        cube, the dots joined, dashed; lower left, mc's members (↔) and
        error (↕) as multiples of latin's, from the fits (see
        mean_distances, write_fit_comparison).
    (b) The headline values. y: the temperature percentile, p. A dot for
        each design at each headline percentile (5, 17, 50, 83, 95), at
        the N where its 1.96 x RMS falls to the tolerance for
        NEEDED_DECIMALS (3) decimal places (NEEDED_TOLERANCE, 0.0005 K):
        from the 1/sqrt(N) fits for latin and mc, as figure 1 (hollow
        where that is beyond the sizes it ran); read off its dots between
        the sizes either side for cube (see
        sampling_sensitivity.design_members_needed); through
        them, faint, the same at every percentile from 0.5 to 99.5. A
        triangle at the left edge: below the axis (met by the smallest
        size, for cube); at the right: beyond it (not met by the largest,
        for cube).
    ITS POINT: Stage 1's answer. Which design, and how many members, to
    report every headline value to 3 decimal places; and, faintly, how
    much harder the tails are.
    """
    # What is compared, and the definition and variables shown
    statistics, left_out = (study['compared_statistics'],
                             study['left_out_size'])
    definition, year = shown_definition(study)
    output_variables = shown_variables(statistics)
    population = study['population']
    designs = list(dict.fromkeys(statistics['design'].values))
    # Each group's mean across seeds of W1: (group, output_variable)
    distances = mean_distances(study, statistics, definition)
    # Each group's 1.96 x RMS at the percentiles (b) reads: (group,
    # output_variable, percentile)
    low, high = sampling_sensitivity.W1_LEVELS
    error = NORMAL_95 * statistics['rms'].sel(definition=definition,
                                              percentile=slice(low, high))
    headlines = sampling_sensitivity.HEADLINE_PERCENTILES
    # The sizes studied, and the x-axis and fits, a little beyond them
    sizes = np.unique(statistics['n_members'].values)
    line_sizes = np.geomspace(sizes.min() / 1.5, sizes.max() * 1.5, 200)
    x_limits = (line_sizes[0], line_sizes[-1])
    # ... and where (b) marks an N met by the smallest size, or not by the
    # largest: just inside each edge
    edge_positions = (x_limits[0] * 1.15, x_limits[1] / 1.15)
    # The W1 axis's limits, from just below the smallest to just above
    # the largest
    plotted_distances = distances.sel(
        output_variable=output_variables).values.ravel()
    plotted_distances = plotted_distances[np.isfinite(plotted_distances)
                                          & (plotted_distances > 0)]
    distance_limits = (plotted_distances.min() / 2,
                       plotted_distances.max() * 2)
    # The seeds per group, e.g. 5 (for the footer)
    n_seeds = int(statistics['n_seeds'].min())

    # Two rows of a panel per variable: (a) W1, (b) the N needed. Room
    # above for the title and the summary, and below for the key and the
    # footer
    n_columns = len(output_variables)
    fig = plt.figure(figsize=(16, 10.5))
    plt.subplots_adjust(left=0.08, right=0.955, top=0.77, bottom=0.17,
                        hspace=0.2, wspace=0.10)
    for column, variable in enumerate(output_variables):
        # (a): each design's W1 against N, with the fits, as figure 1
        ax = plt.subplot2grid((2, n_columns), (0, column))
        scales = draw_convergence_panel(
            ax, distances.sel(output_variable=variable), line_sizes,
            population)
        write_fit_comparison(ax, scales)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(x_limits)
        ax.set_ylim(distance_limits)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
        draw_reporting_lines(ax, named=column == n_columns - 1)
        ax.tick_params(labelleft=column == 0, labelbottom=False)
        ax.set_title(variable, fontsize='x-large', fontweight='bold',
                     color=plot_style.VAR_COLOURS.get(variable,
                                                      TRUTH_COLOUR))
        if column == 0:
            ax.set_ylabel('(a) Mean across seeds\nof W1 (K, log)')

        # (b): the N each design needs at every temperature percentile,
        # faint, and at the headline ones, a dot each
        ax = plt.subplot2grid((2, n_columns), (1, column))
        for level in headlines:
            # A thin guide along each headline percentile
            ax.axhline(level, color=GUIDE_COLOUR, lw=GUIDE_WIDTH, zorder=1)
        for design in designs:
            colour = DESIGN_COLOURS.get(design, GUIDE_COLOUR)
            # The design's 1.96 x RMS for this variable: (group,
            # percentile)
            is_design = (statistics['design'] == design).values
            design_error = error.sel(output_variable=variable).isel(
                group=is_design)
            # The N needed at every percentile: (percentile,)
            n_needed = sampling_sensitivity.design_members_needed(
                design_error['n_members'].values,
                design_error.transpose('group', 'percentile').values,
                design, NEEDED_TOLERANCE, population)
            # ... faint, broken where it's off the axis (0 or inf
            # included), rather than jumping to an edge
            levels = design_error['percentile'].values
            on_axis = (n_needed > x_limits[0]) & (n_needed < x_limits[1])
            ax.plot(np.where(on_axis, n_needed, np.nan), levels,
                    color=colour, alpha=NEEDED_CURVE_ALPHA, lw=0.8,
                    zorder=2)
            # A dot at each headline percentile: hollow if it's beyond the
            # sizes the design ran (a fit's extrapolation); a triangle at
            # an edge if it's off the axis
            sizes_run = design_error['n_members'].values
            for level in headlines:
                level_index = int(np.argmin(np.abs(levels - level)))
                if n_needed[level_index] <= x_limits[0]:
                    marker, x, face_colour = '<', edge_positions[0], colour
                elif n_needed[level_index] >= x_limits[1]:
                    marker, x, face_colour = '>', edge_positions[1], colour
                else:
                    is_extrapolated = not (sizes_run.min()
                                           <= n_needed[level_index]
                                           <= sizes_run.max())
                    marker, x = 'o', n_needed[level_index]
                    face_colour = 'white' if is_extrapolated else colour
                ax.plot(x, level, color=colour, marker=marker, ms=6,
                        mfc=face_colour, ls='none', zorder=4)
        ax.set_xscale('log')
        ax.set_xlim(x_limits)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
        ax.set_ylim(0, 100)
        ax.set_yticks(headlines, [f'{level}th' for level in headlines])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(False)
        ax.tick_params(labelleft=column == 0)
        if column == 0:
            ax.set_ylabel('(b) Temperature percentile, p:\nN for 1.96 × '
                          f'RMS ≤ {NEEDED_TOLERANCE:g} K')
    # The x-axis's name, once, under the panels
    fig.text(0.515, 0.115, 'Ensemble size, N (members, log)', ha='center',
             fontweight='normal')

    # The title, and a plain-words summary under it
    left_note = (f' The largest N ({size_label(left_out)}) is the '
                 'reference, so isn\'t shown.' if left_out else '')
    first, second = COMPARED_DESIGNS
    add_header(
        fig, 0.08,
        'Which design, and how many members: the whole distribution, and '
        'each headline value',
        f'{definition}, {year}: {", ".join(designs)}, {n_seeds} or more '
        f'seeds per size, against {study["reference_label"]}.{left_note}\n'
        '(a) How far a typical run\'s whole distribution is from the truth: '
        'W1, its mean |error| over the temperature percentiles from 0.5 to '
        '99.5 (figure 0 (d)), the mean across the seeds.\nDashed: fits '
        'falling as 1/√N, as figure 1. ↔ and ↕: the members '
        f'{second} needs for the same W1, and its W1 at the same N, as '
        f'multiples of {first}\'s. Grey lines: the reporting tolerances.\n'
        '(b) The N each design needs to report each headline value to '
        f'{NEEDED_DECIMALS} decimal places: where its 1.96 × RMS falls to '
        f'{NEEDED_TOLERANCE:g} K,\nfrom the fits for {first} and {second} '
        '(hollow: beyond the sizes run), read between the sizes either '
        'side for the rest. Faint: the same at every p.\nA triangle at an '
        'edge: off the axis (for a design read off, met by the smallest '
        'size, or not met by the largest).')
    # The key, under the panels, one row: the designs, the tolerances
    entries = [(plt.Line2D([], [], color=DESIGN_COLOURS.get(
                    design, GUIDE_COLOUR),
                    lw=STATISTIC_WIDTH if design in ROOT_N_DESIGNS else 1,
                    ls=DESIGN_LINE, marker='o', ms=4.5),
                design + (' (fit)' if design in ROOT_N_DESIGNS else ''))
               for design in designs]
    entries.append(reporting_entry())
    add_key(fig, entries, y=0.06, ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'{n_seeds} or more seeds per size')
    return save_sampling_figure(fig, 'Design-Comparison', inputs, ensemble,
                                variables, years)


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
        # Figure 1: how fast each design's error falls
        path = figure_convergence(study, inputs, ensemble, variables, years)
        print(f'  Figure 1, convergence: {path}')
        # Figure 2: bias against noise, each seed's error
        path = figure_error_profiles(study, inputs, ensemble, variables,
                                     years)
        print(f'  Figure 2, error profiles: {path}')
        # Figure 3: where in the distribution the error lives
        path = figure_error_by_percentile(study, inputs, ensemble,
                                          variables, years)
        print(f'  Figure 3, error by percentile: {path}')
        # Figure 4: which design, and how many members
        path = figure_design_comparison(study, inputs, ensemble, variables,
                                        years)
        print(f'  Figure 4, design comparison: {path}')


def figure_release_guidance(guide, inputs, ensemble, variables, years):
    """Figure 5a: how far a release's first L members are from its parent,
    as L grows, for each variable and definition: how many of a release a
    user should take.

    guide:
        one release's guide (see sampling_sensitivity.release_guide)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for every release whose parent has its quantile file,
    from the release and that file alone (one run: the nested order makes
    every first L a prefix of the release, so no extra runs are needed).

    WHAT IT SHOWS: each definition at its study year, against the parent
    (the run's N members), not the truth (stage A's figures give the
    parent's own error).
        Columns: the definitions, named above each.
        Rows: W1 (the mean |error| over the 0.5th-99.5th temperature
            percentiles: the whole distribution), and the largest |error|
            over the 5th-95th (the worst headline value).
        x: L, the release's first members taken, log, from 10 to M.
        y: the measure, in K (K decade-1 for RATES), log, one axis per
           row for every definition, so they can be compared, its bottom
           edge the reporting tolerance just below the lowest line; marked
           at
           the reporting tolerances, unnamed (for RATES, the same numbers
           in K decade-1: a rate reported to d places bears half its last
           digit, as a level does).
        A line per variable (SHOWN_VARIABLES), in its colour; the
        stratification target (e.g. Ant, ANNUAL), heavier and named.
        Dotted, on the W1 row: what L members drawn at random would give,
        on average, c / sqrt(L) (see sampling_sensitivity.
        random_draw_scale).
    ITS POINT: it depicts how wrong the first L released members are, and for
    which variables: the target's line falls far below its random-draw theory
    line (the release is specifically ordered in order to minimise for that);
    the other variables sit near their own random-draw guide lines (they drop
    with the target only as far as they are correlated with it across the
    ensemble). If you need to report to d decimal places, you need roughly the
    L where the required variable's line falls below the line for d.
    """
    definitions = list(guide['years']['definition'].values)
    output_variables = [variable for variable in SHOWN_VARIABLES
                        if variable in guide['distance']['output_variable']]
    target_variable = guide['target'][0] if guide['target'] else None
    # The lines' widths: the target's, heavier, the other variables', and
    # the random-draw guides' (dotted, thick enough for the colour to show)
    target_width, line_width, guide_width = 3.2, 1.5, 1.5
    guide_style = (0, (1, 1.5))
    # Every value in the unit drawn: K, and for the rates K decade-1, the
    # unit warming rates are quoted in (the files' K year-1, x 10): along
    # definition
    unit_scale = xr.where(guide['years']['definition'] == 'RATES', 10, 1)
    distance = guide['distance'] * unit_scale
    largest_gap = guide['largest_gap'] * unit_scale
    random_scale = guide['random_scale'] * unit_scale
    # The rows: each one's name, and its values, (size, definition,
    # output_variable)
    rows = [('Whole distribution:\nW1 (K)', distance),
            ('Worst headline value:\nlargest gap, 5th-95th (K)',
             largest_gap)]
    # The reporting tolerances, coarsest first
    tolerances = [sampling_sensitivity.reporting_tolerance(places)
                  for places in sampling_sensitivity.REPORTED_DECIMALS]

    # A panel for each measure (row) and definition (column). Room above
    # for the title and the summary, and below for the key and the footer
    n_rows, n_columns = len(rows), len(definitions)
    fig = plt.figure(figsize=(16, 9))
    plt.subplots_adjust(left=0.1, right=0.955, top=0.83, bottom=0.18,
                        hspace=0.12, wspace=0.22)
    for row, (row_name, values) in enumerate(rows):
        # Every value the row draws: its lines, and on the top row the
        # random-draw guides at the smallest and largest L
        drawn = values.sel(output_variable=output_variables).values.ravel()
        if row == 0:
            scales = random_scale.sel(
                output_variable=output_variables).values.ravel()
            drawn = np.concatenate([drawn,
                                    scales / np.sqrt(guide['sizes'][0]),
                                    scales / np.sqrt(guide['sizes'][-1])])
        drawn = drawn[np.isfinite(drawn) & (drawn > 0)]
        # The row's y axis, shared by every definition: from the tolerance
        # just below the lowest value drawn (so the bottom edge is a
        # tolerance's line), else the finest, to half again above the
        # highest
        below = [tolerance for tolerance in tolerances
                 if tolerance <= drawn.min()]
        bottom = below[0] if below else tolerances[-1]
        top = 1.5 * drawn.max()

        for column, definition in enumerate(definitions):
            ax = plt.subplot2grid((n_rows, n_columns), (row, column))
            for variable in output_variables:
                colour = plot_style.VAR_COLOURS.get(variable, TRUTH_COLOUR)
                # The stratification target, heavier: the variable it was
                # made for, in its ANNUAL value
                is_target = (variable == target_variable
                             and definition == SHOWN_DEFINITION)
                # The first Ls' values: (size,)
                line = values.sel(definition=definition,
                                  output_variable=variable)
                ax.plot(guide['sizes'], line, color=colour,
                        lw=target_width if is_target else line_width,
                        zorder=4 if is_target else 3)
                # On the top row, the random draw's W1, c / sqrt(L),
                # dotted in the same colour
                if row == 0:
                    scale = float(random_scale.sel(
                        definition=definition, output_variable=variable))
                    ax.plot(guide['sizes'], scale / np.sqrt(guide['sizes']),
                            color=colour, lw=guide_width, ls=guide_style,
                            zorder=2)
                # The target named at its line's right end
                if is_target:
                    ax.text(guide['sizes'][-1], float(line[-1]), 'target  ',
                            ha='right', va='top', color=colour,
                            fontweight='bold', fontsize='small')
            # The axes: log-log, x marked at the powers of ten, y the row's
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(guide['sizes'][0], guide['sizes'][-1])
            ax.set_ylim(bottom, top)
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
            # The reporting lines, unnamed: the axis's marks give their
            # values (in K decade-1 for the rates)
            draw_reporting_lines(ax)
            # Marks written only on the left column and the bottom row
            ax.tick_params(labelbottom=row == n_rows - 1,
                           labelleft=column == 0)
            # The definition and its year above the top row (and the
            # rates' unit)
            if row == 0:
                unit = ' (K decade⁻¹)' if definition == 'RATES' else ''
                year = int(guide['years'].sel(definition=definition))
                ax.set_title(f'{definition}, {year}{unit}',
                             fontsize='large', fontweight='bold',
                             color=TRUTH_COLOUR)
            # The measure left of the row
            if column == 0:
                ax.set_ylabel(row_name, fontsize='large',
                              fontweight='bold', color=TRUTH_COLOUR)
    # The x-axis's name, once, across the figure
    fig.text(0.53, 0.115, 'L, the release\'s first members taken (log)',
             ha='center', fontweight='normal')

    # The title, and a plain-words summary under it
    target_note = (f'stratified on {guide["target"][0]} '
                   f'({SHOWN_DEFINITION}, {guide["target"][1]}), the heavy '
                   'line' if guide['target'] else guide['method'])
    add_header(
        fig, 0.1,
        f'How many of the release\'s {guide["n_release"]:,} members to take',
        f'{guide["release"]} of {guide["parent"]}: {target_note}. Each line: '
        'how far the release\'s first L members are from the whole run '
        '(its parent), for one variable.\n'
        'Top: the whole distribution, W1 (the mean gap between their '
        'temperature percentiles, 0.5th to 99.5th). Bottom: the worst '
        'headline value, the largest gap from the 5th to the 95th.\n'
        'Dotted: L members drawn at random, on average. Grey lines: the '
        'error a value reported to d decimal places can bear; take about '
        'the L where your variable\'s line falls below one.')
    # The key, under the panels, one row: the variables, the target, the
    # guide, the tolerances
    entries = [(plt.Line2D([], [], color=plot_style.VAR_COLOURS.get(
                    variable, TRUTH_COLOUR), lw=line_width), variable)
               for variable in output_variables]
    if guide['target']:
        entries.append((plt.Line2D([], [], color=TRUTH_COLOUR,
                                   lw=target_width),
                        'Stratification target'))
    entries.append((plt.Line2D([], [], color=TRUTH_COLOUR,
                               lw=guide_width, ls=guide_style),
                    'Random draw of L'))
    entries.append(reporting_entry('K (K decade⁻¹ for RATES)'))
    add_key(fig, entries, y=0.065, ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'Release: {guide["parent"]} '
                              f'{guide["release"]}')
    return save_sampling_figure(
        fig, f'ReleaseGuidance-{guide["parent"]}-{guide["release"]}', inputs,
        ensemble, variables, years)


def draw_release_figures(guides):
    """The release step: every release's figure 5a.

    guides:
        the releases' guides (see sampling_sensitivity.
        calculate_release_guides), a dict mapping (inputs, ensemble,
        variables, years) to a list of guides
    Prints each figure's path.
    """
    for (inputs, ensemble, variables, years), folder_guides in guides.items():
        for guide in folder_guides:
            path = figure_release_guidance(guide, inputs, ensemble,
                                           variables, years)
            print(f'  Figure 5a, release guidance: {path}')


def figure_release_fidelity(table, inputs, ensemble, variables, years):
    """Figure 5: how far a release of M members is from its parent, by
    method, against M, beside a direct latin run of M members: which M and
    method to ship.

    table:
        the folder's runs' errors (see sampling_sensitivity.
        release_fidelity)
    inputs, ensemble, variables, years:
        the configuration's labels (see figure_reading_guide)
    Returns the saved figure's path.

    WHEN IT'S DRAWN: for a folder with releases of two or more (method, M),
    from a study recipe (e.g. recipes/paper/release-fidelity), never for a
    single production release (figure 5a covers that).

    WHAT IT SHOWS: SHOWN_DEFINITION at its study year.
        Columns: the variables (SHOWN_VARIABLES).
        Rows: W1 (the whole distribution), and the largest |error| over
            the 5th-95th temperature percentiles (the worst headline
            value), as figure 5a's at L = M.
        x: M, the members released (or run), log.
        y: the measure, in K, log, one axis per row for every variable,
           its bottom edge the reporting tolerance just below the lowest
           value; marked at the reporting tolerances.
        A line per route through its mean across runs (seeds), and at
        each M a pale density of its runs, on its side, rising to the
        right: each release method, solid, against its own
        parent; the direct latin runs of M members, dashed, against the
        study's reference, named from the folder's runs (the table's
        reference column: e.g. the mean of the 40 latin-1e6 parents, or
        the `all` run if there is one).
    ITS POINT: stratifying wins, by far, for the target and little else;
    for the other variables a release is about as good as a random draw,
    and a direct latin run of M members (which balances its inputs) does
    better. If every variable matters, a larger M or a run of its own; if
    only the target, a stratified release of the M where its line falls
    below the tolerance needed.
    """
    # The definition shown, its year, and the variables, routes and Ms
    shown = table[table['definition'] == SHOWN_DEFINITION]
    year = int(shown['year'].iloc[0])
    output_variables = [variable for variable in SHOWN_VARIABLES
                        if variable in set(shown['output_variable'])]
    routes = sorted(set(shown['route']))
    # Each route's colour and line: the release methods' own, solid; the
    # direct latin runs', latin's, dashed (a design, as in figures 1-4)
    route_colours = {'stratified': '#2a9d8f', 'random': '#e09f3e',
                     'direct latin': DESIGN_COLOURS['latin']}
    route_lines = {'direct latin': DESIGN_LINE}
    # How far each density reaches to the right of its M at its peak, in
    # decades of M (the Ms measured are half a decade apart)
    density_reach = 0.4
    # Each route's mean across its runs, at each (M, variable)
    means = shown.groupby(['route', 'n_members', 'output_variable'])[
        ['distance', 'largest_gap']].mean()
    # The rows: each one's name, and the column measured
    rows = [('Whole distribution:\nW1 (K)', 'distance'),
            ('Worst headline value:\nlargest gap, 5th-95th (K)',
             'largest_gap')]
    # The reporting tolerances, coarsest first
    tolerances = [sampling_sensitivity.reporting_tolerance(places)
                  for places in sampling_sensitivity.REPORTED_DECIMALS]

    # A panel for each measure (row) and variable (column). Room above for
    # the title and the summary, and below for the key and the footer
    n_rows, n_columns = len(rows), len(output_variables)
    fig = plt.figure(figsize=(16, 9))
    plt.subplots_adjust(left=0.1, right=0.955, top=0.8, bottom=0.18,
                        hspace=0.12, wspace=0.12)
    for row, (row_name, measure) in enumerate(rows):
        # The row's y axis, shared by every variable: from the tolerance
        # just below the lowest value (so the bottom edge is a tolerance's
        # line), else the finest, to half again above the highest
        drawn = shown.loc[shown['output_variable'].isin(output_variables),
                          measure].values
        drawn = drawn[drawn > 0]
        below = [tolerance for tolerance in tolerances
                 if tolerance <= drawn.min()]
        bottom = below[0] if below else tolerances[-1]
        top = 1.5 * drawn.max()

        for column, variable in enumerate(output_variables):
            ax = plt.subplot2grid((n_rows, n_columns), (row, column))
            for route in routes:
                colour = route_colours.get(route, TRUTH_COLOUR)
                runs = shown[(shown['route'] == route)
                             & (shown['output_variable'] == variable)]
                for n_members in sorted(set(runs['n_members'])):
                    # The runs' values at this M, as powers of ten (the
                    # axis is log): (runs,)
                    logs = np.log10(runs.loc[runs['n_members'] == n_members,
                                             measure].values)
                    # Their density: a kernel density estimate (scipy's
                    # gaussian_kde, a normal curve around each value, summed;
                    # its width by Scott's rule), on a grid reaching half
                    # the values' range past each end: (grid,)
                    padding = 0.5 * (logs.max() - logs.min())
                    grid = np.linspace(logs.min() - padding,
                                       logs.max() + padding, 200)
                    density = gaussian_kde(logs)(grid)
                    # ... drawn on its side, rising to the right from M, its
                    # peak density_reach decades out: pale, with its edge
                    reach = n_members * 10 ** (density_reach * density
                                               / density.max())
                    ax.fill_betweenx(10 ** grid, n_members, reach,
                                     color=colour, alpha=0.12, lw=0,
                                     zorder=2)
                    ax.plot(reach, 10 ** grid, color=colour, alpha=0.5,
                            lw=0.6, zorder=2)
                # The mean across the runs at each M, a dot each and a line
                # through them
                route_means = means.loc[route].xs(variable,
                                                  level='output_variable')
                ax.plot(route_means.index, route_means[measure],
                        color=colour, ls=route_lines.get(route, '-'),
                        lw=STATISTIC_WIDTH, marker='o', ms=4.5, zorder=3)
            # The axes: log-log, x marked at the powers of ten, y the row's
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_ylim(bottom, top)
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=20))
            # The reporting lines, unnamed: the axis's marks give their
            # values
            draw_reporting_lines(ax)
            # Marks written only on the left column and the bottom row
            ax.tick_params(labelbottom=row == n_rows - 1,
                           labelleft=column == 0)
            # The variable above the top row, in its colour
            if row == 0:
                ax.set_title(variable, fontsize='x-large', fontweight='bold',
                             color=plot_style.VAR_COLOURS.get(variable,
                                                              TRUTH_COLOUR))
            # The measure left of the row
            if column == 0:
                ax.set_ylabel(row_name, fontsize='large',
                              fontweight='bold', color=TRUTH_COLOUR)
    # The x-axis's name, once, across the figure
    fig.text(0.53, 0.115, 'M, the members released (or run) (log)',
             ha='center', fontweight='normal')

    # The title, and a plain-words summary under it
    # What the direct runs are measured against, as the study names it
    # from the folder's runs (e.g. 'mean of the largest N (latin-1000000 ×
    # 40); errors relative to it')
    direct = shown[shown['route'] == 'direct latin']
    direct_note = (f' Dashed: a run of its own of M members (latin), '
                   f'against {direct["reference"].iloc[0]}.'
                   if len(direct) else '')
    # The runs (seeds) each route has at each M, at most, e.g. 20
    n_runs = (shown.groupby(['route', 'n_members'])['run'].nunique()
              .groupby('route').max())
    run_note = ', '.join(f'{route} {n_runs[route]}' for route in routes)
    add_header(
        fig, 0.1,
        'Which release to ship: how many members, and how they are chosen',
        f'{SHOWN_DEFINITION}, {year}. Runs at each M: {run_note}. Each '
        'line: the mean across the runs; each pale shape, how the runs '
        'spread at that M (their density, on its side).\n'
        'Solid: a release of M members from a larger run (its parent), '
        f'against that parent.{direct_note}\n'
        'Top: the whole distribution, W1 (the mean gap between the '
        'temperature percentiles, 0.5th to 99.5th). Bottom: the worst '
        'headline value, the largest gap from the 5th to the 95th.\n'
        'Grey lines: the error a value reported to d decimal places can '
        'bear; a route meets d places at the M where its line falls below '
        'the line for d.')
    # The key, under the panels, one row: the routes, the tolerances
    entries = [(plt.Line2D([], [], color=route_colours.get(route,
                                                          TRUTH_COLOUR),
                           ls=route_lines.get(route, '-'),
                           lw=STATISTIC_WIDTH, marker='o', ms=4.5),
                route if route == 'direct latin' else f'{route} release')
               for route in routes]
    entries.append(reporting_entry())
    add_key(fig, entries, y=0.065, ncol=len(entries))
    # The configuration, at the foot
    gr.add_configuration_text(fig, inputs, ensemble, variables, years,
                              extra=f'Runs at each M: {run_note}')
    return save_sampling_figure(fig, 'ReleaseFidelity', inputs, ensemble,
                                variables, years)


def draw_release_fidelity_figures(tables):
    """The release-fidelity step: every study's figure 5.

    tables:
        the folders' tables (see sampling_sensitivity.
        calculate_release_fidelity), a dict mapping (inputs, ensemble,
        variables, years) to a table
    Prints each figure's path.
    """
    for (inputs, ensemble, variables, years), table in tables.items():
        path = figure_release_fidelity(table, inputs, ensemble, variables,
                                       years)
        print(f'  Figure 5, release fidelity: {path}')
