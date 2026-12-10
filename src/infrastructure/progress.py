"""A progress bar for long loops, redrawn in place.

After each piece of work a loop redraws one line: how far it has got, as a
bar and a percentage, the time so far, and the time it expects to take
still. E.g., for the single-year definition of a large run:

      [████░░░░░░]  41%    72 of 176 years   1 min 12 s so far, ~1 min 44 s to go

so a run that seems stuck can be told from one that is slow. The line is
redrawn with a carriage return (back to its start, no new line), and ended
with a new line when the work is done.

IN A LOG FILE (Slurm's, or tee's in direct mode) every redraw is kept, on
the one line, separated by carriage returns: cat, tail and tail -f show it
as a terminal does (the bar moving, then its last state), and grep finds
it; less and editors show each carriage return as ^M. So inside a Slurm
job, where nobody watches it redraw, the bar is redrawn only each time
another SLURM_STEP of the work is done (at most 21 redraws, ~2 kB, per
loop), not after every piece; in direct mode, after every piece.

Also timed, for a step with no loop to show: one line once it's done, e.g.

    with progress.timed('Stage B, constraining'):
        ...

prints 'Stage B, constraining ... took 12 s'.

How it's used (see summaries.windowed_percentiles):

    tracker = progress.Progress(total=176, unit='years')
    for block in blocks:
        ...
        tracker.advance(len(block))

The lines are printed with flush=True, so they reach the log as they happen
(gwi.py also makes its output line-buffered; see gwi.main).
"""
import contextlib
import os
import time


# Inside a Slurm job, redraw the bar only each time this fraction more of
# the work is done (every 5%): enough for tail -f to show it moving, few
# enough to keep the log short
SLURM_STEP = 0.05

# The bar's width, in characters, one per tenth
BAR_WIDTH = 10

# How far each line is indented, under the heading of the step it reports on
INDENT = '      '


def format_duration(seconds):
    """A duration in words, to the second: e.g. '8 s', '1 min 12 s', '2 h 05
    min'.

    seconds: the duration, in seconds
    """
    # Whole seconds, then minutes and hours
    seconds = int(round(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours} h {minutes:02d} min'
    if minutes:
        return f'{minutes} min {seconds:02d} s'
    return f'{seconds} s'


class Progress:
    """Reports how far a loop has got, on one line redrawn after each piece
    of work.

    total: how much work there is, e.g. 176 (years)
    unit: what the work is counted in, e.g. 'years'
    """

    def __init__(self, total, unit):
        self.total = total
        self.unit = unit
        # The work done so far, and when it started
        self.done = 0
        self.start = time.perf_counter()
        # The longest line drawn so far, in characters (a shorter line is
        # padded to it, to cover the end of the longer one under it)
        self.width = 0
        # How much more must be done before the next redraw: inside a Slurm
        # job (it sets SLURM_JOB_ID), SLURM_STEP of it; else none
        self.step = SLURM_STEP if 'SLURM_JOB_ID' in os.environ else 0.0
        # The fraction done at the last redraw (none yet)
        self.drawn = None

    def advance(self, amount):
        """Count another amount of work done, and redraw the line: back to
        its start with a carriage return, and on to a new line once the
        work is done.

        amount: the work just done, in the tracker's unit, e.g. 24 (years)
        """
        self.done += amount
        fraction = self.done / self.total if self.total else 1.0
        # Redraw the first time, at the end, and once another step is done
        if not (self.drawn is None or fraction >= 1
                or fraction >= self.drawn + self.step):
            return
        self.drawn = fraction
        # The line, padded to cover any longer one drawn before it
        line = self.line(fraction)
        self.width = max(self.width, len(line))
        # ... over the last one; a new line after it at the end
        print('\r' + line.ljust(self.width),
              end='\n' if fraction >= 1 else '', flush=True)

    def line(self, fraction):
        """The progress line, for the fraction done: bar, percentage, work
        done, time so far, and time to go (by the rate so far).

        fraction: the fraction done, 0 to 1
        """
        # The time so far, and the time to go if the rest goes at the same
        # rate
        elapsed = time.perf_counter() - self.start
        to_go = elapsed * (1 - fraction) / fraction if fraction else 0.0
        # The bar: one full block per tenth done
        filled = int(fraction * BAR_WIDTH)
        bar = '█' * filled + '░' * (BAR_WIDTH - filled)
        timing = (f'{format_duration(elapsed)} so far'
                  + (f', ~{format_duration(to_go)} to go'
                     if fraction < 1 else ''))
        # The work done, right-aligned to the total's width, so the lines'
        # columns line up
        width = len(f'{self.total:,}')
        return (f'{INDENT}[{bar}] {fraction:4.0%}   '
                f'{self.done:>{width},} of {self.total:,} {self.unit}   '
                f'{timing}')


@contextlib.contextmanager
def timed(description):
    """Time a step with no loop to show progress on, and print one line
    once it's done, e.g. 'Stage B, constraining ... took 12 s'.

    description: what the step is, e.g. 'Stage B, constraining'
    """
    start = time.perf_counter()
    yield
    print(f'{description} ... took '
          f'{format_duration(time.perf_counter() - start)}', flush=True)
