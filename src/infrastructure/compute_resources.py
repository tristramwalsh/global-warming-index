"""CPUs and memory: what a run may use, how many workers to start, threaded
percentiles, and checking and reporting what a run costs.

A run is in one of four places, and finds what it may use in one of two
ways:

    In a Slurm job: ask Slurm what the job was given
      1. a batch job (sbatch, e.g. through run-gwi.sh)
      2. an interactive job (srun --pty /bin/bash)
    Not in a Slurm job: ask the machine what it has
      3. a cluster's login node, shared with everyone logged in
      4. a laptop (macOS, or Linux, e.g. WSL)

One trap: salloc, on this cluster, gives a shell on the login node it was
typed on, not on the job's node. A run started there is in case 3, not 2,
whatever its job says, so it is treated as such, with a note saying so.

In a Slurm job, one call, `scontrol show job <id>`, gives the job's CPUs,
memory and time limit, the same way in a batch job and an interactive one.
Going over the job's memory gets it killed, so a run that won't fit stops
before it starts. Off Slurm, the machine's CPUs and memory are counted
(psutil); going over its memory only slows the run, as the system swaps,
so that is a warning instead.
"""
import dataclasses
import functools
import gc
import multiprocessing as mp
import os
import platform
import re
import resource
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import psutil

import src.infrastructure.run_log as run_log


# ── What the run may use ────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class Allocation:
    """What this run may use (see allocation).

    where: where the run is, in a few words, for the log
    cpus: the number of CPUs to use
    memory: the most memory the run may use, in bytes: the job's limit in a
        Slurm job, or else the machine's total
    in_slurm: whether the run is in a Slurm job, so that going over the
        memory gets it killed
    time_limit: the job's time limit as Slurm writes it, e.g. 1-12:00:00 for
        a day and 12 hours; None off Slurm
    """
    where: str
    cpus: int
    memory: int
    in_slurm: bool
    time_limit: str | None


# Worked out once, on the first call: it can't change during the run, and
# the pool sites, some of them in loops, ask for the CPUs often
@functools.lru_cache(maxsize=1)
def allocation():
    """What this run may use, as an Allocation: asked of Slurm in a Slurm
    job, or else of the machine (see the module's docstring)."""
    if 'SLURM_JOB_ID' in os.environ:
        job = _slurm_allocation()
        # None if this shell isn't on the job's node (e.g. salloc's)
        if job is not None:
            return job
    return _machine_allocation()


def _slurm_allocation():
    """What this Slurm job was given, from `scontrol show job <id>`, or
    None if this shell is not on the job's node.

    scontrol prints the job's details as Name=value pairs, e.g.
        JobName=gwi_… BatchFlag=1 Partition=Medium TimeLimit=1-12:00:00
        NodeList=ouce-cn58 NumCPUs=30
        AllocTRES=cpu=30,mem=240G,node=1,billing=30
    BatchFlag is 1 for a batch job and 0 for an interactive one, NodeList
    is the job's node (our jobs have one), and AllocTRES lists what the job
    was allocated, its memory included.
    """
    job_id = os.environ['SLURM_JOB_ID']
    # The job's details, as Name=value pairs
    try:
        details = subprocess.run(
            ['scontrol', 'show', 'job', job_id], capture_output=True,
            text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(
            f'Could not ask Slurm what job {job_id} was given (scontrol '
            f'show job {job_id}): {error}') from error
    fields = dict(re.findall(r'(\w+)=(\S*)', details))
    # A shell of the job's, but not on its node: e.g. salloc's, on the
    # login node it was typed on, where nothing the job was given applies
    host = platform.node().split('.')[0]
    if host != fields['NodeList']:
        run_log.note(
            f'This shell belongs to Slurm job {job_id}, but is on {host}, '
            f'not the job\'s node {fields["NodeList"]} (as salloc\'s shell '
            f'is), so the run uses {host}\'s CPUs and memory. To run on the '
            f'job\'s node, start the run with srun, or use srun --pty '
            f'/bin/bash rather than salloc.')
        return None
    # What was allocated, e.g. {'cpu': '30', 'mem': '240G', ...}
    allocated = dict(item.split('=')
                     for item in fields['AllocTRES'].split(','))
    kind = 'batch' if fields['BatchFlag'] == '1' else 'interactive'
    return Allocation(
        where=(f'Slurm {kind} job {job_id} ({fields["JobName"]}), node '
               f'{host}, partition {fields["Partition"]}'),
        cpus=int(fields['NumCPUs']),
        memory=_slurm_bytes(allocated['mem']),
        in_slurm=True,
        time_limit=fields['TimeLimit'])


def _slurm_bytes(size):
    """A memory size as Slurm writes it, e.g. '240G' or '4000M' (megabytes
    if no unit), in bytes."""
    number, unit = re.fullmatch(r'([\d.]+)([KMGT]?)', size).groups()
    return int(float(number) * 1024**(' KMGT'.index(unit or 'M')))


def _machine_allocation():
    """What this machine has: all of its CPUs, and all of its memory.

    On a cluster's login node (Slurm's tools are there, but there is no
    job), nothing caps the run, and whatever it takes is taken from everyone
    else logged in, so that is warned about.
    """
    host = platform.node()
    if shutil.which('scontrol'):
        where = (f'a cluster login node outside Slurm (host {host}), shared '
                 f'with everyone logged in')
        run_log.note(
            f'Running on this login node, so using all {os.cpu_count()} of '
            f'its CPUs, which slows it for everyone else. Use an '
            f'interactive job instead (srun -p interactive -c 16 '
            f'--mem-per-cpu=2G --pty /bin/bash).')
    else:
        # The operating system, as people call it
        system = platform.system()
        if 'microsoft' in platform.release().lower():
            system = 'WSL'
        elif system == 'Darwin':
            system = 'macOS'
        where = f'{system} on {host}'
    return Allocation(where=where, cpus=os.cpu_count(),
                      memory=psutil.virtual_memory().total, in_slurm=False,
                      time_limit=None)


def n_workers():
    """The number of CPUs this run may use (see allocation)."""
    return allocation().cpus


def memory_free():
    """The memory free for this run now, in bytes.

    In a Slurm job: the job's limit, less what this process holds. Only
    this process counts, as it is asked once stage A's worker processes
    have finished.
    Otherwise: the machine's available memory, what can be used without
    swapping (the free memory, plus caches the system would give up), which
    leaves room for the other programs running.
    """
    if allocation().in_slurm:
        held = psutil.Process().memory_info().rss
        return max(0, allocation().memory - held)
    return psutil.virtual_memory().available


def memory_peak():
    """The most memory this process has used at once, in bytes. Its worker
    processes are not counted, but the rebuilt blocks, the largest part,
    are held here."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Given in bytes on macOS, in KiB on Linux
    return peak if platform.system() == 'Darwin' else peak * 1024


# ── Reporting ───────────────────────────────────────────────────────────────

def describe_bytes(n):
    """A number of bytes as GiB, or as MiB below 1 GiB (where GiB to one
    decimal would show small runs' blocks as 0.0)."""
    if n >= 1024**3:
        return f'{n / 1024**3:.1f} GiB'
    return f'{n / 1024**2:.0f} MiB'


def describe_cpu():
    """The machine's CPU model and its number of CPUs, e.g. 'Apple M3 Pro,
    11 CPUs (5 performance, 6 efficiency)', or the number alone if the
    model can't be read.

    Apple silicon has two kinds of core, the efficiency cores slower than
    the performance ones, so the split is given there: the workers are
    spread over both.
    """
    count = f'{os.cpu_count()} CPUs'
    if platform.system() == 'Darwin':
        def sysctl(name):
            return subprocess.run(['sysctl', '-n', name], capture_output=True,
                                  text=True).stdout.strip()
        performance = sysctl('hw.perflevel0.physicalcpu')
        efficiency = sysctl('hw.perflevel1.physicalcpu')
        if performance and efficiency:
            count += f' ({performance} performance, {efficiency} efficiency)'
        return f'{sysctl("machdep.cpu.brand_string")}, {count}'
    # Linux: the model, from the first processor's entry
    with open('/proc/cpuinfo') as fh:
        for line in fh:
            if line.startswith('model name'):
                return f'{line.split(":", 1)[1].strip()}, {count}'
    return count


def log_compute_resources():
    """Report where the run is, and the CPUs, memory and time it may use.

    Every one of these has at some point been the explanation for why two
    runs of the same configuration behaved differently: which machine
    (their CPUs and memory bandwidth differ), how much memory (what gets a
    run killed), how many CPUs (the pool size), and the time limit (what
    turns a slow run into a TIMEOUT). A Slurm job's ID ties the log back to
    `sacct` and to the batch directory it ends up in.
    """
    found = allocation()
    run_log.log_section('Compute resources')
    print(f'Running on: {found.where}\n'
          f'CPU: {describe_cpu()}\n'
          f'CPUs used: {found.cpus}', flush=True)
    if found.in_slurm:
        print(f'Memory: {describe_bytes(found.memory)}, the job\'s limit\n'
              f'Time limit: {found.time_limit}', flush=True)
    else:
        print(f'Memory: {describe_bytes(found.memory)}, the machine\'s, '
              f'{describe_bytes(memory_free())} of it free now', flush=True)


def check_memory(held_bytes, block_bytes):
    """Report what this run is expected to need, and stop now if it cannot
    fit.

    held_bytes: what is held throughout while the outputs are made, e.g.
        the sample and stage B's coefficients
    block_bytes: the most memory an output holds at once while it is made
        (see summaries.block_bytes)
    Returns the expected peak, held_bytes + block_bytes, for
    report_memory_used.

    Without this a run too big for its allocation would start, spend minutes
    emulating, and only then be killed by the operating system with no
    explanation. Checking first turns that into an immediate, readable
    message, and putting the figures in the log means a run that later dies
    can still be understood from its log alone. The inputs, stage A's
    emulator runs and the output tables come on top, and are not counted.

    In a Slurm job, a run over the job's limit stops here. Off Slurm, a
    run whose blocks won't fit in the memory free now is warned about
    instead: it will swap, and be slow, but may finish. (The sample is
    already held, so it is the blocks that have to fit in what is free.)
    """
    found = allocation()
    expected = held_bytes + block_bytes
    smaller = ('lower the ensemble size (--ensemble-size, or the size in '
               'RECIPE_SAMPLING_ITERATIONS)')
    run_log.log_section('Memory usage anticipated')
    print(f'Held throughout (the sample and the coefficients): '
          f'{describe_bytes(held_bytes)}\n'
          f'Largest block of rebuilt members: {describe_bytes(block_bytes)}\n'
          f'Expected memory peak: near {describe_bytes(expected)}, plus the '
          f'inputs\n'
          f'Memory free now: {describe_bytes(memory_free())} of '
          f'{describe_bytes(found.memory)}', flush=True)
    if found.in_slurm and expected > found.memory:
        raise MemoryError(
            f'This run cannot fit in the memory it has been given: it needs '
            f'about {describe_bytes(expected)}, and this job may use only '
            f'{describe_bytes(found.memory)}. To fix, {smaller}, or raise '
            f'the memory per CPU (RECIPE_CPU_MEM in a run-gwi.sh recipe).')
    if not found.in_slurm and block_bytes > memory_free():
        print(f'Warning: the largest block is more than the memory free now, '
              f'so the system will swap memory to disk, and the run will be '
              f'slow. To fix, {smaller}, or close other programs.',
              flush=True)
    return expected


def report_memory_used(expected_bytes):
    """Report what the run actually cost, to close the loop on the estimate.

    expected_bytes: the peak check_memory expected
    The partner of the 'Memory usage anticipated' block. Printing both
    means a log can be read on its own to see whether the estimate was
    right, without going back to Slurm's accounting, which is purged
    eventually.
    """
    peak, memory = memory_peak(), allocation().memory
    print(f'Peak memory (this process, not its workers): '
          f'{describe_bytes(peak)} of {describe_bytes(memory)} '
          f'({peak / memory:.0%}), against the {describe_bytes(expected_bytes)} '
          f'anticipated (plus the inputs)', flush=True)


def percentile_threaded(array, q, axis, n_threads=None):
    """np.percentile, parallelised by splitting the leading axis over threads.

    numpy is not automatically parallel: it only threads operations that
    dispatch to a threaded BLAS/LAPACK (matmul, decompositions). Reductions and
    sorts -- and so np.percentile, which is built on np.partition -- are plain
    single-threaded C loops.

    Those loops do release the GIL, however, so ordinary threads parallelise
    them. Threads are used rather than processes because the attribution array
    runs to tens of GB: sharing it costs nothing, whereas mp.Pool would pickle
    a copy per worker.

    Results are bitwise identical to np.percentile(array, q, axis), because
    each leading-axis slice is reduced independently of the others and the
    per-slice computation is untouched.

    Parameters
    ----------
    array : ndarray, reduced along `axis`, split along axis 0.
    q, axis : as np.percentile. `axis` must not be 0, which is the split axis.
    n_threads : defaults to n_workers().
    """
    if axis == 0:
        raise ValueError(
            'percentile_threaded splits along axis 0, so it cannot also '
            'reduce along it; use np.percentile directly.')

    if n_threads is None:
        n_threads = n_workers()
    n_chunks = min(n_threads, array.shape[0])

    # Not worth the thread overhead, and keeps a trivially correct fallback.
    if n_chunks <= 1:
        return np.percentile(array, q, axis=axis)

    # np.percentile prepends the q axis, so the array's axis 0 becomes axis 1
    # of the result (axis != 0 is guaranteed above, so it is never consumed).
    out = None
    # Chunk with slices, NOT index arrays. array[slice] is a view, whereas
    # fancy indexing with np.array_split(np.arange(n), k) would COPY each
    # chunk -- and with every thread holding its copy at once that doubles the
    # peak memory of the whole call. On the full attribution array (~69 GB at
    # samples=80, GMT-all) that extra copy was enough to OOM a 224 GB job.
    bounds = np.linspace(0, array.shape[0], n_chunks + 1).astype(int)
    chunks = [slice(bounds[i], bounds[i + 1]) for i in range(n_chunks)]

    def _worker(sl):
        return sl, np.percentile(array[sl], q, axis=axis)

    with ThreadPoolExecutor(n_chunks) as pool:
        for sl, result in pool.map(_worker, chunks):
            if out is None:
                out = np.empty(
                    (result.shape[0], array.shape[0]) + result.shape[2:],
                    dtype=result.dtype)
            out[:, sl, ...] = result

    return out


def run_in_pool(func, tasks):
    """Call func(*task) for each task in a process pool; return the results.

    The results come back in the order of tasks. Tasks are sent in chunks
    sized so that each worker gets about four, however many tasks there are.

    In the pipeline: every parallel step of the script runs through it -- the
    averaging, the loading, and each type of base figure.

    Replaces mp.Pool, which cannot recover from a worker dying. When the
    kernel kills a worker for using too much memory, mp.Pool starts a
    replacement but never fails the task the dead worker held, so the run
    hangs; ProcessPoolExecutor raises BrokenProcessPool instead. (If it is
    this parent process the kernel kills, the shell prints 'Killed' and there
    is nothing left to report anything.)
    """
    n_processes = n_workers()
    chunksize = max(1, int(np.ceil(len(tasks) / (4 * n_processes))))
    # Frozen, the objects already in this process -- all the loaded results
    # -- are left out of the garbage collections the workers make after each
    # figure (close_figure), which then stay quick and do not copy the
    # parent's memory into every worker.
    gc.collect()
    gc.freeze()
    # The workers must be forked, not spawned. A forked worker starts as a
    # copy of this process, with the output folders set_output_folders() set
    # and the results already loaded; a spawned one starts afresh and has
    # neither. Fork is the default on Linux but not on macOS (spawn, since
    # Python 3.8), so it is requested explicitly, as gwi.py does.
    try:
        with ProcessPoolExecutor(
                n_processes, mp_context=mp.get_context('fork')) as executor:
            return list(executor.map(func, *zip(*tasks), chunksize=chunksize))
    finally:
        gc.unfreeze()
