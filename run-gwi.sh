#!/bin/bash
#
# Run the Global Warming Index for every configuration in a recipe: either by
# submitting Slurm jobs, or directly in this shell.
#
# Usage: activate the gwi environment, then run
#   bash run-gwi.sh <recipe> [dry|direct|slurm]
# Run it with no arguments for the full usage message.
#
# The settings live in the recipe (see recipes/TEMPLATE.sh), not here, so
# this script shouldn't need editing to run jobs. Every value taken from the
# recipe is named RECIPE_<NAME>.
#
# This script only produces the GWI results. Combine and plot them afterwards
# with combine_results_iterations.py.

# In direct mode each gwi.py run is piped through tee into its log. Without
# pipefail a failed run would look like a success, because the pipeline
# would report tee's exit status rather than gwi.py's.
set -o pipefail

# The folder holding this script, so that its helper files and recipes/ are
# found from it.
SCRIPT_DIR=$(dirname "$0")

###############################################################################
## Arguments ##################################################################

usage() {
  local recipe_list='' f
  for f in "${SCRIPT_DIR}"/recipes/*.sh; do
    [ -e "${f}" ] && recipe_list+="  ${f#./}"$'\n'
  done
  cat << EOF
Usage: bash run-gwi.sh <recipe> [mode]

Runs the Global Warming Index for every configuration in a recipe: a file
that sets every option for the runs (datasets, regression years, sample
sizes, ...). You shouldn't need to edit run-gwi.sh itself.

  <recipe>   the recipe file to run, e.g. recipes/TEMPLATE.sh
  [mode]     how to run it:
               dry     print the gwi.py commands that would run, and run
                       nothing (the default)
               direct  run each calculation now, one after another, in this
                       shell: on a laptop, or on an interactive Slurm node
               slurm   submit one Slurm job per configuration (ARC or OUCE)

Recipes available:
${recipe_list:-  (none)
}
To make a new recipe, copy the template, which lists and explains every
setting, and edit the values:
  cp recipes/TEMPLATE.sh recipes/my-recipe.sh
recipes/dev*.sh are ignored by git: use them for your own development runs.

The template is itself a quick test (well under a minute on a laptop; its
ensemble is far too small for real results):
  bash run-gwi.sh recipes/TEMPLATE.sh direct

Activate the gwi environment first (direct and slurm modes). Once the runs
have finished, combine and plot them, using the recipe's output tag;
run-gwi.sh prints this command when it finishes:
  python combine_results_iterations.py --output-tag=<RECIPE_OUTPUT_TAG>
(or --recipe=<recipe>, which reads the tag from the recipe).
EOF
}

case "$1" in
  -h|--help) usage; exit 0 ;;
  '') usage >&2; exit 1 ;;
esac
if [ $# -gt 2 ]; then
  echo "Too many arguments: give a recipe, and optionally a mode." \
       "Run bash run-gwi.sh with no arguments for help." >&2
  exit 1
fi

# The recipe file to run: the first argument.
RECIPE=$1

# How to run each GWI calculation: slurm, direct or dry (see usage above).
# ${2:-dry} is the second argument, or dry when there isn't one, so that
# running a recipe never submits or runs anything by accident.
MODE=${2:-dry}

case "${MODE}" in
  slurm|direct|dry) ;;
  *) echo "Unknown mode '${MODE}': use dry, direct or slurm." >&2; exit 1 ;;
esac

if [ ! -f "${RECIPE}" ]; then
  echo "Recipe not found: ${RECIPE}." \
       "Run bash run-gwi.sh with no arguments to list the recipes." >&2
  exit 1
fi

###############################################################################
## Recipe #####################################################################

# Check the recipe against the template, which lists every setting: the
# recipe must set each of them once, and nothing else. The template is only
# the reference here; it is not read for any values. The check is in
# src/infrastructure/check_recipe.sh.
TEMPLATE=${SCRIPT_DIR}/recipes/TEMPLATE.sh
source "${SCRIPT_DIR}/src/infrastructure/check_recipe.sh"
check_recipe "${RECIPE}" "${TEMPLATE}" || exit 1

# Read the recipe: from here on, every RECIPE_<NAME> holds its value.
source "${RECIPE}"

# Check each iteration's sampling before anything runs: a design and an
# ensemble size joined by a dash (e.g. latin-1e6), or all, which rebuilds
# every member and so takes no size. gwi.py checks the size's value.
for sampling in "${RECIPE_SAMPLING_ITERATIONS[@]}"; do
  if ! [[ "${sampling}" =~ ^(cube|mc|latin)-[0-9][0-9.eE+]*$ ||
          "${sampling}" = "all" ]]; then
    echo "Invalid entry in RECIPE_SAMPLING_ITERATIONS: '${sampling}'." \
         "Use a design and an ensemble size, e.g. latin-1e6, cube-1e4 or" \
         "mc-1000000, or all (see recipes/TEMPLATE.sh)." >&2
    exit 1
  fi
done

# Check the regression end years before anything runs: one year, or several
# separated by commas (e.g. 2023,2024,2025, or $(seq -s, 2000 2025) for
# every year from 2000 to 2025). Each is a gwi.py run of its own.
if ! [[ "${RECIPE_END_REGRESS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "Invalid RECIPE_END_REGRESS: '${RECIPE_END_REGRESS}'. Use a year, or" \
       "several separated by commas, e.g. 2025, 2023,2024,2025 or" \
       "\$(seq -s, 2000 2025) (see recipes/TEMPLATE.sh)." >&2
  exit 1
fi

# Check the seed before anything runs: empty, or a whole number, from which
# each iteration's seed is counted (see the iterations loop below)
if ! [[ "${RECIPE_SEED}" =~ ^[0-9]*$ ]]; then
  echo "Invalid RECIPE_SEED: '${RECIPE_SEED}'. Use a whole number, e.g. 42," \
       "or leave it empty for every run to draw its own seed." >&2
  exit 1
fi
# ... and set, with several end years: only a shared seed makes an
# iteration's end years draw the same members, so that what changes from
# one end year to the next is the data, not the sample
if [[ "${RECIPE_END_REGRESS}" == *,* ]] && [ -z "${RECIPE_SEED}" ]; then
  echo "RECIPE_END_REGRESS has several end years, so set RECIPE_SEED" \
       "(e.g. 42): each iteration's end years then draw the same members." >&2
  exit 1
fi

# Check the quantile step before anything runs: a number (in percent), none,
# or empty. gwi.py checks that it divides 100.
if ! [[ "${RECIPE_QUANTILE_STEP}" =~ ^(none|[0-9]*\.?[0-9]+)?$ ]]; then
  echo "Invalid RECIPE_QUANTILE_STEP: '${RECIPE_QUANTILE_STEP}'. Use a step" \
       "in percent, e.g. 0.1 or 1, or none (see recipes/TEMPLATE.sh)." >&2
  exit 1
fi

# Check the releases before anything runs: whole numbers of members (0 for
# none), a known method, and a stratifying year that is a year (gwi.py
# checks the variable, and that the year is within the output years). The
# sizes go to gwi.py as one comma-separated list: one run, one release each.
for size in "${RECIPE_RELEASE_MEMBERS[@]}"; do
  if ! [[ "${size}" =~ ^[0-9][0-9.eE+]*$ ]]; then
    echo "Invalid entry in RECIPE_RELEASE_MEMBERS: '${size}'. Use a number" \
         "of members, e.g. 1000 or 1e3, or 0 for no release." >&2
    exit 1
  fi
done
RELEASE_MEMBERS_LIST=$(IFS=,; echo "${RECIPE_RELEASE_MEMBERS[*]}")
if ! [[ "${RECIPE_RELEASE_METHOD}" =~ ^(stratified|random)$ ]]; then
  echo "Invalid RECIPE_RELEASE_METHOD: '${RECIPE_RELEASE_METHOD}'. Use" \
       "stratified or random (see recipes/TEMPLATE.sh)." >&2
  exit 1
fi
if ! [[ "${RECIPE_RELEASE_TARGET_YEAR}" =~ ^[0-9]*$ ]]; then
  echo "Invalid RECIPE_RELEASE_TARGET_YEAR:" \
       "'${RECIPE_RELEASE_TARGET_YEAR}'. Use a year, e.g. 2025." >&2
  exit 1
fi

###############################################################################
## Run ########################################################################

SIM_NAME=gwi

# Both slurm and direct mode run gwi.py with whatever python this shell has
# (Slurm jobs inherit the environment they were submitted from), so the gwi
# environment must be active. It is not activated here because each machine
# does it differently (conda on a laptop, micromamba on OUCE, a module plus
# mamba on ARC/HTC). CONDA_PREFIX is set by all three.
if [ "${MODE}" != "dry" ] && [ "$(basename "${CONDA_PREFIX:-}")" != "gwi" ]; then
  echo "The gwi environment is not active. Active environment:" \
       "${CONDA_DEFAULT_ENV:-none} (${CONDA_PREFIX:-no environment prefix set})." \
       "Activate it, e.g. with conda activate gwi or micromamba activate gwi" \
       "(on ARC, load the conda or mamba module first), and run again." \
       "To create it, see environment.yml." >&2
  exit 1
fi

if [ "${MODE}" = "slurm" ]; then
  if hostname | grep -Eq "htc|arc"; then  # ARC cluster
    PARTITION=short
    CLUSTER_DIRECTIVE="#SBATCH --clusters=${RECIPE_CLUSTER}"
  elif hostname | grep -q "ouce"; then  # OUCE cluster
    PARTITION=Short
    CLUSTER_DIRECTIVE=""  # OUCE is a single cluster; --clusters is not valid
  else
    echo "Unknown cluster. Please set the partition variable manually," \
         "or use direct mode to run in this shell instead." >&2
    exit 1
  fi
  # ${RECIPE_OUTPUT_TAG:-untagged} is the tag, or 'untagged' when it is
  # empty, as results/ and plots/ are named (results_layout.tagged_folder)
  LOG_DIR=logs/slurm/${RECIPE_OUTPUT_TAG:-untagged}
  mkdir -p "${LOG_DIR}"
elif [ "${MODE}" = "direct" ]; then
  LOG_DIR=logs/direct/${RECIPE_OUTPUT_TAG:-untagged}
  mkdir -p "${LOG_DIR}"
fi

# Keep a copy of the recipe with the logs, headed with when, where and on
# which code it was run, so the logs record what produced them.
if [ "${MODE}" != "dry" ]; then
  if GIT_COMMIT=$(git -C "${SCRIPT_DIR}" rev-parse --short HEAD 2>/dev/null)
  then
    if ! git -C "${SCRIPT_DIR}" diff --quiet HEAD 2>/dev/null; then
      GIT_COMMIT="${GIT_COMMIT} (with uncommitted changes to tracked files)"
    fi
  else
    GIT_COMMIT="unknown (not a git repository)"
  fi
  LOGGED_RECIPE=${LOG_DIR}/recipe_$(basename "${RECIPE}" .sh)
  LOGGED_RECIPE=${LOGGED_RECIPE}_$(date +%Y-%m-%d-%H-%M-%S).sh
  {
    echo "# Copy of ${RECIPE}, as run by run-gwi.sh in ${MODE} mode"
    echo "# Date: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "# Host: $(hostname)"
    echo "# Git commit: ${GIT_COMMIT}"
    echo
    cat "${RECIPE}"
  } > "${LOGGED_RECIPE}"
  echo "Recipe ${RECIPE} copied to ${LOGGED_RECIPE}"
else
  echo "Dry run of ${RECIPE}: the gwi.py commands that would run." \
       "Nothing is run; add direct or slurm to run them."
fi

# Job/file naming ############################################################
# Every generated name (job name, log file, .slurm file) is built from a single
# RUN_TAG describing the configuration, using the same KEY--value convention
# that gwi.py writes into the results paths. This means a job in squeue can be
# matched to the results it produces by eye.

# Ensemble members ###########################################################
# Turn RECIPE_ERF_MEMBERS and RECIPE_GMT_MEMBERS into the runs to make: run n
# uses ERF member ERF_LIST[n] with GMT member GMT_LIST[n]. Also sets
# MEMBER_TAG for the job and log names. Stops if the combination isn't
# allowed. The logic is in src/infrastructure/prepare_ensemble_selections.sh.
source "${SCRIPT_DIR}/src/infrastructure/prepare_ensemble_selections.sh"
build_member_runs "${RECIPE_ERF_MEMBERS}" "${RECIPE_GMT_MEMBERS}" || exit 1

# Regression variables, sorted and dash-joined to match the results naming.
# gwi.py sorts its --regress-variables, so RECIPE_VARS=GHG,OHF,Nat becomes the
# directory VARIABLES--GHG-Nat-OHF; sorting here keeps the two in step. It also
# removes the commas, which otherwise need quoting in every command that
# touches a log file.
VARS_TAG=$(echo "${RECIPE_VARS}" | tr ',' '\n' | sort | paste -sd- -)

# The gwi.py call for one calculation, built here once for every mode.
# Arguments: sampling (e.g. latin-1e6, or all), regression end year, ERF
# member, GMT member. Sets the array GWI_COMMAND.
gwi_command() {
  # The design, and its ensemble size (none for all, which rebuilds every
  # member)
  local design=${1%%-*}
  local size_option=()
  if [ "${design}" != "all" ]; then
    size_option=(--ensemble-size="${1#*-}")
  fi
  GWI_COMMAND=(
    python gwi.py
    --sampling-design="${design}"
    "${size_option[@]}"
    --seed="${ITERATION_SEED}"
    --regress-range="${RECIPE_START_REGRESS}-$2"
    --truncate="${RECIPE_TRUNCATION}"
    --definitions="${RECIPE_DEFINITIONS}"
    --headline-years="${RECIPE_HEADLINE_YEARS}"
    --regress-variables="${RECIPE_VARS}"
    --erf-dataset="${RECIPE_ERF_DATASET}"
    --gmt-dataset="${RECIPE_GMT_DATASET}"
    --picontrol-dataset="${RECIPE_PICONTROL_DATASET}"
    --committed="${RECIPE_COMMITTED}"
    --preindustrial-era="${RECIPE_PREINDUSTRIAL_ERA}"
    --include-reg-const="${RECIPE_INCLUDE_REG_CONST}"
    --erf-member="$3"
    --gmt-member="$4"
    --include-sub-vars="${RECIPE_INCLUDE_SUB_VARS}"
    --output-tag="${RECIPE_OUTPUT_TAG}"
    --quantile-step="${RECIPE_QUANTILE_STEP}"
    --release-members="${RELEASE_MEMBERS_LIST}"
    --release-method="${RECIPE_RELEASE_METHOD}"
    --release-target="${RECIPE_RELEASE_TARGET_VARIABLE}:${RECIPE_RELEASE_TARGET_YEAR}"
  )
}

# Print the command in GWI_COMMAND as one line that the shell can run back.
# Arguments made of ordinary characters are printed as they are; anything
# else (a space, say) is quoted.
print_gwi_command() {
  local arg line=''
  for arg in "${GWI_COMMAND[@]}"; do
    if [[ "${arg}" =~ ^[A-Za-z0-9_./,=:+@%-]*$ ]]; then
      line+="${arg} "
    else
      line+="$(printf '%q' "${arg}") "
    fi
  done
  echo "${line% }"
}

# Keep track of which iteration we are on (avoid overwriting log files)
count=1
# Run, or submit, each configuration
for j in "${RECIPE_SAMPLING_ITERATIONS[@]}"
do

# This iteration's seed: the recipe's seed plus the iteration's number less
# one (seeds 42, 43, 44 for iterations 1, 2, 3 of RECIPE_SEED=42), so that
# repeat iterations draw different members, yet any one of them can be
# re-run on its own by copying its gwi.py command. Every end year of an
# iteration shares its seed, so they draw the same members. Consecutive
# seeds give independent draws: numpy's default_rng hashes each seed into
# its own stream. Empty if the recipe sets no seed: each run then draws its
# own (and logs it).
if [ -n "${RECIPE_SEED}" ]; then
  # (10# reads the seed in base 10, even with a leading zero, e.g. 042)
  ITERATION_SEED=$((10#${RECIPE_SEED} + count - 1))
else
  ITERATION_SEED=""
fi

# Each regression end year, a run of its own
for i in ${RECIPE_END_REGRESS//,/ }
do

echo "Iteration ${count}: sampling ${j}, seed ${ITERATION_SEED:-drawn by gwi.py}, regressed years ${RECIPE_START_REGRESS}-${i}"

# Compose the identifier for this job. Core fields are always present; the
# remaining flags are appended only when set away from their usual value, so
# that ordinary runs keep shorter names. This is needed, not just tidier: the
# identifier goes into the log file name, and file names are limited to 255
# bytes (macOS and Linux), which a name with every field in it can exceed.
# Every setting is in the log itself anyway, in the gwi.py command at its top.
RUN_TAG="ERF--${RECIPE_ERF_DATASET}_GMT--${RECIPE_GMT_DATASET}"
RUN_TAG="${RUN_TAG}_VARIABLES--${VARS_TAG}"
RUN_TAG="${RUN_TAG}_REGRESSED-YEARS--${RECIPE_START_REGRESS}-${i}"
RUN_TAG="${RUN_TAG}_TRUNCATED-YEARS--${RECIPE_TRUNCATION}"
RUN_TAG="${RUN_TAG}_SAMPLING--${j}"
RUN_TAG="${RUN_TAG}_MEMBERS--${MEMBER_TAG}"
RUN_TAG="${RUN_TAG}_ITER--${count}"
if [ "${RECIPE_PREINDUSTRIAL_ERA}" != "1850-1900" ]; then
  RUN_TAG="${RUN_TAG}_PREINDUSTRIAL--${RECIPE_PREINDUSTRIAL_ERA}"
fi
if [ "${RECIPE_COMMITTED}" != "n" ]; then
  RUN_TAG="${RUN_TAG}_COMMITTED--${RECIPE_COMMITTED}"
fi
if [ "${RECIPE_INCLUDE_SUB_VARS}" = "y" ]; then
  RUN_TAG="${RUN_TAG}_SUB-VARS--y"
fi
if [ -n "${ITERATION_SEED}" ]; then
  RUN_TAG="${RUN_TAG}_SEED--${ITERATION_SEED}"
fi

if [ "${MODE}" = "dry" ]; then
  # One gwi.py run per (ERF member, GMT member) pair: the lists line up by n
  for n in "${!ERF_LIST[@]}"; do
    gwi_command "${j}" "${i}" "${ERF_LIST[n]}" "${GMT_LIST[n]}"
    print_gwi_command
  done

elif [ "${MODE}" = "direct" ]; then
  # One log per configuration, holding every member's run, as for a Slurm
  # job. The timestamp keeps repeat runs of the same configuration apart, as
  # the job ID does in slurm mode.
  LOG_FILE=${LOG_DIR}/${SIM_NAME}_${RUN_TAG}_DIRECT--$(date +%Y-%m-%d-%H-%M-%S).out
  # One gwi.py run per (ERF member, GMT member) pair: the lists line up by n
  for n in "${!ERF_LIST[@]}"; do
    gwi_command "${j}" "${i}" "${ERF_LIST[n]}" "${GMT_LIST[n]}"
    print_gwi_command | tee -a "${LOG_FILE}"
    if ! "${GWI_COMMAND[@]}" 2>&1 | tee -a "${LOG_FILE}"; then
      echo "gwi.py failed; stopping. Log: ${LOG_FILE}" >&2
      exit 1
    fi
  done

else  # slurm
  # One Slurm job per configuration, holding every member's gwi.py run, one
  # after another (the same grouping as before).
  SLURM_FILE=${SIM_NAME}_${RUN_TAG}.slurm

  # Write the job file in two steps: first the #SBATCH header, here, then
  # the gwi.py command lines, appended below.
  cat > "${SLURM_FILE}" << EOF
#!/bin/bash
#
## Set the maximum amount of runtime
#SBATCH --time=${RECIPE_WALLTIME}

## Request one node with many cpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=${RECIPE_SIM_CPUS}
#SBATCH --mem-per-cpu=${RECIPE_CPU_MEM}
#SBATCH --partition=${PARTITION}
${CLUSTER_DIRECTIVE}

## Name the job and queue it
#SBATCH --job-name=${SIM_NAME}_${RUN_TAG}

## Declare an output log. %j is expanded by Slurm to the job ID, which
## keeps repeat runs of the same configuration in separate files.
#SBATCH --output=./${LOG_DIR}/${SIM_NAME}_${RUN_TAG}_JOB--%j.out

## One gwi.py run for each selected member, one after another; a single run
## when RECIPE_ERF_MEMBERS and RECIPE_GMT_MEMBERS are both all.
EOF
  # Second step: append one gwi.py command line per member to the end of the
  # job file (>> appends), after the header written above. The job runs
  # these lines in order.
  # One gwi.py run per (ERF member, GMT member) pair: the lists line up by n
  for n in "${!ERF_LIST[@]}"; do
    gwi_command "${j}" "${i}" "${ERF_LIST[n]}" "${GMT_LIST[n]}"
    print_gwi_command >> "${SLURM_FILE}"
  done

  # Submit a single job to slurm.
  sbatch "${SLURM_FILE}"

  # Remove the job file as slurm reads the script at submission time and it
  # is no longer needed.
  rm -f "${SLURM_FILE}"
fi

done

# Increment the counter that keeps track of the iterations: once for each
# entry of RECIPE_SAMPLING_ITERATIONS.
count=$((count + 1))

done

###############################################################################
## Next step ##################################################################

# Print the command that combines and plots these results, so that it is on
# the terminal right where the run finished.
COMBINE_COMMAND="python combine_results_iterations.py"
if [ -n "${RECIPE_OUTPUT_TAG}" ]; then
  COMBINE_COMMAND+=" --output-tag=${RECIPE_OUTPUT_TAG}"
fi
echo
case "${MODE}" in
  dry)    echo "Next, after a direct or slurm run: ${COMBINE_COMMAND}" ;;
  direct) echo "Next: ${COMBINE_COMMAND}" ;;
  slurm)  echo "Next, once the jobs have finished: ${COMBINE_COMMAND}" ;;
esac
