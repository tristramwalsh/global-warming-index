#!/bin/bash
# The sampling study (ENGINE_PLAN 4.2 and 4.3 Stage 1, figures 0-4): latin
# and mc at 1e3 to 3e5 (half-decades), 20 seeds each; cube at the first 5.
# Seeds 1000-1269.
# One of six recipes sharing the output tag sampling-study, split by the
# resources each size needs (see recipes/paper/README.md). Iterations run
# seed by seed (every size and design at the first seed, then the next), so
# a study cut short is still complete, with fewer seeds.

RECIPE_OUTPUT_TAG=sampling-study

RECIPE_START_REGRESS=1850
RECIPE_END_REGRESS="2025"
RECIPE_SAMPLING_ITERATIONS=($(for s in $(seq 1 20); do for n in 1e3 3e3 1e4 3e4 1e5 3e5; do echo -n "latin-$n mc-$n "; [ $s -le 5 ] && echo -n "cube-$n "; done; done))
RECIPE_SEED=1000
RECIPE_PREINDUSTRIAL_ERA=1850-1900
RECIPE_INCLUDE_REG_CONST=n
RECIPE_VARS=GHG,OHF,Nat
RECIPE_INCLUDE_SUB_VARS=n

RECIPE_ERF_DATASET=IGCC-2025
RECIPE_ERF_MEMBERS=all
RECIPE_GMT_DATASET=HadCRUT-2025
RECIPE_GMT_MEMBERS=all
RECIPE_PICONTROL_DATASET=CMIP6
RECIPE_COMMITTED=n
RECIPE_TRUNCATION=1850-2050

RECIPE_DEFINITIONS='annual,AR6,SR1.5,CGWL,rates'
RECIPE_HEADLINE_YEARS='end_regress'
RECIPE_QUANTILE_STEP=0.1
RECIPE_RELEASE_MEMBERS=()
RECIPE_RELEASE_METHOD=stratified
RECIPE_RELEASE_TARGET_VARIABLE=Ant
RECIPE_RELEASE_TARGET_YEAR=2025

RECIPE_CLUSTER=htc
RECIPE_WALLTIME=0:30:00
RECIPE_SIM_CPUS=6
RECIPE_CPU_MEM=2G
