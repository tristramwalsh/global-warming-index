#!/bin/bash
# The sampling study (ENGINE_PLAN 4.2 and 4.3 Stage 1, figures 0-4): the
# full grid, `all` (~7.9e8 members), the exact reference every other run is
# measured against. Seed 6000 (unused: `all` draws nothing). Submit with
# SBATCH_PARTITION=Medium, as it runs past Short's 12 h.
# 30 CPUs, so 5 years per block (one year of each of the 6 output variables
# per thread), a peak near 200 GiB, under the 240 GiB asked for.
# One of six recipes sharing the output tag sampling-study, split by the
# resources each size needs (see recipes/paper/README.md). Iterations run
# seed by seed (every size and design at the first seed, then the next), so
# a study cut short is still complete, with fewer seeds.

RECIPE_OUTPUT_TAG=sampling-study

RECIPE_START_REGRESS=1850
RECIPE_END_REGRESS="2025"
RECIPE_SAMPLING_ITERATIONS=(all)
RECIPE_SEED=6000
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
RECIPE_WALLTIME=1-12:00:00
RECIPE_SIM_CPUS=30
RECIPE_CPU_MEM=8G
