#!/bin/bash
# Release fidelity (ENGINE_PLAN 4.2 and 4.3 Stage 2, figure 5): 20 latin-1e6
# parents, each releasing M = 100, 300, 1000, 3000 and 10,000 members drawn
# at random: what stratifying is measured against. Each release is measured
# against its own parent (its fidelity table), so the parent's own sampling
# error doesn't enter the release's.
# One of three recipes sharing the output tag release-fidelity (see
# recipes/paper/README.md). Each has its own seeds (4000-4019 here), so no
# two runs write the same files.

RECIPE_OUTPUT_TAG=release-fidelity

RECIPE_START_REGRESS=1850
RECIPE_END_REGRESS="2025"
RECIPE_SAMPLING_ITERATIONS=($(for s in $(seq 1 20); do echo -n "latin-1e6 "; done))
RECIPE_SEED=4000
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
RECIPE_RELEASE_MEMBERS=(100 300 1000 3000 10000)
RECIPE_RELEASE_METHOD=random
RECIPE_RELEASE_TARGET_VARIABLE=Ant
RECIPE_RELEASE_TARGET_YEAR=2025

RECIPE_CLUSTER=htc
RECIPE_WALLTIME=0:45:00
RECIPE_SIM_CPUS=24
RECIPE_CPU_MEM=2G
