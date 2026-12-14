#!/bin/bash
# Release fidelity (ENGINE_PLAN 4.2 and 4.3 Stage 2, figure 5): the
# baseline a release must beat, a direct latin run of M members, at M =
# 100, 300, 1000, 3000 and 10,000, 20 seeds each, no release. With no `all`
# in the tag, the combine script measures these against the mean of the
# largest N, the 40 latin-1e6 parents of recipes 1 and 2 (error ~1e-4 K,
# far below these runs').
# One of three recipes sharing the output tag release-fidelity (see
# recipes/paper/README.md). Seeds 5000-5099. Iterations run seed by seed
# (every size at the first seed, then the next).

RECIPE_OUTPUT_TAG=release-fidelity

RECIPE_START_REGRESS=1850
RECIPE_END_REGRESS="2025"
RECIPE_SAMPLING_ITERATIONS=($(for s in $(seq 1 20); do for n in 100 300 1000 3000 10000; do echo -n "latin-$n "; done; done))
RECIPE_SEED=5000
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
