**Dataset:** SSP-extended effective radiative forcing (`ssp_forcing_fair2.1.3_cal1.4.5.nc`) from FaIR v2.1.3, calibration v1.4.5 (`all-2022_hadcrut5`; 841-member ensemble, 1750–2100)

**Cite:**
- Calibration data & harmonized emissions (`fair-calibrate` v1.4.5, `all-2022_hadcrut5`): Smith, C. (2025). FaIR calibration data [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.14786018
- Calibration methodology: Smith, C., Cummins, D. P., Fredriksen, H.-B., Nicholls, Z., Meinshausen, M., Allen, M., Jenkins, S., Leach, N., Mathison, C., and Partanen, A.-I. (2024). fair-calibrate v1.4.1: calibration, constraining, and validation of the FaIR simple climate model for reliable future climate projections. *Geoscientific Model Development*, 17, 8569–8592. https://doi.org/10.5194/gmd-17-8569-2024
- FaIR v2 model: Leach, N. J., et al. (2021). FaIRv2.0.0: a generalized impulse response model for climate uncertainty and future scenario exploration. *Geoscientific Model Development*, 14, 3007–3036. https://doi.org/10.5194/gmd-14-3007-2021
- Forcing projection script: https://github.com/chrisroadmap/thorne-et-al-projections (commit `eb81a360cf2988c6ecfafe5235651f880ad127c9`, `scripts/01_run-fair.py`)

**From:** Supplied by Chris Smith, Feb 2025 (generated via `chrisroadmap/thorne-et-al-projections` using FaIR v2.1.3 and `fair-calibrate` v1.4.5 inputs from Zenodo `10.5281/zenodo.14786018`)

**Contents:**
- NetCDF4 dataset (`W / m2`) with dimensions `time = 351` (annual midpoints `1750.5`–`2100.5`), `scenario = 8` (`ssp119`, `ssp126`, `ssp245`, `ssp370`, `ssp434`, `ssp460`, `ssp534-over`, `ssp585`), and `config = 841` (posterior ensemble member IDs).
- Variables: `total`, `anthro`, `natural` (solar + volcanic), `ghg` (CO₂, CH₄, N₂O + 41 minor GHGs/halocarbons), `aerosol` (ERFari + ERFaci), and `other` (ozone, land use, LAPSI, stratospheric H₂O). GWI's loader (`load_ERF_SSP_extension`) forms `OHF = aerosol + other`.

**Notes:**
- **History and projection:** Historical emissions and volcanic forcing run to 2022, then follow each CMIP6 SSP (with constant background future volcanic forcing) from 2023 to 2100. All SSPs are identical up to 2022 and diverge from 2023, so the dataset is filed with the 2022 data. (Note: when paired with 2023–2025 GMST observations, years 2023–2025 therefore follow the chosen SSP rather than post-2022 observed forcing updates.)
- **Difference from IGCC ERFs & constraining caveat:** Not the same historical ERFs as the IGCC ERFs (`data/observed-2022/ERF/IGCC/`). Both are ERF ensembles, but they are generated differently, so they differ before 2022 as well (`SSP_extension-2022-<SSP>` is not `IGCC-2022` with an extension added). In particular, the 841 parameter sets used here were already constrained inside `fair-calibrate` v1.4.5 against HadCRUT5.0.2 (1850–2023 RMSE < 0.17 K and 2004–2023 warming), IGCC 2023 CO₂, IGCC 1971–2020 OHC, and IPCC AR6 aerosol/ECS/TCR ranges — so this ERF ensemble is mildly pre-conditioned on HadCRUT5.0.2 prior to GWI's OLS regression.
- **Version label quirk:** The `README.md` and script header in `chrisroadmap/thorne-et-al-projections` say `calibration-1.4.4`, while the output filename is `cal1.4.5`. Verification against Zenodo `10.5281/zenodo.14786018` confirms all 6 input CSVs in `thorne-et-al-projections/input/` are byte-for-byte identical to `fair-calibrate` **v1.4.5** (`all-2022_hadcrut5`).

**How to reproduce `ssp_forcing_fair2.1.3_cal1.4.5.nc`:**
`thorne-et-al-projections` contains all 6 parameter/forcing CSVs in `input/`, but excludes the 2.8 MB harmonized emissions file (`ssps_harmonized_1750-2499.nc`) via `.gitignore`. That file is pre-built inside the Zenodo `10.5281/zenodo.14786018` ZIP archive (no need to re-run `fair-calibrate`).

```bash
# 1. Clone the projection repo at the exact commit
git clone https://github.com/chrisroadmap/thorne-et-al-projections.git
cd thorne-et-al-projections
git checkout eb81a360cf2988c6ecfafe5235651f880ad127c9

# 2. Download the Zenodo 14786018 archive (~3.8 GB) and extract only the
#    2.8 MB harmonized SSP emissions file into input/
#    (If Zenodo returns HTTP 403 due to bot filtering on your network,
#    download fair_calibrate_1.4.5.zip via browser from the same URL.)
curl -fL "https://zenodo.org/records/14786018/files/fair_calibrate_1.4.5.zip?download=1" \
  -o fair_calibrate_1.4.5.zip
unzip -p fair_calibrate_1.4.5.zip \
  "*output/fair-2.1.3/v1.4/all-2022_hadcrut5/emissions/ssps_harmonized_1750-2499.nc" \
  > input/ssps_harmonized_1750-2499.nc
rm fair_calibrate_1.4.5.zip

# 3. Create a FaIR v2.1.3 environment and run 01_run-fair.py (headless)
micromamba create -y -n fair213 -c chrisroadmap -c conda-forge \
  python=3.11 fair=2.1.3 xarray netcdf4 matplotlib pooch pandas numpy

(cd scripts && MPLBACKEND=Agg micromamba run -n fair213 python 01_run-fair.py)
# Output written to: output/ssp_forcing_fair2.1.3_cal1.4.5.nc
```

*(Verified numerically against this archived NetCDF: exact schema/coordinate match, `natural` max abs diff `8.9e-16` W/m², and `total`/`anthro`/`ghg` max abs diff `2.7e-8` W/m² across all 2.36M entries per variable, consistent with cross-platform floating-point rounding.)*
