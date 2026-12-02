# UKESM ELI and IGBP Correlation Plots

This README documents the scripts used to produce the ELI and normalized-primary ELI (n-ELI / np-ELI) ensemble maps and decadal time series, and the correlation-by-IGBP-class error-bar plots for UKESM1-3-LL.

## Requirements

Run commands from the project directory with its virtual environment activated, or use `.venv/bin/python` directly. The scripts use Python packages including NumPy, xarray, netCDF4, Matplotlib, and Cartopy.

The expected inputs are:

- CMIP7 monthly data under `MIP-DRS7/CMIP7/`, organized by CMIP experiment, member, variable, table, grid, and version.
- The gridded IGBP classification file at `model_data/UKESM1-3-LL/UKESM1-3-LL_g110_igbp_dominant_class.nc`.
- Common member data for the primary variable, `mrso`, and `rsds` for each period. For `n-evapsbl` and `n-gpp`, the normalized variable is expected in the model data tree.

## ELI Ensemble Map and Time-Series Figure

[compute_eli.py](compute_eli.py) calculates ELI for each member, averages the member maps, and produces a figure with reference and scenario-difference maps plus decadal area where ELI is positive. Its default primary variable is `evspsbl`; ELI is defined as `Cor(primary, mrso) - Cor(primary, rsds)` using monthly anomalies.

```bash
.venv/bin/python compute_eli.py
```

This produces:

- `model_data/UKESM1-3-LL/UKESM1-3-LL_eli_ensemble_mean.nc`
- `model_plots/UKESM1-3-LL/UKESM1-3-LL_eli_ensemble_mean.png`

The plot includes the historical 1850–1950 reference, a recent historical period, and esm-scen7-h, esm-scen7-m, and esm-scen7-vl differences. The time series is decadal ELI-positive area with ensemble spread.

## Normalized-Primary ELI Figures

Use `--primary` to calculate ELI with a normalized primary variable. `n-evapsbl` is normalized evaporation, and `n-gpp` is normalized GPP (GPP/LAI). The resulting indicators are named n-ELI and np-ELI, respectively.

```bash
.venv/bin/python compute_eli.py --primary n-evapsbl
.venv/bin/python compute_eli.py --primary n-gpp
```

The `n-gpp` command produces:

- `model_data/UKESM1-3-LL/UKESM1-3-LL_np-ELI_ensemble_mean.nc`
- `model_plots/UKESM1-3-LL/UKESM1-3-LL_np-ELI_ensemble_mean.png`

For normalized inputs, `compute_eli.py` expects the corresponding `n-evapsbl` or `n-gpp` files to already exist in the CMIP-style input tree.

## Correlation-by-IGBP-Class Figure

[corr_by_igbp_class.py](corr_by_igbp_class.py) aggregates the primary-variable correlations with `mrso` and `rsds` by IGBP class. Each class statistic uses grid-cell area multiplied by the fraction of the cell covered by that class. Error bars show weighted spatial standard deviation divided by 10; marker shape distinguishes period or scenario, and color distinguishes class.

Default evaporation correlations:

```bash
.venv/bin/python corr_by_igbp_class.py
```

This produces `model_plots/UKESM1-3-LL/UKESM1-3-LL_corr_by_igbp_class.png` and the corresponding NetCDF statistics at `model_data/UKESM1-3-LL/UKESM1-3-LL_corr_by_igbp_class.nc`.

For normalized GPP correlations:

```bash
.venv/bin/python corr_by_igbp_class.py --primary n-gpp
```

This produces `model_plots/UKESM1-3-LL/UKESM1-3-LL_n-gpp_corr_by_igbp_class.png` and its NetCDF statistics. The same script accepts `--primary n-evapsbl` for normalized evaporation.

## Common Options

Both scripts accept:

- `--root PATH`: CMIP7 input root (default `MIP-DRS7/CMIP7`).
- `--model NAME`: model identifier (default `UKESM1-3-LL`).
- `--primary {evspsbl,n-evapsbl,n-gpp}`: primary variable (default `evspsbl`).
- `--model-data PATH`: model data/output directory root (default `model_data`).
- `--model-plots PATH`: figure output directory root (default `model_plots`).

Example using custom paths:

```bash
.venv/bin/python compute_eli.py \
  --model UKESM1-3-LL \
  --root /path/to/CMIP7 \
  --model-data /path/to/model_data \
  --model-plots /path/to/model_plots
```

The correlation-by-class script uses the same path options. Use `--help` on either script to see the current command-line interface.
