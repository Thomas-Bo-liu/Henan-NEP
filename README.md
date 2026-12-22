# Net ecosystem productivity in Henan, 1985–2023

This archive accompanies the regional analysis of a calibrated CLM simulation. Positive NEP denotes net carbon uptake (GPP minus ecosystem respiration). The gridded annual estimates cover 6,997 active cells. Regional monthly data cover six fixed landscapes. The spatial driver analysis uses the 6,948 cells with complete predictors.

## Reproduce the main numerical results

From the archive root, use Python 3.11 or newer in a clean environment.

```sh
python -m pip install -r requirements.txt
python -B scripts/analyze.py
```

No model run, downloads or site observations are needed for the analysis. Output CSV files are written to results/. Running the script again replaces those tables.

| Files in results/ | Calculation |
| --- | --- |
| grid.csv, trends.csv, annual.csv | Annual area-weighted means, Theil–Sen trends and Hamed–Rao Mann–Kendall tests. BY adjustment covers the grid and the six regions separately. The provincial test stands alone. |
| contributions.csv | Area shares, mean NEP shares, additive OLS trend components, detrended covariance shares and mean weighted anomalies for the five lowest and highest provincial residuals |
| seasonality.csv | Calendar-month means, OLS slopes and covariance contributions to annual variance after separate monthly detrending |
| strata.csv, spatial_q.csv | Single and pairwise q using common-sample sums of squares and fixed optimal strata. Intervals use 1,000 resamples of 50 km blocks. |
| climate.csv | Standardized regression coefficients and LMG decomposition of explained variance in NV and HP. Annual precipitation is summed. Temperature and shortwave radiation are weighted by days. All series are detrended before regression. |

Annual means and anomalies use g C m⁻² yr⁻¹. Annual slopes are changes in that rate per year. Percentage contributions may be negative. A low or high anomaly component is a signed contribution in flux units. Grid and regional NEP use the original model precision. Small differences from GPP minus ER arise from rounding.

Check for a provincial mean of 254.5253, a Sen slope of −0.30817, 501 increasing and 912 decreasing cells at BY q < 0.05, land-cover q of 0.7331, and climate R² of 0.634 (NV) and 0.338 (HP).

### Optional optimization in R

Python uses data/breaks.json. To select the cut points again, run `Rscript scripts/optimize.R` after the Python analysis with R and GD 10.9 installed. This tests five methods and 3–7 classes, retaining observed extrema. Compare results/optimized_strata.csv with results/strata.csv. The Python calculation retains singleton joint strata. Preserve the precision of drivers.csv to avoid changing assignments at class boundaries.

## Regional model configuration

| Setting | Calibrated historical simulation |
| --- | --- |
| Model | CLM6.0-BGC-CROP |
| CTSM source version | [ctsm5.3.049](https://github.com/ESCOMP/CTSM/tree/ctsm5.3.049) |
| Domain | Henan Province, China |
| Grid | 5 km, 6,997 active cells |
| Biogeochemistry and prognostic crops | Enabled |
| Irrigation and fertilization | Enabled |
| Meteorological forcing | Six-hourly CRU-JRA v2.5 with bilinear spatial interpolation |
| Land cover | China Land Cover Dataset (CLCD) |
| Spin-up sequence | Accelerated decomposition (AD), semi-analytic spin-up (SASU), then normal integration (pSASU) |
| Spin-up forcing | Repeated 1965–1984 meteorology with fixed 1985 land cover |
| Historical simulation | 1975–2023 |
| Analysis | 1985–2023 |
| Calibrated parameters | [ctsm60_params.c250311.optimal.nc](parameters/ctsm60_params.c250311.optimal.nc) |

## Land-cover preparation

These optional scripts require the original study grid and input products. They are independent of the packaged statistical analysis. Install requirements-landcover.txt in a geospatial environment with GDAL support. On Windows use ASCII-only working and temporary paths for NetCDF. Work on copies in a fresh inputs/ directory. Keep the original filenames specified at the top of each script or edit those constants.

| Subdirectory under inputs/ | External inputs |
| --- | --- |
| origin_surfdata&timeseries | Original 1985 surface and 1985–2025 land-use NetCDF templates (78 PFTs, c260912), lnd_mesh_Henan_5km_hist.nc and mask_mesh_Henan_5km_hist.nc |
| henan_5km_grid_outputs | henan_5km_grid_full.shp with sidecars, 112 rows × 117 columns, zero-based grid_row and grid_col, modelmask and basinfrac |
| boundary | henan.shp with sidecars for the provincial polygon |
| CLCD | CLCD_v01_YEAR_albert_province.zip for 1985 and 1990–2020, including Henan and adjacent provinces. National CLCD_v01_YEAR_albert.tif thereafter. |
| CLCD_henan_1985_2020 | CLCD_v01_YEAR_albert_henan_bounding_rect.tif for 1990–2020. Use rectangular windows of the Henan tile on its original pixel grid, covering the active cells. |

The study uses [CLCD v1.0.1](https://doi.org/10.5281/zenodo.5816591) through 2020 and [v1.0.5](https://doi.org/10.5281/zenodo.18180184) for 2021–2023. The original dynamic template and script extend to 2025. Full file generation additionally reads the 2024 and 2025 rasters. These two years do not enter the study statistics.

Run in this order from the archive root.

```sh
python scripts/landcover/01_surface.py
python scripts/landcover/02_timeseries.py
```

The scripts cover CLCD conversion only. They do not reproduce the complete preprocessing of the production inputs. The first assigns 1985 cover fractions. The second uses those fractions through 1989 and then updates land cover annually. Conversion uses complete active cells. Provincial analysis uses only the area inside Henan. Outputs are written under inputs/modify_surfdata&timeseries.

To check numerical rules without the external files, run `python scripts/landcover/02_timeseries.py --self-test`.

## Scope

See [the data dictionary](data/README.md). The land-cover scripts illustrate CLCD conversion only and cannot regenerate the exact model inputs. The archive supports the main regional calculations in Figures 6–10. It does not reproduce every panel, site calibration, sensitivity experiment, holdout, or supplementary uncertainty calculation. Model forcing, original CLCD rasters, custom mesh and surface templates, restart files and full history files must be obtained or prepared separately. The original grid identifiers and weights allow regional calculations without those files.

Xiaolangdi flux observations are available from [Science Data Bank](https://doi.org/10.57760/sciencedb.ecodb.00215). Baotianman observations are excluded. Access requires approval from the Henan Baotianman Forest Ecosystem National Observation and Research Station.
