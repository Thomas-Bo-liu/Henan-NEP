# Data dictionary

All years are calendar years from 1985 through 2023. The model uses 365 days per year.

## annual_grid_NEP.nc

The cell axis contains active cells only. cell_id is the zero-based row-major index in the full 112 × 117 grid. lon and lat are cell center coordinates in degrees east and north. area is the model land area inside Henan in m² and provides the regional weight. NEP has dimensions year × cell and units of g C m⁻² yr⁻¹.

| zone | CSV key | Landscape |
| --- | --- | --- |
| 1 | NV | Natural vegetation dominated |
| 3 | BU | Built-up |
| 11 | HP | Huang–Huai–Hai Plain cropland |
| 12 | MH | Mountain and hill cropland |
| 13 | NB | Nanyang Basin cropland |
| 14 | SH | Southern Henan cropland |

## regional_monthly.csv

One row per zone, year and month. days gives the number of model days. GPP, ER and NEP are area-weighted monthly totals in g C m⁻². P is monthly precipitation in mm, T is mean air temperature in °C and SW is mean downward shortwave radiation in W m⁻². Only NV and HP enter the climate regression. Blank climate fields in the other four zones are intentional and must not be read as zero.

## drivers.csv and breaks.json

Join by cell_id. The spatial sample excludes 49 cells with incomplete predictor coverage. The response is the long-term mean of annual gridded NEP. The unweighted q statistic uses cells as observations. block50 labels 50 km spatial blocks for bootstrap sampling.

T and SW are long-term averages in the units above. P is mean annual precipitation in mm yr⁻¹, VPD is mean vapor pressure deficit in kPa, Ndep is mean annual nitrogen deposition in kg N ha⁻¹ yr⁻¹ and DEM is elevation in m. LC is the dominant CLCD class by mean cover fraction (1 cropland, 2 forest, 4 grassland, 5 water, 8 impervious surface). LC is independent of the six landscape labels.

The JSON entries contain the selected method, bin counts, cut points including extrema, and reference q for each continuous variable. Intervals are closed on the right and include the sample minimum in the first interval.
