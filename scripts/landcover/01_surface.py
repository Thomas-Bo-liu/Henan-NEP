from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask, geometry_window
from shapely.geometry import mapping
from shapely.ops import transform as shapely_transform


# Study-specific grid, raster and output paths.
YEAR = 1985
BASE = Path(__file__).resolve().parents[2] / "inputs"
ORIGINAL_SURFDATA = BASE / "origin_surfdata&timeseries/surfdata_Henan_5km_SSP2-4.5_1985_78pfts_c260912.nc"
GRID_PATH = BASE / "henan_5km_grid_outputs/henan_5km_grid_full.shp"
BOUNDARY_PATH = BASE / "boundary/henan.shp"
CLCD_ZIP_PATH = BASE / "CLCD/CLCD_v01_1985_albert_province.zip"
CLCD_PROVINCES = ["henan", "anhui", "hebei", "hubei", "shaanxi", "shandong", "shanxi", "jiangsu"]
CLCD_MEMBERS = {province: f"CLCD_v01_1985_albert_{province}.tif" for province in CLCD_PROVINCES}
CLCD_RASTER_PATHS = {
    province: "/vsizip/" + str(CLCD_ZIP_PATH).replace("\\", "/") + "/" + member
    for province, member in CLCD_MEMBERS.items()
}
OUTPUT_DIR = BASE / "modify_surfdata&timeseries"
OUTPUT_SURFDATA = OUTPUT_DIR / "surfdata_Henan_5km_SSP2-4.5_1985_78pfts_CLCD_c260914.nc"
TEMP_SURFDATA = OUTPUT_DIR / "surfdata_Henan_5km_SSP2-4.5_1985_78pfts_CLCD_c260914.tmp.nc"
SCRIPT_PATH = Path(__file__)
LOG_PATH = OUTPUT_DIR / "replace_Henan_surfdata_CLCD_1985.log"
QA_JSON_PATH = OUTPUT_DIR / "replace_Henan_surfdata_CLCD_1985_QA.json"
CELL_QA_PATH = OUTPUT_DIR / "replace_Henan_surfdata_CLCD_1985_cell_QA.csv"
QA_FIGURE_PATH = OUTPUT_DIR / "replace_Henan_surfdata_CLCD_1985_QA.png"
OVERWRITE = False
NODATA = 0

CLASS_NAMES = {
    1: "cropland",
    2: "forest",
    3: "shrub",
    4: "grassland",
    5: "water",
    6: "snow_ice",
    7: "barren",
    8: "impervious",
    9: "wetland",
}
PFT_GROUPS = {
    "bare": [0],
    "tree": list(range(1, 9)),
    "shrub": list(range(9, 12)),
    "grass": list(range(12, 15)),
}
PFT_FALLBACK = {"tree": 7, "shrub": 10, "grass": 13}
TARGET_VARIABLES = {
    "PCT_CROP", "PCT_NATVEG", "PCT_LAKE", "PCT_WETLAND",
    "PCT_GLACIER", "PCT_URBAN", "PCT_NAT_PFT",
}
TOL = 1.0e-6
def _setup_logger() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("henan_clcd_surfdata_1985")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


LOGGER = logging.getLogger("henan_clcd_surfdata_1985")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def variables_equal_chunked(a: nc.Variable, b: nc.Variable, max_elements: int = 2_000_000) -> bool:
    if a.dimensions != b.dimensions or a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not a.shape:
        return arrays_equal(a[...], b[...])
    trailing = int(np.prod(a.shape[1:], dtype=np.int64)) if len(a.shape) > 1 else 1
    step = max(1, max_elements // max(1, trailing))
    for start in range(0, a.shape[0], step):
        stop = min(a.shape[0], start + step)
        if not arrays_equal(a[start:stop], b[start:stop]):
            return False
    return True


def attr_equal(a: Any, b: Any) -> bool:
    aa = np.asarray(a)
    bb = np.asarray(b)
    if aa.shape != bb.shape:
        return False
    if np.issubdtype(aa.dtype, np.floating):
        return bool(np.array_equal(aa, bb, equal_nan=True))
    return bool(np.array_equal(aa, bb))


def inspect_clcd() -> dict[str, Any]:
    with ZipFile(CLCD_ZIP_PATH) as archive:
        missing = sorted(set(CLCD_MEMBERS.values()) - set(archive.namelist()))
        if missing:
            raise FileNotFoundError(f"CLCD members not found in {CLCD_ZIP_PATH}: {missing}")
    tile_info = {}
    total_counts = np.zeros(256, dtype=np.int64)
    reference_crs = None
    for province in CLCD_PROVINCES:
        counts = np.zeros(256, dtype=np.int64)
        with rasterio.open(CLCD_RASTER_PATHS[province]) as src:
            if src.count != 1 or src.dtypes[0] != "uint8":
                raise ValueError(f"Unexpected CLCD band structure for {province}: count={src.count}, dtype={src.dtypes}")
            if src.nodata != NODATA:
                raise ValueError(f"Expected CLCD NoData=0 for {province}, got {src.nodata}")
            if not np.allclose([abs(src.res[0]), abs(src.res[1])], [30.0, 30.0], atol=1e-9):
                raise ValueError(f"Expected 30 m CLCD for {province}, got resolution {src.res}")
            if src.crs is None or not src.crs.is_projected:
                raise ValueError(f"Expected projected equal-area CLCD CRS for {province}, got {src.crs}")
            if reference_crs is None:
                reference_crs = str(src.crs)
            elif str(src.crs) != reference_crs:
                raise ValueError(f"CLCD CRS differs between source tiles: {province}")
            for _, window in src.block_windows(1):
                values, block_counts = np.unique(src.read(1, window=window), return_counts=True)
                counts[values.astype(np.int64)] += block_counts
            valid_values = set(np.flatnonzero(counts).tolist())
            unexpected = valid_values - ({0} | set(CLASS_NAMES))
            if unexpected:
                raise ValueError(f"Unexpected CLCD classes in {province}: {sorted(unexpected)}")
            total_counts += counts
            tile_info[province] = {
                "member": CLCD_MEMBERS[province],
                "path": CLCD_RASTER_PATHS[province],
                "shape": [src.height, src.width],
                "bounds": tuple(src.bounds),
                "transform": tuple(src.transform),
                "dtype": src.dtypes[0],
                "nodata": src.nodata,
                "class_pixel_counts": {str(i): int(counts[i]) for i in range(10) if counts[i] > 0},
            }
    return {
        "zip_path": str(CLCD_ZIP_PATH),
        "members": CLCD_MEMBERS,
        "provinces": CLCD_PROVINCES,
        "crs": reference_crs,
        "resolution_m": [30.0, 30.0],
        "nodata": NODATA,
        "tiles": tile_info,
        "class_pixel_counts": {str(i): int(total_counts[i]) for i in range(10) if total_counts[i] > 0},
        "class_area_km2": {str(i): float(total_counts[i] * 0.0009) for i in CLASS_NAMES},
    }


def read_surfdata_inputs() -> dict[str, Any]:
    required = TARGET_VARIABLES | {"LONGXY", "LATIXY", "PCT_CFT", "PCT_GLC_MEC"}
    with nc.Dataset(ORIGINAL_SURFDATA, "r") as ds:
        ds.set_auto_mask(False)
        missing = sorted(required - set(ds.variables))
        if missing:
            raise KeyError(f"surfdata missing required variables: {missing}")
        dims = {name: len(dim) for name, dim in ds.dimensions.items()}
        if dims.get("lsmlat") != 112 or dims.get("lsmlon") != 117:
            raise ValueError(f"Expected surfdata 112 x 117, got {dims}")
        if dims.get("natpft") != 15 or dims.get("numurbl") != 3:
            raise ValueError(f"Unexpected natpft/numurbl dimensions: {dims}")
        data = {
            "dims": dims,
            "data_model": ds.data_model,
            "lon": np.asarray(ds.variables["LONGXY"][:], dtype=np.float64),
            "lat": np.asarray(ds.variables["LATIXY"][:], dtype=np.float64),
            "crop": np.asarray(ds.variables["PCT_CROP"][:], dtype=np.float64),
            "natveg": np.asarray(ds.variables["PCT_NATVEG"][:], dtype=np.float64),
            "lake": np.asarray(ds.variables["PCT_LAKE"][:], dtype=np.float64),
            "wetland": np.asarray(ds.variables["PCT_WETLAND"][:], dtype=np.float64),
            "glacier": np.asarray(ds.variables["PCT_GLACIER"][:], dtype=np.float64),
            "urban_layers": np.asarray(ds.variables["PCT_URBAN"][:], dtype=np.float64),
            "pft": np.asarray(ds.variables["PCT_NAT_PFT"][:], dtype=np.float64),
        }
        original_landunit = (
            data["crop"] + data["natveg"] + data["lake"] + data["wetland"]
            + data["glacier"] + data["urban_layers"].sum(axis=0)
        )
        original_pft_sum = data["pft"].sum(axis=0)
        if np.max(np.abs(original_landunit - 100.0)) > TOL:
            raise ValueError("Original surfdata landunit sum is not 100")
        if np.max(np.abs(original_pft_sum - 100.0)) > TOL:
            raise ValueError("Original surfdata PCT_NAT_PFT sum is not 100 on every cell")
        return data


def read_grid_and_validate(surf: dict[str, Any]) -> dict[str, Any]:
    grid = gpd.read_file(GRID_PATH).sort_values(["grid_row", "grid_col"]).reset_index(drop=True)
    boundary_gdf = gpd.read_file(BOUNDARY_PATH)
    required_columns = {"grid_row", "grid_col", "modelmask", "basinfrac", "geometry"}
    missing = sorted(required_columns - set(grid.columns))
    if missing:
        raise KeyError(f"grid shapefile missing required fields: {missing}")
    if grid.crs is None or not grid.crs.is_projected:
        raise ValueError(f"Expected projected 5 km grid, got {grid.crs}")
    if boundary_gdf.crs is None:
        raise ValueError("Henan boundary has no CRS")

    nlat, nlon = surf["lat"].shape
    if len(grid) != nlat * nlon:
        raise ValueError(f"grid has {len(grid)} cells but surfdata has {nlat * nlon}")
    expected_rows = np.repeat(np.arange(nlat), nlon)
    expected_cols = np.tile(np.arange(nlon), nlat)
    if not np.array_equal(grid["grid_row"].to_numpy(), expected_rows):
        raise ValueError("grid_row order does not match surfdata C order")
    if not np.array_equal(grid["grid_col"].to_numpy(), expected_cols):
        raise ValueError("grid_col order does not match surfdata C order")
    element_mask = grid["modelmask"].to_numpy(dtype=np.int32)
    if set(np.unique(element_mask).tolist()) - {0, 1}:
        raise ValueError(f"Unexpected modelmask values: {np.unique(element_mask)}")

    center_geo = gpd.GeoSeries(grid.geometry.centroid, crs=grid.crs).to_crs("EPSG:4326")
    centers = np.column_stack([center_geo.x.to_numpy(), center_geo.y.to_numpy()])
    surf_centers = np.column_stack([surf["lon"].ravel(order="C"), surf["lat"].ravel(order="C")])
    center_max_diff = float(np.max(np.abs(centers - surf_centers)))
    if center_max_diff > 1.0e-10:
        raise ValueError(f"grid/surfdata center ordering mismatch; max difference={center_max_diff}")

    boundary = boundary_gdf.to_crs(grid.crs).geometry.union_all()
    if boundary.is_empty or not boundary.is_valid:
        raise ValueError("Henan boundary geometry is empty or invalid")
    clipped_geometry = grid.geometry.intersection(boundary)
    intersection_area = clipped_geometry.area.to_numpy(dtype=np.float64)
    boundary_active = intersection_area > 0.0
    mask_disagreement = int(np.sum(boundary_active != element_mask.astype(bool)))
    if mask_disagreement:
        raise ValueError(f"Henan boundary disagrees with modelmask in {mask_disagreement} cells")
    calculated_fraction = intersection_area / grid.geometry.area.to_numpy(dtype=np.float64)
    fraction_max_diff = float(np.max(np.abs(calculated_fraction - grid["basinfrac"].to_numpy(dtype=np.float64))))
    if fraction_max_diff > 1.0e-8:
        raise ValueError(f"provincial boundary differs from stored basin fractions: max diff={fraction_max_diff}")

    return {
        "grid_dims": np.asarray([nlon, nlat], dtype=np.int64),
        "centers": centers,
        "active_flat": element_mask.astype(bool),
        "active": element_mask.astype(bool).reshape(nlat, nlon, order="C"),
        "polygons": grid.geometry.tolist(),
        "clipped_polygons": clipped_geometry.tolist(),
        "grid_crs": grid.crs,
        "boundary": boundary,
        "basin_fraction": calculated_fraction.reshape(nlat, nlon, order="C"),
        "boundary_area_km2": float(boundary.area / 1.0e6),
        "boundary_fraction_max_abs_diff": fraction_max_diff,
        "center_max_abs_diff_degrees": center_max_diff,
    }


def aggregate_clcd(mesh: dict[str, Any], surf_shape: tuple[int, int]) -> dict[str, Any]:
    nlat, nlon = surf_shape
    coverage = np.full(surf_shape, np.nan, dtype=np.float64)
    inside_pixels = np.zeros(surf_shape, dtype=np.int64)
    valid_pixels = np.zeros(surf_shape, dtype=np.int64)
    class_full_pct = {class_id: np.zeros(surf_shape, dtype=np.float64) for class_id in CLASS_NAMES}
    class_aggregated_counts = {class_id: 0 for class_id in CLASS_NAMES}
    class_cell_counts = {class_id: 0 for class_id in CLASS_NAMES}
    source_valid_pixels = {province: 0 for province in CLCD_PROVINCES}

    active_indices = np.flatnonzero(mesh["active_flat"])
    with ExitStack() as stack:
        sources = {
            province: stack.enter_context(rasterio.open(CLCD_RASTER_PATHS[province]))
            for province in CLCD_PROVINCES
        }
        reference = sources["henan"]
        transformers = {
            province: Transformer.from_crs(mesh["grid_crs"], src.crs, always_xy=True)
            for province, src in sources.items()
        }
        for sequence, flat_index in enumerate(active_indices, start=1):
            row, col = divmod(int(flat_index), nlon)
            reference_polygon = shapely_transform(
                transformers["henan"].transform, mesh["polygons"][flat_index]
            )
            try:
                reference_window = geometry_window(
                    reference, [mapping(reference_polygon)], boundless=True
                )
            except Exception:
                coverage[row, col] = 0.0
                continue
            inside_reference = geometry_mask(
                [mapping(reference_polygon)],
                out_shape=(reference_window.height, reference_window.width),
                transform=reference.window_transform(reference_window),
                invert=True,
                all_touched=False,
            )
            inside_count = int(inside_reference.sum())
            counts_total = np.zeros(10, dtype=np.int64)
            for province, src in sources.items():
                polygon = shapely_transform(
                    transformers[province].transform, mesh["polygons"][flat_index]
                )
                try:
                    window = geometry_window(src, [mapping(polygon)], boundless=True)
                except Exception:
                    continue
                values = src.read(1, window=window, boundless=True, fill_value=NODATA)
                inside = geometry_mask(
                    [mapping(polygon)],
                    out_shape=values.shape,
                    transform=src.window_transform(window),
                    invert=True,
                    all_touched=False,
                )
                valid = inside & (values != NODATA)
                if not np.any(valid):
                    continue
                tile_counts = np.bincount(values[valid].astype(np.int64), minlength=10)
                counts_total += tile_counts[:10]
                source_valid_pixels[province] += int(valid.sum())

            valid_count = int(counts_total.sum())
            # Provincial tiles are independently clipped and may share a seam pixel. Keep
            # the denominator tied to the full 5 km target cell and cap any tiny overlap.
            if inside_count and valid_count > inside_count:
                counts_total = np.rint(counts_total * (inside_count / valid_count)).astype(np.int64)
                valid_count = int(counts_total.sum())
            inside_pixels[row, col] = inside_count
            valid_pixels[row, col] = valid_count
            coverage[row, col] = min(valid_count / inside_count, 1.0) if inside_count else 0.0
            if valid_count:
                for class_id in CLASS_NAMES:
                    count = int(counts_total[class_id])
                    class_full_pct[class_id][row, col] = count / inside_count * 100.0
                    class_aggregated_counts[class_id] += count
                    if count:
                        class_cell_counts[class_id] += 1
            if sequence % 500 == 0 or sequence == len(active_indices):
                LOGGER.info("Mosaicked CLCD for %d/%d active cells", sequence, len(active_indices))

    active_cov = coverage[mesh["active"]]
    if np.any(~np.isfinite(active_cov)):
        raise ValueError("Some active cells were not assigned a CLCD coverage value")
    return {
        "coverage": coverage,
        "inside_pixels": inside_pixels,
        "valid_pixels": valid_pixels,
        "class_full_pct": class_full_pct,
        "class_aggregated_counts": class_aggregated_counts,
        "class_cell_counts": class_cell_counts,
        "source_valid_pixels": source_valid_pixels,
    }


def build_replacement(surf: dict[str, Any], mesh: dict[str, Any], agg: dict[str, Any]) -> dict[str, Any]:
    active = mesh["active"]
    coverage = agg["coverage"]
    replace = active & (coverage > 0.0)
    no_coverage = active & (coverage <= 0.0)
    missing_fraction = np.zeros_like(coverage)
    missing_fraction[replace] = 1.0 - coverage[replace]

    old_pft = surf["pft"]
    old_pft_sum = old_pft.sum(axis=0)
    old_pft_norm = old_pft / old_pft_sum[None, :, :] * 100.0
    old_natural_components = {
        "barren": surf["natveg"] * old_pft_norm[PFT_GROUPS["bare"]].sum(axis=0) / 100.0,
        "forest": surf["natveg"] * old_pft_norm[PFT_GROUPS["tree"]].sum(axis=0) / 100.0,
        "shrub": surf["natveg"] * old_pft_norm[PFT_GROUPS["shrub"]].sum(axis=0) / 100.0,
        "grass": surf["natveg"] * old_pft_norm[PFT_GROUPS["grass"]].sum(axis=0) / 100.0,
    }
    old_urban_total = surf["urban_layers"].sum(axis=0)
    old_components = {
        "crop": surf["crop"],
        "forest": old_natural_components["forest"],
        "shrub": old_natural_components["shrub"],
        "grass": old_natural_components["grass"],
        "lake": surf["lake"],
        "glacier": surf["glacier"],
        "barren": old_natural_components["barren"],
        "urban": old_urban_total,
        "wetland": surf["wetland"],
    }
    class_for_component = {
        "crop": 1, "forest": 2, "shrub": 3, "grass": 4, "lake": 5,
        "glacier": 6, "barren": 7, "urban": 8, "wetland": 9,
    }
    components = {name: values.copy() for name, values in old_components.items()}
    for name, class_id in class_for_component.items():
        components[name][replace] = (
            agg["class_full_pct"][class_id][replace]
            + missing_fraction[replace] * old_components[name][replace]
        )

    component_sum = np.zeros_like(surf["crop"])
    for values in components.values():
        component_sum += values
    scale = np.ones_like(component_sum)
    scale[replace] = 100.0 / component_sum[replace]
    for values in components.values():
        values[replace] *= scale[replace]

    new_natveg = components["forest"] + components["shrub"] + components["grass"] + components["barren"]
    # Cells not actually covered by CLCD must remain bit-for-bit identical to the original.
    # Re-summing the four natural groups can introduce harmless roundoff, so copy them directly.
    new_natveg[~replace] = surf["natveg"][~replace]

    new_urban_layers = surf["urban_layers"].copy()
    has_old_urban = old_urban_total > 0.0
    use_old_ratio = replace & has_old_urban
    for layer in range(new_urban_layers.shape[0]):
        new_urban_layers[layer, use_old_ratio] = (
            surf["urban_layers"][layer, use_old_ratio]
            / old_urban_total[use_old_ratio]
            * components["urban"][use_old_ratio]
        )
    urban_fallback = replace & (~has_old_urban) & (components["urban"] > 0.0)
    if np.any(urban_fallback):
        new_urban_layers[:, urban_fallback] = 0.0
        new_urban_layers[-1, urban_fallback] = components["urban"][urban_fallback]

    new_pft = old_pft.copy()
    rows, cols = np.where(replace)
    for row, col in zip(rows, cols):
        if new_natveg[row, col] <= 1.0e-12:
            if old_pft_sum[row, col] <= 1.0e-12:
                new_pft[:, row, col] = 0.0
                new_pft[PFT_FALLBACK["grass"], row, col] = 100.0
            continue
        new_pft[:, row, col] = 0.0
        new_pft[0, row, col] = components["barren"][row, col] / new_natveg[row, col] * 100.0
        for group_name, component_name in [("tree", "forest"), ("shrub", "shrub"), ("grass", "grass")]:
            group_indices = PFT_GROUPS[group_name]
            group_target = components[component_name][row, col] / new_natveg[row, col] * 100.0
            old_group = old_pft[group_indices, row, col]
            old_group_sum = float(old_group.sum())
            if old_group_sum > 1.0e-12:
                new_pft[group_indices, row, col] = old_group / old_group_sum * group_target
            elif group_target > 0.0:
                new_pft[PFT_FALLBACK[group_name], row, col] = group_target
        pft_total = float(new_pft[:, row, col].sum())
        if pft_total <= 1.0e-12:
            new_pft[PFT_FALLBACK["grass"], row, col] = 100.0
        else:
            new_pft[:, row, col] *= 100.0 / pft_total

    result = {
        "PCT_CROP": components["crop"],
        "PCT_NATVEG": new_natveg,
        "PCT_LAKE": components["lake"],
        "PCT_WETLAND": components["wetland"],
        "PCT_GLACIER": components["glacier"],
        "PCT_URBAN": new_urban_layers,
        "PCT_NAT_PFT": new_pft,
        "replace_mask": replace,
        "no_coverage_mask": no_coverage,
        "urban_fallback_mask": urban_fallback,
        "natural_components": {
            "forest": components["forest"],
            "shrub": components["shrub"],
            "grass": components["grass"],
            "barren": components["barren"],
        },
    }
    return result


def write_temporary_surfdata(replacement: dict[str, Any]) -> None:
    if TEMP_SURFDATA.exists():
        TEMP_SURFDATA.unlink()
    shutil.copy2(ORIGINAL_SURFDATA, TEMP_SURFDATA)
    with nc.Dataset(TEMP_SURFDATA, "r+") as ds:
        for name in TARGET_VARIABLES:
            ds.variables[name][:] = replacement[name]
        ds.setncattr("CLCD_replace_source", f"{CLCD_ZIP_PATH}::{','.join(CLCD_MEMBERS.values())}")
        ds.setncattr("CLCD_replace_year", np.int32(YEAR))
        ds.setncattr("CLCD_replace_nodata_policy", "valid CLCD fraction + original surfdata for uncovered fraction; NoData=0")
        ds.setncattr("CLCD_replace_grid", str(GRID_PATH))
        ds.setncattr("CLCD_replace_boundary", str(BOUNDARY_PATH))
        ds.setncattr("CLCD_replace_script", SCRIPT_PATH.name)
        ds.setncattr("CLCD_replace_time", datetime.now().astimezone().isoformat(timespec="seconds"))
        ds.sync()


def validate_output(
    surf: dict[str, Any], mesh: dict[str, Any], replacement: dict[str, Any], original_hash_before: str
) -> dict[str, Any]:
    inactive = ~mesh["active"]
    no_coverage = replacement["no_coverage_mask"]
    non_target_changed: list[str] = []
    original_attrs_changed: list[str] = []
    with nc.Dataset(ORIGINAL_SURFDATA, "r") as original, nc.Dataset(TEMP_SURFDATA, "r") as output:
        original.set_auto_mask(False)
        output.set_auto_mask(False)
        if original.data_model != output.data_model:
            raise ValueError(f"NetCDF format changed: {original.data_model} -> {output.data_model}")
        if set(original.variables) != set(output.variables):
            raise ValueError("Output variable set differs from original")
        if {k: len(v) for k, v in original.dimensions.items()} != {k: len(v) for k, v in output.dimensions.items()}:
            raise ValueError("Output dimensions differ from original")
        for attr in original.ncattrs():
            if attr not in output.ncattrs() or not attr_equal(original.getncattr(attr), output.getncattr(attr)):
                original_attrs_changed.append(attr)
        for name in original.variables:
            if name not in TARGET_VARIABLES and not variables_equal_chunked(original.variables[name], output.variables[name]):
                non_target_changed.append(name)

        crop = np.asarray(output.variables["PCT_CROP"][:], dtype=np.float64)
        natveg = np.asarray(output.variables["PCT_NATVEG"][:], dtype=np.float64)
        lake = np.asarray(output.variables["PCT_LAKE"][:], dtype=np.float64)
        wetland = np.asarray(output.variables["PCT_WETLAND"][:], dtype=np.float64)
        glacier = np.asarray(output.variables["PCT_GLACIER"][:], dtype=np.float64)
        urban = np.asarray(output.variables["PCT_URBAN"][:], dtype=np.float64)
        pft = np.asarray(output.variables["PCT_NAT_PFT"][:], dtype=np.float64)
        landunit_sum = crop + natveg + lake + wetland + glacier + urban.sum(axis=0)
        pft_sum = pft.sum(axis=0)

        target_arrays = {
            "PCT_CROP": crop,
            "PCT_NATVEG": natveg,
            "PCT_LAKE": lake,
            "PCT_WETLAND": wetland,
            "PCT_GLACIER": glacier,
            "PCT_URBAN": urban,
            "PCT_NAT_PFT": pft,
        }
        bad_value_counts = {}
        for name, values in target_arrays.items():
            bad_value_counts[name] = int(np.sum((~np.isfinite(values)) | (values < -TOL) | (values > 100.0 + TOL)))

        old_target_arrays = {
            "PCT_CROP": surf["crop"],
            "PCT_NATVEG": surf["natveg"],
            "PCT_LAKE": surf["lake"],
            "PCT_WETLAND": surf["wetland"],
            "PCT_GLACIER": surf["glacier"],
            "PCT_URBAN": surf["urban_layers"],
            "PCT_NAT_PFT": surf["pft"],
        }
        outside_changed = {}
        no_coverage_changed = {}
        modified_cell_counts = {}
        for name, values in target_arrays.items():
            old_values = old_target_arrays[name]
            if values.ndim == 3:
                cell_changed = np.any(values != old_values, axis=0)
            else:
                cell_changed = values != old_values
            modified_cell_counts[name] = int(cell_changed.sum())
            outside_changed[name] = int(cell_changed[inactive].sum())
            no_coverage_changed[name] = int(cell_changed[no_coverage].sum())

    original_hash_after = sha256_file(ORIGINAL_SURFDATA)
    validation = {
        "netcdf_data_model": surf["data_model"],
        "landunit_sum_min": float(landunit_sum.min()),
        "landunit_sum_max": float(landunit_sum.max()),
        "landunit_bad_cell_count": int(np.sum(np.abs(landunit_sum - 100.0) > TOL)),
        "pft_sum_min": float(pft_sum.min()),
        "pft_sum_max": float(pft_sum.max()),
        "pft_bad_all_cell_count": int(np.sum(np.abs(pft_sum - 100.0) > TOL)),
        "urban_total_max_abs_error": float(np.max(np.abs(urban.sum(axis=0) - replacement["PCT_URBAN"].sum(axis=0)))),
        "bad_value_counts": bad_value_counts,
        "outside_changed_cell_counts": outside_changed,
        "no_coverage_changed_cell_counts": no_coverage_changed,
        "modified_cell_counts": modified_cell_counts,
        "non_target_changed_variables": non_target_changed,
        "original_global_attrs_changed": original_attrs_changed,
        "original_sha256_before": original_hash_before,
        "original_sha256_after": original_hash_after,
        "original_unchanged": original_hash_before == original_hash_after,
    }
    failures = []
    if validation["landunit_bad_cell_count"]:
        failures.append("landunit sum")
    if validation["pft_bad_all_cell_count"]:
        failures.append("PCT_NAT_PFT sum")
    if any(bad_value_counts.values()):
        failures.append("invalid target values")
    if any(outside_changed.values()):
        failures.append("outside cells changed")
    if any(no_coverage_changed.values()):
        failures.append("zero-coverage active cells changed")
    if non_target_changed:
        failures.append("non-target variables changed")
    if original_attrs_changed:
        failures.append("original global attrs changed")
    if original_hash_before != original_hash_after:
        failures.append("original file changed")
    if failures:
        raise ValueError("Output validation failed: " + ", ".join(failures))
    return validation


def write_cell_qa(
    surf: dict[str, Any], mesh: dict[str, Any], agg: dict[str, Any], replacement: dict[str, Any]
) -> None:
    nlat, nlon = surf["lat"].shape
    old_urban = surf["urban_layers"].sum(axis=0)
    new_urban = replacement["PCT_URBAN"].sum(axis=0)
    fieldnames = [
        "flat_index_0based", "row_0based", "col_0based", "longitude", "latitude", "active",
        "coverage_status", "clcd_valid_fraction", "inside_pixel_count", "valid_pixel_count",
    ]
    fieldnames += [f"clcd_class_{i}_full_cell_pct" for i in CLASS_NAMES]
    for prefix in ["old", "new"]:
        fieldnames += [
            f"{prefix}_pct_crop", f"{prefix}_pct_natveg", f"{prefix}_pct_lake",
            f"{prefix}_pct_wetland", f"{prefix}_pct_glacier", f"{prefix}_pct_urban_total",
        ]
    with CELL_QA_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for flat_index in range(nlat * nlon):
            row, col = divmod(flat_index, nlon)
            active = bool(mesh["active"][row, col])
            cov = agg["coverage"][row, col]
            if not active:
                status = "outside"
                cov_out: Any = ""
            elif cov <= 0.0:
                status = "no_coverage_keep_original"
                cov_out = float(cov)
            elif cov >= 1.0 - 1.0e-12:
                status = "full"
                cov_out = float(cov)
            else:
                status = "partial_blend"
                cov_out = float(cov)
            row_data = {
                "flat_index_0based": flat_index,
                "row_0based": row,
                "col_0based": col,
                "longitude": float(surf["lon"][row, col]),
                "latitude": float(surf["lat"][row, col]),
                "active": int(active),
                "coverage_status": status,
                "clcd_valid_fraction": cov_out,
                "inside_pixel_count": int(agg["inside_pixels"][row, col]),
                "valid_pixel_count": int(agg["valid_pixels"][row, col]),
                "old_pct_crop": float(surf["crop"][row, col]),
                "old_pct_natveg": float(surf["natveg"][row, col]),
                "old_pct_lake": float(surf["lake"][row, col]),
                "old_pct_wetland": float(surf["wetland"][row, col]),
                "old_pct_glacier": float(surf["glacier"][row, col]),
                "old_pct_urban_total": float(old_urban[row, col]),
                "new_pct_crop": float(replacement["PCT_CROP"][row, col]),
                "new_pct_natveg": float(replacement["PCT_NATVEG"][row, col]),
                "new_pct_lake": float(replacement["PCT_LAKE"][row, col]),
                "new_pct_wetland": float(replacement["PCT_WETLAND"][row, col]),
                "new_pct_glacier": float(replacement["PCT_GLACIER"][row, col]),
                "new_pct_urban_total": float(new_urban[row, col]),
            }
            for class_id in CLASS_NAMES:
                row_data[f"clcd_class_{class_id}_full_cell_pct"] = float(agg["class_full_pct"][class_id][row, col])
            writer.writerow(row_data)


def write_qa_figure(surf: dict[str, Any], mesh: dict[str, Any], replacement: dict[str, Any]) -> None:
    active = mesh["active"]
    old_fields = [surf["crop"], surf["natveg"], surf["lake"], surf["glacier"]]
    new_fields = [
        replacement["PCT_CROP"], replacement["PCT_NATVEG"],
        replacement["PCT_LAKE"], replacement["PCT_GLACIER"],
    ]
    names = ["PCT_CROP", "PCT_NATVEG", "PCT_LAKE", "PCT_GLACIER"]
    fig, axes = plt.subplots(4, 3, figsize=(15, 18), constrained_layout=True)
    for row, (name, old, new) in enumerate(zip(names, old_fields, new_fields)):
        old_masked = np.where(active, old, np.nan)
        new_masked = np.where(active, new, np.nan)
        diff_masked = np.where(active, new - old, np.nan)
        vmin = float(np.nanmin([np.nanmin(old_masked), np.nanmin(new_masked)]))
        vmax = float(np.nanmax([np.nanmax(old_masked), np.nanmax(new_masked)]))
        vmax_diff = max(float(np.nanmax(np.abs(diff_masked))), 1.0e-12)
        images = [
            axes[row, 0].imshow(old_masked, origin="upper", vmin=vmin, vmax=vmax, cmap="viridis"),
            axes[row, 1].imshow(new_masked, origin="upper", vmin=vmin, vmax=vmax, cmap="viridis"),
            axes[row, 2].imshow(diff_masked, origin="upper", vmin=-vmax_diff, vmax=vmax_diff, cmap="RdBu_r"),
        ]
        axes[row, 0].set_title(f"Original {name}")
        axes[row, 1].set_title(f"CLCD-replaced {name}")
        axes[row, 2].set_title(f"Difference {name}")
        for ax, image in zip(axes[row], images):
            ax.set_xlabel("lsmlon index")
            ax.set_ylabel("lsmlat index")
            fig.colorbar(image, ax=ax, shrink=0.82)
    fig.suptitle("Henan 5 km surfdata: original vs CLCD 1985", fontsize=16)
    fig.savefig(QA_FIGURE_PATH, dpi=180)
    plt.close(fig)


def run() -> dict[str, Any]:
    LOGGER.info("Starting Henan 1985 CLCD surfdata replacement")
    for required_path in [ORIGINAL_SURFDATA, GRID_PATH, BOUNDARY_PATH, CLCD_ZIP_PATH]:
        if not required_path.is_file():
            raise FileNotFoundError(required_path)
    if YEAR != 1985 or "1985" not in ORIGINAL_SURFDATA.name or not all("1985" in member for member in CLCD_MEMBERS.values()):
        raise ValueError("This run is restricted to 1985")
    if OUTPUT_SURFDATA.exists() and not OVERWRITE:
        raise FileExistsError(OUTPUT_SURFDATA)

    original_hash_before = sha256_file(ORIGINAL_SURFDATA)
    LOGGER.info("Original surfdata SHA-256: %s", original_hash_before)
    clcd_info = inspect_clcd()
    LOGGER.info("CLCD mosaic sources validated: tiles=%d, nodata=%s", len(clcd_info["provinces"]), clcd_info["nodata"])
    surf = read_surfdata_inputs()
    mesh = read_grid_and_validate(surf)
    LOGGER.info(
        "Grid and provincial boundary validated: cells=%d, active=%d, outside=%d, center max diff=%.3g degrees",
        mesh["active"].size,
        int(mesh["active"].sum()),
        int((~mesh["active"]).sum()),
        mesh["center_max_abs_diff_degrees"],
    )
    agg = aggregate_clcd(mesh, surf["lat"].shape)
    active_cov = agg["coverage"][mesh["active"]]
    coverage_summary = {
        "active_cell_count": int(mesh["active"].sum()),
        "outside_cell_count": int((~mesh["active"]).sum()),
        "full_coverage_cell_count": int(np.sum(active_cov >= 1.0 - 1.0e-12)),
        "partial_coverage_cell_count": int(np.sum((active_cov > 0.0) & (active_cov < 1.0 - 1.0e-12))),
        "zero_coverage_cell_count": int(np.sum(active_cov <= 0.0)),
        "coverage_min": float(active_cov.min()),
        "coverage_max": float(active_cov.max()),
        "coverage_mean": float(active_cov.mean()),
        "coverage_quantiles": {
            str(q): float(v) for q, v in zip(
                [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0],
                np.quantile(active_cov, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]),
            )
        },
        "class_cell_counts": agg["class_cell_counts"],
        "aggregated_class_pixel_counts": agg["class_aggregated_counts"],
        "source_valid_pixel_counts": agg["source_valid_pixels"],
        "aggregated_class_area_km2": {
            str(i): float(agg["class_aggregated_counts"][i] * 0.0009) for i in CLASS_NAMES
        },
    }
    LOGGER.info(
        "Coverage: full=%d, partial=%d, zero=%d, mean=%.6f",
        coverage_summary["full_coverage_cell_count"],
        coverage_summary["partial_coverage_cell_count"],
        coverage_summary["zero_coverage_cell_count"],
        coverage_summary["coverage_mean"],
    )

    replacement = build_replacement(surf, mesh, agg)
    LOGGER.info(
        "Replacement prepared: replaced=%d, no-coverage kept=%d, urban fallback=%d",
        int(replacement["replace_mask"].sum()),
        int(replacement["no_coverage_mask"].sum()),
        int(replacement["urban_fallback_mask"].sum()),
    )
    try:
        write_temporary_surfdata(replacement)
        validation = validate_output(surf, mesh, replacement, original_hash_before)
        LOGGER.info("Temporary NetCDF passed all validation checks")
        if OUTPUT_SURFDATA.exists():
            OUTPUT_SURFDATA.unlink()
        os.replace(TEMP_SURFDATA, OUTPUT_SURFDATA)
    except Exception:
        LOGGER.exception("Replacement failed before final output promotion")
        if TEMP_SURFDATA.exists():
            TEMP_SURFDATA.unlink()
        raise

    write_cell_qa(surf, mesh, agg, replacement)
    write_qa_figure(surf, mesh, replacement)
    output_hash = sha256_file(OUTPUT_SURFDATA)
    report = {
        "status": "passed",
        "run_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "year": YEAR,
        "inputs": {
            "original_surfdata": str(ORIGINAL_SURFDATA),
            "grid": str(GRID_PATH),
            "henan_boundary": str(BOUNDARY_PATH),
            "clcd_zip": str(CLCD_ZIP_PATH),
            "clcd_members": CLCD_MEMBERS,
        },
        "outputs": {
            "surfdata": str(OUTPUT_SURFDATA),
            "script": str(SCRIPT_PATH),
            "log": str(LOG_PATH),
            "qa_json": str(QA_JSON_PATH),
            "cell_qa_csv": str(CELL_QA_PATH),
            "qa_figure": str(QA_FIGURE_PATH),
        },
        "policy": {
            "nodata": NODATA,
            "partial_coverage": "CLCD valid fraction plus original surfdata for uncovered fraction",
            "active_modelmask_value": 1,
            "outside_cells": "unchanged",
            "class_mapping": {
                "1": "PCT_CROP", "2": "PCT_NATVEG/tree", "3": "PCT_NATVEG/shrub",
                "4": "PCT_NATVEG/grass", "5": "PCT_LAKE", "6": "PCT_GLACIER",
                "7": "PCT_NATVEG/bare", "8": "PCT_URBAN", "9": "PCT_WETLAND",
            },
            "pft_groups": PFT_GROUPS,
            "pft_fallback": PFT_FALLBACK,
            "urban_fallback": "last urban density layer",
        },
        "surfdata_dimensions": surf["dims"],
        "grid": {
            "orig_grid_dims": mesh["grid_dims"],
            "active_cell_count": int(mesh["active"].sum()),
            "outside_cell_count": int((~mesh["active"]).sum()),
            "center_max_abs_diff_degrees": mesh["center_max_abs_diff_degrees"],
            "grid_crs": str(mesh["grid_crs"]),
            "boundary_area_km2": mesh["boundary_area_km2"],
            "boundary_fraction_max_abs_diff": mesh["boundary_fraction_max_abs_diff"],
        },
        "clcd": clcd_info,
        "coverage": coverage_summary,
        "replacement": {
            "replace_cell_count": int(replacement["replace_mask"].sum()),
            "kept_original_no_coverage_cell_count": int(replacement["no_coverage_mask"].sum()),
            "urban_fallback_cell_count": int(replacement["urban_fallback_mask"].sum()),
        },
        "validation": validation,
        "output_sha256": output_hash,
    }
    QA_JSON_PATH.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Final surfdata: %s", OUTPUT_SURFDATA)
    LOGGER.info("Output SHA-256: %s", output_hash)
    LOGGER.info("QA report: %s", QA_JSON_PATH)
    LOGGER.info("All requested outputs completed successfully")
    return json_safe(report)

if __name__ == "__main__":
    _setup_logger()
    run()


