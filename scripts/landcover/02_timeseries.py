#!/usr/bin/env python
"""Replace Henan 5 km land-cover fractions, preserving management data.

--self-test checks numerical
policies; --aggregate-only --years 1990,2025 builds selected raster caches.
The default run processes and validates all 1985--2025 slices before publishing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely.geometry import box, mapping

WORKSPACE = Path(__file__).resolve().parents[2]
BASE = WORKSPACE / "inputs"
OUTPUT_DIR = BASE / "modify_surfdata&timeseries"
ORIGIN_DIR = BASE / "origin_surfdata&timeseries"
SOURCE_TS = ORIGIN_DIR / "landuse.timeseries_Henan_5km_SSP2-4.5_1985-2025_78pfts_c260912.nc"
SOURCE_SURF = OUTPUT_DIR / "surfdata_Henan_5km_SSP2-4.5_1985_78pfts_CLCD_c260914.nc"
GRID = BASE / "henan_5km_grid_outputs" / "henan_5km_grid_full.shp"
CROP_DIR = BASE / "CLCD_henan_1985_2020"
CLCD_DIR = BASE / "CLCD"
STEM = "replace_Henan_landuse_timeseries_CLCD"
OUTPUT_NC = OUTPUT_DIR / "landuse_CLCD_conversion.nc"
CACHE_DIR = OUTPUT_DIR / ".clcd_timeseries_cache"
TARGETS = ("PCT_CROP", "PCT_LAKE", "PCT_URBAN", "PCT_NAT_PFT", "PCT_CFT")
YEARS = np.arange(1985, 2026)
SHAPE = (112, 117)
N = int(np.prod(SHAPE))
TOL = 1e-8
GROUPS = {2: np.arange(1, 9), 3: np.arange(9, 12), 4: np.arange(12, 15)}
FALLBACKS = {2: 7, 3: 10, 4: 13}
PROVINCES = ("henan", "anhui", "hebei", "hubei", "shaanxi", "shandong", "shanxi", "jiangsu")
LOGGER = logging.getLogger(STEM)
CACHE_VERSION = 1


def setup_logger() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(OUTPUT_DIR / f"{STEM}.log", mode="a", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def memory_dataset(path: Path):
    return netCDF4.Dataset("input.nc", memory=path.read_bytes())


def equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if np.issubdtype(a.dtype, np.inexact):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def canonical_hash(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def read_grid(surf, ts) -> tuple:
    with memory_dataset(ORIGIN_DIR / "lnd_mesh_Henan_5km_hist.nc") as mesh, memory_dataset(ORIGIN_DIR / "mask_mesh_Henan_5km_hist.nc") as inverse:
        m = np.asarray(mesh["elementMask"][:])
        if not np.array_equal(m, 1 - np.asarray(inverse["elementMask"][:])):
            raise ValueError("lnd_mesh/mask_mesh are not complementary")
        if not np.array_equal(mesh["origGridDims"][:], [117, 112]):
            raise ValueError("Unexpected mesh dimensions")
    active = m.reshape(SHAPE) == 1
    if active.sum() != 6997 or set(np.unique(m)) != {0, 1}:
        raise ValueError("Unexpected active mesh")
    grid = gpd.read_file(GRID).sort_values(["grid_row", "grid_col"]).reset_index(drop=True)
    if len(grid) != N or not np.array_equal(grid.modelmask.to_numpy(), m):
        raise ValueError("Grid/mesh mask mismatch")
    if not np.array_equal(grid.grid_row.to_numpy(), np.repeat(np.arange(112), 117)) or not np.array_equal(grid.grid_col.to_numpy(), np.tile(np.arange(117), 112)):
        raise ValueError("Grid order mismatch")
    if not np.array_equal(ts["YEAR"][:], YEARS) or not np.array_equal(ts["time"][:], YEARS):
        raise ValueError("Expected 1985--2025 time coordinates")
    if not np.array_equal(ts["natpft"][:], np.arange(15)) or not np.array_equal(ts["cft"][:], np.arange(15, 79)):
        raise ValueError("Unexpected PFT/CFT indices")
    centers = gpd.GeoSeries(grid.geometry.centroid, crs=grid.crs).to_crs("EPSG:4326")
    for k, expected in (("LONGXY", centers.x.to_numpy().reshape(SHAPE)), ("LATIXY", centers.y.to_numpy().reshape(SHAPE))):
        if not np.array_equal(ts[k][:], surf[k][:]) or np.max(np.abs(ts[k][:] - expected)) > 1e-10:
            raise ValueError(f"Grid coordinates do not match {k}")
    static = sum(np.asarray(surf[k][:], dtype=np.float64) for k in ("PCT_GLACIER", "PCT_WETLAND", "PCT_OCEAN"))
    # The agreed policy is valid because these static classes are absent here.
    if np.any(static[active] != 0):
        raise ValueError("Nonzero static glacier/wetland/ocean requires a revised mapping")
    return grid, active, static


def label_grid(grid, active, raster) -> tuple:
    """Rasterize whole target polygons on the source's pixel-center lattice."""
    projected = grid.loc[active.ravel()].to_crs(raster.crs)
    key = canonical_hash({"version": CACHE_VERSION, "crs": raster.crs.to_wkt(), "transform": tuple(raster.transform), "grid": [signature(GRID.with_suffix(ext)) for ext in (".shp", ".shx", ".dbf", ".prj")]})
    path = CACHE_DIR / f"labels_{key[:16]}.tif"
    bounds = projected.total_bounds
    raw = from_bounds(*bounds, raster.transform)
    col, row = int(np.floor(raw.col_off)) - 1, int(np.floor(raw.row_off)) - 1
    right, bottom = int(np.ceil(raw.col_off + raw.width)) + 1, int(np.ceil(raw.row_off + raw.height)) + 1
    window = Window(col, row, right - col, bottom - row)
    transform = window_transform(window, raster.transform)
    if not path.exists():
        pending = path.with_suffix(".partial.tif")
        with rasterio.open(pending, "w", driver="GTiff", height=int(window.height), width=int(window.width), count=1, dtype="uint16", crs=raster.crs, transform=transform, nodata=0, tiled=True, blockxsize=512, blockysize=512, compress="LZW", predictor=2) as dst:
            for off in range(0, dst.height, 512):
                strip = Window(0, off, dst.width, min(512, dst.height - off))
                tr = dst.window_transform(strip)
                bbox = box(*array_bounds(int(strip.height), int(strip.width), tr))
                hits = projected.sindex.query(bbox, predicate="intersects")
                shapes = [(mapping(projected.geometry.iloc[j]), int(projected.index[j]) + 1) for j in hits]
                arr = rasterize(shapes, out_shape=(int(strip.height), dst.width), transform=tr, fill=0, all_touched=False, dtype="uint16") if shapes else np.zeros((int(strip.height), dst.width), dtype="uint16")
                dst.write(arr, 1, window=strip)
        os.replace(pending, path)
        LOGGER.info("Created label grid: %s (%s pixels)", path.name, int(window.width * window.height))
    with rasterio.open(path) as labels:
        if labels.transform != transform or labels.crs != raster.crs or labels.shape != (int(window.height), int(window.width)):
            raise ValueError("Cached label grid geometry mismatch")
    return path, window, key


def annual_sources(year: int) -> tuple:
    if year <= 2020:
        primary = CROP_DIR / f"CLCD_v01_{year}_albert_henan_bounding_rect.tif"
        zip_path = CLCD_DIR / f"CLCD_v01_{year}_albert_province.zip"
        members = {p: f"CLCD_v01_{year}_albert_{p}.tif" for p in PROVINCES}
        with ZipFile(zip_path) as archive:
            missing = sorted(set(members.values()) - set(archive.namelist()))
            if missing:
                raise FileNotFoundError(f"Missing ZIP members: {missing}")
        paths = {p: "/vsizip/" + zip_path.as_posix() + "/" + member for p, member in members.items()}
        provenance = {"primary": signature(primary), "supplement_zip": signature(zip_path), "supplement_priority": list(PROVINCES)}
    else:
        primary = CLCD_DIR / f"CLCD_v01_{year}_albert.tif"
        paths = {}
        provenance = {"primary": signature(primary)}
    return primary, paths, provenance


def tally(ids, values) -> np.ndarray:
    selected = ids > 0
    v = values[selected]
    if np.any(v > 9):
        raise ValueError(f"Unexpected raster classes: {np.unique(v[v > 9]).tolist()}")
    return np.bincount(ids[selected].astype(np.int64) * 10 + v, minlength=(N + 1) * 10).reshape(N + 1, 10)


def fill_missing(values, ids, supplements, transform, crs) -> dict:
    """Nearest-neighbor supplement on the primary lattice; fill zeros only."""
    filled = {p: 0 for p in supplements}
    for province, src in supplements.items():
        missing = (ids > 0) & (values == 0)
        if not np.any(missing):
            break
        rr, cc = np.where(missing)
        r0, r1, c0, c1 = int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1
        win = Window(c0, r0, c1 - c0, r1 - r0)
        tr = window_transform(win, transform)
        bb = array_bounds(r1 - r0, c1 - c0, tr)
        # All sources use the same Albers projection, but independent origins.
        if bb[2] <= src.bounds.left or bb[0] >= src.bounds.right or bb[3] <= src.bounds.bottom or bb[1] >= src.bounds.top:
            continue
        data = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
        reproject(source=rasterio.band(src, 1), destination=data, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs=crs, src_nodata=0, dst_nodata=0, resampling=Resampling.nearest, num_threads=1, warp_mem_limit=128)
        destination = values[r0:r1, c0:c1]
        use = missing[r0:r1, c0:c1] & (data > 0)
        destination[use] = data[use]
        filled[province] += int(use.sum())
    return filled


def aggregate_year(year, grid, active) -> tuple:
    primary_path, supplement_paths, provenance = annual_sources(year)
    with ExitStack() as stack:
        primary = stack.enter_context(rasterio.open(primary_path))
        if primary.count != 1 or primary.dtypes != ("uint8",) or primary.nodata != 0 or primary.res != (30., 30.):
            raise ValueError(f"Unexpected CLCD metadata for {year}")
        label_path, primary_window, label_key = label_grid(grid, active, primary)
        provenance.update(label_key=label_key, cache_version=CACHE_VERSION)
        fingerprint = canonical_hash(provenance)
        cache = CACHE_DIR / f"counts_{year}_{fingerprint[:16]}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved["fingerprint"]) != fingerprint:
                    raise ValueError("Cache fingerprint mismatch")
                LOGGER.info("%d raster counts loaded from validated cache", year)
                return saved["counts"].copy(), saved["primary_valid"].copy(), saved["filled"].copy(), json.loads(str(saved["provenance"]))
        labels = stack.enter_context(rasterio.open(label_path))
        supplements = {p: stack.enter_context(rasterio.open(path)) for p, path in supplement_paths.items()}
        for p, src in supplements.items():
            if src.crs != primary.crs or src.nodata != 0 or src.dtypes != ("uint8",):
                raise ValueError(f"Supplement metadata mismatch: {p}, {year}")
        counts = np.zeros((N + 1, 10), dtype=np.int64)
        primary_valid = np.zeros(N + 1, dtype=np.int64)
        filled = np.zeros(N + 1, dtype=np.int64)
        province_fills = {p: 0 for p in supplements}
        started = time.monotonic()
        for off in range(0, labels.height, 512):
            strip = Window(0, off, labels.width, min(512, labels.height - off))
            ids = labels.read(1, window=strip)
            if not np.any(ids):
                continue
            src_window = Window(primary_window.col_off, primary_window.row_off + off, strip.width, strip.height)
            values = primary.read(1, window=src_window, boundless=True, fill_value=0)
            initial = tally(ids, values)
            primary_valid += initial[:, 1:].sum(axis=1)
            additions = fill_missing(values, ids, supplements, labels.window_transform(strip), primary.crs)
            for p, count in additions.items():
                province_fills[p] += count
            final = tally(ids, values)
            counts += final
            filled += final[:, 1:].sum(axis=1) - initial[:, 1:].sum(axis=1)
            if time.monotonic() - started > 30:
                LOGGER.info("%d raster aggregation: %.1f%% rows", year, 100 * (off + strip.height) / labels.height)
                started = time.monotonic()
        counts, primary_valid, filled = counts[1:], primary_valid[1:], filled[1:]
        if np.any(counts[active.ravel()].sum(axis=1) <= 0):
            raise ValueError("An active grid cell has no pixel centers")
        unsupported = counts[active.ravel()][:, [6, 9]].sum(axis=0)
        if np.any(unsupported):
            raise ValueError(f"Unsupported ice/wetland pixels in {year}: {unsupported.tolist()}")
        provenance["supplement_filled_pixels_by_province"] = province_fills
        pending = cache.with_suffix(".partial.npz")
        np.savez_compressed(pending, counts=counts, primary_valid=primary_valid, filled=filled, fingerprint=np.asarray(fingerprint), provenance=np.asarray(json.dumps(provenance)))
        os.replace(pending, cache)
        LOGGER.info("%d aggregated: primary=%d, supplements=%d, residual_NoData=%d", year, primary_valid.sum(), filled.sum(), counts[:, 0].sum())
        return counts, primary_valid, filled, provenance


def build_slice(old, counts, active, static) -> tuple:
    valid = counts[:, 1:].sum(axis=1).reshape(SHAPE)
    inside = counts.sum(axis=1).reshape(SHAPE)
    coverage = np.zeros(SHAPE)
    np.divide(valid, inside, out=coverage, where=inside > 0)
    replace = active & (coverage > 0)
    pft = old["PCT_NAT_PFT"]
    if np.max(np.abs(pft[:, active].sum(axis=0) - 100)) > TOL:
        raise ValueError("Original natural PFT fractions are not normalized")
    if np.max(np.abs(old["PCT_CFT"][:, active].sum(axis=0) - 100)) > TOL:
        raise ValueError("Original CFT fractions are not normalized")
    old_nat = 100 - static - old["PCT_CROP"] - old["PCT_LAKE"] - old["PCT_URBAN"].sum(axis=0)
    if np.any(old_nat[active] < -TOL):
        raise ValueError("Negative original natural landunit fraction")
    old_nat = np.maximum(old_nat, 0.)
    old_components = {1: old["PCT_CROP"], 5: old["PCT_LAKE"], 8: old["PCT_URBAN"].sum(axis=0), 7: old_nat * pft[0] / 100}
    old_components.update({k: old_nat * pft[idx].sum(axis=0) / 100 for k, idx in GROUPS.items()})
    components = {k: a.copy() for k, a in old_components.items()}
    for k, a in components.items():
        pct = np.zeros(SHAPE)
        np.divide(100 * counts[:, k].reshape(SHAPE), inside, out=pct, where=inside > 0)
        a[replace] = pct[replace] + (1 - coverage[replace]) * old_components[k][replace]
    total = sum(components.values())
    scale = np.ones(SHAPE)
    scale[replace] = (100 - static[replace]) / total[replace]
    for a in components.values():
        a[replace] *= scale[replace]
    new = {k: v.copy() for k, v in old.items()}
    new["PCT_CROP"] = components[1]
    new["PCT_LAKE"] = components[5]
    urban = new["PCT_URBAN"]
    old_urban = old["PCT_URBAN"].sum(axis=0)
    normal_urban = replace & (old_urban > 0)
    urban[:, normal_urban] = old["PCT_URBAN"][:, normal_urban] / old_urban[normal_urban] * components[8][normal_urban]
    urban_fallback = replace & (old_urban <= 0) & (components[8] > 0)
    urban[:, urban_fallback] = 0.
    urban[-1, urban_fallback] = components[8][urban_fallback]
    nat = sum(components[k] for k in (2, 3, 4, 7))
    residual_nat = 100 - static - new["PCT_CROP"] - new["PCT_LAKE"] - new["PCT_URBAN"].sum(axis=0)
    if np.max(np.abs(nat[replace] - residual_nat[replace]), initial=0) > TOL:
        raise AssertionError("Mapped natural components disagree with landunit remainder")
    vegetation = replace & (nat > 1e-12)
    new_pft = new["PCT_NAT_PFT"]
    new_pft[:, vegetation] = 0.
    new_pft[0, vegetation] = components[7][vegetation] / nat[vegetation] * 100
    fallback_counts = {}
    for k, idx in GROUPS.items():
        group_sum = pft[idx].sum(axis=0)
        use = vegetation & (group_sum > 1e-12)
        fallback = vegetation & (group_sum <= 1e-12) & (components[k] > 0)
        for j in idx:
            new_pft[j, use] = pft[j, use] / group_sum[use] * components[k][use] / nat[use] * 100
        new_pft[FALLBACKS[k], fallback] = components[k][fallback] / nat[fallback] * 100
        fallback_counts[str(k)] = int(fallback.sum())
    new_pft[:, vegetation] *= 100 / new_pft[:, vegetation].sum(axis=0)
    crop_cells = active & (new["PCT_CROP"] > 0)
    stats = {"coverage_min": float(coverage[active].min()), "coverage_mean": float(coverage[active].mean()), "full_coverage_cells": int(np.count_nonzero(active & (coverage == 1))), "partial_coverage_cells": int(np.count_nonzero(active & (coverage > 0) & (coverage < 1))), "zero_coverage_cells": int(np.count_nonzero(active & (coverage == 0))), "urban_fallback_cells": int(urban_fallback.sum()), "pft_group_fallback_cells": fallback_counts, "crop_cells": int(crop_cells.sum()), "positive_cft_before": int(np.count_nonzero(old["PCT_CFT"][:, crop_cells] > 0)), "positive_cft_after": int(np.count_nonzero(new["PCT_CFT"][:, crop_cells] > 0))}
    return new, stats, coverage


def validate_slice(new, old, active, static, reference=None) -> dict:
    for k in TARGETS:
        a = new[k]
        if not equal(a[..., ~active], old[k][..., ~active]):
            raise AssertionError(f"Outside-mask values changed: {k}")
        if reference is not None and not equal(a[..., active], reference[k][..., active]):
            raise AssertionError(f"1985--1989 surfdata mismatch: {k}")
        if not np.all(np.isfinite(a[..., active])) or np.any(a[..., active] < 0) or np.any(a[..., active] > 100 + TOL):
            raise AssertionError(f"Invalid fractions in {k}")
    pft_error = float(np.max(np.abs(new["PCT_NAT_PFT"][:, active].sum(axis=0) - 100)))
    cft_error = float(np.max(np.abs(new["PCT_CFT"][:, active].sum(axis=0) - 100)))
    nat = 100 - static - new["PCT_CROP"] - new["PCT_LAKE"] - new["PCT_URBAN"].sum(axis=0)
    if np.any(nat[active] < -TOL) or pft_error > TOL or cft_error > TOL:
        raise AssertionError("Landunit/PFT/CFT normalization failure")
    return {"pft_sum_max_abs_error": pft_error, "cft_sum_max_abs_error": cft_error, "natural_landunit_min_pct": float(nat[active].min()), "landunit_sum_max_abs_error": float(np.max(np.abs((static + nat + new["PCT_CROP"] + new["PCT_LAKE"] + new["PCT_URBAN"].sum(axis=0))[active] - 100)))}


def self_test() -> None:
    ids = np.array([[1, 1, 0], [2, 2, 2]], dtype=np.uint16)
    vals = np.array([[1, 0, 255], [2, 4, 8]], dtype=np.uint8)
    counts = tally(ids, vals)
    assert counts[1, 1] == 1 and counts[1, 0] == 1 and counts[2].sum() == 3
    # Exercise group fallback, urban fallback, partial coverage, zero crop,
    # and exact preservation of an inactive cell in the production mapping.
    old = {"PCT_CROP": np.full(SHAPE, 50.), "PCT_LAKE": np.zeros(SHAPE), "PCT_URBAN": np.zeros((3,) + SHAPE), "PCT_NAT_PFT": np.zeros((15,) + SHAPE), "PCT_CFT": np.zeros((64,) + SHAPE)}
    old["PCT_NAT_PFT"][13] = 100
    old["PCT_CFT"][0] = 40
    old["PCT_CFT"][1] = 60

    active = np.zeros(SHAPE, dtype=bool)
    active[0, :3] = True
    counts = np.zeros((N, 10), dtype=np.int64)
    counts[0, [1, 2, 3, 4, 7, 8]] = [40, 10, 10, 20, 10, 10]
    counts[1, [0, 1, 2]] = [50, 25, 25]
    counts[2, 2] = 100
    new, stats, _ = build_slice(old, counts, active, np.zeros(SHAPE))
    validate_slice(new, old, active, np.zeros(SHAPE))
    assert new["PCT_NAT_PFT"][7, 0, 0] == 20 and new["PCT_NAT_PFT"][10, 0, 0] == 20
    assert new["PCT_URBAN"][-1, 0, 0] == 10 and new["PCT_CROP"][0, 1] == 50
    assert new["PCT_CROP"][0, 2] == 0 and np.array_equal(new["PCT_CFT"][:, 0, 2], old["PCT_CFT"][:, 0, 2])
    print("Self-tests passed: pixel counting, partial coverage, PFT/urban fallback, inactive preservation")


def validate_file(source_path, output_path, surf, active, static) -> dict:
    changed_non_targets, max_checks = [], {}
    with netCDF4.Dataset(source_path) as source, netCDF4.Dataset(output_path) as output:
        data_model = output.data_model
        source.set_auto_maskandscale(False)
        output.set_auto_maskandscale(False)
        if source.data_model != output.data_model or set(source.variables) != set(output.variables):
            raise AssertionError("NetCDF format or variable set changed")
        source_dims = {k: (len(v), v.isunlimited()) for k, v in source.dimensions.items()}
        if source_dims != {k: (len(v), v.isunlimited()) for k, v in output.dimensions.items()}:
            raise AssertionError("Dimensions changed")
        for k in source.ncattrs():
            if not equal(source.getncattr(k), output.getncattr(k)):
                raise AssertionError(f"Original global attribute changed: {k}")
        for k, v in source.variables.items():
            w = output[k]
            if v.dimensions != w.dimensions or v.dtype != w.dtype or set(v.ncattrs()) != set(w.ncattrs()) or any(not equal(v.getncattr(a), w.getncattr(a)) for a in v.ncattrs()):
                raise AssertionError(f"Variable metadata changed: {k}")
            if k not in TARGETS and k not in {t + "_MAX" for t in TARGETS}:
                if v.ndim == 0:
                    same = equal(v[...], w[...])
                else:
                    same = all(equal(v[j:j + 1], w[j:j + 1]) for j in range(v.shape[0]))
                if not same:
                    changed_non_targets.append(k)
        errors = []
        maxima = {k: None for k in TARGETS}
        reference = {k: np.asarray(surf[k][:]) for k in TARGETS}
        for i, year in enumerate(YEARS):
            new = {k: np.asarray(output[k][i]) for k in TARGETS}
            old = {k: np.asarray(source[k][i]) for k in TARGETS}
            errors.append(validate_slice(new, old, active, static, reference if year <= 1989 else None))
            for k in TARGETS:
                maxima[k] = new[k].copy() if maxima[k] is None else np.maximum(maxima[k], new[k])
        for k in TARGETS:
            saved = np.asarray(output[k + "_MAX"][:])
            if not equal(saved, maxima[k]) or not equal(saved[..., ~active], source[k + "_MAX"][:][..., ~active]):
                raise AssertionError(f"MAX mismatch: {k}")
            max_checks[k + "_MAX"] = True
        if changed_non_targets:
            raise AssertionError(f"Non-target variables changed: {changed_non_targets}")
    return {"data_model": data_model, "non_target_changed_variables": changed_non_targets, "all_original_attributes_preserved": True, "outside_mask_unchanged": True, "surfdata_1985_1989_exact_match": True, "max_checks": max_checks, "normalization_max_errors": {k: max(e[k] for e in errors) for k in errors[0] if "error" in k}}


def write_reports(rows, report, spatial_fields, active) -> None:
    annual_path = OUTPUT_DIR / f"{STEM}_annual_QA.csv"
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with annual_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    figure_path = OUTPUT_DIR / f"{STEM}_QA.png"
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    years = [r["year"] for r in rows]
    for k, label in (("mean_pct_crop", "Crop"), ("mean_pct_natveg", "Natural vegetation"), ("mean_pct_lake", "Lake"), ("mean_pct_urban", "Urban")):
        axes[0, 0].plot(years, [r[k] for r in rows], label=label)
    axes[0, 0].set(title="Mean landunit fractions: 6,997 full grid cells", ylabel="Percent")
    axes[0, 0].legend()
    axes[0, 1].plot(years, [r["positive_cft_after"] for r in rows], label="After")
    axes[0, 1].plot(years, [r["positive_cft_before"] for r in rows], label="Before", linestyle="--")
    axes[0, 1].set(title="Nonzero CFT entries in active crop cells", ylabel="Count")
    axes[0, 1].legend()
    measured = [r for r in rows if r["year"] >= 1990]
    axes[0, 2].plot([r["year"] for r in measured], [r["coverage_min"] for r in measured], label="Minimum")
    axes[0, 2].plot([r["year"] for r in measured], [r["coverage_mean"] for r in measured], label="Mean")
    axes[0, 2].set(title="CLCD coverage after supplements", ylabel="Fraction")
    axes[0, 2].legend()
    for ax, (key, title) in zip(axes[1], (("crop_1985", "1985 crop: copied from surfdata"), ("crop_2025", "2025 crop: CLCD"), ("coverage_1990", "1990 coverage after supplements"))):
        arr = np.where(active, spatial_fields[key], np.nan)
        im = ax.imshow(arr, origin="upper", cmap="viridis")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.8)
    for ax in axes[0]:
        ax.set_xlabel("Year")
        ax.grid(alpha=.25)
    fig.savefig(figure_path, dpi=170)
    plt.close(fig)
    report["outputs"].update(annual_csv=str(annual_path), qa_figure=str(figure_path))
    (OUTPUT_DIR / f"{STEM}_QA.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main(args) -> None:
    setup_logger()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Starting run: Python=%s; numpy=%s; netCDF4=%s; rasterio=%s", sys.executable, np.__version__, netCDF4.__version__, rasterio.__version__)
    if OUTPUT_NC.exists() and not args.aggregate_only:
        raise FileExistsError(f"Output already exists; preserve it and choose a new filename: {OUTPUT_NC}")
    hashes_before = {str(p): sha256(p) for p in (SOURCE_TS, SOURCE_SURF)}
    source_signatures = {str(p): signature(p) for p in (SOURCE_TS, SOURCE_SURF, GRID, ORIGIN_DIR / "lnd_mesh_Henan_5km_hist.nc", ORIGIN_DIR / "mask_mesh_Henan_5km_hist.nc")}
    rows, annual_provenance, spatial_fields = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="henan_clcd_ts_") as temporary, rasterio.Env(GDAL_CACHEMAX=128 * 1024 * 1024):
        temp = Path(temporary)
        if not str(temp).isascii():
            raise ValueError("Temporary path must be ASCII for Windows NetCDF libraries")
        ascii_source, ascii_surf, ascii_output = temp / "source.nc", temp / "surf.nc", temp / "output.nc"
        shutil.copy2(SOURCE_TS, ascii_source)
        shutil.copy2(SOURCE_SURF, ascii_surf)
        with netCDF4.Dataset(ascii_source) as source, netCDF4.Dataset(ascii_surf) as surf:
            source.set_auto_maskandscale(False)
            surf.set_auto_maskandscale(False)
            grid, active, static = read_grid(surf, source)
            LOGGER.info("Validated grid coordinates, order, 6,997 active cells, and complementary mesh masks")
            if args.aggregate_only:
                for year in [int(y) for y in args.years.split(",")]:
                    if year < 1990 or year > 2025:
                        raise ValueError("Aggregate years must be 1990--2025")
                    aggregate_year(year, grid, active)
                return
            shutil.copy2(ascii_source, ascii_output)
            reference = {k: np.asarray(surf[k][:]) for k in TARGETS}
            maxima = {k: None for k in TARGETS}
            with netCDF4.Dataset(ascii_output, "r+") as output:
                output.set_auto_maskandscale(False)
                for i, year_value in enumerate(YEARS):
                    year = int(year_value)
                    old = {k: np.asarray(source[k][i]) for k in TARGETS}
                    if year <= 1989:
                        new = {k: v.copy() for k, v in old.items()}
                        for k in TARGETS:
                            new[k][..., active] = reference[k][..., active]
                        crop = active & (new["PCT_CROP"] > 0)
                        stats = {"source_policy": "Copy 1985 surfdata land-cover fractions", "crop_cells": int(crop.sum()), "positive_cft_before": int(np.count_nonzero(old["PCT_CFT"][:, crop] > 0)), "positive_cft_after": int(np.count_nonzero(new["PCT_CFT"][:, crop] > 0)), "coverage_min": 1., "coverage_mean": 1.}
                        coverage = np.ones(SHAPE)
                    else:
                        counts, primary_valid, fills, provenance = aggregate_year(year, grid, active)
                        annual_provenance[str(year)] = provenance
                        new, stats, coverage = build_slice(old, counts, active, static)
                        stats.update(source_policy="Annual CLCD + same-year original internal PFT/CFT ratios", primary_valid_pixels=int(primary_valid.sum()), supplemented_pixels=int(fills.sum()), residual_nodata_pixels=int(counts[:, 0].sum()), valid_pixels=int(counts[:, 1:].sum()), full_cell_pixels=int(counts.sum()), clcd_class_pixel_counts={str(k): int(counts[:, k].sum()) for k in range(10)})
                    checks = validate_slice(new, old, active, static, reference if year <= 1989 else None)
                    nat = 100 - static - new["PCT_CROP"] - new["PCT_LAKE"] - new["PCT_URBAN"].sum(axis=0)
                    stats.update(year=year, **checks, mean_pct_crop=float(new["PCT_CROP"][active].mean()), mean_pct_natveg=float(nat[active].mean()), mean_pct_lake=float(new["PCT_LAKE"][active].mean()), mean_pct_urban=float(new["PCT_URBAN"].sum(axis=0)[active].mean()))
                    rows.append(stats)
                    for k in TARGETS:
                        output[k][i] = new[k]
                        maxima[k] = new[k].copy() if maxima[k] is None else np.maximum(maxima[k], new[k])
                    if year in (1985, 2025):
                        spatial_fields[f"crop_{year}"] = new["PCT_CROP"].copy()
                    if year == 1990:
                        spatial_fields["coverage_1990"] = coverage.copy()
                    output.sync()
                    LOGGER.info("%d written and checked: mean crop=%.3f%%", year, stats["mean_pct_crop"])
                for k in TARGETS:
                    output[k + "_MAX"][:] = maxima[k]
                output.setncattr("CLCD_timeseries_processing", "Whole active 5km cells; pixel-center counts; primary CLCD + same-year provincial nearest-neighbor NoData-only supplements; residual NoData blended with original annual fractions; 1985--1989 copied from surfdata; MAX recomputed; management and unrepresented transitions preserved.")
                output.setncattr("CLCD_timeseries_reference_surfdata", str(SOURCE_SURF))
                output.setncattr("CLCD_timeseries_source_directory", str(CLCD_DIR))
                output.setncattr("CLCD_timeseries_henan_raster_directory", str(CROP_DIR))
                output.setncattr("CLCD_timeseries_active_mask", "lnd_mesh elementMask=1; mask_mesh elementMask=0; 6997 cells")
                output.setncattr("CLCD_timeseries_script", str(Path(__file__).resolve()))
                output.setncattr("CLCD_timeseries_script_sha256", sha256(Path(__file__)))
                output.setncattr("CLCD_timeseries_created", datetime.now().astimezone().isoformat())
            LOGGER.info("Starting complete output validation, including all non-target variables")
            validation = validate_file(ascii_source, ascii_output, surf, active, static)
        hashes_after = {str(p): sha256(p) for p in (SOURCE_TS, SOURCE_SURF)}
        if hashes_before != hashes_after or any(signature(Path(p)) != s for p, s in source_signatures.items()):
            raise AssertionError("An input changed during processing")
        stage = OUTPUT_DIR / (OUTPUT_NC.stem + ".partial.nc")
        shutil.copy2(ascii_output, stage)
        output_hash = sha256(ascii_output)
        if sha256(stage) != output_hash:
            raise AssertionError("Output copy checksum mismatch")
        report = {"status": "passed", "created": datetime.now().astimezone().isoformat(), "inputs": source_signatures, "input_sha256_before": hashes_before, "input_sha256_after": hashes_after, "original_files_unchanged": True, "output_sha256": output_hash, "output_size_bytes": stage.stat().st_size, "active_cells": 6997, "outside_cells": 6107, "years": YEARS.tolist(), "preserved_management_variables": ["FERTNITRO_CFT", "HARVEST_VH1", "HARVEST_VH2", "HARVEST_SH1", "HARVEST_SH2", "HARVEST_SH3", "GRAZING", "UNREPRESENTED_PFT_LULCC", "UNREPRESENTED_CFT_LULCC"], "annual_source_provenance": annual_provenance, "annual_statistics": rows, "validation": validation, "runtime": {"python": sys.executable, "numpy": np.__version__, "netCDF4": netCDF4.__version__, "rasterio": rasterio.__version__, "geopandas": gpd.__version__}, "outputs": {"netcdf": str(OUTPUT_NC), "script": str(Path(__file__).resolve()), "log": str(OUTPUT_DIR / f"{STEM}.log"), "count_cache_directory": str(CACHE_DIR)}, "scope": "Data-file validation only; server case configuration unchanged; means summarize complete active model cells, including their portions outside the provincial boundary"}
        write_reports(rows, report, spatial_fields, active)
        os.replace(stage, OUTPUT_NC)
        LOGGER.info("All checks passed. Published %s; SHA256=%s", OUTPUT_NC, output_hash)
    print(json.dumps({"status": "passed", "output": str(OUTPUT_NC), "sha256": output_hash, "validation": validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--years", default="1990,2025", help="Comma-separated years for --aggregate-only")
    parser.add_argument("--output-name", default=OUTPUT_NC.name, help="New output filename in the specified output directory; existing files are never overwritten")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or not args.output_name.endswith(".nc"):
        raise ValueError("--output-name must be a plain filename ending in .nc")
    OUTPUT_NC = OUTPUT_DIR / args.output_name
    if args.self_test:
        self_test()
    else:
        try:
            main(args)
        except Exception:
            LOGGER.exception("Processing failed; no unvalidated final NetCDF is published")
            raise

