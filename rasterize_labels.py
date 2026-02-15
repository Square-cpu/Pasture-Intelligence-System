#!/usr/bin/env python3
"""
rasterize_labels.py

Rasterize vector labels to the exact grid of a reference raster (image).
Usage:
    python rasterize_labels.py --vector Images/Camp_1/Vector_Labels.geojson \
        --reference Images/Camp_1/Camp_1_...tiff \
        --out Images/Camp_1/labels_mask_rasterized.tif \
        --burn 1 --all-touched

Note on Windows paths: either use raw strings (r"Path\to\file") or forward slashes.
"""

import os
import argparse
import json
from pathlib import Path
import glob

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom


def rasterize_vector_to_reference(vector_path, reference_raster, out_path,
                                  burn_value=1, attribute=None,
                                  all_touched=False, dtype='uint8', nodata=0):
    """Rasterize vector to match reference raster grid."""
    # Open reference raster to get transform, size, crs
    with rasterio.open(reference_raster) as ref:
        transform = ref.transform
        width = ref.width
        height = ref.height
        ref_crs = ref.crs
        ref_meta = ref.meta.copy()

    if not os.path.isfile(vector_path):
        print(f"Vector file {vector_path} does not exist.")
        return

    # Read vector and prepare shapes (reproject if needed)
    shapes = []
    with fiona.open(vector_path, 'r') as src:
        vec_crs = src.crs
        for feat in src:
            geom = feat['geometry']
            # reproject geometry to reference CRS if different
            if vec_crs != ref_crs:
                try:
                    geom = transform_geom(vec_crs, ref_crs, geom)
                except Exception:
                    # fallback: try using EPSG strings
                    geom = transform_geom(src.crs_wkt, ref_crs, geom)
            # decide value: attribute or burn_value
            value = burn_value
            if attribute:
                props = feat.get('properties', {}) or {}
                if attribute in props:
                    try:
                        value = props[attribute]
                    except Exception:
                        value = burn_value
            shapes.append((geom, value))

    if len(shapes) == 0:
        raise RuntimeError("No geometries found in vector file.")

    # Rasterize
    mask = rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=nodata,
        all_touched=all_touched,
        dtype=dtype
    ).astype(dtype)

    # Write output with same metadata as reference (single band)
    out_meta = {
        'driver': 'GTiff',
        'height': height,
        'width': width,
        'count': 1,
        'dtype': dtype,
        'crs': ref_crs,
        'transform': transform,
        'nodata': nodata,
        'compress': 'deflate'
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, 'w', **out_meta) as dst:
        dst.write(mask, 1)

    # Print quick diagnostics
    positives = int((mask != nodata).sum())
    uniques, counts = np.unique(mask, return_counts=True)
    counts_dict = dict(zip(map(int, uniques.tolist()), counts.tolist()))
    print(f"✓ Rasterized saved: {out_path}")
    print(f"  shape: {mask.shape}, dtype: {mask.dtype}")
    print(f"  positive pixels (!= nodata): {positives}")
    print(f"  value counts: {json.dumps(counts_dict, indent=2)}")

    return mask


def main():
    p = argparse.ArgumentParser(description="Rasterize vector labels to reference raster grid")
    # p.add_argument('--vector', required=True, help='Path to vector (shapefile/geojson)')
    # p.add_argument('--reference', required=True, help='Reference raster (image) path')
    # p.add_argument('--out', required=True, help='Output mask path (GeoTIFF)')
    p.add_argument('--burn', type=float, default=1.0, help='Burn value for polygons (default=1)')
    p.add_argument('--attribute', type=str, default=None, help='Use this attribute value from vector instead of burn')
    p.add_argument('--all-touched', action='store_true', help='Set all_touched=True (QGIS-like behaviour)')
    p.add_argument('--dtype', type=str, default='uint8', help='Output dtype (default uint8)')
    p.add_argument('--nodata', type=float, default=0.0, help='Nodata value (default 0)')
    args = p.parse_args()

    for i in range(14, 27):
        Camp_number = i

        vector_path = f"Images\Camp_{Camp_number}\Vector_Labels.geojson"
        reference_raster = glob.glob(f"Images/Camp_{Camp_number}/Camp_{Camp_number}*.tiff")[0]
        out_path = f"Images\Camp_{Camp_number}\labels_mask.tif"

        rasterize_vector_to_reference(
            vector_path=vector_path,
            reference_raster=reference_raster,
            out_path=out_path,
            burn_value=args.burn,
            attribute=args.attribute,
            all_touched=args.all_touched,
            dtype=args.dtype,
            nodata=args.nodata
        )


if __name__ == "__main__":
    main()

