"""
run_prediction.py
-----------------
THE single script you run for the prediction stage.

Requires:
  - movement_prediction_latlon.py   (the cost surface + pathfinding engine)
  - hierarchical_system.py          (the orchestrator)

Usage:
  python run_prediction.py --model experiments/.../best_model.h5
                           --tile  Images/Camp_2/Camp_2_large_stacked.tiff
                           --out   results/Camp_2

Optional flags:
  --conflict  path/to/acled_south_sudan.csv
  --distance  15          (prediction distance in km, default 15)
  --paths     3           (number of alternative paths, default 3)
  --stride    128         (sliding window stride in pixels, default 128 = 50% overlap)
  --threshold 0.5         (kraal detection threshold, default 0.5)
"""

import argparse
import json
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')  # headless-safe
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime

from hierarchical_system import HierarchicalCattleSystem
from movement_prediction_latlon import (
    GeoMovementCostSurface,
    GeoMovementPredictor,
    extract_water_from_sentinel1_vh
)


# ─────────────────────────────────────────────
# HELPER: Extract NDVI from your stacked image
# ─────────────────────────────────────────────
def extract_ndvi_band(stacked_tif_path, output_path="temp_ndvi.tif"):
    """
    Pull the NDVI band out of your stacked .tiff and save it separately.
    Your filename contains 'NDVI' in the band ordering:
    VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True  →  band 9 (1-indexed)
    """
    with rasterio.open(stacked_tif_path) as src:
        # Try to auto-detect NDVI band from band descriptions
        ndvi_band_idx = None
        for i, desc in enumerate(src.descriptions or []):
            if desc and "NDVI" in desc.upper():
                ndvi_band_idx = i + 1  # rasterio is 1-indexed
                break

        # If not found by description, fall back to band 9 (your naming order)
        if ndvi_band_idx is None:
            print("  ⚠ Could not detect NDVI band by name, using band 9")
            ndvi_band_idx = 9

        ndvi = src.read(ndvi_band_idx).astype("float32")
        profile = src.profile.copy()
        profile.update(count=1, dtype="float32")

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(ndvi, 1)

    print(f"  ✓ NDVI extracted from band {ndvi_band_idx} → {output_path}")
    return output_path


# ─────────────────────────────────────────────
# HELPER: Load ACLED conflict CSV
# ─────────────────────────────────────────────
def load_acled_csv(csv_path, bounds_latlon, date_range=None):
    """
    Load conflict events from ACLED CSV.
    Returns list of (lon, lat, severity) tuples within bounds.

    ACLED CSV columns expected: longitude, latitude, fatalities
    Download from https://acleddata.com → South Sudan filter
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    min_lon, min_lat, max_lon, max_lat = bounds_latlon

    df = df[
        (df['CENTROID_LONGITUDE'] >= min_lon) & (df['CENTROID_LONGITUDE'] <= max_lon) &
        (df['CENTROID_LATITUDE'] >= min_lat)  & (df['CENTROID_LATITUDE'] <= max_lat)
    ]

    if date_range:
        df['WEEK'] = pd.to_datetime(df['WEEK'], dayfirst=True, errors='coerce')
        df = df[(df['WEEK'] >= date_range[0]) & (df['WEEK'] <= date_range[1])]

    if len(df) == 0:
        print("  ⚠ No conflict events found within bounds")
        return []

    max_fat = max(df["FATALITIES"].max(), 1)
    points = [
        (float(row["CENTROID_LONGITUDE"]), float(row["CENTROID_LATITUDE"]),
         float(min(row["FATALITIES"] / max_fat, 1.0)))
        for _, row in df.iterrows()
    ]

    print(f"  ✓ Loaded {len(points)} conflict events within bounds")
    return points


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────
def create_map(kraals, predictions, cost_surface, save_path):
    """
    Produce a clean, presentation-ready map.
    - Background: cost surface (green=easy, red=hard to travel)
    - Blue dots: detected kraals
    - Coloured lines: predicted paths, thickness ∝ probability
    - Labels: probability percentage
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    bounds = cost_surface.bounds_latlon  # (min_lon, min_lat, max_lon, max_lat)
    extent = [bounds[0], bounds[2], bounds[1], bounds[3]]  # for imshow

    # ── Left panel: cost surface + kraals ──
    ax = axes[0]
    im = ax.imshow(
        cost_surface.cost_surface,
        extent=extent,
        cmap="RdYlGn_r",
        vmin=0, vmax=2,
        origin="upper",
        aspect="auto"
    )
    plt.colorbar(im, ax=ax, label="Movement cost (lower = more attractive)", shrink=0.7)
    ax.set_title("Movement Cost Surface + Detected Kraals", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")

    ax.plot(k["lon"], k["lat"], "o", color="dodgerblue",
        markersize=10, markeredgecolor="white", markeredgewidth=1.5)

    for k in kraals:
        ax.plot(k["lon"], k["lat"], "o", color="dodgerblue",
                markersize=10, markeredgecolor="white", markeredgewidth=1.5)

    ax.grid(True, alpha=0.3)

    # ── Right panel: predicted paths ──
    ax = axes[1]
    ax.imshow(
        cost_surface.cost_surface,
        extent=extent,
        cmap="gray",
        vmin=0, vmax=2,
        origin="upper",
        aspect="auto",
        alpha=0.4
    )
    ax.set_title("Predicted Movement Paths", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")

    path_colors = ["#1f77b4", "#2ca02c", "#d62728"]   # blue, green, red

    for kraal_id, pred in predictions.items():
        kraal = pred["kraal"]
        ax.plot(kraal["lon"], kraal["lat"], "*", color="black",
                markersize=14, zorder=5)
        ax.text(kraal["lon"], kraal["lat"] + 0.01,
                f"Camp {kraal_id + 1}", ha="center", fontsize=8,
                fontweight="bold", color="black")

        for path_idx, (path, prob) in enumerate(pred["paths"]):
            if len(path) < 2:
                continue
            lons = [p[0] for p in path]
            lats = [p[1] for p in path]
            color = path_colors[path_idx % len(path_colors)]

            ax.plot(lons, lats,
                    color=color,
                    linewidth=1.5 + 4 * prob,
                    alpha=0.4 + 0.6 * prob,
                    linestyle="-" if path_idx == 0 else "--",
                    zorder=4)

            # Arrow at end point
            if len(lons) >= 2:
                ax.annotate("",
                    xy=(lons[-1], lats[-1]),
                    xytext=(lons[-3], lats[-3]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))

            # Probability label near midpoint
            mid = len(lons) // 2
            ax.text(lons[mid], lats[mid] + 0.001, f"{prob:.0%}",
                    fontsize=8, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", alpha=0.8, edgecolor=color))

    # Legend
    legend_handles = [
        mpatches.Patch(color=path_colors[i], label=f"Path {i+1}")
        for i in range(3)
    ]
    legend_handles.append(
        plt.Line2D([0], [0], marker="*", color="black",
                   markersize=12, linestyle="none", label="Detected kraal")
    )
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Map saved → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def run(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_path = args.tile

    print("=" * 65)
    print("CATTLE MOVEMENT PREDICTION PIPELINE")
    print("=" * 65)
    print(f"  Model  : {args.model}")
    print(f"  Tile   : {tile_path}")
    print(f"  Output : {out_dir}")

    # ── 1. DETECT KRAALS ──────────────────────────────────────────
    print("\n[1/5] Detecting kraals in tile...")

    system = HierarchicalCattleSystem(detection_model_path=args.model)

    kraals = system.process_large_tile(
        sentinel_tile_path=tile_path,
        stride_pixels=args.stride,
        detection_threshold=args.threshold,
        min_kraal_size=20
    )

    if len(kraals) == 0:
        print("\n⚠ No kraals detected. Try lowering --threshold (e.g. 0.3).")
        return

    # ── 2. BUILD CONTEXT BOUNDS ───────────────────────────────────
    # Expand well beyond the tile for the cost surface so paths have room
    print("\n[2/5] Building cost surface...")

    with rasterio.open(tile_path) as src:
        tile_bounds = src.bounds   # BoundingBox(left, bottom, right, top)

    tile_center_lon = (tile_bounds.left + tile_bounds.right) / 2
    tile_center_lat = (tile_bounds.bottom + tile_bounds.top) / 2

    # Convert requested prediction distance to degrees (rough)
    context_km = args.distance * 2   # give 2× the prediction distance as context
    lat_offset  = context_km / 111
    lon_offset  = context_km / (111 * np.cos(np.radians(tile_center_lat)))

    context_bounds = (
        tile_center_lon - lon_offset,   # min_lon
        tile_center_lat - lat_offset,   # min_lat
        tile_center_lon + lon_offset,   # max_lon
        tile_center_lat + lat_offset    # max_lat
    )

    print(f"  Context: {context_km:.0f}km × {context_km:.0f}km centred on tile")
    print(f"  Bounds : {tuple(round(b, 4) for b in context_bounds)}")

    # Create cost surface (all in lat/lon)
    cost_surface = GeoMovementCostSurface(context_bounds, resolution_meters=200)

    # Water: extract from the VH band of your stacked tif
    print("  Extracting water sources from Sentinel-1 VH band...")
    water_json = str(out_dir / "water_sources.json")
    water_sources = extract_water_from_sentinel1_vh(tile_path, output_json=water_json)
    water_latlon = [(w["lon"], w["lat"]) for w in water_sources]
    if water_latlon:
        cost_surface.add_water_sources(water_latlon, max_distance_meters=5000)

    # NDVI: extract band 9 from your stacked tif
    print("  Extracting NDVI...")
    ndvi_path = str(out_dir / "ndvi_temp.tif")
    ndvi_path = extract_ndvi_band(tile_path, output_path=ndvi_path)
    cost_surface.add_vegetation_from_raster(ndvi_path)

    # Conflict: optional ACLED CSV
    if args.conflict and Path(args.conflict).exists():
        print("  Loading conflict data...")
        conflict_pts = load_acled_csv(args.conflict, context_bounds, date_range=None)
        if conflict_pts:
            cost_surface.add_conflict_zones(conflict_pts, risk_radius_meters=10000)
    else:
        print("  ⚠ No conflict data (use --conflict path/to/acled.csv to add)")

    cost_surface.compute_combined_cost()

    # ── 3. PREDICT PATHS ──────────────────────────────────────────
    print(f"\n[3/5] Predicting movement paths ({args.distance} km, {args.paths} paths per kraal)...")

    predictor = GeoMovementPredictor(cost_surface)
    predictions = {}

    for i, kraal in enumerate(kraals):
        print(f"  Kraal {i+1}/{len(kraals)}  ({kraal['lon']:.4f}°, {kraal['lat']:.4f}°)  conf={kraal['confidence']:.2f}")

        paths = predictor.predict_path(
            start_latlon=(kraal["lon"], kraal["lat"]),
            target_distance_meters=args.distance * 1000,
            num_paths=args.paths,
            randomness=0.2
        )

        if not paths:
            print("    ⚠ No paths generated for this kraal")
            continue

        predictions[i] = {"kraal": kraal, "paths": paths}

        for j, (path, prob) in enumerate(paths):
            print(f"    Path {j+1}: {prob:.1%} probability, {len(path)} waypoints")

    # ── 4. EXPORT ─────────────────────────────────────────────────
    print(f"\n[4/5] Saving outputs to {out_dir} ...")

    # GeoJSON (load directly in QGIS)
    features = []
    for k in kraals:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [k["lon"], k["lat"]]},
            "properties": {"type": "kraal", "confidence": k["confidence"], "size": k["size"]}
        })
    for kraal_id, pred in predictions.items():
        for path_idx, (path, prob) in enumerate(pred["paths"]):
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": path},
                "properties": {
                    "type": "predicted_path",
                    "kraal_id": int(kraal_id),
                    "path_index": path_idx,
                    "probability": float(prob)
                }
            })

    geojson = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        "features": features
    }

    geojson_path = out_dir / "cattle_predictions.geojson"
    with open(geojson_path, "w") as f:
        json.dump(geojson, f, indent=2)
    print(f"  ✓ GeoJSON  → {geojson_path}")

    # Summary JSON
    summary = {
        "timestamp": datetime.now().isoformat(),
        "tile": str(tile_path),
        "num_kraals": len(kraals),
        "kraals": kraals,
        "predictions": {
            str(k): {
                "kraal": v["kraal"],
                "paths": [
                    {"probability": float(p), "num_waypoints": len(path),
                     "start": path[0], "end": path[-1]}
                    for path, p in v["paths"]
                ]
            }
            for k, v in predictions.items()
        }
    }

    json_path = out_dir / "summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  ✓ Summary  → {json_path}")

    # Map image
    map_path = out_dir / "prediction_map.png"
    create_map(kraals, predictions, cost_surface, save_path=str(map_path))

    # ── 5. GENERATE COMMUNITY ALERTS ──────────────────────────────────────
    print(f"\n[5/5] Generating community alerts (SMS / radio / print) ...")
    from alert_generator import generate_alerts, save_alerts
    alerts = generate_alerts(kraals, predictions, cost_surface)
    save_alerts(alerts, out_dir)

    print("\n" + "=" * 65)
    print("DONE")
    print(f"  {len(kraals)} kraals detected")
    print(f"  {len(predictions)} kraals with movement predictions")
    print(f"  Open {geojson_path} in QGIS to inspect results")
    print(f"  Send sms_alert.txt to community liaisons via SMS gateway")
    print(f"  Send radio_script.txt to Radio Miraya / local FM station")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cattle movement prediction pipeline")

    parser.add_argument("--model",     required=True,  help="Path to best_model.h5")
    parser.add_argument("--tile",      required=True,  help="Path to stacked Sentinel .tif")
    parser.add_argument("--out",       required=True,  help="Output directory")

    parser.add_argument("--conflict",  default=None,   help="(Optional) ACLED CSV path")
    parser.add_argument("--distance",  type=int, default=15,  help="Prediction distance in km (default 15)")
    parser.add_argument("--paths",     type=int, default=3,   help="Number of paths per kraal (default 3)")
    parser.add_argument("--stride",    type=int, default=128, help="Detection window stride in pixels (default 128)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Kraal detection threshold (default 0.5)")

    args = parser.parse_args()
    run(args)
