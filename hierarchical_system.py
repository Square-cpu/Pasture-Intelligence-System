"""
Hierarchical Multi-Scale System
Following ONS approach: Large tiles for context, small windows for detection

Scale 1: Country level (50km x 50km tiles)
Scale 2: Detection level (2.56km x 2.56km = 256x256 at 10m)
Scale 3: Movement prediction (20-50km context)
"""

import math
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
import json
from datetime import datetime
import tensorflow as tf
from pyproj import CRS, Transformer

from movement_prediction import MovementCostSurface, MovementPredictor


class HierarchicalCattleSystem:
    """
    Multi-scale system for cattle detection and movement prediction
    Handles the scale mismatch between detection (2.56km) and prediction (20-50km)
    """
    
    def __init__(self, detection_model_path):
        """
        Args:
            detection_model_path: Path to trained U-Net model
        """
        print("=" * 70)
        print("HIERARCHICAL MULTI-SCALE CATTLE MONITORING SYSTEM")
        print("=" * 70)
        
        # Load detection model
        print(f"\nLoading detection model...")
        self.detection_model = tf.keras.models.load_model(
            detection_model_path,
            compile=False
        )
        print("✓ Model loaded")
        
        self.detected_kraals = []
    
    def process_large_tile(self, sentinel_tile_path, stride_pixels=128,
                          detection_threshold=0.5, min_kraal_size=20):
        """
        Process a large Sentinel tile (can be any size, e.g., 50km x 50km)
        by dividing it into detection windows
        
        Args:
            sentinel_tile_path: Path to large stacked Sentinel GeoTIFF
            stride_pixels: Stride for sliding window (128 = 50% overlap)
            detection_threshold: Confidence threshold
            min_kraal_size: Minimum kraal size in pixels
        
        Returns:
            List of detected kraals with lat/lon coordinates
        """
        print(f"\n{'='*70}")
        print("PROCESSING LARGE TILE")
        print(f"{'='*70}")
        print(f"Input: {sentinel_tile_path}")
        
        with rasterio.open(sentinel_tile_path) as src:
            # Get tile info
            width = src.width
            height = src.height
            transform = src.transform
            bounds = src.bounds
            
            print(f"Tile dimensions: {width} x {height} pixels")
            print(f"Coverage: {(bounds.right-bounds.left)*111:.1f} km x {(bounds.top-bounds.bottom)*111:.1f} km")
            print(f"Bounds: {bounds}")
            
            # Read entire tile
            img = src.read()
            img = np.moveaxis(img, 0, 2)  # (C,H,W) -> (H,W,C)
            
            # Normalize
            img = self._normalize_image(img)
            
            print(f"Image shape: {img.shape}")
            print(f"Image range: [{img.min():.3f}, {img.max():.3f}]")
            
            # Process with sliding window
            window_size = 256
            kraals = []
            
            n_windows_x = (width - window_size) // stride_pixels + 1
            n_windows_y = (height - window_size) // stride_pixels + 1
            total_windows = n_windows_x * n_windows_y
            
            print(f"\nProcessing {total_windows} detection windows...")
            
            processed = 0
            for y in range(0, height - window_size + 1, stride_pixels):
                for x in range(0, width - window_size + 1, stride_pixels):
                    # Extract window
                    window_img = img[y:y+window_size, x:x+window_size]
                    
                    # Detect kraals in this window
                    window_kraals = self._detect_in_window(
                        window_img,
                        window_offset=(x, y),
                        transform=transform,
                        threshold=detection_threshold,
                        min_size=min_kraal_size
                    )
                    
                    kraals.extend(window_kraals)
                    
                    processed += 1
                    if processed % 50 == 0:
                        print(f"  Progress: {processed}/{total_windows} windows ({processed/total_windows*100:.1f}%)", end='\r')
            
            print(f"\n\n✓ Found {len(kraals)} kraal candidates")
            
            # Remove duplicate detections (from overlapping windows)
            kraals = self._remove_duplicates(kraals, distance_threshold_degrees=0.001)
            
            print(f"✓ After removing duplicates: {len(kraals)} kraals")
            
            self.detected_kraals = kraals
            return kraals
    
    def build_regional_cost_surface(self, center_latlon, context_radius_km=25,
                                    water_sources=None, ndvi_path=None, 
                                    conflict_data=None):
        """
        Build cost surface for a region around detected kraals
        
        Args:
            center_latlon: (lon, lat) center point
            context_radius_km: Radius of context to include (km)
            water_sources: List of (lon, lat) water points
            ndvi_path: Path to NDVI raster (or will extract from detection tile)
            conflict_data: List of (lon, lat, severity) conflict points
        
        Returns:
            GeoMovementCostSurface instance
        """
        print(f"\n{'='*70}")
        print("BUILDING REGIONAL COST SURFACE")
        print(f"{'='*70}")
        
        # Calculate bounds (approximate)
        # 1 degree latitude ≈ 111 km
        # 1 degree longitude ≈ 111 km * cos(lat)
        lat_offset = context_radius_km / 111
        lon_offset = context_radius_km / (111 * np.cos(np.radians(center_latlon[1])))
        
        bounds = (
            center_latlon[0] - lon_offset,  # min_lon
            center_latlon[1] - lat_offset,  # min_lat
            center_latlon[0] + lon_offset,  # max_lon
            center_latlon[1] + lat_offset   # max_lat
        )
        
        print(f"Context area: {context_radius_km*2:.1f} km x {context_radius_km*2:.1f} km")
        print(f"Bounds: {bounds}")
        
        # Create cost surface
        cost_surface = MovementCostSurface(bounds, resolution_meters=200)
        
        # Add water sources
        if water_sources:
            water_latlon = [(w['lon'], w['lat']) if isinstance(w, dict) else w 
                           for w in water_sources]
            cost_surface.add_water_sources(water_latlon, max_distance_meters=5000)
        else:
            print("⚠ No water data - using uniform water cost")
        
        # Add vegetation
        if ndvi_path:
            cost_surface.add_vegetation_from_raster(ndvi_path)
        else:
            print("⚠ No NDVI data - using uniform vegetation cost")
        
        # Add conflict zones
        if conflict_data:
            cost_surface.add_conflict_zones(conflict_data, risk_radius_meters=10000)
        else:
            print("⚠ No conflict data - assuming safe zones")
        
        # Compute combined cost
        cost_surface.compute_combined_cost()
        
        return cost_surface
    
    def predict_movements_for_all_kraals(self, cost_surface, 
                                        prediction_distance_km=15,
                                        num_paths=3):
        """
        Predict movement paths for all detected kraals
        
        Args:
            cost_surface: GeoMovementCostSurface instance
            prediction_distance_km: Prediction horizon in km
            num_paths: Number of alternative paths per kraal
        
        Returns:
            Dictionary of predictions
        """
        print(f"\n{'='*70}")
        print("PREDICTING MOVEMENTS")
        print(f"{'='*70}")
        print(f"Prediction distance: {prediction_distance_km} km")
        print(f"Paths per kraal: {num_paths}")
        
        predictor = MovementPredictor(cost_surface)
        
        predictions = {}
        
        for i, kraal in enumerate(self.detected_kraals):
            print(f"\nKraal {i+1}/{len(self.detected_kraals)}")
            print(f"  Location: ({kraal['lon']:.4f}°, {kraal['lat']:.4f}°)")
            print(f"  Confidence: {kraal['confidence']:.2f}")
            
            start_point = (kraal['lon'], kraal['lat'])
            
            try:
                paths = predictor.predict_path(
                    start_point,
                    target_distance_meters=prediction_distance_km * 1000,
                    num_paths=num_paths,
                    randomness=0.2
                )
                
                predictions[i] = {
                    'kraal': kraal,
                    'paths': paths,
                    'timestamp': datetime.now().isoformat()
                }
                
                print(f"  ✓ Generated {len(paths)} paths")
                for j, (path, prob) in enumerate(paths):
                    print(f"    Path {j+1}: {len(path)} waypoints, {prob:.1%} probability")
            
            except Exception as e:
                print(f"  ✗ Error: {str(e)}")
                continue
        
        print(f"\n✓ Predictions complete for {len(predictions)} kraals")
        
        return predictions
    
        # ----------------- helpers for hierarchical Scale-3 -----------------
    @staticmethod
    def _haversine_m(lon1, lat1, lon2, lat2):
        """Return distance in meters between two lon/lat points (approx haversine)."""
        R = 6371000.0  # Earth radius in meters
        lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = math.sin(dlat/2.0)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2.0)**2
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
        return R * c

    def _cluster_kraals(self, kraals, reuse_radius_km=10.0):
        """
        Simple greedy clustering: group kraals if within reuse_radius_km of a cluster center.
        Returns list of clusters, each cluster is a list of kraal dicts.
        """
        clusters = []
        for k in kraals:
            added = False
            for cl in clusters:
                # compute distance to cluster center (mean of cluster)
                center_lon = sum(p['lon'] for p in cl) / len(cl)
                center_lat = sum(p['lat'] for p in cl) / len(cl)
                d = self._haversine_m(center_lon, center_lat, k['lon'], k['lat']) / 1000.0
                if d <= reuse_radius_km:
                    cl.append(k)
                    added = True
                    break
            if not added:
                clusters.append([k])
        return clusters

    def run_scale3_predictions(self,
                               sentinel_tile_path,
                               context_radius_km=25,
                               reuse_radius_km=10,
                               resolution_meters=200,
                               water_sources=None,
                               ndvi_path=None,
                               conflict_data=None,
                               prediction_distance_km=15,
                               num_paths=3,
                               randomness=0.2):
        """
        High-level Scale-3 runner: clusters detected kraals into regions and runs movement prediction
        for each region using a regional (context_radius_km) MovementCostSurface.

        Returns: dict mapping kraal_index -> prediction data (paths, probabilities, region info)
        """
        if not self.detected_kraals:
            print("⚠ No detected kraals to run Scale-3 on.")
            return {}

        print(f"\nRunning Scale-3 predictions with context {context_radius_km} km and reuse radius {reuse_radius_km} km")
        # cluster kraals into regions to reuse cost surfaces
        clusters = self._cluster_kraals(self.detected_kraals, reuse_radius_km=reuse_radius_km)
        print(f"-> {len(clusters)} region(s) created from {len(self.detected_kraals)} kraals")

        all_predictions = {}
        region_idx = 0

        for cluster in clusters:
            region_idx += 1
            # region center (lon, lat)
            center_lon = sum(p['lon'] for p in cluster) / len(cluster)
            center_lat = sum(p['lat'] for p in cluster) / len(cluster)

            print(f"\nRegion {region_idx}: center = ({center_lon:.5f}, {center_lat:.5f}), {len(cluster)} kraals")

            # Build metric bounds around center using a local UTM/azimuthal approach
            # Choose a UTM zone based on center longitude for accurate meters
            center_lon_lat = (center_lon, center_lat)
            utm_zone = int((center_lon + 180) / 6) + 1
            hemisphere = 'south' if center_lat < 0 else 'north'
            utm_crs = CRS.from_proj4(f"+proj=utm +zone={utm_zone} +{hemisphere} +datum=WGS84 +units=m +no_defs")
            transformer_to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
            transformer_from_utm = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

            # center in meters
            cx_m, cy_m = transformer_to_utm.transform(center_lon, center_lat)

            # build square bounds of context_radius_km around center in meters
            half_m = context_radius_km * 1000.0
            minx_m = cx_m - half_m
            miny_m = cy_m - half_m
            maxx_m = cx_m + half_m
            maxy_m = cy_m + half_m
            bounds_m = (minx_m, miny_m, maxx_m, maxy_m)

            print(f"  Region bounds in meters: {bounds_m}")

            # Instantiate MovementCostSurface with explicit metric bounds (do NOT pass reference_raster here
            # because we want a focused regional grid).
            cost_surface = MovementCostSurface(bounds=bounds_m, resolution_meters=resolution_meters)

            # Add layers.
            # If inputs water_sources / conflict_data are lon/lat, pass input_crs='EPSG:4326'
            if water_sources:
                # normalize water sources format to (lon,lat) tuples if dicts
                wpts = [(w['lon'], w['lat']) if isinstance(w, dict) else w for w in water_sources]
                cost_surface.add_water_sources(wpts, input_crs='EPSG:4326', max_distance_meters=5000)
            else:
                # Option: try to extract from sentinel_tile_path (if you have a sentinel1-derived water mask)
                print("  ⚠ No water sources provided for region; using uniform water cost")

            # Vegetation / NDVI: if NDVI raster provided, provide its path and the reproject will handle it.
            if ndvi_path:
                cost_surface.add_vegetation_from_raster(ndvi_path)
            else:
                print("  ⚠ No NDVI provided for region; vegetation left uniform")

            # Conflict
            if conflict_data:
                cost_surface.add_conflict_zones(conflict_data, input_crs='EPSG:4326', risk_radius_meters=10000)
            else:
                print("  ⚠ No conflict data for this region; assuming safe")

            # Compute combined cost (use weights appropriate to Scale-3)
            weights = {
                'water': 0.30,
                'vegetation': 0.30,
                'conflict': 0.30,
                'baseline': 0.10
            }
            cost_surface.compute_combined_cost(weights=weights)

            # Predictor for this region
            predictor = MovementPredictor(cost_surface)

            # Run predictions for each kraal in this cluster
            for kraal in cluster:
                start = (kraal['lon'], kraal['lat'])
                print(f"    Predicting for kraal at ({start[0]:.5f}, {start[1]:.5f}) ...")
                paths = predictor.predict_path(
                    start,
                    start_crs='EPSG:4326',
                    target_distance_meters=prediction_distance_km * 1000,
                    num_paths=num_paths,
                    randomness=randomness
                )

                # Save predictions keyed by a unique identifier (lat,lon tuple)
                key = f"{kraal['lon']:.6f}_{kraal['lat']:.6f}"
                all_predictions[key] = {
                    'kraal': kraal,
                    'region_center': (center_lon, center_lat),
                    'context_radius_km': context_radius_km,
                    'paths': paths
                }

        print("\nScale-3 predictions complete.")
        return all_predictions

    
    def export_results(self, predictions, output_dir):
        """
        Export detection and prediction results
        
        Args:
            predictions: Dictionary from predict_movements_for_all_kraals
            output_dir: Directory to save outputs
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Export as GeoJSON
        features = []
        
        # Add kraals as points
        for i, kraal in enumerate(self.detected_kraals):
            features.append({
                'type': 'Feature',
                'geometry': {
                    'type': 'Point',
                    'coordinates': [kraal['lon'], kraal['lat']]
                },
                'properties': {
                    'type': 'kraal',
                    'id': i,
                    'confidence': kraal['confidence'],
                    'size': kraal['size']
                }
            })
        
        # Add paths as LineStrings
        for kraal_id, data in predictions.items():
            for path_idx, (path, prob) in enumerate(data['paths']):
                features.append({
                    'type': 'Feature',
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': path  # Already in [lon, lat] format
                    },
                    'properties': {
                        'type': 'predicted_path',
                        'kraal_id': kraal_id,
                        'path_index': path_idx,
                        'probability': prob
                    }
                })
        
        geojson = {
            'type': 'FeatureCollection',
            'crs': {
                'type': 'name',
                'properties': {'name': 'EPSG:4326'}
            },
            'features': features
        }
        
        geojson_path = output_dir / 'cattle_predictions.geojson'
        with open(geojson_path, 'w') as f:
            json.dump(geojson, f, indent=2)
        
        print(f"\n✓ Exported GeoJSON: {geojson_path}")
        
        # Also export as simple JSON
        json_export = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'num_kraals': len(self.detected_kraals),
                'num_predictions': len(predictions)
            },
            'kraals': self.detected_kraals,
            'predictions': {
                str(k): {
                    'kraal': v['kraal'],
                    'paths': [
                        {
                            'waypoints': path,
                            'probability': float(prob),
                            'num_waypoints': len(path)
                        }
                        for path, prob in v['paths']
                    ]
                }
                for k, v in predictions.items()
            }
        }
        
        json_path = output_dir / 'predictions.json'
        with open(json_path, 'w') as f:
            json.dump(json_export, f, indent=2)
        
        print(f"✓ Exported JSON: {json_path}")
        
        return geojson_path, json_path
    
    def _normalize_image(self, img):
        """Normalize multi-band image"""
        img = img.astype(np.float32)
        
        # For each band
        normalized = np.zeros_like(img)
        for i in range(img.shape[2]):
            band = img[:, :, i]
            valid_mask = np.isfinite(band)
            
            if not valid_mask.any():
                continue
            
            valid_values = band[valid_mask]
            band_min = valid_values.min()
            band_max = valid_values.max()
            
            # Detect band type and normalize accordingly
            if band_max > 100:  # Sentinel-2 reflectance
                normalized[:, :, i] = np.clip(band / 10000.0, 0, 1)
            elif band_min < -5:  # SAR in dB
                normalized[:, :, i] = np.clip((band + 30) / 30.0, 0, 1)
            elif band_max <= 1.5:  # Already normalized
                normalized[:, :, i] = band
            else:  # Generic
                normalized[:, :, i] = (band - band_min) / (band_max - band_min + 1e-10)
        
        return normalized
    
    def _detect_in_window(self, window_img, window_offset, transform,
                         threshold, min_size):
        """Detect kraals in a single 256x256 window"""
        # Ensure correct size
        if window_img.shape[:2] != (256, 256):
            return []
        
        # Predict
        img_batch = np.expand_dims(window_img, axis=0)
        prediction = self.detection_model.predict(img_batch, verbose=0)[0]
        
        # Get kraal probability (class 1)
        kraal_prob = prediction[:, :, 1]
        
        # Threshold
        kraal_mask = kraal_prob > threshold
        
        # Connected components
        from scipy import ndimage
        labeled, num_kraals = ndimage.label(kraal_mask)
        
        kraals = []
        for kraal_id in range(1, num_kraals + 1):
            kraal_pixels = np.argwhere(labeled == kraal_id)
            
            if len(kraal_pixels) < min_size:
                continue
            
            # Get centroid in window coordinates
            centroid_yx = kraal_pixels.mean(axis=0)
            
            # Convert to absolute pixel coordinates
            abs_y = window_offset[1] + centroid_yx[0]
            abs_x = window_offset[0] + centroid_yx[1]
            
            # Convert to lat/lon
            lon, lat = rasterio.transform.xy(transform, abs_y, abs_x)
            
            # Calculate confidence
            confidence = kraal_prob[kraal_pixels[:, 0], kraal_pixels[:, 1]].mean()
            
            kraals.append({
                'lon': float(lon),
                'lat': float(lat),
                'confidence': float(confidence),
                'size': len(kraal_pixels)
            })
        
        return kraals
    
    def _remove_duplicates(self, kraals, distance_threshold_degrees=0.001):
        """Remove duplicate detections from overlapping windows"""
        if len(kraals) == 0:
            return []
        
        # Simple clustering by distance
        unique_kraals = []
        used = set()
        
        for i, kraal in enumerate(kraals):
            if i in used:
                continue
            
            # Find nearby kraals
            cluster = [kraal]
            used.add(i)
            
            for j, other in enumerate(kraals[i+1:], start=i+1):
                if j in used:
                    continue
                
                # Calculate distance
                dist = np.sqrt(
                    (kraal['lon'] - other['lon'])**2 +
                    (kraal['lat'] - other['lat'])**2
                )
                
                if dist < distance_threshold_degrees:
                    cluster.append(other)
                    used.add(j)
            
            # Merge cluster (average position, max confidence)
            merged = {
                'lon': np.mean([k['lon'] for k in cluster]),
                'lat': np.mean([k['lat'] for k in cluster]),
                'confidence': max([k['confidence'] for k in cluster]),
                'size': max([k['size'] for k in cluster])
            }
            
            unique_kraals.append(merged)
        
        return unique_kraals


# Example usage
if __name__ == "__main__":
    print("Hierarchical Multi-Scale System Example\n")
    
    # Initialize system
    system = HierarchicalCattleSystem(
        detection_model_path="experiments/best_model.h5"
    )
    
    # Step 1: Process large tile (can be 50km x 50km)
    kraals = system.process_large_tile(
        "path/to/large_sentinel_tile.tif",
        stride_pixels=128,  # 50% overlap
        detection_threshold=0.5
    )
    
    # Step 2: Build regional cost surface
    # Use center of detected kraals as reference point
    if kraals:
        center_lon = np.mean([k['lon'] for k in kraals])
        center_lat = np.mean([k['lat'] for k in kraals])
        
        cost_surface = system.build_regional_cost_surface(
            center_latlon=(center_lon, center_lat),
            context_radius_km=30,  # 60km x 60km context
            water_sources=None,  # Will extract from Sentinel-1
            ndvi_path="path/to/ndvi.tif"
        )
        
        # Step 3: Predict movements
        predictions = system.predict_movements_for_all_kraals(
            cost_surface,
            prediction_distance_km=15,
            num_paths=3
        )
        
        # Step 4: Export
        system.export_results(predictions, "results/")
    
    print("\n✓ Hierarchical system complete!")
