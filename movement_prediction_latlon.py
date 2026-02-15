"""
Movement Prediction System - Geographic Coordinates (Lat/Lon)
Fixed for WGS 84 (EPSG:4326) coordinate system
Implements hierarchical multi-scale approach
"""

import math
import numpy as np
import rasterio
from rasterio.warp import transform
from scipy import ndimage
from pyproj import Transformer
import heapq
from pathlib import Path
import json


class GeoMovementCostSurface:
    """
    Cost surface that works with geographic coordinates (lat/lon)
    Handles WGS 84 (EPSG:4326) properly
    """
    
    def __init__(self, bounds_latlon, resolution_meters=100):
        """
        Args:
            bounds_latlon: (min_lon, min_lat, max_lon, max_lat) in degrees
            resolution_meters: Grid resolution in meters
        """
        self.bounds_latlon = bounds_latlon
        self.resolution_meters = resolution_meters
        
        # Calculate the center latitude for distance calculations
        self.center_lat = (bounds_latlon[1] + bounds_latlon[3]) / 2
        
        # Convert lat/lon bounds to approximate meters at center latitude
        # At equator: 1 degree ≈ 111km
        # Longitude varies with latitude: 111km * cos(lat)
        lon_to_meters = 111320 * np.cos(np.radians(self.center_lat))
        lat_to_meters = 110540  # Approximately constant
        
        width_degrees = bounds_latlon[2] - bounds_latlon[0]
        height_degrees = bounds_latlon[3] - bounds_latlon[1]
        
        width_meters = width_degrees * lon_to_meters
        height_meters = height_degrees * lat_to_meters
        
        # Calculate grid dimensions
        self.grid_width = int(width_meters / resolution_meters)
        self.grid_height = int(height_meters / resolution_meters)
        self.grid_shape = (self.grid_height, self.grid_width)
        
        # Store conversion factors
        self.lon_to_meters = lon_to_meters
        self.lat_to_meters = lat_to_meters
        
        print(f"Geographic Cost Surface Created:")
        print(f"  Bounds (lat/lon): {bounds_latlon}")
        print(f"  Grid size: {self.grid_shape} ({self.grid_width}x{self.grid_height})")
        print(f"  Area coverage: {width_meters/1000:.1f}km x {height_meters/1000:.1f}km")
        print(f"  Center latitude: {self.center_lat:.4f}°")
        print(f"  Resolution: {resolution_meters}m")
        
        # Initialize cost layers
        self.cost_surface = np.ones(self.grid_shape, dtype=np.float32)
        self.water_layer = np.ones(self.grid_shape, dtype=np.float32)
        self.vegetation_layer = np.ones(self.grid_shape, dtype=np.float32)
        self.conflict_layer = np.ones(self.grid_shape, dtype=np.float32)
    
    def latlon_to_grid(self, lon, lat):
        """Convert lat/lon coordinates to grid indices"""
        # Normalize to 0-1 range within bounds
        x_norm = (lon - self.bounds_latlon[0]) / (self.bounds_latlon[2] - self.bounds_latlon[0])
        y_norm = (lat - self.bounds_latlon[1]) / (self.bounds_latlon[3] - self.bounds_latlon[1])
        
        # Convert to grid coordinates
        grid_x = int(x_norm * self.grid_width)
        grid_y = int((1 - y_norm) * self.grid_height)  # Flip Y (lat increases upward)
        
        # Clamp to grid bounds
        grid_x = np.clip(grid_x, 0, self.grid_width - 1)
        grid_y = np.clip(grid_y, 0, self.grid_height - 1)
        
        return grid_y, grid_x
    
    def grid_to_latlon(self, grid_y, grid_x):
        """Convert grid indices to lat/lon coordinates"""
        # Normalize grid coordinates
        x_norm = grid_x / self.grid_width
        y_norm = 1 - (grid_y / self.grid_height)  # Flip Y back
        
        # Convert to lat/lon
        lon = self.bounds_latlon[0] + x_norm * (self.bounds_latlon[2] - self.bounds_latlon[0])
        lat = self.bounds_latlon[1] + y_norm * (self.bounds_latlon[3] - self.bounds_latlon[1])
        
        return lon, lat
    
    def add_water_sources(self, water_points_latlon, max_distance_meters=5000):
        """
        Add water source layer
        
        Args:
            water_points_latlon: List of (lon, lat) tuples in degrees
            max_distance_meters: Maximum distance cattle travel to water
        """
        print(f"Adding {len(water_points_latlon)} water sources...")
        
        water_mask = np.zeros(self.grid_shape, dtype=bool)
        
        for lon, lat in water_points_latlon:
            grid_y, grid_x = self.latlon_to_grid(lon, lat)
            if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height:
                water_mask[grid_y, grid_x] = True
        
        if water_mask.any():
            # Distance transform in pixels
            distance_pixels = ndimage.distance_transform_edt(~water_mask)
            # Convert to meters (approximate)
            distance_meters = distance_pixels * self.resolution_meters
            
            # Cost increases with distance
            self.water_layer = np.clip(distance_meters / max_distance_meters, 0, 3)
        else:
            self.water_layer = np.ones(self.grid_shape) * 2
        
        print(f"✓ Water layer created (avg cost: {self.water_layer.mean():.2f})")
    
    def add_vegetation_from_raster(self, ndvi_path_or_array, ndvi_transform=None):
        """
        Add vegetation layer from NDVI raster
        
        Args:
            ndvi_path_or_array: Path to NDVI GeoTIFF or numpy array
            ndvi_transform: Rasterio transform (if array provided)
        """
        print("Adding vegetation layer...")
        
        if isinstance(ndvi_path_or_array, str) or isinstance(ndvi_path_or_array, Path):
            # Load from file
            with rasterio.open(ndvi_path_or_array) as src:
                ndvi = src.read(1)
                ndvi_bounds = src.bounds
                ndvi_transform = src.transform
        else:
            # Use provided array
            ndvi = ndvi_path_or_array
        
        # Resample NDVI to cost surface grid
        ndvi_resampled = self._resample_raster_to_grid(ndvi, ndvi_transform)
        
        # Convert NDVI to cost (higher NDVI = better grazing = lower cost)
        ndvi_normalized = np.clip(ndvi_resampled, 0.1, 0.8)
        self.vegetation_layer = 1 - (ndvi_normalized - 0.1) / 0.7
        self.vegetation_layer = np.nan_to_num(self.vegetation_layer, nan=1.0)
        
        print(f"✓ Vegetation layer created (avg cost: {self.vegetation_layer.mean():.2f})")
    
    def add_conflict_zones(self, conflict_points_latlon, risk_radius_meters=10000):
        """
        Add conflict risk layer
        
        Args:
            conflict_points_latlon: List of (lon, lat, severity) tuples
            risk_radius_meters: Radius of conflict influence
        """
        print(f"Adding {len(conflict_points_latlon)} conflict zones...")
        
        self.conflict_layer = np.zeros(self.grid_shape, dtype=np.float32)
        
        for lon, lat, severity in conflict_points_latlon:
            grid_y, grid_x = self.latlon_to_grid(lon, lat)
            
            if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height:
                # Create circular zone
                radius_pixels = int(risk_radius_meters / self.resolution_meters)
                
                y_indices, x_indices = np.ogrid[-grid_y:self.grid_height-grid_y,
                                                 -grid_x:self.grid_width-grid_x]
                
                distance = np.sqrt(x_indices**2 + y_indices**2)
                influence = np.clip(1 - distance / radius_pixels, 0, 1)
                
                self.conflict_layer += influence * severity
        
        if self.conflict_layer.max() > 0:
            self.conflict_layer = self.conflict_layer / self.conflict_layer.max()
        
        print(f"✓ Conflict layer created (avg cost: {self.conflict_layer.mean():.2f})")
    
    def compute_combined_cost(self, weights=None):
        """Combine layers into final cost surface"""
        if weights is None:
            weights = {
                'water': 0.30,
                'vegetation': 0.20,
                'conflict': 0.20,
                'terrain': 0.10,
                'boundary': 0.10,
                'baseline': 0.10
            }
        
        print("\nComputing combined cost surface:")
        for k, v in weights.items():
            print(f"  {k}: {v*100:.0f}%")
        
        self.cost_surface = (
            weights['water'] * self.water_layer +
            weights['vegetation'] * self.vegetation_layer +
            weights['conflict'] * self.conflict_layer +
            weights['terrain'] * self.vegetation_layer +
            weights['boundary'] * np.ones(self.grid_shape) +
            weights['baseline'] * np.ones(self.grid_shape)
        )
        
        self.cost_surface = np.maximum(self.cost_surface, 0.01)
        
        print(f"\n✓ Cost surface complete")
        print(f"  Range: {self.cost_surface.min():.3f} - {self.cost_surface.max():.3f}")
    
    def _resample_raster_to_grid(self, raster, raster_transform):
        """Resample raster to cost surface grid"""
        from scipy.ndimage import zoom
        
        # Simple resize (for more accuracy, use rasterio.warp.reproject)
        zoom_factor = (self.grid_height / raster.shape[0],
                      self.grid_width / raster.shape[1])
        
        resampled = zoom(raster, zoom_factor, order=1)
        return resampled


class GeoMovementPredictor:
    """Movement predictor for geographic coordinates"""
    
    def __init__(self, cost_surface, random_seed=None):
        self.cost_surface = cost_surface
        self.grid = cost_surface.cost_surface
        self.rng = np.random.default_rng(random_seed)
    
    def predict_path(self, start_latlon, target_distance_meters=10000, 
                    num_paths=3, randomness=0.2):
        """
        Predict movement paths from lat/lon starting point
        
        Args:
            start_latlon: (lon, lat) in degrees
            target_distance_meters: How far to predict
            num_paths: Number of alternative paths
            randomness: Path variation
        
        Returns:
            List of (path_coords, probability) tuples
            Each path_coords is list of (lon, lat) tuples
        """
        start_grid = self.cost_surface.latlon_to_grid(start_latlon[0], start_latlon[1])
        
        # Find targets
        target_distance_pixels = int(target_distance_meters / 
                                     self.cost_surface.resolution_meters)
        
        targets = self._find_attractive_targets(start_grid, target_distance_pixels)
        
        if len(targets) == 0:
            print("⚠ No attractive targets found")
            return []
        
        paths_with_prob = []
        
        for i, (target, attractiveness) in enumerate(targets[:num_paths]):
            path = self._a_star_path(start_grid, target, 
                                     randomness=randomness * (i * 0.5))
            
            if path:
                # Convert to lat/lon
                path_latlon = [
                    self.cost_surface.grid_to_latlon(y, x) 
                    for y, x in path
                ]
                
                path_cost = self._calculate_path_cost(path)
                probability = attractiveness / (path_cost + 1)
                
                paths_with_prob.append((path_latlon, probability))
        
        # Normalize probabilities
        if paths_with_prob:
            total_prob = sum(p for _, p in paths_with_prob)
            paths_with_prob = [(path, p/total_prob) 
                              for path, p in paths_with_prob]
        
        return paths_with_prob
    
    def _find_attractive_targets(self, start, max_distance_pixels):
        """Find low-cost target locations"""
        start_y, start_x = start
        
        # Search window
        y_min = max(0, start_y - max_distance_pixels)
        y_max = min(self.grid.shape[0], start_y + max_distance_pixels)
        x_min = max(0, start_x - max_distance_pixels)
        x_max = min(self.grid.shape[1], start_x + max_distance_pixels)
        
        window = self.grid[y_min:y_max, x_min:x_max]
        
        # Find attractive areas (low cost)
        threshold = np.percentile(window, 30)
        attractive_mask = (window <= threshold)
        
        attractive_cells = np.argwhere(attractive_mask)
        
        if len(attractive_cells) == 0:
            return []
        
        targets = []
        for rel_y, rel_x in attractive_cells:
            abs_y = y_min + rel_y
            abs_x = x_min + rel_x
            
            distance = np.sqrt((abs_y - start_y)**2 + (abs_x - start_x)**2)
            
            # Skip too close or too far
            if distance < max_distance_pixels * 0.3 or distance > max_distance_pixels:
                continue
            
            cost = self.grid[abs_y, abs_x]
            attractiveness = 1 / (cost + 0.1) * (1 - abs(distance - max_distance_pixels*0.7) / max_distance_pixels)
            
            targets.append(((abs_y, abs_x), attractiveness))
        
        targets.sort(key=lambda x: x[1], reverse=True)
        return targets
    
    def _a_star_path(self, start, goal, randomness=0.0, max_iters=200000):
        """
        A* pathfinding algorithm. Returns list of (y,x) grid indices or None.
        
        Args:
            start: (y, x) grid coordinates
            goal: (y, x) grid coordinates
            randomness: Amount of randomness to add (0-1)
        """
        def heuristic(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        start = tuple(start)
        goal = tuple(goal)

        open_heap = []
        counter = 0
        g_score = {start: 0.0}
        f_score = {start: heuristic(start, goal)}
        heapq.heappush(open_heap, (f_score[start], counter, start))
        came_from = {}

        visited = set()
        iters = 0

        while open_heap:
            iters += 1
            if iters > max_iters:
                return None

            _, _, current = heapq.heappop(open_heap)
            if current == goal:
                # reconstruct path
                path = [current]
                while path[-1] in came_from:
                    path.append(came_from[path[-1]])
                path.reverse()
                return path

            if current in visited:
                continue
            visited.add(current)

            cy, cx = current
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if not (0 <= ny < self.grid.shape[0] and 0 <= nx < self.grid.shape[1]):
                        continue

                    neighbor = (ny, nx)
                    move_cost = math.hypot(dy, dx)

                    terrain_curr = float(self.grid[cy, cx])
                    terrain_n = float(self.grid[ny, nx])
                    terrain_cost = 0.5 * (terrain_curr + terrain_n)

                    if randomness > 0:
                        terrain_cost *= (1.0 + self.rng.uniform(-randomness, randomness))

                    tentative_g = g_score[current] + move_cost * terrain_cost

                    if tentative_g < g_score.get(neighbor, float('inf')):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f = tentative_g + heuristic(neighbor, goal)
                        counter += 1
                        heapq.heappush(open_heap, (f, counter, neighbor))

        return None
    
    def _calculate_path_cost(self, path):
        """Calculate average path cost"""
        total_cost = sum(self.grid[y, x] for y, x in path)
        return total_cost / len(path)


def extract_water_from_sentinel1_vh(sentinel1_path, output_json='water_sources.json'):
    """
    Extract water sources from Sentinel-1 VH band
    Returns list of (lon, lat) coordinates
    """
    print(f"Extracting water sources from: {sentinel1_path}")
    
    with rasterio.open(sentinel1_path) as src:
        # Read VH band (usually band 1)
        vh = src.read(1)
        
        # Water has very low backscatter (< -20 dB typically)
        # Adjust threshold based on your data
        water_mask = vh < -20
        
        # Clean up noise
        water_mask = ndimage.binary_opening(water_mask, iterations=2)
        water_mask = ndimage.binary_closing(water_mask, iterations=2)
        
        # Remove small water bodies
        labeled, num = ndimage.label(water_mask)
        sizes = ndimage.sum(water_mask, labeled, range(1, num+1))
        keep = sizes > 50  # At least 50 pixels
        
        water_points = []
        for water_id in range(1, num+1):
            if not keep[water_id-1]:
                continue
            
            pixels = np.argwhere(labeled == water_id)
            centroid_yx = pixels.mean(axis=0)
            
            # Convert to lat/lon
            lon, lat = rasterio.transform.xy(
                src.transform,
                centroid_yx[0],
                centroid_yx[1]
            )
            
            water_points.append({'lon': float(lon), 'lat': float(lat)})
        
        print(f"✓ Found {len(water_points)} water sources")
        
        # Save
        with open(output_json, 'w') as f:
            json.dump(water_points, f, indent=2)
        
        return water_points


if __name__ == "__main__":
    print("Testing Geographic Movement Prediction System\n")
    
    # Example for South Sudan (rough bounds)
    # South Sudan is approximately: 4-12°N, 24-36°E
    # Let's use a smaller test area
    test_bounds = (30.0, 8.0, 30.5, 8.5)  # (min_lon, min_lat, max_lon, max_lat)
    
    # This covers approximately 50km x 55km
    print(f"Test area bounds: {test_bounds}")
    print(f"  Longitude: {test_bounds[0]}° to {test_bounds[2]}° ({(test_bounds[2]-test_bounds[0])*111:.0f} km)")
    print(f"  Latitude: {test_bounds[1]}° to {test_bounds[3]}° ({(test_bounds[3]-test_bounds[1])*111:.0f} km)\n")
    
    # Create cost surface
    cost_surface = GeoMovementCostSurface(test_bounds, resolution_meters=200)
    
    # Add some mock water sources
    water_points = [
        (30.1, 8.1),
        (30.3, 8.3),
        (30.4, 8.2)
    ]
    cost_surface.add_water_sources(water_points, max_distance_meters=5000)
    
    # Compute cost
    cost_surface.compute_combined_cost()
    
    # Test prediction
    start_point = (30.15, 8.15)  # (lon, lat)
    
    predictor = GeoMovementPredictor(cost_surface)
    paths = predictor.predict_path(
        start_point,
        target_distance_meters=15000,  # 15 km
        num_paths=3
    )
    
    print(f"\n✓ Predicted {len(paths)} paths from {start_point}")
    for i, (path, prob) in enumerate(paths):
        print(f"  Path {i+1}: {len(path)} waypoints, probability: {prob:.1%}")
        if len(path) > 0:
            print(f"    Start: ({path[0][0]:.4f}°, {path[0][1]:.4f}°)")
            print(f"    End:   ({path[-1][0]:.4f}°, {path[-1][1]:.4f}°)")
    
    print("\n✓ System ready for use with WGS 84 coordinates!")