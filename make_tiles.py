import os
import csv
import glob
import numpy as np
import rasterio
from rasterio.windows import Window
from pathlib import Path
from datetime import datetime
import json

# ===== USER PARAMS - edit these =====
CAMP_NUMBER = 26
STACK_TIF = glob.glob(f"Images/Camp_{CAMP_NUMBER}/Camp_{CAMP_NUMBER}*.tiff")[0]
MASK_TIF = f"Images/Camp_{CAMP_NUMBER}/labels_mask.tif"
OUT_DIR = "data/tiles"
MANIFEST = "data/manifests/manifest.csv"
TILE_SIZE = 256
OVERLAP = 0.2
MIN_POS_PIXELS = 10
SKIP_EMPTY_IMAGE_TILES = True

# NEW PARAMS
NORMALIZE_METHOD = "sentinel_standard"  # "sentinel_standard", "minmax", or "none"
SAVE_STATS = True  # save band statistics for later normalization
BALANCE_CLASSES = True  # optionally skip some negative tiles for balance
TARGET_POS_RATIO = 0.3  # target ratio of positive tiles (if BALANCE_CLASSES=True)
# ====================================

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)


def normalize_image(img, method="sentinel_standard"):
    """
    Normalize multi-band image
    
    Args:
        img: numpy array (H, W, C)
        method: normalization method
    
    Returns:
        Normalized image (H, W, C) as float32
    """
    img = img.astype(np.float32)
    
    if method == "sentinel_standard":
        # Standard Sentinel-2 reflectance values are 0-10000
        # Sentinel-1 VH/VV are in dB (typically -30 to 0)
        # Apply per-band normalization
        
        # Detect which bands are SAR vs optical based on value range
        normalized = np.zeros_like(img, dtype=np.float32)
        
        for i in range(img.shape[2]):
            band = img[:, :, i]
            # Remove NaN and inf
            valid_mask = np.isfinite(band)
            
            if not valid_mask.any():
                normalized[:, :, i] = 0
                continue
            
            valid_values = band[valid_mask]
            band_min = valid_values.min()
            band_max = valid_values.max()
            
            # If values are small (likely optical reflectance scaled)
            if band_max <= 1.5:
                # Already normalized
                normalized[:, :, i] = band
            # If values are typical Sentinel-2 range
            elif band_max > 100:
                normalized[:, :, i] = np.clip(band / 10000.0, 0, 1)
            # If values are negative (likely SAR in dB)
            elif band_min < -5:
                # SAR normalization: -30 to 0 dB -> 0 to 1
                normalized[:, :, i] = np.clip((band + 30) / 30.0, 0, 1)
            else:
                # Generic normalization
                normalized[:, :, i] = (band - band_min) / (band_max - band_min + 1e-10)
        
        return normalized
    
    elif method == "minmax":
        # Simple min-max normalization per band
        normalized = np.zeros_like(img, dtype=np.float32)
        for i in range(img.shape[2]):
            band = img[:, :, i]
            valid_mask = np.isfinite(band)
            if valid_mask.any():
                band_min = band[valid_mask].min()
                band_max = band[valid_mask].max()
                normalized[:, :, i] = (band - band_min) / (band_max - band_min + 1e-10)
        return normalized
    
    else:  # "none"
        return img


def calculate_band_statistics(img, band_names=None):
    """Calculate statistics for each band"""
    stats = []
    for i in range(img.shape[2]):
        band = img[:, :, i]
        valid_mask = np.isfinite(band)
        
        if valid_mask.any():
            valid_values = band[valid_mask]
            stats.append({
                'band': i if band_names is None else band_names[i],
                'min': float(valid_values.min()),
                'max': float(valid_values.max()),
                'mean': float(valid_values.mean()),
                'std': float(valid_values.std()),
                'percentile_2': float(np.percentile(valid_values, 2)),
                'percentile_98': float(np.percentile(valid_values, 98))
            })
        else:
            stats.append({
                'band': i if band_names is None else band_names[i],
                'min': 0, 'max': 0, 'mean': 0, 'std': 0,
                'percentile_2': 0, 'percentile_98': 0
            })
    
    return stats


def assess_tile_quality(img, mask):
    """
    Assess quality of a tile
    
    Returns:
        dict with quality metrics
    """
    # Check for NaN/inf
    nan_ratio = np.isnan(img).sum() / img.size
    inf_ratio = np.isinf(img).sum() / img.size
    
    # Check for zero values
    zero_ratio = (img == 0).sum() / img.size
    
    # Calculate variance (low variance = uniform/boring tile)
    valid_pixels = img[np.isfinite(img)]
    variance = valid_pixels.var() if len(valid_pixels) > 0 else 0
    
    # Mask statistics
    positive_pixels = (mask > 0).sum()
    positive_ratio = positive_pixels / mask.size
    
    return {
        'nan_ratio': float(nan_ratio),
        'inf_ratio': float(inf_ratio),
        'zero_ratio': float(zero_ratio),
        'variance': float(variance),
        'positive_pixels': int(positive_pixels),
        'positive_ratio': float(positive_ratio),
        'is_valid': nan_ratio < 0.1 and inf_ratio < 0.01 and variance > 0.001
    }


def iterate_windows(width, height, tile_size, overlap):
    """Generate sliding window coordinates"""
    stride = int(tile_size * (1 - overlap))
    if stride <= 0:
        raise ValueError("overlap too large")
    
    windows = []
    
    # Main grid
    for y in range(0, height - tile_size + 1, stride):
        for x in range(0, width - tile_size + 1, stride):
            windows.append((x, y))
    
    # Right edge
    if (width - tile_size) % stride != 0:
        x = width - tile_size
        for y in range(0, height - tile_size + 1, stride):
            if (x, y) not in windows:
                windows.append((x, y))
    
    # Bottom edge
    if (height - tile_size) % stride != 0:
        y = height - tile_size
        for x in range(0, width - tile_size + 1, stride):
            if (x, y) not in windows:
                windows.append((x, y))
    
    # Bottom-right corner
    if (width - tile_size) % stride != 0 and (height - tile_size) % stride != 0:
        corner = (width - tile_size, height - tile_size)
        if corner not in windows:
            windows.append(corner)
    
    return windows


def load_existing_manifest(manifest_path):
    """Load existing manifest entries"""
    existing_tiles = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    key = (row['source_tif'], int(row['x_off']), int(row['y_off']))
                    existing_tiles.add(key)
                except Exception:
                    pass
    return existing_tiles


def next_tile_index(out_dir):
    """Find next available tile index"""
    existing = glob.glob(os.path.join(out_dir, "tile_*.npz"))
    if not existing:
        return 0
    
    indices = []
    for path in existing:
        name = os.path.basename(path)
        try:
            num = int(name.split("_")[1].split(".")[0])
            indices.append(num)
        except Exception:
            pass
    
    return max(indices) + 1 if indices else 0


def main():
    """Main tiling function"""
    print("=" * 60)
    print("ENHANCED TILE GENERATION")
    print("=" * 60)
    print(f"\nInput image: {STACK_TIF}")
    print(f"Input mask: {MASK_TIF}")
    print(f"Output directory: {OUT_DIR}")
    print(f"Tile size: {TILE_SIZE}x{TILE_SIZE}")
    print(f"Overlap: {OVERLAP * 100:.0f}%")
    print(f"Normalization: {NORMALIZE_METHOD}")
    print()
    
    # Load existing manifest
    existing_tiles = load_existing_manifest(MANIFEST)
    print(f"Found {len(existing_tiles)} existing tiles in manifest")
    
    # Get starting index
    start_idx = next_tile_index(OUT_DIR)
    print(f"Starting from tile index: {start_idx}\n")
    
    # Open image
    with rasterio.open(STACK_TIF) as src_img:
        width, height = src_img.width, src_img.height
        channels = src_img.count
        
        print(f"Image dimensions: {width} x {height} x {channels}")
        
        # Try to extract band names from metadata
        band_names = [src_img.descriptions[i] or f"Band_{i+1}" 
                     for i in range(channels)]
        print(f"Bands: {', '.join(band_names)}")
        
        # Calculate and save band statistics if requested
        if SAVE_STATS:
            print("\nCalculating band statistics...")
            full_img = src_img.read()
            full_img = np.moveaxis(full_img, 0, 2)
            band_stats = calculate_band_statistics(full_img, band_names)
            
            stats_path = os.path.join(os.path.dirname(MANIFEST), 
                                     f"band_stats_{CAMP_NUMBER}.json")
            with open(stats_path, 'w') as f:
                json.dump(band_stats, f, indent=2)
            print(f"✓ Band statistics saved to: {stats_path}")
        
        # Open or create mask
        if os.path.exists(MASK_TIF):
            src_mask = rasterio.open(MASK_TIF)
            mask_present = True
            print(f"✓ Mask file loaded")
        else:
            src_mask = None
            mask_present = False
            print(f"⚠ Mask file not found - creating zero masks")
        
        # Generate windows
        print(f"\nGenerating tile windows...")
        windows = iterate_windows(width, height, TILE_SIZE, OVERLAP)
        print(f"Total windows: {len(windows)}")
        
        # Process tiles
        tiles_created = []
        tiles_skipped_empty = 0
        tiles_skipped_duplicate = 0
        tiles_skipped_quality = 0
        tiles_skipped_balance = 0
        
        idx = start_idx
        
        # For class balancing
        positive_count = 0
        negative_count = 0
        
        for i, (x_off, y_off) in enumerate(windows):
            if (i + 1) % 100 == 0:
                print(f"Processing tile {i+1}/{len(windows)}...", end='\r')
            
            # Check for duplicates
            key = (STACK_TIF, int(x_off), int(y_off))
            if key in existing_tiles:
                tiles_skipped_duplicate += 1
                continue
            
            # Read image window
            win = Window(x_off, y_off, TILE_SIZE, TILE_SIZE)
            img = src_img.read(window=win)
            img = np.moveaxis(img, 0, 2)  # (C,H,W) -> (H,W,C)
            
            # Skip empty tiles
            if SKIP_EMPTY_IMAGE_TILES:
                if np.all(np.isnan(img)) or np.all(img == 0):
                    tiles_skipped_empty += 1
                    continue
            
            # Read or create mask
            if mask_present:
                mask = src_mask.read(1, window=win)
            else:
                mask = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.uint8)
            
            # Assess quality
            quality = assess_tile_quality(img, mask)
            
            if not quality['is_valid']:
                tiles_skipped_quality += 1
                continue
            
            # Determine if positive
            has_positives = int(quality['positive_pixels'] >= MIN_POS_PIXELS)
            
            # Class balancing (skip some negatives if we have too many)
            if BALANCE_CLASSES and has_positives == 0:
                total_so_far = positive_count + negative_count
                if total_so_far > 0:
                    current_pos_ratio = positive_count / total_so_far
                    # If we have too many negatives, skip this one with some probability
                    if current_pos_ratio > TARGET_POS_RATIO:
                        skip_prob = 0.5  # Skip 50% of negatives when over target
                        if np.random.random() < skip_prob:
                            tiles_skipped_balance += 1
                            continue
            
            # Normalize image
            if NORMALIZE_METHOD != "none":
                img = normalize_image(img, method=NORMALIZE_METHOD)
            
            # Generate unique filename
            while True:
                fname = f"tile_{idx:06d}.npz"
                out_path = os.path.join(OUT_DIR, fname)
                if not os.path.exists(out_path):
                    break
                idx += 1
            
            # Save tile
            np.savez_compressed(
                out_path,
                image=img.astype(np.float32),
                mask=mask.astype(np.uint8)
            )
            
            # Record metadata
            tiles_created.append({
                'tile_id': idx,
                'npz_path': out_path,
                'source_tif': STACK_TIF,
                'x_off': x_off,
                'y_off': y_off,
                'has_positives': has_positives,
                'positive_pixels': quality['positive_pixels'],
                'variance': quality['variance'],
                'date': os.path.basename(STACK_TIF).split('_')[2] if '_' in STACK_TIF else 'unknown'
            })
            
            # Update counts
            if has_positives:
                positive_count += 1
            else:
                negative_count += 1
            
            existing_tiles.add(key)
            idx += 1
        
        print()  # Clear progress line
        
        # Close mask if opened
        if mask_present:
            src_mask.close()
    
    # Save to manifest
    write_header = not os.path.exists(MANIFEST)
    with open(MANIFEST, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            'tile_id', 'npz_path', 'source_tif', 'x_off', 'y_off',
            'has_positives', 'positive_pixels', 'variance', 'date'
        ])
        
        if write_header:
            writer.writeheader()
        
        for tile in tiles_created:
            writer.writerow(tile)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TILING SUMMARY")
    print("=" * 60)
    print(f"Total windows considered: {len(windows)}")
    print(f"New tiles created: {len(tiles_created)}")
    print(f"  - Positive tiles: {positive_count}")
    print(f"  - Negative tiles: {negative_count}")
    if positive_count + negative_count > 0:
        actual_ratio = positive_count / (positive_count + negative_count)
        print(f"  - Positive ratio: {actual_ratio:.2%}")
    print(f"\nSkipped:")
    print(f"  - Empty tiles: {tiles_skipped_empty}")
    print(f"  - Duplicate tiles: {tiles_skipped_duplicate}")
    print(f"  - Low quality tiles: {tiles_skipped_quality}")
    if BALANCE_CLASSES:
        print(f"  - For class balance: {tiles_skipped_balance}")
    print(f"\nOutput:")
    print(f"  - Tiles directory: {OUT_DIR}")
    print(f"  - Manifest: {MANIFEST}")
    
    # Save summary JSON
    summary = {
        'timestamp': datetime.now().isoformat(),
        'source_image': STACK_TIF,
        'source_mask': MASK_TIF,
        'tile_size': TILE_SIZE,
        'overlap': OVERLAP,
        'total_windows': len(windows),
        'tiles_created': len(tiles_created),
        'positive_tiles': positive_count,
        'negative_tiles': negative_count,
        'tiles_skipped_empty': tiles_skipped_empty,
        'tiles_skipped_duplicate': tiles_skipped_duplicate,
        'tiles_skipped_quality': tiles_skipped_quality,
        'tiles_skipped_balance': tiles_skipped_balance,
        'normalization_method': NORMALIZE_METHOD
    }
    
    summary_path = os.path.join(os.path.dirname(MANIFEST), 
                                f"summary_camp{CAMP_NUMBER}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  - Summary: {summary_path}")
    print()


if __name__ == "__main__":
    main()
