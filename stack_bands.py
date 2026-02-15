import rasterio
from rasterio.enums import Resampling
import numpy as np
from pathlib import Path

def read_resample(src_path, match_src, resampling=Resampling.bilinear):
    with rasterio.open(match_src) as m:
        target_transform = m.transform
        target_width = m.width
        target_height = m.height
        target_crs = m.crs

    with rasterio.open(src_path) as src:
        data = src.read(
            out_shape=(src.count, target_height, target_width),
            resampling=resampling
        )
        return data, target_transform, target_crs, src.meta

def stack_and_write(band_paths, out_path, reference= None):
    # choose reference (use first file or pass reference path)
    ref = reference or band_paths[0]
    # read/reference metadata from ref
    with rasterio.open(ref) as r:
        meta = r.meta.copy()
        width, height = r.width, r.height
        transform = r.transform
        crs = r.crs

    # prepare stack container
    stack = []
    for p in band_paths:
        # Skip if not a .tiff file
        if not p.endswith(".tiff"):
            print(f"Skipping {p}")
            continue

        with rasterio.open(p) as src:
            if src.crs != crs or src.transform != transform or src.width != width or src.height != height:
                # resample to match reference
                out = src.read(
                    out_shape=(src.count, height, width),
                    resampling=Resampling.bilinear
                )
            else:
                out = src.read()
        # If multi-band source, take first band or adjust as needed.
        if out.shape[0] > 1:
            for b in range(out.shape[0]):
                stack.append(out[b])
        else:
            stack.append(out[0])
    arr = np.stack(stack, axis=0)

    # update meta and write
    meta.update(count=arr.shape[0], dtype=arr.dtype)
    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(arr)

# Example usage
if __name__ == "__main__":
    for i in range(25, 26):
        camp = f"Camp_{i}"
        date = None
        res = "10m"
        bands = "VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True"
        cloud = "c0"

        dir_path = Path(f'./Images/{camp}')   # change to the folder you want

        bands_paths = []    

        for p in dir_path.iterdir():
            if not p.is_file():
                continue
            
            bands_paths.append(f"./Images/{camp}/{p.name}")

            if date is None:
                date = p.name.split("_")[0]
            
        #print(f"{camp}_{date}_{bands}.tiff")
        stack_and_write(bands_paths, f"./Images/{camp}/{camp}_{date}_{res}_{bands}_{cloud}.tiff")
