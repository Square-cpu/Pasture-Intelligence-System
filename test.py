import rasterio
import numpy as np
import matplotlib.pyplot as plt


img_path = "Images\Camp_25\Camp_25_2026-02-03_10m_VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True_c0.tiff"   # your image file
mask_path = "Images/Camp_25/labels_mask.tif"

with rasterio.open(img_path) as src:
    img = np.moveaxis(src.read(), 0, 2)  # (H,W,C)
    # build RGB quick view (bands 2,3,4 -> indices 1,2,3 if available)
    if img.shape[2] >= 4:
        rgb = img[:, :, [1,2,3]].astype(np.float32)
        rgb = (rgb - rgb.min())/(rgb.max()-rgb.min()+1e-10)
    else:
        rgb = np.repeat(img[:,:,0:1], 3, axis=-1)

with rasterio.open(mask_path) as m:
    full_mask = m.read(1)

plt.figure(figsize=(6,6))
plt.imshow(rgb, interpolation='nearest')
plt.contour((full_mask>0).astype(int), levels=[0.5], colors='cyan', linewidths=1)
plt.title("Full image with mask contour")
plt.axis('off')
plt.show()


from scipy import ndimage
labels, n = ndimage.label(full_mask>0)
sizes = ndimage.sum(full_mask>0, labels, range(1, n+1))
# print largest components
order = np.argsort(sizes)[::-1]
for i in order[:10]:
    print(f"component {i+1}: pixels={sizes[i]}")
# bounding box for largest
largest_id = order[0] + 1
coords = np.argwhere(labels == largest_id)
ymin, xmin = coords.min(axis=0)
ymax, xmax = coords.max(axis=0)
print("largest bbox:", (ymin, xmin, ymax, xmax))
