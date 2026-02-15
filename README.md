# Pasture Intelligence System

**Satellite-based cattle camp detection and movement prediction for conflict early warning in South Sudan.**

Built by [The Knowledge Society](https://tks.world) Innovators in Residence in [collaboration with the United Nations](https://www.linkedin.com/posts/jennah-dohms_every-year-at-the-knowledge-society-tks-activity-7417374582397108224-8eEN/).

---

## What This Is

Pastoral conflict in South Sudan (cattle raids, competition for water points, inter-community violence) kills more civilians in some years than the formal armed conflict. It is concentrated in two dry seasons (June–September, January–February) and is driven primarily by resource scarcity: too many herds, too few water points, converging in the same place at the same time.

This system uses freely available Sentinel-1 and Sentinel-2 satellite imagery to:

1. **Detect** active cattle camp (kraal) locations across South Sudan at 10m resolution
2. **Predict** where each herd is likely to move over the following 4–6 weeks, and which movement corridors carry conflict risk
3. **Deliver** structured early warning alerts to UN field coordinators (web dashboard), community liaisons (SMS), FM radio stations (broadcast script), and NGO field officers (printed maps)

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [System Architecture](#system-architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
  - [File Structure](#file-structure)
  - [Step 1: Stack Bands](#step-1-stack-bands)
  - [Step 2: Create Tiles](#step-2-create-tiles)
- [Detection Model](#detection-model)
  - [Training](#training)
  - [Inference on NPZ Tiles](#inference-on-npz-tiles)
- [Movement Prediction](#movement-prediction)
  - [Quick Start](#quick-start)
  - [Understanding the Outputs](#understanding-the-outputs)
  - [Optional: ACLED Conflict Data](#optional-acled-conflict-data)
- [Alert Generation](#alert-generation)
- [File Reference](#file-reference)
- [Known Limitations](#known-limitations)
- [Data Sources](#data-sources)

---

## Repository Structure

```
pasture-intelligence-system/
│
├── data_pipeline/
│   ├── rasterize_labels.py         # Rasterizes vector labels from each annotated image
│   ├── make_tiles.py               # Sentinel GeoTIFF → labelled .npz tiles + manifest.csv
│   └── npz_data_loader.py          # PyTorch-style dataset class for .npz tiles
│
├── detection/
│   ├── unet_model.py               # U-Net architecture (18-channel input, binary output)
│   ├── train_npz.py                # Training script — reads manifest.csv
│   └── inference.py                # Batch inference on existing .npz tile sets
│
├── prediction/
│   ├── movement_prediction_latlon.py   # Cost surface + A* pathfinding in WGS 84 (lat/lon)
│   ├── hierarchical_system.py          # Sliding-window detection on large tiles
│   ├── run_prediction.py               # ← THE SCRIPT YOU ACTUALLY RUN
│   └── alert_generator.py              # Converts predictions to SMS / radio / print alerts
│
├── data/
│   ├── tiles/                      # .npz tiles (created by make_tiles.py)
│   └── manifests/
│       └── manifest.csv            # Tile index with paths and metadata
│
├── experiments/
│   ├── logs/                       # TensorBoard logs
│   ├── checkpoints/                # Model checkpoints during training
│   └── results/                    # Evaluation outputs
│
├── results/                        # run_prediction.py outputs per camp area
│
├── requirements.txt
└── README.md
```

---

## System Architecture

```
Sentinel-1 (SAR: VH, VV)
Sentinel-2 (Optical: B02, B03, B04, B05, B08, B11, True Color, NDVI)
        │
        ▼
make_tiles_enhanced.py
  → 256×256 .npz tiles + manifest.csv
        │
        ├─── TRAINING PATH ──────────────────────────────────────────
        │    train_npz.py  →  experiments/…/best_model.h5
        │
        └─── PREDICTION PATH ─────────────────────────────────────────
             run_prediction.py
               │
               ├── hierarchical_system.py
               │     Slides 256×256 window over large tile
               │     Runs U-Net on each window
               │     Deduplicates detections
               │     → list of {lon, lat, confidence} kraals
               │
               ├── movement_prediction_latlon.py
               │     Builds cost surface in WGS 84
               │     Layers: water (30%) + NDVI (20%) + conflict (20%)
               │             + terrain (10%) + boundaries (10%) + baseline (10%)
               │     A* pathfinding → 3 paths per kraal with probabilities
               │     Convergence zone detection
               │
               └── alert_generator.py
                     → cattle_predictions.geojson   (QGIS / dashboard)
                     → sms_alert.txt                (Africa's Talking)
                     → radio_script.txt             (Radio Miraya FM)
                     → print_notice.txt             (NGO field officers)
                     → alert_structured.json        (UN dashboard API)
```

---

## Prerequisites

- Python 3.9 or higher
- A CUDA-capable GPU is strongly recommended for training (CPU training is possible but slow)
- Labelled Sentinel imagery in the file structure described below

The application was tested on Windows 11 (25H2) using the MSYS2 Bash terminal.

---

## Installation

```bash
git clone https://github.com/square-cpu/pasture-intelligence-system.git
cd pasture-intelligence-system

python -m venv venv
source # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import tensorflow as tf; import rasterio; print('OK')"
```

---

## Data Preparation

### Your File Structure

This project was built around a specific data layout produced by downloading imagery from [Copernicus Browser](https://browser.dataspace.copernicus.eu/) and labelling in QGIS. Each camp should look like this:

```
Images/
  Camp_1/
    Camp_1_2026-02-03_10m_VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True_c0.tiff   ← 10-band stack
    labels_mask.tif                                                             ← binary mask from QGIS
  Camp_2/
    Camp_2_…_stacked.tiff
    labels_mask.tif
```

**Band order in the stacked TIFF:**

| Index | Band | Source | Description |
|-------|------|--------|-------------|
| 1 | VH | Sentinel-1 | SAR vertical-horizontal polarization |
| 2 | VV | Sentinel-1 | SAR vertical-vertical polarization |
| 3 | B02 | Sentinel-2 | Blue (490 nm) |
| 4 | B03 | Sentinel-2 | Green (560 nm) |
| 5 | B04 | Sentinel-2 | Red (665 nm) |
| 6 | B05 | Sentinel-2 | Red Edge (705 nm) |
| 7 | B08 | Sentinel-2 | Near-Infrared (842 nm) |
| 8 | B11 | Sentinel-2 | Short-wave Infrared (1610 nm) |
| 9 | NDVI | Sentinel-2 | (B08 − B04) / (B08 + B04) |
| 10 | True | Sentinel-2 | True colour composite |

**Coordinate system:** WGS 84 (EPSG:4326). All prediction code is written for lat/lon degrees. Do not reproject to UTM before running.

**Image size:** 256×256 pixels at 10m native Sentinel-2 resolution = 2.56km × 2.56km coverage per image. This size is appropriate for training the detection model. For movement prediction you will want a larger tile — see [Movement Prediction](#movement-prediction).

**Labels:** `labels_mask.tif` is a single-band GeoTIFF aligned to the stacked TIFF. Pixel values: `0` = background, `1` = kraal. After creating the vector label for your image in QGIS, run rasterize_labels.py to create a rasterized mask.

---

### Step 1: Stack Bands

If you downloaded bands separately (standard Copernicus output), run your `stack_bands.py` script first to produce the 18-band GeoTIFF. If you already have a stacked file, skip this step.

---

### Step 2: Create Tiles

```bash
python make_tiles_enhanced.py
```

Before running, edit the `USER PARAMS` block at the top of the file:

```python
CAMP_NUMBER     = 2         # which camp folder to process
TILE_SIZE       = 256       # pixels (do not change)
OVERLAP         = 0.2       # 20% tile overlap
MIN_POS_PIXELS  = 10        # minimum positive pixels to count as positive tile
BALANCE_CLASSES = True      # undersample negatives to ~TARGET_POS_RATIO
TARGET_POS_RATIO = 0.3      # 30% positive tiles in output
NORMALIZE_METHOD = "sentinel_standard"   # recommended
SAVE_STATS       = True     # saves band_stats.json for later use
```

The script writes `.npz` tiles to `data/tiles/` and appends rows to `data/manifests/manifest.csv`.

**Run for each camp in sequence** — the manifest accumulates automatically across runs.

**Output: `manifest.csv` columns:**

| Column | Description |
|--------|-------------|
| `tile_id` | Unique tile identifier |
| `npz_path` | Relative path to the `.npz` file |
| `source_tif` | Path to the source stacked GeoTIFF |
| `x_off`, `y_off` | Pixel offset of the tile within the source |
| `has_positives` | `True` if any kraal pixels are present |

Each `.npz` file contains two arrays: `image` (shape `[256, 256, 18]`, float32) and `mask` (shape `[256, 256]`, uint8).

---

## Detection Model

### Training

```bash
python train_npz.py \
  --manifest  data/manifests/manifest.csv \
  --experiment kraals_v1
```

All hyperparameters have sensible defaults. Override any of them:

```bash
python train_npz.py \
  --manifest   data/manifests/manifest.csv \
  --experiment kraals_v1 \
  --epochs     100 \
  --batch-size 8
```

Or pass a JSON config file for reproducibility:

```bash
python train_npz.py --manifest data/manifests/manifest.csv --config config.json
```

Example `config.json`:

```json
{
  "experiment_name": "kraals_v1",
  "epochs": 100,
  "batch_size": 8,
  "learning_rate": 0.0001,
  "dropout": 0.2,
  "augmentation": true,
  "class_balance": true
}
```

**Before training, check your dataset:**

```bash
python train_npz.py --manifest data/manifests/manifest.csv --analyze-only
```

This prints tile counts, class balance, and band statistics without starting a training run.

**Outputs** are saved to `experiments/<experiment_name>/`:

```
experiments/kraals_v1/
  checkpoints/
    best_model_*.h5          ← use this for inference and prediction
  logs/                    ← TensorBoard logs
  results/
    evaluation_report.json
    training_history.png
```

Monitor training:

```bash
tensorboard --logdir experiments/
```

**What to look for:**

| Metric | Minimum target | Good result |
|--------|---------------|-------------|
| Validation IoU | 0.55 | 0.65+ |
| Tile-level recall | 0.70 | 0.78+ |
| Precision | 0.60 | 0.70+ |

If IoU is stuck below 0.45 after 30 epochs, the most common cause is insufficient positive tiles. Add more labelled data before continuing.

---

### Inference on NPZ Tiles

To run the trained model on your existing tile set:

```bash
python inference.py \
  --model    experiments/kraals_v1/checkpoints/best_model.h5 \
  --manifest data/manifests/manifest.csv \
  --output   results/inference \
  --threshold 0.5
```

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--threshold` | `0.5` | Confidence cutoff for positive prediction |
| `--max-samples` | all | Process only N tiles (useful for spot checks) |
| `--classes` | `background kraal` | Class names for visualisation labels |

Outputs saved to `results/inference/`:
- Per-tile prediction maps (PNG)
- Aggregate detection statistics (JSON)
- Precision/recall curve

---

## Movement Prediction

### Quick Start

This is the main end-to-end script. It takes a large Sentinel tile, detects kraals with the trained model using a sliding window, builds a movement cost surface, predicts paths, and writes all outputs in one pass.

```bash
python run_prediction.py \
  --model  experiments/kraals_v1/checkpoints/best_model.h5 \
  --tile   Images/Big_image/Big_image_2026-02-03_10m_VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True_c0.tiff \
  --out    results/kraals_v1
```

Full options:

```bash
python run_prediction.py \
  --model  experiments/kraals_v1/checkpoints/best_model.h5 \
  --tile   Images/Big_image/Big_image_2026-02-03_10m_VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True_c0.tiff \
  --out    results/kraals_v1 \
  --distance  15 \        # prediction horizon in km (default 15)
  --paths     3  \        # alternative paths per kraal (default 3)
  --stride    128 \       # sliding window stride in pixels (default 128 = 50% overlap)
  --threshold 0.5 \       # detection confidence cutoff
  --conflict  data/acled_south_sudan.csv    # optional, see below
```

**A note on tile size and prediction quality:**

Your 256×256 training images cover 2.56km × 2.56km — the right size for detection but too small for meaningful movement prediction. Cattle move 5–15km per week; a 2.56km tile gives the pathfinder almost no room.

For prediction, download a larger context tile for each camp (10km × 10km = ~1000×1000 pixels, or ideally 50km × 50km). Use the same band stack and coordinate system, no other changes needed. The sliding window handles any input size automatically.

---

### Understanding the Outputs

All outputs are written to `--out` directory:

| File | Format | Description |
|------|--------|-------------|
| `cattle_predictions.geojson` | GeoJSON (EPSG:4326) | Open directly in QGIS. Points = kraals, LineStrings = predicted paths |
| `summary.json` | JSON | Structured predictions: coordinates, probabilities, path endpoints |
| `prediction_map.png` | PNG | Two-panel map: cost surface + predicted paths |
| `water_sources.json` | JSON | Water points extracted from Sentinel-1 VH band |
| `sms_alert.txt` | Plain text | Ready to send via Africa's Talking SMS gateway |
| `radio_script.txt` | Plain text | 90-second broadcast script for Radio Miraya FM |
| `print_notice.txt` | Plain text | A4 bulletin for printing and posting at water points |
| `alert_structured.json` | JSON | Machine-readable alert for UN dashboard API |

**Interpreting `cattle_predictions.geojson`:**

Kraal features carry:
- `confidence`: model detection confidence (0–1)
- `size`: estimated area in pixels

Path features carry:
- `probability`: predicted likelihood of this being the actual route (values sum to 1.0 across paths for each kraal)
- `path_index`: 0 = most likely, 1 = second, 2 = third
- `kraal_id`: links each path back to its source kraal

If two kraals from different detected clusters have paths that terminate within 5km of each other, a **convergence zone** is flagged in `alert_structured.json`. This is the highest-priority early warning signal — it indicates two separate groups are likely to compete for the same resource point within the prediction window.

---

### Optional: ACLED Conflict Data

The conflict layer (20% weight in the cost surface) improves prediction quality significantly in areas with recent violence. Without it, all areas are treated as equally safe.

To add conflict data:
1. Download the ACLED dataset for South Sudan from [acleddata.com/data](https://acleddata.com/data/) (free registration required)
2. Export as CSV
3. Pass to `run_prediction.py`:

```bash
python run_prediction.py \
  --model  experiments/kraals_v1/checkpoints/best_model.h5 \
  --tile   Images/Big_image/Big_image_2026-02-03_10m_VH-VV-B02-B03-B04-B05-B08-B11-NDVI-True_c0.tiff \
  --out    results/kraals_v1 \
  --conflict data/acled_south_sudan.csv
```

The script expects columns named `longitude`, `latitude`, and `fatalities`. All events within the tile's bounding box are automatically selected; no filtering needed before passing.

---

## Alert Generation

`alert_generator.py` is called automatically by `run_prediction.py`. If you want to regenerate alerts from existing prediction outputs without re-running detection and prediction:

```python
import json
from alert_generator import generate_alerts, save_alerts
from movement_prediction_latlon import GeoMovementCostSurface

# Load your previously computed objects
with open("results/Camp_2/summary.json") as f:
    summary = json.load(f)

# Re-run alert generation only
alerts = generate_alerts(
    kraals      = summary["kraals"],
    predictions = summary["predictions"],   # must be the full dict with paths
    cost_surface = cost_surface,             # must rebuild or pickle and reload
)

save_alerts(alerts, out_dir="results/Camp_2")
```

The three output formats and their intended recipients:

| File | Channel | Who receives it |
|------|---------|-----------------|
| `sms_alert.txt` | Africa's Talking SMS API | 1 registered youth liaison per community (any button phone) |
| `radio_script.txt` | Email to editorial team | Radio Miraya FM — UN-operated, national coverage, $0 cost |
| `print_notice.txt` | NGO field officer printing | Posted at water points, salt licks, markets; no device required |

---

## File Reference

| File | Status | Purpose |
|------|--------|---------|
| `make_tiles_enhanced.py` | ✅ Use | Tiles Sentinel GeoTIFFs into .npz format |
| `npz_data_loader.py` | ✅ Use | Dataset class and data generators for training |
| `data_preprocessing.py` | ✅ Use | Normalisation utilities |
| `unet_model.py` | ✅ Use | U-Net architecture definition |
| `train_npz.py` | ✅ Use | Model training — primary training script |
| `inference_npz.py` | ✅ Use | Batch inference on .npz tiles |
| `movement_prediction_latlon.py` | ✅ Use | Cost surface + pathfinding engine (WGS 84) |
| `hierarchical_system.py` | ✅ Use | Sliding-window detection on large tiles |
| `run_prediction.py` | ✅ Use | End-to-end prediction pipeline |
| `alert_generator.py` | ✅ Use | SMS / radio / print alert formatter |

---

## Known Limitations

**Detection**

- The current model was trained on a dataset with only 26 tiles. Expected low metrics when running the model.
- Model is trained on camps from specific areas of South Sudan. Performance in ecologically different zones (permanent swampland, dense forest, highland escarpments) requires additional labelled data from those environments.
- Kraals smaller than approximately 20×20 pixels (200m × 200m) at 10m resolution are difficult to detect reliably. Very small temporary camps may be missed.
- Sentinel-2 optical bands are degraded by thick cloud cover. During sustained cloud periods the pipeline falls back to Sentinel-1 SAR bands only, which reduces detection accuracy. SAR-only detection is functional but not as accurate as the full 18-band composite.

**Prediction**

- The movement prediction algorithm does not use historical cattle movement tracks (none exist for South Sudan at scale). It infers likely movement from environmental conditions. The assumption is that cattle move toward water and vegetation and away from conflict, which is well-supported by field evidence but does not capture social, political, or kinship factors.
- Prediction accuracy has not been validated against observed movement outcomes.
- Prediction quality degrades significantly if the input tile is small. Use tiles of at least 10km × 10km for meaningful predictions. 2.56km tiles (your standard training images) will produce low-variance predictions.

**Deployment**

- SMS delivery depends on mobile coverage, which is approximately 65% in South Sudan's pastoral zones. Communities in coverage gaps receive printed maps only.
- ACLED conflict data has a typical reporting lag of 1–2 weeks for South Sudan. Recent but unreported events are not reflected in the cost surface.

---

## Data Sources

| Source | What it provides | Cost | Access |
|--------|-----------------|------|--------|
| [ESA Copernicus Browser](https://browser.dataspace.copernicus.eu/) | Sentinel-1 SAR + Sentinel-2 optical imagery | **Free** | Registration required |
| [ACLED](https://acleddata.com/data/) | Georeferenced conflict events, updated weekly | **Free** | Registration required |
| [SRTM](https://srtm.csi.cgiar.org/) | 30m digital elevation model (terrain layer) | **Free** | Open |
| [NASA EarthData](https://earthdata.nasa.gov/) | Alternative DEM + soil data | **Free** | Registration required |
| [FEWS NET](https://fews.net/south-sudan) | Food security and vegetation anomaly context | **Free** | Open |
| [Radio Miraya](https://unmiss.unmissions.org/radio-miraya) | National FM broadcast channel | **Free** | Editorial contact via UNMISS |
| [Africa's Talking](https://africastalking.com/) | SMS gateway for South Sudan | ~$0.008/SMS | Commercial API |

---

## Acknowledgements

Technical approach informed by:

- ONS Data Science Campus, *Predicting Cattle Camp Locations in South Sudan from Sentinel-2 Satellite Imagery* (2021) — datasciencecampus.ons.gov.uk
- IGAD-CEWARN, *Conflict Early Warning and Response Mechanism* — cewarn.org
- ACLED, *Armed Conflict Location & Event Data* — acleddata.com
- FAO South Sudan, *Livestock Sector Assessment* — fao.org/south-sudan

Expert interview:

Field knowledge and deployment architecture validated through an interview with a pastoral community practitioner from the Youth Pastoralist Gathering Society with direct experience in Kenya, Uganda, and cross-border South Sudan pastoral dynamics (February 2026).
Technical performance and pontention validated through an interview with a Research Engineer at University of California, Santa Barbara with expert knowledge in the field of computer vision and image segmentation (February 2026).

---

## Licence

MIT Licence. See `LICENSE` for details.

Sentinel satellite data is provided by the European Space Agency under the Copernicus Open Access policy and is free for any use, including commercial.
