# BDD100K Dataset Setup

This project uses the **BDD100K** dataset for drivable area segmentation and lane line segmentation in both **TwinLiteNet** and **TwinLiteNet+**.

> **Note:** Raw images, masks, and video files are excluded from Git via `.gitignore`. Do not commit dataset files.

---

## 1. Download Instructions

1. Download from the official BDD100K portal (https://bdd-data.berkeley.edu) or its Berkeley mirror (`http://128.32.162.150/bdd100k/`).
2. Download **only these three archives**:
   - `bdd100k_images_100k.zip` (~5 GB) — 100K RGB driving images (`train/`, `val/`).
   - `bdd100k_drivable_maps.zip` (~451 MB) — drivable area segmentation masks (`train/`, `val/`).
   - `bdd100k_labels.zip` (~181 MB) — JSON annotations containing lane line polylines (used to generate lane PNG masks if you don't use pre-rendered lane masks).
   - **Skip** `bdd100k_videos.zip` (1.8 TB), `bdd100k_info.zip` (5 GB), `bdd100k_images_10k.zip` (1 GB), `bdd100k_seg_maps.zip` (160 MB), and `bdd100k_det_20_labels.zip` (220 MB).
3. Extract the files into `data/bdd100k/` (or any directory pointed to by `BDD100K_ROOT`).
4. If using `bdd100k_labels.zip` for lane line masks, rasterize the JSON labels to PNGs:

```bash
python scripts/prepare_bdd100k_lanes.py \
  --labels-dir data/bdd100k/labels \
  --out-dir data/bdd100k/lane_line_annotations
```

Reference repositories:
- TwinLiteNet: https://github.com/chequanghuy/TwinLiteNet
- TwinLiteNet+: https://github.com/chequanghuy/TwinLiteNetPlus

---

## 2. Dataset Root Configuration

All dataset loaders read the dataset root from the `BDD100K_ROOT` environment variable, defaulting to `data/bdd100k`:

```powershell
# PowerShell
$env:BDD100K_ROOT = "C:\path\to\bdd100k"
```

```bash
# bash / zsh
export BDD100K_ROOT=/path/to/bdd100k
```

---

## 3. Folder Layouts

Both layouts share the same `images/train` and `images/val` directories, but use different mask directory names matching their reference implementations:

### TwinLiteNet+ (canonical layout)

```text
data/bdd100k/
├── images/
│   ├── train/
│   └── val/
├── drivable_area_annotations/
│   ├── train/
│   └── val/
└── lane_line_annotations/
    ├── train/
    └── val/
```

### TwinLiteNet

```text
data/bdd100k/
├── images/
│   ├── train/
│   └── val/
├── segments/
│   ├── train/
│   └── val/
└── lane/
    ├── train/
    └── val/
```

> **Tip:** If you only want to store one copy of the masks on disk, you can symlink or junction `segments/` -> `drivable_area_annotations/` and `lane/` -> `lane_line_annotations/` (or configure the layout in the loader).

---

## 4. File Pairing & Mask Format

- Every image `<stem>.jpg` (or `.png`) in `images/<split>/` must have matching mask files with the same `<stem>` (typically `.png`) in the drivable area and lane annotation directories.
- Missing masks raise a clear `FileNotFoundError` listing the expected path.
- Raw BDD100K segmentation masks are resized to `640×360` (bilinear), binarized with `foreground = value > 0` (capturing both direct `1` and alternative `2` drivable area classes as well as binary `255` lane masks), and converted to a 2-channel `[2, 360, 640]` target (channel `0`: background, channel `1`: foreground).
