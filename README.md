# FastSfM

Two-step PyTorch CLI (`extract.py` + `match.py`) for generating and matching **COLMAP 4.x** `database.db` files on a CUDA GPU.

Uses **MegaLoc** for pair retrieval and batched **LoMa** or **ALIKED + LightGlue** for extraction and matching. Reads and writes COLMAP's SQLite format (`rigs`, `frames`, `descriptors.type`) directly, so databases work in both directions with COLMAP 4.2.x and 4.3.x.

Tested on:
- Windows 11 & Linux (WSL2), Python 3.11
- NVIDIA RTX 5080 (16 GB VRAM, `sm_120`)
- PyTorch 2.11.0 + CUDA 12.8
- Triton 3.6.0 (`triton-windows` on Windows; bundled with PyTorch on Linux)
- COLMAP 4.3.0 / pycolmap 4.2.1

Linux should also work with a matching PyTorch CUDA wheel (Triton is bundled with PyTorch on Linux).

## Installation

Install PyTorch for your CUDA version first so `pip` does not pull a CPU build.

```bash
git clone https://github.com/B2mbiczek/FastSfM.git
cd FastSfM

conda create -n fastsfm python=3.11 -y
conda activate fastsfm

# Example for CUDA 12.8 (required for RTX 50-series / sm_120)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Dependencies
pip install -r requirements.txt

# Optional on Windows: enables torch.compile in match.py (match version to your PyTorch)
pip install "triton-windows>=3.6,<3.7"
```

Model weights are downloaded automatically on first run into your local Hugging Face / PyTorch Hub cache.

## Usage

Both `-i` and `-o` accept any path on your disk. Config files (`-c / --config`) are **optional** — without `-c`, built-in defaults are used, and any CLI flag overrides the config.

### Step 1: Feature extraction (`extract.py`)

```bash
# With default settings (no config file required)
python extract.py -i /path/to/images -o outputs/my_scene

# With an optional preset config
python extract.py -i /path/to/images -o outputs/my_scene -c configs/pro.yaml
```

- `-i / --input` — folder containing your source images (plus up to 1 level of subfolders by default).
- `-o / --output` — folder where `images/` and `database.db` will be created.

| Flag | Default | Description |
| --- | --- | --- |
| `-c, --config` | `None` | Optional YAML preset config |
| `-i, --input` | required | Path to input image folder |
| `-o, --output` | required | Path to output folder (creates `images/` and `database.db`) |
| `-d, --database` | `<output>/database.db` | Custom `database.db` path |
| `-e, --extractor` | `loma-b` | `loma-b`, `loma-b128`, `loma-b64`, `aliked-n16rot`, `aliked-n16` |
| `-s, --max-image-size` | `0` | Max long edge in px (`0` = keep original resolution) |
| `-k, --max-keypoints` | `3072` | Max keypoints per image |
| `--camera-model` | `SIMPLE_RADIAL` | `SIMPLE_RADIAL`, `PINHOLE`, `SIMPLE_PINHOLE` |
| `--camera-grouping` | `per_subfolder` | `per_subfolder`, `per_subfolder_exif`, `shared`, `per_image` |
| `--copy-mode` | `link` | `link` (hardlink, falls back to copy), `copy`, `inplace` |
| `--max-depth` | `1` | Subfolder scan depth (`0` = flat, `1` = one level, `-1` = unlimited) |
| `--no-keep-subfolders` | `False` | Flatten subfolder names into `<sub__img>` |
| `--no-exif-fallback` | `False` | Disable `FocalLengthIn35mmFilm` EXIF fallback |
| `--no-save-desc` | `False` | Skip writing descriptors to `database.db` (smaller DB, disables matching later) |

Note: storing 256-dim float32 descriptors for ~1,700 images × 4,096 keypoints uses ~7 GB in SQLite.

### Step 2: Matching (`match.py`)

```bash
# With default settings (no config file required)
python match.py -o outputs/my_scene

# With an optional preset config
python match.py -o outputs/my_scene -c configs/pro.yaml
```

Reads keypoints and descriptors from `database.db`, generates pairs, runs batched GPU matching, and writes `matches` back into the same `database.db`.

| Flag | Default | Description |
| --- | --- | --- |
| `-c, --config` | `None` | Optional YAML preset config |
| `-o, --output` | `None` | Output folder containing `database.db` and `images/` |
| `-d, --database` | `<output>/database.db` | Custom `database.db` path (overrides `-o`) |
| `-i, --images` | `<output>/images` | Custom images folder (overrides `-o`) |
| `-m, --matcher` | `loma-b` | `loma-b`, `loma-r`, `loma-l`, `loma-g`, `loma-b128`, `loma-b64`, `lightglue` |
| `--pair-mode` | `megaloc` | `megaloc`, `sequential`, `exhaustive` |
| `--top-k` | `35` | Top-K retrieved neighbors per image (MegaLoc) |
| `--seq-overlap` | `2` | Adjacent sequential neighbors per subfolder |
| `-b, --batch-size` | `32` | GPU batch size (capped at `24` for `loma-l`, `16` for `loma-g`) |
| `--filter-threshold` | `0.10` | LoMa dual-softmax confidence threshold |
| `--min-matches` | `15` | Minimum raw matches kept per pair |
| `--no-compile` | `False` | Disable `torch.compile` (Triton) |
| `--verify` | `False` | Run `pycolmap.verify_matches()` after matching |
| `--keep-existing` | `False` | Do not clear existing matches before writing |

Precision: uses `bfloat16` automatically when supported (`torch.cuda.is_bf16_supported()`), otherwise `float16`. `filter_matches` stays in `float32` (benchmarked ~17% faster than `bfloat16` on RTX 5080).

### Next step in COLMAP

After matching, open `database.db` and `images/` in the COLMAP GUI or run `colmap geometric_verifier` (skip if `--verify` succeeded) followed by `colmap mapper` / `colmap global_mapper`.

## Two-way compatibility with COLMAP 4.x

Descriptor types stored in `database.db` match COLMAP's `FeatureExtractorType` enum:
- `loma-b` (`type = 3`, 256-dim float32 `DeDoDe-G`) — works with `loma-b`, `loma-r`, `loma-l`, `loma-g`
- `loma-b128` (`type = 4`, 128-dim float32 `DeDoDe-B`)
- `aliked-n16rot` (`type = 1`, 128-dim float32)
- `loma-b64` (`type = -1`, 64-dim) — `match.py` only

`match.py` reads and writes SQLite directly via Python's `sqlite3`, so it works with databases from both COLMAP 4.2.x and 4.3.x.

```bash
# COLMAP extraction -> FastSfM matching
colmap feature_extractor --database_path my.db --image_path /path/to/images \
  --FeatureExtraction.type LOMA_B --LomaExtraction.max_num_features 4096
python match.py -d my.db -i /path/to/images -m loma-l --top-k 45 --filter-threshold 0.07
```

## Optional presets (`configs/`)

CLI flags override values loaded from `-c / --config`.

| Config | Extractor | `max_image_size` | Keypoints | Matcher | `top_k` | `seq_overlap` | `filter_threshold` | `batch_size` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fast.yaml` | `aliked-n16rot` | `1600` | `2048` | `lightglue` | `25` | `2` | - | `48` |
| `balanced.yaml` | `loma-b` | `1600` | `2048` | `loma-b` | `25` | `2` | `0.10` | `32` |
| `pro.yaml` | `loma-b` | `2048` | `3072` | `loma-b` | `35` | `2` | `0.10` | `32` |
| `hard_rotation.yaml` | `loma-b` | `2048` | `4096` | `loma-r` | `40` | `3` | `0.05` | `24` |
| `ultra.yaml` | `loma-b` | `0` (original) | `4096` | `loma-l` | `45` | `3` | `0.07` | `24` |

## Measured timings (RTX 5080 16 GB)

### Head-to-Head: FastSfM vs Native COLMAP 4.3.0 (1,733 images, RTX 5080)
Measured on the snowy ski slope dataset (1,733 images, `2048px` / `1600px`, matching on GPU):

| Pipeline | Feature Extraction | Pair Retrieval | Feature Matching | Total to `database.db` |
|---|---|---|---|---|
| **COLMAP SIFT** | 0.7 min | 8.9 min *(vocab tree)* | 10.1 min | **19.7 min** *(struggles on snow)* |
| **COLMAP LoMa-B (ONNX)** | 8.6 min | 3.2 min *(vocab tree)* | ~133 min *(~4.6s/img)* | **~145 min (2.4 h)** |
| **FastSfM LoMa-B (`pro.yaml`)** | **5.2 min** | **9.8 s** *(MegaLoc)* | **~6.0 min** *(106.5 pairs/s)* | **~11.4 min** (**13× faster**) |
| **FastSfM Fast (`fast.yaml`)** | **1.2 min** | **18.4 s** *(MegaLoc)* | **~3.8 min** *(133.0 pairs/s)* | **~5.0 min** (**4× faster than SIFT**) |

Both LoMa pipelines produce an identical COLMAP 4.x `database.db` with 256-dim `LoMa-B` features, which can be fed directly into `colmap mapper` or `colmap global_mapper`.

### Matching micro-benchmark (`torch.compile` vs eager)

| Matcher | Keypoints | Batch size | Eager | `torch.compile` (`default`) | Speedup | Peak VRAM | Match parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `LoMa-L` | 4096 | 24 | 21.0 pairs/s | 26.2 pairs/s | 1.25× | 5.92 → 2.50 GB | 100.00% |
| `LoMa-B` | 3072 | 32 | 66.6 pairs/s | 91.4 pairs/s | 1.37× | 4.28 → 1.79 GB | 100.00% |
| `LoMa-B64` | 3072 | 32 | 67.1 pairs/s | 93.3 pairs/s | 1.39× | 4.24 → 1.76 GB | 100.00% |

First compiled run adds ~20–25 s of Triton compilation; later runs reuse Inductor's cache. Only full batches use the compiled module so partial tail batches do not trigger recompilation.

### Full dataset runs (combined prototype before splitting scripts)

- **944 photos (drone + phone, 2400 px, `loma-l`, 4096 kpts, `top_k=45`):**
  - Pre-process: 16.0 s, MegaLoc (28,192 pairs): 20.8 s, `loma-l` extract+match (eager): 1397.4 s, DB write: 1.2 s, `geometric_verifier`: 43.4 s, COLMAP incremental (Caspar): 750.2 s
  - Result: 944/944 registered, 416,808 points, 1.16 px mean reprojection error
- **1,419 video frames (1920×1080, no EXIF, `loma-b`, 3072 kpts, `top_k=35`):**
  - Pre-process: 1.8 s, MegaLoc (31,883 pairs): 9.1 s, `loma-b` extract+match (eager): 688.4 s, DB write: 2.3 s, `geometric_verifier`: 65.1 s
- **1,733 video frames (snow/outdoor, no EXIF, `loma-l`, 4096 kpts, `top_k=45`):**
  - Pre-process: 2.7 s, MegaLoc (50,394 pairs): 10.2 s, `loma-l` extract+match (compiled): 1957.7 s, DB write: 2.8 s, `geometric_verifier`: 66.1 s, COLMAP incremental (Caspar): 1605.4 s
  - Result: 1,733/1,733 registered, 695,787 points (after `point_filtering` + Caspar BA in 4.2 s), 1.01 px mean reprojection error

Note: saving float32 descriptors to SQLite in `extract.py` adds extra disk space and read/write time compared to the combined prototype numbers above.

## Credits

Model weights are not included in this repository and are downloaded from upstream:
- [MegaLoc](https://github.com/gmberton/MegaLoc)
- [LoMa](https://github.com/davnords/LoMa) & [DaD](https://github.com/Parskatt/dad)
- [LightGlue & ALIKED](https://github.com/cvg/LightGlue)
- [COLMAP / pycolmap](https://github.com/colmap/colmap)
