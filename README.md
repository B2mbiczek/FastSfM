\# FastSfM



Two-step PyTorch CLI (`extract.py` + `match.py`) for generating and matching \*\*COLMAP 4.x\*\* `database.db` files on a CUDA GPU.



Uses \*\*MegaLoc\*\* for pair retrieval and batched \*\*LoMa\*\* or \*\*ALIKED + LightGlue\*\* for extraction and matching. Reads and writes COLMAP's SQLite format (`rigs`, `frames`, `descriptors.type`) directly, so databases work in both directions with COLMAP 4.2.x and 4.3.x.



Tested on:

\- Windows 11, Python 3.11

\- NVIDIA RTX 5080 (16 GB VRAM, `sm\_120`)

\- PyTorch 2.11.0 + CUDA 12.8

\- Triton 3.6.0 (`triton-windows`)

\- COLMAP 4.3.0 (with Caspar GPU BA) / `pycolmap` 4.2.1



Linux should also work with a matching PyTorch CUDA wheel (Triton is bundled with PyTorch on Linux).



\## Project structure



```text

fastsfm/

├── extract.py        # image prep, EXIF camera grouping, feature extraction -> database.db

├── match.py          # pair retrieval (MegaLoc/seq/exhaustive) + GPU matching -> database.db

├── utils.py          # YAML loading, SQLite read/write, image scanning

├── configs/

│   ├── fast.yaml

│   ├── balanced.yaml

│   ├── pro.yaml

│   ├── hard\_rotation.yaml

│   └── ultra.yaml

├── datasets/         # empty directory for input datasets

├── outputs/          # empty directory for outputs

└── requirements.txt

```



\## Installation



Install PyTorch for your CUDA version first so `pip` does not pull a CPU build.



```bash

conda create -n fastsfm python=3.11 -y

conda activate fastsfm



\# Example for CUDA 12.8 (required for RTX 50-series / sm\_120)

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128



\# Dependencies

pip install -r requirements.txt



\# Optional on Windows: enables torch.compile in match.py (match version to your PyTorch)

pip install "triton-windows>=3.6,<3.7"

```



Model weights are downloaded automatically on first run into your local Hugging Face / PyTorch Hub cache.



\## Basic usage



\### 1. Extract features (`extract.py`)



```bash

python extract.py -i datasets/my\_scene -o outputs/my\_scene -c configs/pro.yaml

```



This creates:

\- `outputs/my\_scene/images/` — linked/copied or resized images (subfolders kept by default)

\- `outputs/my\_scene/database.db` — cameras, rigs, frames, images, keypoints, and float32 descriptors



\### 2. Match features (`match.py`)



```bash

python match.py -o outputs/my\_scene -c configs/pro.yaml

```



Reads keypoints and descriptors from `outputs/my\_scene/database.db`, generates pairs (MegaLoc by default), runs batched matching on GPU, and writes `matches` back into the same `database.db`.



\### 3. Verify and reconstruct in COLMAP



`extract.py` and `match.py` do not call the `colmap` executable. Run verification and mapping with your COLMAP binary (or open `database.db` and `images/` in the COLMAP GUI):



```bash

colmap geometric\_verifier --database\_path outputs/my\_scene/database.db



\# Incremental mapper (add --Mapper.ba\_local\_backend CASPAR --Mapper.ba\_global\_backend CASPAR if built with Caspar)

colmap mapper \\

&#x20; --database\_path outputs/my\_scene/database.db \\

&#x20; --image\_path outputs/my\_scene/images \\

&#x20; --output\_path outputs/my\_scene/sparse



\# Or global mapper

colmap global\_mapper \\

&#x20; --database\_path outputs/my\_scene/database.db \\

&#x20; --image\_path outputs/my\_scene/images \\

&#x20; --output\_path outputs/my\_scene/sparse

```



You can also pass `--verify` to `match.py` to run `pycolmap.verify\_matches()` after matching. If `database.db` was created by a newer COLMAP dev build than your installed `pycolmap`, `verify\_matches` will print a warning and you should run `colmap geometric\_verifier` instead.



\## Two-way compatibility with COLMAP 4.x



Descriptor types stored in `database.db` match COLMAP's `FeatureExtractorType` enum:

\- `loma-b` (`type = 3`, 256-dim float32 `DeDoDe-G`) — usable with `loma-b`, `loma-r`, `loma-l`, `loma-g` matchers in both `match.py` and COLMAP

\- `loma-b128` (`type = 4`, 128-dim float32 `DeDoDe-B`)

\- `aliked-n16rot` (`type = 1`, 128-dim float32)

\- `loma-b64` (`type = -1`, 64-dim) — `match.py` only, not in COLMAP's enum



Because `match.py` reads and writes `keypoints`, `descriptors`, and `matches` via Python's `sqlite3` directly (not `pycolmap.Database`), it works with databases created by both COLMAP 4.2.x and 4.3.x.



\### Match COLMAP-extracted features with `match.py`



```bash

colmap feature\_extractor \\

&#x20; --database\_path my.db \\

&#x20; --image\_path ./images \\

&#x20; --FeatureExtraction.type LOMA\_B \\

&#x20; --LomaExtraction.max\_num\_features 4096



python match.py -d my.db -i ./images -m loma-l --top-k 45 --filter-threshold 0.07

```



\### Match `extract.py` features inside COLMAP



`outputs/my\_scene/database.db` can be passed straight to `colmap exhaustive\_matcher`, `colmap vocab\_tree\_matcher`, or opened in the COLMAP GUI.



\## Presets (`configs/`)



Flags passed on the command line override values from `--config`.



| Config | Extractor | `max\_image\_size` | Keypoints | Matcher | `top\_k` | `seq\_overlap` | `filter\_threshold` | `batch\_size` |

| --- | --- | --- | --- | --- | --- | --- | --- | --- |

| `fast.yaml` | `aliked-n16rot` | `1600` | `2048` | `lightglue` | `25` | `2` | - | `48` |

| `balanced.yaml` | `loma-b` | `1600` | `2048` | `loma-b` | `25` | `2` | `0.10` | `32` |

| `pro.yaml` | `loma-b` | `2048` | `3072` | `loma-b` | `35` | `2` | `0.10` | `32` |

| `hard\_rotation.yaml` | `loma-b` | `2048` | `4096` | `loma-r` | `40` | `3` | `0.05` | `24` |

| `ultra.yaml` | `loma-b` | `0` (original) | `4096` | `loma-l` | `45` | `3` | `0.07` | `24` |



Example override:



```bash

python match.py -o outputs/my\_scene -c configs/pro.yaml -m loma-r --top-k 50

```



\## Important options \& defaults



Run `python extract.py -h` or `python match.py -h` for the full list.



\### `extract.py`

\- `-s / --max-image-size` (default: `0`) — `0` keeps original image resolution. Set to `1600` or `2048` to resize large photos and speed up decoding/extraction.

\- `--copy-mode` (default: `link`) — `link` creates hardlinks (falls back to `copy` across drives), `copy` copies files, `inplace` uses `--input` directly without creating `<output>/images/`.

\- `--max-depth` (default: `1`) — scans files in `--input` and 1 level of subfolders only, so unrelated nested directories are skipped. Use `0` for flat folders or `-1` for unlimited recursion.

\- `--camera-grouping` (default: `per\_subfolder`) — options: `per\_subfolder`, `per\_subfolder\_exif`, `shared`, `per\_image`.

\- `--camera-model` (default: `SIMPLE\_RADIAL`) — options: `SIMPLE\_RADIAL`, `PINHOLE`, `SIMPLE\_PINHOLE`.

\- `--no-save-desc` — skips saving float32 descriptors to `database.db`. Storing 256-dim float32 descriptors for \~1,700 images × 4,096 keypoints uses \~7 GB in SQLite. Pass `--no-save-desc` if you don't need them written to disk (note: `match.py` requires saved descriptors).

\- EXIF fallback: when COLMAP's `infer\_camera\_from\_image` returns no prior focal length, `FocalLengthIn35mmFilm` is read directly from EXIF unless `--no-exif-fallback` is set.



\### `match.py`

\- `--pair-mode` (default: `megaloc`) — `megaloc`, `sequential`, or `exhaustive`.

\- `--top-k` (default: `35`) and `--seq-overlap` (default: `2`) — MegaLoc neighbors plus adjacent filenames inside each subfolder.

\- `-b / --batch-size` (default: `32`) — automatically capped at `24` for `loma-l` and `16` for `loma-g` to stay comfortable in 16 GB VRAM.

\- `--no-compile` — disables `torch.compile` (Triton). If Triton is not installed, it falls back to eager mode automatically.

\- `--verify` — runs `pycolmap.verify\_matches()` after matching.

\- `--keep-existing` — keeps existing rows in `matches` instead of clearing them before writing.



Precision: uses `bfloat16` automatically when supported by the GPU (`torch.cuda.is\_bf16\_supported()`), otherwise `float16`. `filter\_matches` stays in `float32` because it benchmarked \~17% faster than `bfloat16` on RTX 5080.



\## Measured timings (RTX 5080 16 GB)



\### Matching micro-benchmark (`torch.compile` vs eager)



| Matcher | Keypoints | Batch size | Eager | `torch.compile` (`default`) | Speedup | Peak VRAM | Match parity |

| --- | --- | --- | --- | --- | --- | --- | --- |

| `LoMa-L` | 4096 | 24 | 21.0 pairs/s | 26.2 pairs/s | 1.25× | 5.92 → 2.50 GB | 100.00% |

| `LoMa-B` | 3072 | 32 | 66.6 pairs/s | 91.4 pairs/s | 1.37× | 4.28 → 1.79 GB | 100.00% |

| `LoMa-B64` | 3072 | 32 | 67.1 pairs/s | 93.3 pairs/s | 1.39× | 4.24 → 1.76 GB | 100.00% |



First compiled run adds \~20–25 s of Triton compilation; later runs reuse Inductor's cache. Only full batches use the compiled module so partial tail batches do not trigger recompilation.



\### Full dataset runs (before splitting into `extract.py` / `match.py`)



\- \*\*944 photos (drone + phone, 2400 px, `loma-l`, 4096 kpts, `top\_k=45`):\*\*

&#x20; - Pre-process: 16.0 s, MegaLoc (28,192 pairs): 20.8 s, `loma-l` extract+match (eager): 1397.4 s, DB write: 1.2 s, `geometric\_verifier`: 43.4 s, COLMAP incremental (Caspar): 750.2 s

&#x20; - Result: 944/944 registered, 416,808 points, 1.16 px mean reprojection error

\- \*\*1,419 video frames (1920×1080, no EXIF, `loma-b`, 3072 kpts, `top\_k=35`):\*\*

&#x20; - Pre-process: 1.8 s, MegaLoc (31,883 pairs): 9.1 s, `loma-b` extract+match (eager): 688.4 s, DB write: 2.3 s, `geometric\_verifier`: 65.1 s

\- \*\*1,733 video frames (snow/outdoor, no EXIF, `loma-l`, 4096 kpts, `top\_k=45`):\*\*

&#x20; - Pre-process: 2.7 s, MegaLoc (50,394 pairs): 10.2 s, `loma-l` extract+match (compiled): 1957.7 s, DB write: 2.8 s, `geometric\_verifier`: 66.1 s, COLMAP incremental (Caspar): 1605.4 s

&#x20; - Result: 1,733/1,733 registered, 695,787 points (after `point\_filtering` + Caspar BA in 4.2 s), 1.01 px mean reprojection error



Note: saving float32 descriptors to SQLite in `extract.py` adds extra disk space and write/read time compared to the combined single-run numbers above.



\## Credits



This repository does not redistribute model weights. Models are downloaded from their original repositories:

\- \[MegaLoc](https://github.com/gmberton/MegaLoc)

\- \[LoMa](https://github.com/davnords/LoMa) \& \[DaD](https://github.com/Parskatt/dad)

\- \[LightGlue \& ALIKED](https://github.com/cvg/LightGlue)

\- \[COLMAP / pycolmap](https://github.com/colmap/colmap)

