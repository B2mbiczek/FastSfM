from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_NUM_IMAGES = 2147483647  # COLMAP pair_id multiplier (2^31 - 1)

# Official COLMAP FeatureExtractorType enum values
DESC_TYPES = {
    "undefined": -1,
    "sift": 0,
    "aliked-n16rot": 1,
    "aliked-n32": 2,
    "loma-b": 3,
    "loma-b128": 4,
}
DESC_TYPE_NAMES = {v: k for k, v in DESC_TYPES.items()}


def image_ids_to_pair_id(image_id1: int, image_id2: int) -> int:
    if image_id1 > image_id2:
        image_id1, image_id2 = image_id2, image_id1
    return MAX_NUM_IMAGES * image_id1 + image_id2


def load_yaml_config(config_path: str | Path | None) -> dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return data


def flatten_config(cfg: dict[str, Any], section: str) -> dict[str, Any]:
    """Merge top-level keys with a specific section ('extract' or 'match')."""
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if k in ("extract", "match"):
            continue
        out[k] = v
    sec = cfg.get(section)
    if isinstance(sec, dict):
        out.update(sec)
    return out


def find_images(input_dir: Path, max_depth: int = 1) -> list[Path]:
    """Find images in input_dir.

    max_depth=0: only files directly in input_dir
    max_depth=1: direct files + 1 level of subfolders (safe default)
    max_depth=-1: unlimited recursive search
    """
    if not input_dir.is_dir():
        return []
    if max_depth < 0:
        return [
            p for p in sorted(input_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]

    files: list[Path] = []

    def _walk(folder: Path, depth: int):
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                files.append(p)
            elif p.is_dir() and depth < max_depth:
                _walk(p, depth + 1)

    _walk(input_dir, 0)
    return files


def link_or_copy(src_path: Path, dst_path: Path, mode: str = "link"):
    if mode == "inplace":
        return
    if dst_path.exists():
        try:
            if os.path.samefile(src_path, dst_path):
                return
        except OSError:
            pass
        dst_path.unlink()
    if mode == "link":
        try:
            os.link(src_path, dst_path)
            return
        except OSError:
            pass
    shutil.copy2(src_path, dst_path)


def write_sqlite_descriptors(
    db_path: Path,
    desc_type: int,
    descriptors_by_id: dict[int, np.ndarray],
):
    """Write float32 descriptors in COLMAP 4.x SQLite layout (raw uint8 bytes)."""
    conn = sqlite3.connect(str(db_path))
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(descriptors)").fetchall()]
        has_type_col = "type" in cols
        cur = conn.cursor()
        cur.execute("BEGIN")
        for img_id, desc_f32 in descriptors_by_id.items():
            arr_f32 = np.ascontiguousarray(desc_f32, dtype=np.float32)
            rows = int(arr_f32.shape[0])
            raw_u8 = arr_f32.view(np.uint8)
            cols_bytes = int(raw_u8.shape[1])
            blob = raw_u8.tobytes()
            if has_type_col:
                cur.execute(
                    "INSERT OR REPLACE INTO descriptors (image_id, type, rows, cols, data) VALUES (?, ?, ?, ?, ?)",
                    (int(img_id), int(desc_type), rows, cols_bytes, blob),
                )
            else:
                cur.execute(
                    "INSERT OR REPLACE INTO descriptors (image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
                    (int(img_id), rows, cols_bytes, blob),
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def read_sqlite_cameras_and_images(db_path: Path) -> tuple[dict[int, dict], list[dict]]:
    """Version-independent SQLite reader compatible with COLMAP 4.2.x and 4.3.x."""
    conn = sqlite3.connect(str(db_path))
    try:
        cameras: dict[int, dict] = {}
        for cam_id, model, width, height in conn.execute(
            "SELECT camera_id, model, width, height FROM cameras"
        ):
            cameras[int(cam_id)] = {
                "camera_id": int(cam_id),
                "model": int(model),
                "width": int(width),
                "height": int(height),
            }

        images: list[dict] = []
        for img_id, name, cam_id in conn.execute(
            "SELECT image_id, name, camera_id FROM images ORDER BY image_id"
        ):
            cam = cameras[int(cam_id)]
            images.append({
                "image_id": int(img_id),
                "name": str(name),
                "camera_id": int(cam_id),
                "width": cam["width"],
                "height": cam["height"],
            })
        return cameras, images
    finally:
        conn.close()


def read_sqlite_features(
    db_path: Path,
    image_ids: list[int],
) -> tuple[list[np.ndarray], list[np.ndarray], set[int]]:
    """Read keypoints (x, y) and float32 descriptors directly from COLMAP SQLite DB."""
    conn = sqlite3.connect(str(db_path))
    try:
        desc_cols = [r[1] for r in conn.execute("PRAGMA table_info(descriptors)").fetchall()]
        has_type_col = "type" in desc_cols

        kpts_map: dict[int, np.ndarray] = {}
        for img_id, rows, cols, blob in conn.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"
        ):
            if blob is None or rows == 0:
                kpts_map[int(img_id)] = np.zeros((0, 2), dtype=np.float32)
            else:
                arr = np.frombuffer(blob, dtype=np.float32).reshape(int(rows), int(cols))
                kpts_map[int(img_id)] = np.ascontiguousarray(arr[:, :2], dtype=np.float32)

        desc_map: dict[int, np.ndarray] = {}
        seen_types: set[int] = set()
        query = (
            "SELECT image_id, type, rows, cols, data FROM descriptors"
            if has_type_col
            else "SELECT image_id, -1, rows, cols, data FROM descriptors"
        )
        for img_id, d_type, rows, cols, blob in conn.execute(query):
            seen_types.add(int(d_type))
            if blob is None or rows == 0:
                desc_map[int(img_id)] = np.zeros((0, 0), dtype=np.float32)
            else:
                raw = np.frombuffer(blob, dtype=np.uint8).reshape(int(rows), int(cols))
                desc_map[int(img_id)] = np.ascontiguousarray(raw.view(np.float32))

        kpts_list: list[np.ndarray] = []
        desc_list: list[np.ndarray] = []
        for img_id in image_ids:
            if img_id not in kpts_map:
                raise RuntimeError(f"Missing keypoints in DB for image_id={img_id}")
            if img_id not in desc_map:
                raise RuntimeError(
                    f"Missing descriptors in DB for image_id={img_id}. "
                    "Re-run extract.py without --no-save-desc or run COLMAP feature_extractor."
                )
            kpts_list.append(kpts_map[img_id])
            desc_list.append(desc_map[img_id])

        return kpts_list, desc_list, seen_types
    finally:
        conn.close()


def write_sqlite_matches(
    db_path: Path,
    matches_by_pair: dict[tuple[int, int], np.ndarray],
    clear_existing: bool = True,
):
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("BEGIN")
        if clear_existing:
            cur.execute("DELETE FROM matches")
            cur.execute("DELETE FROM two_view_geometries")
        for (id1, id2), m_arr in matches_by_pair.items():
            if id1 > id2:
                id1, id2 = id2, id1
                m_arr = m_arr[:, [1, 0]]
            pair_id = image_ids_to_pair_id(id1, id2)
            arr_u32 = np.ascontiguousarray(m_arr, dtype=np.uint32)
            cur.execute(
                "INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
                (pair_id, int(arr_u32.shape[0]), 2, arr_u32.tobytes()),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()