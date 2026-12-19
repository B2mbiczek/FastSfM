from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from utils import (
    DESC_TYPES,
    find_images,
    flatten_config,
    link_or_copy,
    load_yaml_config,
    write_sqlite_descriptors,
)

EXTRACTOR_CHOICES = ["loma-b", "loma-b128", "loma-b64", "aliked-n16rot", "aliked-n16"]


def _warm_os_cache(path_str: str) -> str:
    with open(path_str, "rb") as f:
        while f.read(1024 * 1024):
            pass
    return path_str


def _load_uint8_hwc(path_str: str):
    import cv2
    import torch

    data = np.fromfile(path_str, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot decode image: {path_str}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb)


def _prepare_single_image(task):
    import cv2
    import pycolmap
    from PIL import Image, ImageOps

    (
        src_str,
        input_str,
        dst_str,
        max_image_size,
        camera_model,
        camera_grouping,
        exif_fallback,
        keep_subfolders,
        copy_mode,
    ) = task

    src_path = Path(src_str)
    input_dir = Path(input_str)
    rel = src_path.relative_to(input_dir)
    subfolder = rel.parent.as_posix()

    if copy_mode == "inplace":
        rel_name = rel.as_posix()
        dst_path = src_path
    elif keep_subfolders:
        rel_name = rel.as_posix()
        dst_path = Path(dst_str) / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        rel_name = "__".join(rel.parts)
        dst_path = Path(dst_str) / rel_name

    opts = pycolmap.ImageReaderOptions(camera_model=camera_model)
    cam_orig = pycolmap.infer_camera_from_image(src_str, opts)
    orig_w, orig_h = cam_orig.width, cam_orig.height
    has_prior = bool(cam_orig.has_prior_focal_length)
    params = list(cam_orig.params)

    cam_make_model = ""
    with Image.open(src_path) as im:
        orient = 1
        try:
            exif = im.getexif()
            if exif:
                orient = int(exif.get(274, 1) or 1)
                make = str(exif.get(271, "")).strip()
                model_tag = str(exif.get(272, "")).strip()
                cam_make_model = f"{make}_{model_tag}".strip("_")
                if exif_fallback and not has_prior:
                    exif_ifd = exif.get_ifd(0x8769)
                    f35 = exif_ifd.get(41989) or exif.get(41989)
                    if f35 is not None:
                        f35_val = float(f35)
                        if f35_val > 0:
                            focal_px = max(orig_w, orig_h) * (f35_val / 36.0)
                            if camera_model == "PINHOLE":
                                params[0] = focal_px
                                params[1] = focal_px
                            else:
                                params[0] = focal_px
                            has_prior = True
        except Exception:
            pass

        w_raw, h_raw = im.size
        needs_resize = max_image_size > 0 and max(w_raw, h_raw) > max_image_size
        needs_rotate = orient != 1

        if copy_mode == "inplace":
            new_w, new_h = (h_raw, w_raw) if orient in (5, 6, 7, 8) else (w_raw, h_raw)
            if (new_w > new_h) != (orig_w > orig_h):
                if camera_model == "PINHOLE":
                    params[0], params[1] = params[1], params[0]
                    params[2], params[3] = params[3], params[2]
                else:
                    params[1], params[2] = params[2], params[1]
                orig_w, orig_h = new_w, new_h
        elif not needs_resize and not needs_rotate and src_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            new_w, new_h = w_raw, h_raw
            link_or_copy(src_path, dst_path, mode=copy_mode)
        else:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            w_t, h_t = im.size

            if (w_t > h_t) != (orig_w > orig_h):
                if camera_model == "PINHOLE":
                    params[0], params[1] = params[1], params[0]
                    params[2], params[3] = params[3], params[2]
                else:
                    params[1], params[2] = params[2], params[1]
                orig_w, orig_h = w_t, h_t

            if needs_resize:
                scale = max_image_size / max(w_t, h_t)
                new_w = max(1, int(round(w_t * scale)))
                new_h = max(1, int(round(h_t * scale)))
                arr = cv2.resize(np.asarray(im), (new_w, new_h), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                if ok:
                    buf.tofile(str(dst_path))
                else:
                    im.resize((new_w, new_h), Image.Resampling.BILINEAR).save(dst_path, quality=95)
            else:
                new_w, new_h = w_t, h_t
                im.save(dst_path, quality=95)

    scale_x = new_w / orig_w
    scale_y = new_h / orig_h
    if camera_model == "PINHOLE":
        params[0] *= scale_x
        params[1] *= scale_y
        params[2] *= scale_x
        params[3] *= scale_y
        focal_px_new = params[0]
    elif camera_model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        params[0] *= scale_x
        params[1] *= scale_x
        params[2] *= scale_y
        focal_px_new = params[0]
    else:
        focal_px_new = params[0] * scale_x

    if camera_grouping == "shared":
        cam_key = ("shared", new_w, new_h)
    elif camera_grouping == "per_image":
        cam_key = ("img", rel_name)
    elif camera_grouping == "per_subfolder_exif":
        cam_key = ("exif", subfolder, cam_make_model, new_w, new_h, round(focal_px_new, -1), has_prior)
    else:
        cam_key = ("sub", subfolder, new_w, new_h)

    return {
        "name": rel_name,
        "subfolder": subfolder,
        "path": str(dst_path),
        "width": new_w,
        "height": new_h,
        "model_name": camera_model,
        "params": params,
        "has_prior": has_prior,
        "exif_rotated": needs_rotate,
        "cam_key": cam_key,
    }


def _extract_loma(
    meta_list: list[dict],
    extractor_name: str,
    max_keypoints: int,
    save_descriptors: bool,
) -> tuple[list[np.ndarray], dict[int, np.ndarray], int]:
    import loma
    import torch
    from loma.loma import to_pixel_coords
    from tqdm import tqdm

    cfg_map = {
        "loma-b": ("LoMaB", DESC_TYPES["loma-b"]),
        "loma-b128": ("LoMaB128", DESC_TYPES["loma-b128"]),
        "loma-b64": ("LoMaB64", DESC_TYPES["undefined"]),
    }
    cls_name, desc_type_id = cfg_map[extractor_name]
    cfg_cls = getattr(loma, cls_name, None)
    if cfg_cls is None:
        raise RuntimeError(f"Extractor '{extractor_name}' ({cls_name}) not available in installed lomatch package.")

    model = loma.LoMa(cfg_cls()).eval()
    kpts_list: list[np.ndarray] = [None] * len(meta_list)  # type: ignore
    desc_by_id: dict[int, np.ndarray] = {}

    workers = min(8, os.cpu_count() or 4)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=workers) as pool:
        q_pf = deque()
        next_submit = 0
        while next_submit < len(meta_list) and len(q_pf) < 16:
            q_pf.append((next_submit, pool.submit(_warm_os_cache, meta_list[next_submit]["path"])))
            next_submit += 1

        pbar = tqdm(total=len(meta_list), desc=f"Extract ({extractor_name})", ascii=True)
        while q_pf:
            idx, fut = q_pf.popleft()
            path_str = fut.result()
            if next_submit < len(meta_list):
                q_pf.append((next_submit, pool.submit(_warm_os_cache, meta_list[next_submit]["path"])))
                next_submit += 1

            k_n, d_n, h, w = model.detect_and_describe(path_str, num_keypoints=max_keypoints)
            px = to_pixel_coords(k_n[0], h, w).float()
            px[:, 0] = px[:, 0].clamp(0.5, float(w) - 1.5)
            px[:, 1] = px[:, 1].clamp(0.5, float(h) - 1.5)
            kpts_list[idx] = px.cpu().numpy().astype(np.float32)

            if save_descriptors:
                desc_by_id[idx + 1] = d_n[0].float().cpu().numpy().astype(np.float32)

            pbar.update(1)
        pbar.close()

    del model
    torch.cuda.empty_cache()
    return kpts_list, desc_by_id, desc_type_id


def _extract_aliked(
    meta_list: list[dict],
    extractor_name: str,
    max_keypoints: int,
    save_descriptors: bool,
) -> tuple[list[np.ndarray], dict[int, np.ndarray], int]:
    import torch
    from lightglue import ALIKED
    from tqdm import tqdm

    model_name = "aliked-n16rot" if extractor_name == "aliked-n16rot" else "aliked-n16"
    desc_type_id = DESC_TYPES["aliked-n16rot"] if extractor_name == "aliked-n16rot" else DESC_TYPES["undefined"]

    extractor = ALIKED(
        model_name=model_name,
        max_num_keypoints=max_keypoints,
        detection_threshold=0.01,
    ).eval().cuda()

    kpts_list: list[np.ndarray] = [None] * len(meta_list)  # type: ignore
    desc_by_id: dict[int, np.ndarray] = {}

    workers = min(12, os.cpu_count() or 8)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=workers) as pool:
        q_pf = deque()
        it = enumerate(meta_list)
        for _ in range(min(32, len(meta_list))):
            idx, m = next(it)
            q_pf.append((idx, pool.submit(_load_uint8_hwc, m["path"])))

        pbar = tqdm(total=len(meta_list), desc=f"Extract ({extractor_name})", ascii=True)
        while q_pf:
            idx, fut = q_pf.popleft()
            hwc = fut.result()
            try:
                n_idx, n_m = next(it)
                q_pf.append((n_idx, pool.submit(_load_uint8_hwc, n_m["path"])))
            except StopIteration:
                pass

            img_t = hwc.cuda(non_blocking=True).permute(2, 0, 1).contiguous().float().div_(255.0)
            out = extractor.extract(img_t, resize=None)
            kp = out["keypoints"].squeeze(0).float().cpu().numpy().astype(np.float32) + 0.5
            kpts_list[idx] = kp

            if save_descriptors:
                desc_by_id[idx + 1] = out["descriptors"].squeeze(0).float().cpu().numpy().astype(np.float32)

            pbar.update(1)
        pbar.close()

    del extractor
    torch.cuda.empty_cache()
    return kpts_list, desc_by_id, desc_type_id


def _write_database(
    db_path: Path,
    meta_list: list[dict],
    kpts_list: list[np.ndarray],
    desc_by_id: dict[int, np.ndarray],
    desc_type_id: int,
    save_descriptors: bool,
) -> int:
    import pycolmap

    if db_path.exists():
        db_path.unlink()

    def _populate(db):
        cam_map = {}
        next_cam_id = 1
        for idx, meta in enumerate(meta_list):
            img_id = idx + 1
            ckey = meta["cam_key"]
            if ckey not in cam_map:
                cam_id = next_cam_id
                next_cam_id += 1
                cam = pycolmap.Camera(
                    model=meta["model_name"],
                    width=meta["width"],
                    height=meta["height"],
                    params=meta["params"],
                )
                cam.camera_id = cam_id
                cam.has_prior_focal_length = meta["has_prior"]
                db.write_camera(cam, use_camera_id=True)

                rig = pycolmap.Rig(rig_id=cam_id)
                rig.add_ref_sensor(cam.sensor_id)
                db.write_rig(rig, use_rig_id=True)
                cam_map[ckey] = cam_id

            cam_id = cam_map[ckey]
            image = pycolmap.Image(
                image_id=img_id,
                camera_id=cam_id,
                frame_id=img_id,
                name=meta["name"],
            )
            frame = pycolmap.Frame(frame_id=img_id, rig_id=cam_id)
            frame.add_data_id(image.data_id)
            db.write_frame(frame, use_frame_id=True)
            db.write_image(image, use_image_id=True)

            xy = kpts_list[idx]
            kp6 = np.zeros((xy.shape[0], 6), dtype=np.float32)
            kp6[:, :2] = xy
            kp6[:, 2] = 1.0
            kp6[:, 5] = 1.0
            db.write_keypoints(img_id, kp6)
        return len(cam_map)

    with pycolmap.Database.open(str(db_path)) as db:
        if hasattr(pycolmap, "DatabaseTransaction"):
            with pycolmap.DatabaseTransaction(db):
                n_cams = _populate(db)
        else:
            n_cams = _populate(db)

    if save_descriptors and desc_by_id:
        write_sqlite_descriptors(db_path, desc_type_id, desc_by_id)

    return n_cams


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("-c", "--config", type=str, default=None, help="Path to YAML preset config")
    known, _ = pre.parse_known_args(argv)
    cfg_defaults = flatten_config(load_yaml_config(known.config), "extract")

    parser = argparse.ArgumentParser(
        prog="extract.py",
        description="FastSfM feature extraction -> COLMAP 4.x compatible database.db",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-c", "--config", type=str, default=None, help="YAML preset config file")
    parser.add_argument("-i", "--input", required=True, type=Path, help="Input image directory")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output project directory (creates images/ and database.db)")
    parser.add_argument("-d", "--database", type=Path, default=None, help="Custom database.db path (defaults to <output>/database.db)")
    parser.add_argument("-e", "--extractor", choices=EXTRACTOR_CHOICES, default="loma-b", help="Feature extractor model")
    parser.add_argument("-s", "--max-image-size", type=int, default=0, help="Max long image edge in px (0 = keep original resolution)")
    parser.add_argument("-k", "--max-keypoints", type=int, default=3072, help="Max keypoints per image")
    parser.add_argument("--camera-model", choices=["SIMPLE_RADIAL", "PINHOLE", "SIMPLE_PINHOLE"], default="SIMPLE_RADIAL")
    parser.add_argument(
        "--camera-grouping",
        choices=["per_subfolder", "per_subfolder_exif", "shared", "per_image"],
        default="per_subfolder",
    )
    parser.add_argument("--copy-mode", choices=["link", "copy", "inplace"], default="link", help="How to populate <output>/images")
    parser.add_argument("--max-depth", type=int, default=1, help="Subfolder scan depth (0=flat, 1=one level, -1=unlimited)")
    parser.add_argument("--no-keep-subfolders", action="store_true", help="Flatten subfolder names into <sub__img>")
    parser.add_argument("--no-exif-fallback", action="store_true", help="Disable FocalLengthIn35mmFilm EXIF fallback")
    parser.add_argument("--no-save-desc", action="store_true", help="Skip writing descriptors to database.db (smaller DB, disables matching later)")

    if cfg_defaults:
        valid_keys = {a.dest for a in parser._actions}
        filtered = {k.replace("-", "_"): v for k, v in cfg_defaults.items() if k.replace("-", "_") in valid_keys}
        parser.set_defaults(**filtered)

    return parser.parse_args(argv)


def main():
    import torch

    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required.")
    torch.set_float32_matmul_precision("high")

    t_total = time.perf_counter()
    out_images = args.output / "images"
    db_path = args.database if args.database else args.output / "database.db"
    args.output.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if args.copy_mode != "inplace":
        out_images.mkdir(parents=True, exist_ok=True)
    elif args.max_image_size > 0:
        print("NOTE: --max-image-size is ignored when --copy-mode is inplace.")

    src_images = find_images(args.input, max_depth=args.max_depth)
    if not src_images:
        raise SystemExit(f"No images found in: {args.input}")

    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    print(f"Found {len(src_images)} images | max_image_size={args.max_image_size} | copy_mode={args.copy_mode}")

    # 1. Pre-processing
    t0 = time.perf_counter()
    workers = os.cpu_count() or 8
    tasks = [
        (
            str(p),
            str(args.input),
            str(out_images),
            args.max_image_size,
            args.camera_model,
            args.camera_grouping,
            not args.no_exif_fallback,
            not args.no_keep_subfolders,
            args.copy_mode,
        )
        for p in src_images
    ]
    from tqdm import tqdm
    with ProcessPoolExecutor(max_workers=workers) as pool:
        meta_list = list(tqdm(pool.map(_prepare_single_image, tasks, chunksize=8), total=len(tasks), desc="Pre-process", ascii=True))
    t_prep = time.perf_counter() - t0
    n_priors = sum(1 for m in meta_list if m["has_prior"])
    if args.copy_mode == "inplace":
        n_rot = sum(1 for m in meta_list if m["exif_rotated"])
        if n_rot > 0:
            print(
                f"WARNING: {n_rot} image(s) have EXIF orientation != 1. "
                "With --copy-mode inplace, images are not auto-rotated on disk; use link/copy if orientation issues occur."
            )
    print(f"[1/3] Pre-process: {t_prep:.1f}s | EXIF focal prior: {n_priors}/{len(meta_list)}")

    # 2. Extraction
    t0 = time.perf_counter()
    save_desc = not args.no_save_desc
    if args.extractor.startswith("loma-"):
        kpts_list, desc_by_id, desc_type_id = _extract_loma(meta_list, args.extractor, args.max_keypoints, save_desc)
    else:
        kpts_list, desc_by_id, desc_type_id = _extract_aliked(meta_list, args.extractor, args.max_keypoints, save_desc)
    t_ext = time.perf_counter() - t0
    print(f"[2/3] Feature extraction ({args.extractor}, k={args.max_keypoints}): {t_ext:.1f}s")

    # 3. Database write
    t0 = time.perf_counter()
    n_cams = _write_database(db_path, meta_list, kpts_list, desc_by_id, desc_type_id, save_desc)
    t_db = time.perf_counter() - t0
    db_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"[3/3] Wrote database.db: {t_db:.1f}s | {n_cams} camera(s) | size={db_mb:.1f} MB | desc_saved={save_desc}")

    t_all = time.perf_counter() - t_total
    print(f"\nDone in {t_all:.1f}s ({t_all/60:.2f} min).")
    print(f"Database: {db_path}")
    print(f"Images:   {args.input if args.copy_mode == 'inplace' else out_images}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()