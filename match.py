from __future__ import annotations

import argparse
import os
import tempfile
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from utils import (
    DESC_TYPE_NAMES,
    DESC_TYPES,
    flatten_config,
    load_yaml_config,
    read_sqlite_cameras_and_images,
    read_sqlite_features,
    write_sqlite_matches,
)

MATCHER_CHOICES = ["loma-b", "loma-r", "loma-l", "loma-g", "loma-b128", "loma-b64", "lightglue"]


def _load_megaloc_img(path_str: str):
    import cv2
    import torch

    data = np.fromfile(path_str, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot decode image: {path_str}")
    rgb = cv2.cvtColor(cv2.resize(bgr, (322, 322), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb)


def _generate_pairs(
    images: list[dict],
    images_dir: Path,
    pair_mode: str,
    top_k: int,
    seq_overlap: int,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> list[tuple[int, int]]:
    n = len(images)
    if n < 2:
        return []

    if pair_mode == "exhaustive":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]

    pair_set: set[tuple[int, int]] = set()
    if seq_overlap > 0 or pair_mode == "sequential":
        ov = max(1, seq_overlap) if pair_mode == "sequential" else seq_overlap
        by_folder: dict[str, list[int]] = defaultdict(list)
        for idx, im in enumerate(images):
            sub = Path(im["name"]).parent.as_posix()
            by_folder[sub].append(idx)
        for idxs in by_folder.values():
            for pos, i in enumerate(idxs):
                for off in range(1, ov + 1):
                    if pos + off < len(idxs):
                        j = idxs[pos + off]
                        pair_set.add((min(i, j), max(i, j)))

    if pair_mode == "sequential":
        return sorted(pair_set)

    # MegaLoc retrieval
    import torch
    from tqdm import tqdm

    img_paths = [str(images_dir / im["name"]) for im in images]
    missing = [p for p in img_paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} image(s), e.g. {missing[0]}. "
            "Pass --images pointing to the image folder used during extraction."
        )

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    with torch.inference_mode():
        model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().cuda()
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

        descs = []
        workers = min(16, os.cpu_count() or 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in tqdm(range(0, n, batch_size), desc="MegaLoc", ascii=True):
                chunk = img_paths[start : start + batch_size]
                imgs = list(pool.map(_load_megaloc_img, chunk))
                x = torch.stack(imgs, dim=0).cuda(non_blocking=True)
                x = x.permute(0, 3, 1, 2).float().div_(255.0)
                x = (x - mean) / std
                with torch.autocast("cuda", dtype=amp_dtype):
                    d = model(x)
                descs.append(d.float())

        all_descs = torch.cat(descs, dim=0)
        k = min(top_k, n - 1)
        idx_parts = []
        for r0 in range(0, n, 2048):
            r1 = min(r0 + 2048, n)
            sim_c = all_descs[r0:r1] @ all_descs.T
            rows = torch.arange(r1 - r0, device=sim_c.device)
            cols = torch.arange(r0, r1, device=sim_c.device)
            sim_c[rows, cols] = -1.0
            _, top_idx = torch.topk(sim_c, k=k, dim=1)
            idx_parts.append(top_idx.cpu().numpy())
        idx_cpu = np.concatenate(idx_parts, axis=0)

        for i in range(n):
            for j in idx_cpu[i]:
                jj = int(j)
                pair_set.add((min(i, jj), max(i, jj)))

        del model, all_descs
        torch.cuda.empty_cache()

    return sorted(pair_set)


def _validate_compatibility(matcher: str, desc_dim: int, seen_types: set[int]):
    known = {t for t in seen_types if t != DESC_TYPES["undefined"]}
    names = [DESC_TYPE_NAMES.get(t, str(t)) for t in sorted(seen_types)]
    if matcher in ("loma-b", "loma-r", "loma-l", "loma-g"):
        if DESC_TYPES["sift"] in known or DESC_TYPES["aliked-n16rot"] in known or DESC_TYPES["aliked-n32"] in known:
            raise SystemExit(f"Incompatible descriptors in DB ({names}) for matcher '{matcher}'. Expected LOMA_B (256-dim).")
        if desc_dim != 256:
            raise SystemExit(f"Matcher '{matcher}' requires 256-dim descriptors, got {desc_dim}-dim.")
    elif matcher == "loma-b128":
        if desc_dim != 128:
            raise SystemExit(f"Matcher 'loma-b128' requires 128-dim descriptors, got {desc_dim}-dim.")
    elif matcher == "loma-b64":
        if desc_dim != 64:
            raise SystemExit(f"Matcher 'loma-b64' requires 64-dim descriptors, got {desc_dim}-dim.")
    elif matcher == "lightglue":
        if desc_dim != 128:
            raise SystemExit(f"Matcher 'lightglue' (ALIKED) requires 128-dim descriptors, got {desc_dim}-dim.")


def _pack_loma_batch_cpu(matches_dict, chunk_ref, keep_b_list, counts_list, packed_np):
    if packed_np.shape[0] == 0:
        return
    if packed_np.shape[0] > 1 and not np.all(packed_np[:-1, 0] <= packed_np[1:, 0]):
        order = np.argsort(packed_np[:, 0], kind="stable")
        packed_np = packed_np[order]
    offset = 0
    for idx_in_chunk, cnt in zip(keep_b_list, counts_list):
        arr = np.ascontiguousarray(packed_np[offset : offset + cnt, 1:3], dtype=np.uint32)
        offset += cnt
        matches_dict[chunk_ref[idx_in_chunk]] = arr


def _match_loma(
    images: list[dict],
    kpts_list: list[np.ndarray],
    desc_list: list[np.ndarray],
    desc_dim: int,
    pairs: list[tuple[int, int]],
    matcher_name: str,
    batch_size: int,
    filter_threshold: float,
    min_matches: int,
    use_compile: bool,
    use_bf16: bool,
) -> dict[tuple[int, int], np.ndarray]:
    import loma
    import torch
    from loma.loma import filter_matches
    from tqdm import tqdm

    warnings.filterwarnings("ignore", message="Online softmax is disabled.*")

    cfg_map = {
        "loma-b": "LoMaB",
        "loma-r": "LoMaR",
        "loma-l": "LoMaL",
        "loma-g": "LoMaG",
        "loma-b128": "LoMaB128",
        "loma-b64": "LoMaB64",
    }
    cfg_cls = getattr(loma, cfg_map[matcher_name], None)
    if cfg_cls is None:
        raise RuntimeError(f"Matcher '{matcher_name}' not available in installed lomatch package.")

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    store_dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = loma.LoMa(cfg_cls()).eval()
    if hasattr(model, "_detector"):
        del model._detector
    if hasattr(model, "_descriptor"):
        del model._descriptor

    n_imgs = len(images)
    lengths = [k.shape[0] for k in kpts_list]
    common_n = max(set(lengths), key=lengths.count)
    if common_n == 0:
        return {}

    est_bytes = n_imgs * (common_n * desc_dim * 2 + common_n * 2 * 4)
    free_vram, _ = torch.cuda.mem_get_info()
    store_dev = "cuda" if est_bytes < int(free_vram * 0.45) else "cpu"
    print(
        f"LoMa ({matcher_name}): dtype={str(amp_dtype).split('.')[-1]} | "
        f"feature cache={store_dev.upper()} (~{est_bytes/1024**3:.2f} GB, free VRAM={free_vram/1024**3:.1f} GB)"
    )

    all_kpts = torch.empty((n_imgs, common_n, 2), dtype=torch.float32, device=store_dev, pin_memory=(store_dev == "cpu"))
    all_desc = torch.empty((n_imgs, common_n, desc_dim), dtype=store_dtype, device=store_dev, pin_memory=(store_dev == "cpu"))
    is_full = np.zeros(n_imgs, dtype=bool)
    short_feats = {}

    for idx, im in enumerate(images):
        kp_px = kpts_list[idx]
        if kp_px.shape[0] == 0:
            short_feats[idx] = (
                torch.empty((0, 2), dtype=torch.float32, device=store_dev),
                torch.empty((0, desc_dim), dtype=store_dtype, device=store_dev),
            )
            continue
        w, h = float(im["width"]), float(im["height"])
        kp_norm = np.empty_like(kp_px, dtype=np.float32)
        kp_norm[:, 0] = (kp_px[:, 0] / w) * 2.0 - 1.0
        kp_norm[:, 1] = (kp_px[:, 1] / h) * 2.0 - 1.0
        ds = torch.from_numpy(desc_list[idx]).to(store_dtype)
        kp_t = torch.from_numpy(kp_norm)
        if kp_t.shape[0] == common_n:
            all_kpts[idx].copy_(kp_t)
            all_desc[idx].copy_(ds)
            is_full[idx] = True
        else:
            short_feats[idx] = (kp_t.to(store_dev), ds.to(store_dev))

    full_pairs: list[tuple[int, int]] = []
    short_buckets: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for i, j in pairs:
        if is_full[i] and is_full[j]:
            full_pairs.append((i, j))
        else:
            n0 = common_n if is_full[i] else short_feats[i][0].shape[0]
            n1 = common_n if is_full[j] else short_feats[j][0].shape[0]
            if n0 >= min_matches and n1 >= min_matches:
                short_buckets[(n0, n1)].append((i, j))
    full_pairs.sort()

    if matcher_name == "loma-g":
        bs_full = max(1, min(batch_size, 16))
    elif matcher_name == "loma-l":
        bs_full = max(1, min(batch_size, 24))
    else:
        bs_full = max(1, batch_size)

    compiled_model = None
    if use_compile and len(full_pairs) >= bs_full * 4:
        try:
            import triton  # noqa: F401
            compiled_model = torch.compile(model, mode="default")
            print(f"torch.compile (Triton): ENABLED (bs={bs_full})")
        except Exception as exc:
            print(f"torch.compile unavailable ({exc}) -> using eager mode")

    total_pairs = len(full_pairs) + sum(len(v) for v in short_buckets.values())
    matches_by_pair: dict[tuple[int, int], np.ndarray] = {}
    pack_pool = ThreadPoolExecutor(max_workers=1)
    pending_pack = None

    with torch.inference_mode():
        def _handle_scores(chunk_ref, scores_tensor):
            nonlocal pending_pack
            m0, _, _, _ = filter_matches(scores_tensor.float(), filter_threshold)
            counts = (m0 > -1).sum(dim=1)
            keep_b = torch.where(counts >= min_matches)[0]
            if keep_b.numel() == 0:
                return
            m0_sub = m0[keep_b]
            b_rel, i0_all = torch.where(m0_sub > -1)
            i1_all = m0_sub[b_rel, i0_all]
            packed_np = torch.stack([b_rel, i0_all, i1_all], dim=-1).cpu().numpy()
            keep_list = keep_b.cpu().tolist()
            cnt_list = counts[keep_b].cpu().tolist()
            pair_keys = [(images[i]["image_id"], images[j]["image_id"]) for i, j in chunk_ref]
            if pending_pack is not None:
                pending_pack.result()
            pending_pack = pack_pool.submit(_pack_loma_batch_cpu, matches_by_pair, pair_keys, keep_list, cnt_list, packed_np)

        mode_lbl = "compiled" if compiled_model is not None else "eager"
        pbar = tqdm(total=total_pairs, desc=f"Match {matcher_name} ({mode_lbl}, bs={bs_full})", ascii=True)

        for start in range(0, len(full_pairs), bs_full):
            chunk = full_pairs[start : start + bs_full]
            i0 = torch.tensor([i for i, _ in chunk], dtype=torch.long, device=store_dev)
            i1 = torch.tensor([j for _, j in chunk], dtype=torch.long, device=store_dev)
            k0 = all_kpts[i0].cuda(non_blocking=True)
            k1 = all_kpts[i1].cuda(non_blocking=True)
            d0 = all_desc[i0].cuda(non_blocking=True)
            d1 = all_desc[i1].cuda(non_blocking=True)

            if len(chunk) == bs_full and compiled_model is not None:
                try:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        scores = compiled_model(k0, k1, d0, d1)["scores"]
                except Exception as exc:
                    print(f"\ntorch.compile error ({exc}) -> falling back to eager")
                    compiled_model = None
                    with torch.autocast("cuda", dtype=amp_dtype):
                        scores = model(k0, k1, d0, d1)["scores"]
            else:
                with torch.autocast("cuda", dtype=amp_dtype):
                    scores = model(k0, k1, d0, d1)["scores"]

            _handle_scores(chunk, scores)
            pbar.update(len(chunk))

        for (n0, n1), b_pairs in sorted(short_buckets.items(), key=lambda x: len(x[1]), reverse=True):
            b_pairs.sort()
            bs_s = bs_full if max(n0, n1) <= 3072 else max(1, bs_full // 2)
            for start in range(0, len(b_pairs), bs_s):
                chunk = b_pairs[start : start + bs_s]
                k0 = torch.stack([all_kpts[i] if is_full[i] else short_feats[i][0] for i, _ in chunk], dim=0).cuda(non_blocking=True)
                k1 = torch.stack([all_kpts[j] if is_full[j] else short_feats[j][0] for _, j in chunk], dim=0).cuda(non_blocking=True)
                d0 = torch.stack([all_desc[i] if is_full[i] else short_feats[i][1] for i, _ in chunk], dim=0).cuda(non_blocking=True)
                d1 = torch.stack([all_desc[j] if is_full[j] else short_feats[j][1] for _, j in chunk], dim=0).cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=amp_dtype):
                    scores = model(k0, k1, d0, d1)["scores"]
                _handle_scores(chunk, scores)
                pbar.update(len(chunk))

        if pending_pack is not None:
            pending_pack.result()
        pack_pool.shutdown(wait=True)
        pbar.close()

    del model, compiled_model, all_kpts, all_desc, short_feats
    torch.cuda.empty_cache()
    return matches_by_pair


def _match_lightglue(
    images: list[dict],
    kpts_list: list[np.ndarray],
    desc_list: list[np.ndarray],
    pairs: list[tuple[int, int]],
    batch_size: int,
    min_matches: int,
) -> dict[tuple[int, int], np.ndarray]:
    import torch
    from lightglue import LightGlue
    from tqdm import tqdm

    matcher = LightGlue(
        features="aliked",
        depth_confidence=-1,
        width_confidence=-1,
        mp=True,
        flash=True,
    ).eval().cuda()

    n_imgs = len(images)
    lengths = [k.shape[0] for k in kpts_list]
    common_n = max(set(lengths), key=lengths.count)
    if common_n == 0:
        return {}

    est_bytes = n_imgs * (common_n * 128 * 2 + common_n * 2 * 2)
    free_vram, _ = torch.cuda.mem_get_info()
    store_dev = "cuda" if est_bytes < int(free_vram * 0.45) else "cpu"

    all_kpts = torch.empty((n_imgs, common_n, 2), dtype=torch.float16, device=store_dev, pin_memory=(store_dev == "cpu"))
    all_desc = torch.empty((n_imgs, common_n, 128), dtype=torch.float16, device=store_dev, pin_memory=(store_dev == "cpu"))
    all_sizes = torch.empty((n_imgs, 2), dtype=torch.float16, device=store_dev, pin_memory=(store_dev == "cpu"))
    is_full = np.zeros(n_imgs, dtype=bool)
    short_feats = {}

    for idx, im in enumerate(images):
        if kpts_list[idx].shape[0] == 0:
            short_feats[idx] = (
                torch.empty((0, 2), dtype=torch.float16, device=store_dev),
                torch.empty((0, 128), dtype=torch.float16, device=store_dev),
                torch.tensor([im["width"], im["height"]], dtype=torch.float16, device=store_dev),
            )
            continue
        kp_t = torch.from_numpy(kpts_list[idx] - 0.5).half()
        ds_t = torch.from_numpy(desc_list[idx]).half()
        sz_t = torch.tensor([im["width"], im["height"]], dtype=torch.float16)
        if kp_t.shape[0] == common_n:
            all_kpts[idx].copy_(kp_t)
            all_desc[idx].copy_(ds_t)
            all_sizes[idx].copy_(sz_t)
            is_full[idx] = True
        else:
            short_feats[idx] = (kp_t.to(store_dev), ds_t.to(store_dev), sz_t.to(store_dev))

    full_pairs: list[tuple[int, int]] = []
    short_buckets: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for i, j in pairs:
        if is_full[i] and is_full[j]:
            full_pairs.append((i, j))
        else:
            m = common_n if is_full[i] else short_feats[i][0].shape[0]
            n = common_n if is_full[j] else short_feats[j][0].shape[0]
            if m >= min_matches and n >= min_matches:
                short_buckets[(m, n)].append((i, j))
    full_pairs.sort()

    bs_full = max(1, batch_size if common_n <= 2048 else max(1, batch_size // 2))
    total_pairs = len(full_pairs) + sum(len(v) for v in short_buckets.values())
    matches_by_pair: dict[tuple[int, int], np.ndarray] = {}

    with torch.inference_mode():
        pbar = tqdm(total=total_pairs, desc=f"Match lightglue (bs={bs_full})", ascii=True)
        for start in range(0, len(full_pairs), bs_full):
            chunk = full_pairs[start : start + bs_full]
            i0 = torch.tensor([i for i, _ in chunk], dtype=torch.long, device=store_dev)
            i1 = torch.tensor([j for _, j in chunk], dtype=torch.long, device=store_dev)
            pred = matcher({
                "image0": {
                    "keypoints": all_kpts[i0].cuda(non_blocking=True),
                    "descriptors": all_desc[i0].cuda(non_blocking=True),
                    "image_size": all_sizes[i0].cuda(non_blocking=True),
                },
                "image1": {
                    "keypoints": all_kpts[i1].cuda(non_blocking=True),
                    "descriptors": all_desc[i1].cuda(non_blocking=True),
                    "image_size": all_sizes[i1].cuda(non_blocking=True),
                },
            })
            for idx, m_idx in enumerate(pred["matches"]):
                if m_idx.shape[0] >= min_matches:
                    i, j = chunk[idx]
                    matches_by_pair[(images[i]["image_id"], images[j]["image_id"])] = (
                        m_idx.detach().cpu().numpy().astype(np.uint32)
                    )
            pbar.update(len(chunk))

        for (m, n), b_pairs in sorted(short_buckets.items(), key=lambda x: len(x[1]), reverse=True):
            b_pairs.sort()
            bs_s = max(1, batch_size if max(m, n) <= 2048 else max(1, batch_size // 2))
            for start in range(0, len(b_pairs), bs_s):
                chunk = b_pairs[start : start + bs_s]
                pred = matcher({
                    "image0": {
                        "keypoints": torch.stack([all_kpts[i] if is_full[i] else short_feats[i][0] for i, _ in chunk], dim=0).cuda(non_blocking=True),
                        "descriptors": torch.stack([all_desc[i] if is_full[i] else short_feats[i][1] for i, _ in chunk], dim=0).cuda(non_blocking=True),
                        "image_size": torch.stack([all_sizes[i] if is_full[i] else short_feats[i][2] for i, _ in chunk], dim=0).cuda(non_blocking=True),
                    },
                    "image1": {
                        "keypoints": torch.stack([all_kpts[j] if is_full[j] else short_feats[j][0] for _, j in chunk], dim=0).cuda(non_blocking=True),
                        "descriptors": torch.stack([all_desc[j] if is_full[j] else short_feats[j][1] for _, j in chunk], dim=0).cuda(non_blocking=True),
                        "image_size": torch.stack([all_sizes[j] if is_full[j] else short_feats[j][2] for _, j in chunk], dim=0).cuda(non_blocking=True),
                    },
                })
                for idx, m_idx in enumerate(pred["matches"]):
                    if m_idx.shape[0] >= min_matches:
                        i, j = chunk[idx]
                        matches_by_pair[(images[i]["image_id"], images[j]["image_id"])] = (
                            m_idx.detach().cpu().numpy().astype(np.uint32)
                        )
                pbar.update(len(chunk))
        pbar.close()

    del matcher, all_kpts, all_desc, all_sizes, short_feats
    torch.cuda.empty_cache()
    return matches_by_pair


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("-c", "--config", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    cfg_defaults = flatten_config(load_yaml_config(known.config), "match")

    parser = argparse.ArgumentParser(
        prog="match.py",
        description="FastSfM batched GPU matching directly on a COLMAP 4.x database.db",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-c", "--config", type=str, default=None, help="YAML preset config file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Project directory containing database.db and images/")
    parser.add_argument("-d", "--database", type=Path, default=None, help="Path to database.db (overrides <output>/database.db)")
    parser.add_argument("-i", "--images", type=Path, default=None, help="Path to images directory (overrides <output>/images)")
    parser.add_argument("-m", "--matcher", choices=MATCHER_CHOICES, default="loma-b", help="Matcher model")
    parser.add_argument("--pair-mode", choices=["megaloc", "sequential", "exhaustive"], default="megaloc", help="Pair generation strategy")
    parser.add_argument("--top-k", type=int, default=35, help="Top-K retrieved neighbors per image (MegaLoc)")
    parser.add_argument("--seq-overlap", type=int, default=2, help="Adjacent sequential neighbors per subfolder")
    parser.add_argument("-b", "--batch-size", type=int, default=32, help="GPU matching batch size")
    parser.add_argument("--filter-threshold", type=float, default=0.10, help="LoMa dual-softmax confidence threshold")
    parser.add_argument("--min-matches", type=int, default=15, help="Minimum raw matches kept per pair")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile (Triton)")
    parser.add_argument("--verify", action="store_true", help="Run pycolmap.verify_matches (geometric verification) after matching")
    parser.add_argument("--keep-existing", action="store_true", help="Do not clear existing matches before writing")

    if cfg_defaults:
        valid_keys = {a.dest for a in parser._actions}
        filtered = {k.replace("-", "_"): v for k, v in cfg_defaults.items() if k.replace("-", "_") in valid_keys}
        parser.set_defaults(**filtered)

    args = parser.parse_args(argv)
    if args.output is None and args.database is None:
        parser.error("Provide either -o/--output or -d/--database.")
    return args


def main():
    import torch

    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required.")
    torch.set_float32_matmul_precision("high")
    use_bf16 = torch.cuda.is_bf16_supported()

    db_path = args.database if args.database else args.output / "database.db"
    if not db_path.is_file():
        raise SystemExit(f"Database not found: {db_path}")
    images_dir = args.images if args.images else (args.output / "images" if args.output else db_path.parent / "images")

    t_total = time.perf_counter()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | bf16: {use_bf16}")

    # 1. Read database via pure sqlite3 (compatible with COLMAP 4.2.x and 4.3.x)
    t0 = time.perf_counter()
    _, images = read_sqlite_cameras_and_images(db_path)
    if len(images) < 2:
        raise SystemExit(f"Need at least 2 images in database to match (found {len(images)}).")
    image_ids = [im["image_id"] for im in images]
    kpts_list, desc_list, seen_types = read_sqlite_features(db_path, image_ids)
    desc_dim = next((d.shape[1] for d in desc_list if d.ndim == 2 and d.shape[0] > 0), 0)
    _validate_compatibility(args.matcher, desc_dim, seen_types)
    t_read = time.perf_counter() - t0
    print(f"[1/4] Loaded DB: {len(images)} images | {desc_dim}-dim desc | types={sorted(seen_types)} ({t_read:.1f}s)")

    # 2. Pair generation
    t0 = time.perf_counter()
    pairs = _generate_pairs(
        images, images_dir, args.pair_mode, args.top_k, args.seq_overlap, batch_size=64, use_bf16=use_bf16
    )
    t_ret = time.perf_counter() - t0
    print(f"[2/4] Pair generation ({args.pair_mode}): {len(pairs)} unique pairs ({t_ret:.1f}s)")

    # 3. Batched GPU matching
    t0 = time.perf_counter()
    if args.matcher == "lightglue":
        matches_by_pair = _match_lightglue(images, kpts_list, desc_list, pairs, args.batch_size, args.min_matches)
    else:
        matches_by_pair = _match_loma(
            images,
            kpts_list,
            desc_list,
            desc_dim,
            pairs,
            args.matcher,
            args.batch_size,
            args.filter_threshold,
            args.min_matches,
            use_compile=not args.no_compile,
            use_bf16=use_bf16,
        )
    t_mat = time.perf_counter() - t0
    print(f"[3/4] Matching ({args.matcher}): {len(matches_by_pair)}/{len(pairs)} pairs kept ({t_mat:.1f}s)")

    # 4. Write matches back to same DB
    t0 = time.perf_counter()
    write_sqlite_matches(db_path, matches_by_pair, clear_existing=not args.keep_existing)
    t_write = time.perf_counter() - t0
    print(f"[4/4] Wrote matches to database.db ({t_write:.1f}s)")

    # Optional geometric verification via pycolmap
    if args.verify:
        import pycolmap

        t0 = time.perf_counter()
        id_to_name = {im["image_id"]: im["name"] for im in images}
        tmp_pairs = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tmp_pairs = Path(tf.name)
                for id1, id2 in matches_by_pair:
                    tf.write(f"{id_to_name[id1]} {id_to_name[id2]}\n")
            print("Running pycolmap.verify_matches...")
            pycolmap.verify_matches(str(db_path), str(tmp_pairs))
            print(f"Geometric verification finished in {time.perf_counter() - t0:.1f}s")
        except Exception as exc:
            print(f"WARNING: pycolmap.verify_matches failed ({exc}).")
            print(f'Run COLMAP directly instead: colmap geometric_verifier --database_path "{db_path}"')
        finally:
            if tmp_pairs is not None and tmp_pairs.exists():
                tmp_pairs.unlink(missing_ok=True)

    t_all = time.perf_counter() - t_total
    print(f"\nDone in {t_all:.1f}s ({t_all/60:.2f} min).")


if __name__ == "__main__":
    main()