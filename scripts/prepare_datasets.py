"""Leak-free 3-class dataset preparation for DeepGuard AI v3.

Sources:
  1. FaceForensics++ C23 (video_split_v3 leak-free group split):
       - original -> REAL / real_ffpp
       - Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures -> DEEPFAKE / <method>
  2. osunlp/MagicBrush (official train / dev / test splits, grouped by img_id):
       - target_img -> AI_EDITED / ai_edited
       - source_img (turn_index == 1 ONLY) -> REAL / real_photo
  3. Hemg/AI-Generated-vs-Real-Images-Datasets (MD5 hash-grouped 70/15/15 split):
       - label 0 (AiArtData) -> AI_EDITED / ai_generated
       - label 1 (RealArt) -> REAL / real_photo

Disk usage is kept small by streaming HuggingFace parquet shards one at a time
and deleting each shard immediately after extracting 224x224 JPEGs.
"""

import csv
import gc
import hashlib
import io
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from forensics.face_utils import detect_and_crop_dual, preload_face_detector

SEED = 42
rng = random.Random(SEED)

# Paths
DATASETS_PARENT = r"D:\abdullah project\datasets"
FFPP_MANIFEST = os.path.join(DATASETS_PARENT, "datasets", "video_split_v3", "video_manifest.csv")
OUT_ROOT = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection")
IMG_ROOT = os.path.join(OUT_ROOT, "images")
MANIFEST_DIR = os.path.join(OUT_ROOT, "manifests")
TMP_PARQUET_DIR = os.path.join(OUT_ROOT, "_tmp_parquet")

FFPP_FAKE_CATS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]

# Target counts
FFPP_TARGETS = {
    "train": {"original_videos": 500, "original_frames": 3, "fake_videos_per_cat": 500, "fake_frames": 1},
    "val": {"original_videos": 150, "original_frames": 3, "fake_videos_per_cat": 150, "fake_frames": 1},
    "test": {"original_videos": 150, "original_frames": 3, "fake_videos_per_cat": 150, "fake_frames": 1},
}

MAGICBRUSH_TARGETS = {
    "train": {"ai_edited": 1250, "real_photo": 600},
    "val": {"ai_edited": 350, "real_photo": 200},
    "test": {"ai_edited": 350, "real_photo": 250},
}

HEMG_TARGETS = {
    "train": {"ai_generated": 1250, "real_photo": 600},
    "val": {"ai_generated": 350, "real_photo": 150},
    "test": {"ai_generated": 350, "real_photo": 150},
}

MANIFEST_FIELDS = [
    "sample_id",
    "split",
    "label",
    "subcategory",
    "source_dataset",
    "group_id",
    "has_face",
    "face_area_ratio",
    "orig_min_dim",
    "face_path",
    "full_path",
]


def _save_jpeg(bgr: np.ndarray, path: str, quality: int = 92) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return bool(cv2.imwrite(path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]))


def _rel_path(abs_path: str) -> str:
    return os.path.relpath(abs_path, PROJECT_ROOT).replace("\\", "/")


def _decode_hf_image_cell(cell) -> Optional[Tuple[np.ndarray, bytes]]:
    """Decode a HuggingFace parquet image struct (bytes/path) -> (BGR ndarray, raw_bytes)."""
    raw = None
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if raw is None and cell.get("path") and os.path.isfile(cell["path"]):
            with open(cell["path"], "rb") as f:
                raw = f.read()
    elif isinstance(cell, (bytes, bytearray)):
        raw = bytes(cell)
    if not raw:
        return None
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = pil.size
        if min(w, h) < 128:
            return None
        arr = np.asarray(pil, dtype=np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return bgr, raw
    except Exception:
        return None


def _process_and_save_sample(
    bgr: np.ndarray,
    sample_id: str,
    split: str,
    label: str,
    subcategory: str,
    source_dataset: str,
    group_id: str,
    always_save_face: bool = False,
) -> Optional[Dict]:
    orig_h, orig_w = bgr.shape[:2]
    orig_min_dim = int(min(orig_w, orig_h))
    dual = detect_and_crop_dual(bgr, out_size=224, pad_scale=1.45, conf_thresh=0.5)
    has_face = bool(dual["has_face"])

    base_dir = os.path.join(IMG_ROOT, split, label)
    full_abs = os.path.join(base_dir, f"{sample_id}_full.jpg")
    if not _save_jpeg(dual["full_img"], full_abs, quality=92):
        return None

    if has_face or always_save_face:
        face_abs = os.path.join(base_dir, f"{sample_id}_face.jpg")
        if not _save_jpeg(dual["face_img"], face_abs, quality=92):
            return None
    else:
        face_abs = full_abs

    return {
        "sample_id": sample_id,
        "split": split,
        "label": label,
        "subcategory": subcategory,
        "source_dataset": source_dataset,
        "group_id": str(group_id),
        "has_face": int(has_face),
        "face_area_ratio": round(float(dual["face_area_ratio"]), 5),
        "orig_min_dim": orig_min_dim,
        "face_path": _rel_path(face_abs),
        "full_path": _rel_path(full_abs),
    }


def _extract_ffpp_video(args) -> List[Dict]:
    row, n_frames = args
    split = "val" if row["split"] == "validation" else row["split"]
    cat = row["category"]
    label = "REAL" if row["label"].upper() == "REAL" else "DEEPFAKE"
    subcat = "real_ffpp" if label == "REAL" else cat
    group_id = row["group_id"]

    # Manifest paths start with datasets/FaceForensics++_C23/...
    rel_vp = row["video_path"].replace("/", os.sep)
    video_abs = os.path.join(DATASETS_PARENT, rel_vp)
    if not os.path.isfile(video_abs):
        return []

    cap = cv2.VideoCapture(video_abs)
    if not cap.isOpened():
        return []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        return []

    # Sequential grab+retrieve avoids expensive H.264 seeks
    if n_frames == 1:
        # Deterministic early-to-mid index derived from video name (<= frame 45 for speed)
        vid_hash = int(hashlib.md5(video_abs.encode("utf-8")).hexdigest()[:6], 16)
        target = min(max(0, frame_count - 1), 10 + (vid_hash % 36))
        targets = [target]
    else:
        step = max(12, min(30, frame_count // (n_frames + 1)))
        targets = sorted(set(min(max(0, frame_count - 1), 10 + i * step) for i in range(n_frames)))

    vid_stem = os.path.splitext(os.path.basename(video_abs))[0]
    out_rows = []
    target_set = set(targets)
    max_t = max(targets)
    for fidx in range(max_t + 1):
        if not cap.grab():
            break
        if fidx in target_set:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            sid = f"ffpp_{subcat}_{vid_stem}_f{fidx}"
            rec = _process_and_save_sample(
                frame,
                sample_id=sid,
                split=split,
                label=label,
                subcategory=subcat,
                source_dataset="ffpp_c23",
                group_id=f"ffpp_{group_id}",
                always_save_face=False,
            )
            if rec is not None:
                out_rows.append(rec)
    cap.release()
    return out_rows


def prepare_ffpp() -> List[Dict]:
    print("\n=== [1/3] Preparing FaceForensics++ C23 (video_split_v3) ===")
    with open(FFPP_MANIFEST, "r", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    by_split_cat: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in all_rows:
        sp = "val" if r["split"] == "validation" else r["split"]
        by_split_cat[(sp, r["category"])].append(r)

    tasks = []
    for sp in ("train", "val", "test"):
        cfg = FFPP_TARGETS[sp]
        orig_rows = list(by_split_cat[(sp, "original")])
        rng.shuffle(orig_rows)
        for r in orig_rows[: cfg["original_videos"]]:
            tasks.append((r, cfg["original_frames"]))

        for cat in FFPP_FAKE_CATS:
            frows = list(by_split_cat[(sp, cat)])
            rng.shuffle(frows)
            for r in frows[: cfg["fake_videos_per_cat"]]:
                tasks.append((r, cfg["fake_frames"]))

    print(f"Extracting from {len(tasks)} video entries using ThreadPool (8 workers)...")
    cv2.setNumThreads(1)
    records: List[Dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_extract_ffpp_video, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="FF++"):
            try:
                records.extend(fut.result())
            except Exception as exc:
                print(f"  [FF++ warn] {exc}")

    print(f"FF++ extracted samples: {len(records)}")
    return records


def _get_hf_parquet_files(dataset_id: str) -> List[Dict]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json().get("parquet_files", [])


def _download_file(url: str, dst: str, retries: int = 3) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return dst
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  Download retry {attempt}/{retries} for {os.path.basename(dst)}: {exc}")
            time.sleep(2 * attempt)
    return dst


def prepare_magicbrush(seen_md5_by_split: Dict[str, Set[str]]) -> List[Dict]:
    print("\n=== [2/3] Preparing osunlp/MagicBrush (AI-edited + turn-1 real) ===")
    pfiles = _get_hf_parquet_files("osunlp/MagicBrush")
    by_split: Dict[str, List[Dict]] = defaultdict(list)
    for pf in pfiles:
        sp = pf["split"]
        if sp == "dev":
            sp = "val"
        if sp in ("train", "val", "test"):
            by_split[sp].append(pf)

    records: List[Dict] = []
    seen_real_img_ids: Set[str] = set()
    seen_edit_keys: Set[Tuple[str, int]] = set()
    seen_global_md5: Set[str] = set()

    for sp in ("train", "val", "test"):
        target_edit = MAGICBRUSH_TARGETS[sp]["ai_edited"]
        target_real = MAGICBRUSH_TARGETS[sp]["real_photo"]
        got_edit = 0
        got_real = 0
        shards = sorted(by_split[sp], key=lambda d: d["filename"])
        print(f"  MagicBrush {sp}: {len(shards)} shards available (targets: edit={target_edit}, real={target_real})")

        for shard in shards:
            if got_edit >= target_edit and got_real >= target_real:
                break
            local_pq = os.path.join(TMP_PARQUET_DIR, f"mb_{sp}_{shard['filename']}")
            size_mb = shard.get("size", 0) / 1e6
            print(f"    Downloading {sp}/{shard['filename']} ({size_mb:.1f} MB)...")
            _download_file(shard["url"], local_pq)
            try:
                table = pq.read_table(local_pq, columns=["img_id", "turn_index", "source_img", "target_img"])
                n_rows = table.num_rows
                col_img_id = table["img_id"].to_pylist()
                col_turn = table["turn_index"].to_pylist()
                col_src = table["source_img"].to_pylist()
                col_tgt = table["target_img"].to_pylist()
                del table

                indices = list(range(n_rows))
                rng.shuffle(indices)

                for i in indices:
                    if got_edit >= target_edit and got_real >= target_real:
                        break
                    img_id = str(col_img_id[i])
                    turn_idx = int(col_turn[i]) if col_turn[i] is not None else 0

                    # 1. Source image ONLY when turn_index == 1 (un-edited original photo)
                    if turn_idx == 1 and got_real < target_real and img_id not in seen_real_img_ids:
                        decoded = _decode_hf_image_cell(col_src[i])
                        if decoded is not None:
                            bgr, raw = decoded
                            md5 = hashlib.md5(raw).hexdigest()
                            if md5 not in seen_global_md5:
                                sid = f"mb_real_{sp}_{img_id}"
                                rec = _process_and_save_sample(
                                    bgr,
                                    sample_id=sid,
                                    split=sp,
                                    label="REAL",
                                    subcategory="real_photo",
                                    source_dataset="magicbrush",
                                    group_id=f"mb_{img_id}",
                                    always_save_face=False,
                                )
                                if rec is not None:
                                    seen_real_img_ids.add(img_id)
                                    seen_global_md5.add(md5)
                                    seen_md5_by_split[sp].add(md5)
                                    records.append(rec)
                                    got_real += 1

                    # 2. Target image -> AI_EDITED / ai_edited
                    edit_key = (img_id, turn_idx)
                    if got_edit < target_edit and edit_key not in seen_edit_keys:
                        decoded = _decode_hf_image_cell(col_tgt[i])
                        if decoded is not None:
                            bgr, raw = decoded
                            md5 = hashlib.md5(raw).hexdigest()
                            if md5 not in seen_global_md5:
                                sid = f"mb_edit_{sp}_{img_id}_t{turn_idx}"
                                rec = _process_and_save_sample(
                                    bgr,
                                    sample_id=sid,
                                    split=sp,
                                    label="AI_EDITED",
                                    subcategory="ai_edited",
                                    source_dataset="magicbrush",
                                    group_id=f"mb_{img_id}",
                                    always_save_face=False,
                                )
                                if rec is not None:
                                    seen_edit_keys.add(edit_key)
                                    seen_global_md5.add(md5)
                                    seen_md5_by_split[sp].add(md5)
                                    records.append(rec)
                                    got_edit += 1

                del col_img_id, col_turn, col_src, col_tgt
                gc.collect()
                print(f"    -> progress {sp}: ai_edited={got_edit}/{target_edit}, real_photo={got_real}/{target_real}")
            finally:
                if os.path.exists(local_pq):
                    os.remove(local_pq)

    print(f"MagicBrush extracted samples: {len(records)}")
    return records


def _md5_to_split(md5_hex: str) -> str:
    bucket = int(md5_hex[:8], 16) % 100
    if bucket < 70:
        return "train"
    elif bucket < 85:
        return "val"
    return "test"


def prepare_hemg(seen_md5_by_split: Dict[str, Set[str]]) -> List[Dict]:
    print("\n=== [3/3] Preparing Hemg/AI-Generated-vs-Real-Images-Datasets ===")
    pfiles = _get_hf_parquet_files("Hemg/AI-Generated-vs-Real-Images-Datasets")
    shards = sorted([pf for pf in pfiles if pf["split"] == "train"], key=lambda d: d["filename"])
    # Interleave first and last shards in case dataset is sorted by label (0=AiArtData, 1=RealArt)
    order = []
    lo, hi = 0, len(shards) - 1
    while lo <= hi:
        order.append(shards[lo])
        if lo != hi:
            order.append(shards[hi])
        lo += 1
        hi -= 1

    print(f"  Found {len(order)} shards; iterating interleaved order: {[s['filename'] for s in order]}")

    counts = {
        sp: {"ai_generated": 0, "real_photo": 0}
        for sp in ("train", "val", "test")
    }
    seen_md5: Set[str] = set()
    for sset in seen_md5_by_split.values():
        seen_md5.update(sset)

    def _done() -> bool:
        for sp in ("train", "val", "test"):
            if counts[sp]["ai_generated"] < HEMG_TARGETS[sp]["ai_generated"]:
                return False
            if counts[sp]["real_photo"] < HEMG_TARGETS[sp]["real_photo"]:
                return False
        return True

    records: List[Dict] = []
    for shard in order:
        if _done():
            break
        local_pq = os.path.join(TMP_PARQUET_DIR, f"hemg_{shard['filename']}")
        size_mb = shard.get("size", 0) / 1e6
        print(f"    Downloading {shard['filename']} ({size_mb:.1f} MB)...")
        _download_file(shard["url"], local_pq)
        try:
            table = pq.read_table(local_pq, columns=["image", "label"])
            col_img = table["image"].to_pylist()
            col_lbl = table["label"].to_pylist()
            del table

            label_dist = Counter(col_lbl)
            print(f"    Shard label distribution (0=AiArt, 1=RealArt): {dict(label_dist)}")

            indices = list(range(len(col_lbl)))
            rng.shuffle(indices)

            for i in indices:
                if _done():
                    break
                lbl_int = int(col_lbl[i])
                if lbl_int == 0:
                    subcat = "ai_generated"
                    label = "AI_EDITED"
                elif lbl_int == 1:
                    subcat = "real_photo"
                    label = "REAL"
                else:
                    continue

                decoded = _decode_hf_image_cell(col_img[i])
                if decoded is None:
                    continue
                bgr, raw = decoded
                md5 = hashlib.md5(raw).hexdigest()
                if md5 in seen_md5:
                    continue

                sp = _md5_to_split(md5)
                if counts[sp][subcat] >= HEMG_TARGETS[sp][subcat]:
                    continue

                sid = f"hemg_{'gen' if lbl_int == 0 else 'real'}_{sp}_{md5[:12]}"
                rec = _process_and_save_sample(
                    bgr,
                    sample_id=sid,
                    split=sp,
                    label=label,
                    subcategory=subcat,
                    source_dataset="hemg_aiart",
                    group_id=f"hemg_{md5[:16]}",
                    always_save_face=False,
                )
                if rec is not None:
                    seen_md5.add(md5)
                    seen_md5_by_split[sp].add(md5)
                    counts[sp][subcat] += 1
                    records.append(rec)

            del col_img, col_lbl
            gc.collect()
            print(f"    -> progress: {counts}")
        finally:
            if os.path.exists(local_pq):
                os.remove(local_pq)

    print(f"Hemg extracted samples: {len(records)}")
    return records


def verify_no_leakage(records: List[Dict], seen_md5_by_split: Dict[str, Set[str]]) -> None:
    print("\n=== Leakage Verification ===")
    groups_by_split: Dict[str, Set[str]] = defaultdict(set)
    for r in records:
        groups_by_split[r["split"]].add(r["group_id"])

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        g_overlap = groups_by_split[a] & groups_by_split[b]
        m_overlap = seen_md5_by_split[a] & seen_md5_by_split[b]
        print(f"  {a} vs {b}: group_id_overlap={len(g_overlap)}, md5_overlap={len(m_overlap)}")
        if g_overlap:
            raise AssertionError(f"Group leakage detected between {a} and {b}: {list(g_overlap)[:5]}")
        if m_overlap:
            raise AssertionError(f"MD5 leakage detected between {a} and {b}: {list(m_overlap)[:5]}")
    print("  PASS: Zero group_id or MD5 leakage across train/val/test!")


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / (1024.0 * 1024.0)


def main():
    t0 = time.time()
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(TMP_PARQUET_DIR, exist_ok=True)

    # Warm up OpenCV DNN face detector on main thread before ThreadPool
    preload_face_detector()

    seen_md5_by_split: Dict[str, Set[str]] = {sp: set() for sp in ("train", "val", "test")}

    ffpp_records = prepare_ffpp()
    mb_records = prepare_magicbrush(seen_md5_by_split)
    hemg_records = prepare_hemg(seen_md5_by_split)

    # Clean up temp parquet folder
    if os.path.isdir(TMP_PARQUET_DIR):
        shutil.rmtree(TMP_PARQUET_DIR, ignore_errors=True)

    all_records = ffpp_records + mb_records + hemg_records
    verify_no_leakage(all_records, seen_md5_by_split)

    # Save manifests per split
    for sp in ("train", "val", "test"):
        sp_rows = [r for r in all_records if r["split"] == sp]
        rng.shuffle(sp_rows)
        mpath = os.path.join(MANIFEST_DIR, f"{sp}.csv")
        with open(mpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(sp_rows)
        print(f"Saved {mpath} ({len(sp_rows)} rows)")

    # Print summary tables
    print("\n=== Split x Label Counts ===")
    for sp in ("train", "val", "test"):
        c = Counter(r["label"] for r in all_records if r["split"] == sp)
        print(f"  {sp:5s}: REAL={c['REAL']:4d}, DEEPFAKE={c['DEEPFAKE']:4d}, AI_EDITED={c['AI_EDITED']:4d}, TOTAL={sum(c.values()):4d}")

    print("\n=== Split x Subcategory Counts ===")
    subcats = sorted({r["subcategory"] for r in all_records})
    for sc in subcats:
        tr = sum(1 for r in all_records if r["split"] == "train" and r["subcategory"] == sc)
        va = sum(1 for r in all_records if r["split"] == "val" and r["subcategory"] == sc)
        te = sum(1 for r in all_records if r["split"] == "test" and r["subcategory"] == sc)
        fc = sum(r["has_face"] for r in all_records if r["subcategory"] == sc)
        tot = tr + va + te
        print(f"  {sc:16s}: train={tr:4d}  val={va:3d}  test={te:3d}  (faces: {fc}/{tot})")

    print(f"\nTotal dataset disk usage: {dir_size_mb(OUT_ROOT):.1f} MB")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
