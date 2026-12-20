# === Cell 2B: Stream Modern Photorealistic AI & Real Portraits (DeepGuard v4) ===
# Run AFTER Cell 2. Streams directly from HuggingFace inside Colab (fast, leak-free).
# Keeps the exact 9 SUBCATEGORY_NAMES for 100% web app compatibility while adding
# source_dataset breakdown (flux_persona, flux_dev, omniedit, omniedit_real, ffhq_real).

import csv, hashlib, os, random, shutil, subprocess, sys
from collections import Counter, defaultdict
import cv2
import numpy as np
from tqdm.auto import tqdm

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets>=2.20"])
from datasets import load_dataset
from forensics.face_utils import detect_and_crop_dual, preload_face_detector

preload_face_detector()

WORK_DIR = "/content/deepguard_work"
IMG_ROOT = os.path.join(WORK_DIR, "datasets", "advanced_detection", "images")
MANIFEST_DIR = os.path.join(WORK_DIR, "datasets", "advanced_detection", "manifests")
BACKUP_DIR = os.path.join(MANIFEST_DIR, "_v3_backup")

# Backup original v3 manifests once so Cell 2B is safely idempotent
if not os.path.isdir(BACKUP_DIR):
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for sp in ("train", "val", "test"):
        shutil.copy2(os.path.join(MANIFEST_DIR, f"{sp}.csv"), os.path.join(BACKUP_DIR, f"{sp}.csv"))
    print("Backed up original v3 manifests to", BACKUP_DIR)

MANIFEST_FIELDS = [
    "sample_id", "split", "label", "subcategory", "source_dataset",
    "group_id", "has_face", "face_area_ratio", "orig_min_dim",
    "face_path", "full_path",
]

def _md5_split(md5_hex: str) -> str:
    b = int(md5_hex[:8], 16) % 100
    if b < 70:
        return "train"
    elif b < 85:
        return "val"
    return "test"

def _save_pil_dual(pil_img, sample_id, split, label, subcat, src_name, group_id):
    try:
        pil = pil_img.convert("RGB")
        w, h = pil.size
        if min(w, h) < 128:
            return None
        bgr = cv2.cvtColor(np.asarray(pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        dual = detect_and_crop_dual(bgr, out_size=224, pad_scale=1.45, conf_thresh=0.5)
        has_face = bool(dual["has_face"])
        base = os.path.join(IMG_ROOT, split, label)
        os.makedirs(base, exist_ok=True)
        full_abs = os.path.join(base, f"{sample_id}_full.jpg")
        if not cv2.imwrite(full_abs, dual["full_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            return None
        if has_face:
            face_abs = os.path.join(base, f"{sample_id}_face.jpg")
            if not cv2.imwrite(face_abs, dual["face_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                return None
        else:
            face_abs = full_abs
        return {
            "sample_id": sample_id,
            "split": split,
            "label": label,
            "subcategory": subcat,
            "source_dataset": src_name,
            "group_id": str(group_id),
            "has_face": int(has_face),
            "face_area_ratio": round(float(dual["face_area_ratio"]), 5),
            "orig_min_dim": int(min(w, h)),
            "face_path": os.path.relpath(face_abs, WORK_DIR).replace("\\", "/"),
            "full_path": os.path.relpath(full_abs, WORK_DIR).replace("\\", "/"),
        }
    except Exception:
        return None

def _img_md5(pil_img) -> str:
    return hashlib.md5(pil_img.convert("RGB").resize((64, 64)).tobytes()).hexdigest()

def stream_single_class(hf_id, img_key, label, subcat, src_name, targets, seen_md5, max_scan=5000):
    print(f"\nStreaming {hf_id} -> {label}/{subcat} ({src_name}) targets={targets}")
    ds = load_dataset(hf_id, split="train", streaming=True)
    counts = {k: 0 for k in targets}
    added = []
    scanned = 0
    for row in ds:
        if all(counts[k] >= targets[k] for k in targets):
            break
        scanned += 1
        if scanned > max_scan:
            break
        pil = row.get(img_key)
        if pil is None:
            continue
        try:
            md5 = _img_md5(pil)
        except Exception:
            continue
        if md5 in seen_md5:
            continue
        sp = _md5_split(md5)
        if counts[sp] >= targets[sp]:
            continue
        sid = f"{src_name}_{sp}_{md5[:12]}"
        rec = _save_pil_dual(pil, sid, sp, label, subcat, src_name, f"{src_name}_{md5[:16]}")
        if rec is not None:
            seen_md5.add(md5)
            counts[sp] += 1
            added.append(rec)
            if sum(counts.values()) % 200 == 0:
                print(f"  [{src_name}] progress={counts} (scanned={scanned})")
    print(f"  DONE {src_name}: {counts} (total={len(added)}, scanned={scanned})")
    return added

def stream_omniedit(seen_md5, edit_targets, real_targets, max_scan=4000):
    print(f"\nStreaming sayakpaul/OmniEdit-mini -> edited={edit_targets}, real={real_targets}")
    ds = load_dataset("sayakpaul/OmniEdit-mini", split="train", streaming=True)
    c_edit = {k: 0 for k in edit_targets}
    c_real = {k: 0 for k in real_targets}
    added = []
    scanned = 0
    for row in ds:
        if all(c_edit[k] >= edit_targets[k] for k in edit_targets) and all(c_real[k] >= real_targets[k] for k in real_targets):
            break
        scanned += 1
        if scanned > max_scan:
            break
        oid = str(row.get("omni_edit_id", scanned))
        sp_key = hashlib.md5(oid.encode("utf-8")).hexdigest()
        sp = _md5_split(sp_key)
        gid = f"omni_{oid}"

        if c_edit[sp] < edit_targets[sp] and row.get("edited_img") is not None:
            md5 = _img_md5(row["edited_img"])
            if md5 not in seen_md5:
                rec = _save_pil_dual(row["edited_img"], f"omniedit_{sp}_{md5[:12]}", sp, "AI_EDITED", "ai_edited", "omniedit", gid)
                if rec is not None:
                    seen_md5.add(md5)
                    c_edit[sp] += 1
                    added.append(rec)

        if c_real[sp] < real_targets[sp] and row.get("src_img") is not None:
            md5 = _img_md5(row["src_img"])
            if md5 not in seen_md5:
                rec = _save_pil_dual(row["src_img"], f"omnireal_{sp}_{md5[:12]}", sp, "REAL", "real_photo", "omniedit_real", gid)
                if rec is not None:
                    seen_md5.add(md5)
                    c_real[sp] += 1
                    added.append(rec)
    print(f"  DONE omniedit: edit={c_edit}, real={c_real} (scanned={scanned})")
    return added

seen_md5 = set()
new_records = []
# 1. Modern photorealistic Flux portraits (AI_GENERATED)
new_records.extend(stream_single_class(
    "retowyss/Persona-Fluxed-10k-2608", "image",
    "AI_EDITED", "ai_generated", "flux_persona",
    {"train": 1050, "val": 225, "test": 225}, seen_md5, max_scan=5000
))
# 2. Flux.1-Dev photorealistic scenes & portraits (AI_GENERATED)
new_records.extend(stream_single_class(
    "LukasT9/Flux-1-Dev-Images-1k", "image",
    "AI_EDITED", "ai_generated", "flux_dev",
    {"train": 600, "val": 130, "test": 130}, seen_md5, max_scan=2000
))
# 3. OmniEdit-mini modern 1024px edits + paired real sources
new_records.extend(stream_omniedit(
    seen_md5,
    edit_targets={"train": 500, "val": 100, "test": 100},
    real_targets={"train": 350, "val": 75, "test": 75},
    max_scan=4000,
))
# 4. Authentic real human portraits (FFHQ-256) balanced against Flux portraits
new_records.extend(stream_single_class(
    "bitmind/ffhq-256", "image",
    "REAL", "real_photo", "ffhq_real",
    {"train": 1050, "val": 225, "test": 225}, seen_md5, max_scan=6000
))

# Merge with original v3 backup manifests & verify zero group leakage
rng_m = random.Random(42)
merged_all = []
for sp in ("train", "val", "test"):
    with open(os.path.join(BACKUP_DIR, f"{sp}.csv"), "r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    extra_rows = [r for r in new_records if r["split"] == sp]
    comb = base_rows + extra_rows
    rng_m.shuffle(comb)
    with open(os.path.join(MANIFEST_DIR, f"{sp}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(comb)
    merged_all.extend(comb)
    c = Counter(r["label"] for r in comb)
    print(f"MERGED {sp:5s}: TOTAL={len(comb):5d} | REAL={c['REAL']:4d}, DEEPFAKE={c['DEEPFAKE']:4d}, AI_EDITED={c['AI_EDITED']:4d}")

# Leakage assertion
g_by_sp = defaultdict(set)
for r in merged_all:
    g_by_sp[r["split"]].add(r["group_id"])
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    ov = len(g_by_sp[a] & g_by_sp[b])
    assert ov == 0, f"Leakage {a} vs {b}: {ov}"
print("PASS: Zero group_id leakage across train/val/test!")
print("New source counts:", dict(Counter(r["source_dataset"] for r in new_records)))
