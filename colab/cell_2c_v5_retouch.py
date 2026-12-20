# === Cell 2C: Add Facial Makeup-Edit & Photoshopped-Face Datasets (DeepGuard v5) ===
import csv, hashlib, os, random, shutil, sys
from collections import Counter, defaultdict
import cv2, numpy as np
from datasets import load_dataset
from forensics.face_utils import detect_and_crop_dual, preload_face_detector

preload_face_detector()
WORK_DIR = "/content/deepguard_work"
IMG_ROOT = os.path.join(WORK_DIR, "datasets", "advanced_detection", "images")
MANIFEST_DIR = os.path.join(WORK_DIR, "datasets", "advanced_detection", "manifests")
BACKUP_V4 = os.path.join(MANIFEST_DIR, "_v4_backup")

# Backup v4 manifests once so Cell 2C is idempotent
if not os.path.isdir(BACKUP_V4):
    os.makedirs(BACKUP_V4, exist_ok=True)
    for sp in ("train", "val", "test"):
        shutil.copy2(os.path.join(MANIFEST_DIR, f"{sp}.csv"), os.path.join(BACKUP_V4, f"{sp}.csv"))
    print("Backed up v4 manifests to", BACKUP_V4)

FIELDS = [
    "sample_id", "split", "label", "subcategory", "source_dataset",
    "group_id", "has_face", "face_area_ratio", "orig_min_dim",
    "face_path", "full_path",
]

def _md5_split(h: str) -> str:
    b = int(h[:8], 16) % 100
    return "train" if b < 70 else ("val" if b < 85 else "test")

def _save_pil_dual(pil_img, sid, sp, label, subcat, src_name, gid):
    try:
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        if min(w, h) < 128:
            return None
        bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        dual = detect_and_crop_dual(bgr, out_size=224, pad_scale=1.45, conf_thresh=0.5)
        has_face = bool(dual["has_face"])
        outd = os.path.join(IMG_ROOT, sp, label)
        os.makedirs(outd, exist_ok=True)
        full_abs = os.path.join(outd, f"{sid}_full.jpg")
        if not cv2.imwrite(full_abs, dual["full_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            return None
        face_abs = os.path.join(outd, f"{sid}_face.jpg") if has_face else full_abs
        if has_face and not cv2.imwrite(face_abs, dual["face_img"], [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            return None
        return {
            "sample_id": sid, "split": sp, "label": label, "subcategory": subcat,
            "source_dataset": src_name, "group_id": str(gid),
            "has_face": int(has_face), "face_area_ratio": round(float(dual["face_area_ratio"]), 5),
            "orig_min_dim": int(min(w, h)),
            "face_path": os.path.relpath(face_abs, WORK_DIR).replace("\\", "/"),
            "full_path": os.path.relpath(full_abs, WORK_DIR).replace("\\", "/"),
        }
    except Exception:
        return None

new_rows = []

# 1. youkoutyou/FFHQ-Makeup-Blended (512x512 paired bare vs makeup-blended portraits)
print("Streaming youkoutyou/FFHQ-Makeup-Blended...")
t_bare = {"train": 500, "val": 110, "test": 110}
t_mkup = {"train": 700, "val": 150, "test": 150}
c_bare, c_mkup = {k: 0 for k in t_bare}, {k: 0 for k in t_mkup}
ds_mk = load_dataset("youkoutyou/FFHQ-Makeup-Blended", split="train", streaming=True)
scanned = 0
for row in ds_mk:
    if all(c_bare[k] >= t_bare[k] for k in t_bare) and all(c_mkup[k] >= t_mkup[k] for k in t_mkup):
        break
    scanned += 1
    if scanned > 3000:
        break
    rid = str(row.get("id", scanned))
    sp = _md5_split(hashlib.md5(f"ffhqmk_{rid}".encode()).hexdigest())
    gid = f"ffhqmk_{rid}"
    if c_bare[sp] < t_bare[sp] and row.get("bare") is not None:
        rec = _save_pil_dual(row["bare"], f"mkbare_{sp}_{rid}", sp, "REAL", "real_photo", "ffhq_makeup_real", gid)
        if rec:
            c_bare[sp] += 1
            new_rows.append(rec)
    for mcol in ("makeup_01", "makeup_02"):
        if c_mkup[sp] < t_mkup[sp] and row.get(mcol) is not None:
            rec = _save_pil_dual(row[mcol], f"mkedit_{sp}_{rid}_{mcol}", sp, "AI_EDITED", "ai_edited", "ffhq_makeup_edit", gid)
            if rec:
                c_mkup[sp] += 1
                new_rows.append(rec)
print(f"  DONE FFHQ-Makeup-Blended: bare={c_bare}, makeup={c_mkup}, scanned={scanned}")

# 2. LeeWlving/Photoshopped-faces (822x911: 0=modified, 1=original, skip 2=reference)
print("Streaming LeeWlving/Photoshopped-faces...")
t_ps_e = {"train": 700, "val": 150, "test": 150}
t_ps_r = {"train": 400, "val": 85, "test": 85}
c_ps_e, c_ps_r = {k: 0 for k in t_ps_e}, {k: 0 for k in t_ps_r}
seen_ps = set()
ds_ps = load_dataset("LeeWlving/Photoshopped-faces", split="train", streaming=True)
scanned = 0
for row in ds_ps:
    if all(c_ps_e[k] >= t_ps_e[k] for k in t_ps_e) and all(c_ps_r[k] >= t_ps_r[k] for k in t_ps_r):
        break
    scanned += 1
    if scanned > 3000:
        break
    lbl_i = int(row.get("label", -1))
    if lbl_i not in (0, 1):
        continue
    pil = row.get("image")
    if pil is None:
        continue
    h = hashlib.md5(pil.convert("RGB").resize((64, 64)).tobytes()).hexdigest()
    if h in seen_ps:
        continue
    sp = _md5_split(h)
    if lbl_i == 0 and c_ps_e[sp] < t_ps_e[sp]:
        rec = _save_pil_dual(pil, f"psedit_{sp}_{h[:12]}", sp, "AI_EDITED", "ai_edited", "photoshop_edit", f"ps_{h[:16]}")
        if rec:
            seen_ps.add(h)
            c_ps_e[sp] += 1
            new_rows.append(rec)
    elif lbl_i == 1 and c_ps_r[sp] < t_ps_r[sp]:
        rec = _save_pil_dual(pil, f"psreal_{sp}_{h[:12]}", sp, "REAL", "real_photo", "photoshop_real", f"ps_{h[:16]}")
        if rec:
            seen_ps.add(h)
            c_ps_r[sp] += 1
            new_rows.append(rec)
print(f"  DONE Photoshopped-faces: edit={c_ps_e}, real={c_ps_r}, scanned={scanned}")

# 3. Merge with v4 backup & assert zero leakage
rng_m = random.Random(42)
merged = []
for sp in ("train", "val", "test"):
    with open(os.path.join(BACKUP_V4, f"{sp}.csv"), "r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    comb = base_rows + [r for r in new_rows if r["split"] == sp]
    rng_m.shuffle(comb)
    with open(os.path.join(MANIFEST_DIR, f"{sp}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(comb)
    merged.extend(comb)
    c = Counter(r["label"] for r in comb)
    print(f"MERGED v5 {sp:5s}: TOTAL={len(comb):5d} | REAL={c['REAL']:4d}, DEEPFAKE={c['DEEPFAKE']:4d}, AI_EDITED={c['AI_EDITED']:4d}")

g = defaultdict(set)
for r in merged:
    g[r["split"]].add(r["group_id"])
assert len(g["train"] & g["val"]) == 0 and len(g["train"] & g["test"]) == 0 and len(g["val"] & g["test"]) == 0
print("PASS: ZERO LEAKAGE (v5)!")
print("Added v5 source counts:", dict(Counter(r["source_dataset"] for r in new_rows)))
