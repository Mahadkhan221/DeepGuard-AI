"""Generates the 1-click Google Colab GPU training notebook for DeepGuard AI v3."""

import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(PROJECT_ROOT, "colab", "DeepGuard_AI_v3_Colab_GPU.ipynb")


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


cells = [
    md(
        """# DeepGuard AI v3 — End-to-End GPU Training (SigLIP-Base + DINOv2-Base + Classical Forensics)

This notebook trains the **best multi-class image forensics detector** for DeepGuard AI on a **Google Colab GPU (T4 / L4 / A100)**:
- **3 classes**: `REAL`, `DEEPFAKE` (all 5 FF++ methods), `AI_EDITED` (AI-edited/inpainted + AI-generated)
- **+ `UNCERTAIN` state** via validation temperature scaling & confidence/margin threshold calibration
- **Best Architecture**:
  - **Vision Backbone A**: `google/siglip-base-patch16-224` (patch16 fine-detail, last **4** transformer blocks + layernorm **unfrozen** for end-to-end fine-tuning)
  - **Vision Backbone B**: `facebook/dinov2-base` (patch14 high-resolution texture/blending forensics, last **4** transformer blocks + layernorm **unfrozen**)
  - **Dual-View Contrast**: `[face, full, |face - full|]` for both backbones (`2304` dims each)
  - **Classical Forensic Branch**: 68-dim ELA + 2D FFT Radial Spectrum + SRM High-Pass Noise + Chroma/Sharpness features
  - **Gated Attention Fusion**: `DeepGuardForensicNet` with interpretable modality weights + 9-subcategory auxiliary head
- **Live Realistic Augmentations**: horizontal flip, JPEG recompression (Q=55–95), downscale/upscale, blur, brightness/contrast jitter.

### Before Running
1. Go to **Runtime → Change runtime type → GPU (T4 or better)**.
2. Upload `deepguard_v3_dataset.zip` to Google Drive at **`MyDrive/DeepGuard_v3/deepguard_v3_dataset.zip`** (recommended — fast & persistent) **OR** directly into Colab Files (`/content/deepguard_v3_dataset.zip`).
3. Run all cells (**Runtime → Run all**). At the end, `deepguard_forensic_v3.pt` + evaluation reports will be saved to Drive **and** downloaded automatically."""
    ),
    md("## Cell 1 — GPU Check, Mount Google Drive & Install Dependencies"),
    code(
        """import os, sys, subprocess, torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.")
print("GPU:", torch.cuda.get_device_name(0))
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"VRAM: {vram_gb:.1f} GB")

# Mount Google Drive (optional fallback handled cleanly if cancelled)
DRIVE_OUT_DIR = "/content/drive/MyDrive/DeepGuard_v3/outputs"
USE_DRIVE = True
try:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_OUT_DIR, exist_ok=True)
except Exception as e:
    print("Drive mount skipped:", e)
    USE_DRIVE = False

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.44", "timm", "scikit-learn",
    "opencv-python-headless", "scipy", "matplotlib", "tqdm"
])
print("Dependencies installed successfully.")"""
    ),
    md("## Cell 2 — Extract `deepguard_v3_dataset.zip`"),
    code(
        """import zipfile, shutil, csv
from collections import Counter

WORK_DIR = "/content/deepguard_work"
CANDIDATE_ZIPS = [
    "/content/drive/MyDrive/DeepGuard_v3/deepguard_v3_dataset.zip",
    "/content/deepguard_v3_dataset.zip",
]
ZIP_PATH = next((p for p in CANDIDATE_ZIPS if os.path.isfile(p)), None)
if ZIP_PATH is None:
    raise FileNotFoundError(
        "deepguard_v3_dataset.zip not found! Upload it to "
        "MyDrive/DeepGuard_v3/deepguard_v3_dataset.zip or /content/deepguard_v3_dataset.zip"
    )

print(f"Found dataset bundle: {ZIP_PATH} ({os.path.getsize(ZIP_PATH)/1e6:.1f} MB)")
if os.path.isdir(os.path.join(WORK_DIR, "datasets", "advanced_detection", "manifests")):
    print("Already extracted at", WORK_DIR)
else:
    os.makedirs(WORK_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(WORK_DIR)
    print("Extracted successfully to", WORK_DIR)

if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

MANIFEST_DIR = os.path.join(WORK_DIR, "datasets", "advanced_detection", "manifests")
for sp in ("train", "val", "test"):
    with open(os.path.join(MANIFEST_DIR, f"{sp}.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    c = Counter(r["label"] for r in rows)
    print(f"  {sp:5s}: TOTAL={len(rows):4d} | REAL={c['REAL']:4d}, DEEPFAKE={c['DEEPFAKE']:4d}, AI_EDITED={c['AI_EDITED']:4d}")"""
    ),
    md("## Cell 2B — Stream Modern Photorealistic AI & Real Portraits (Flux + OmniEdit + FFHQ)"),
    code(open(os.path.join(PROJECT_ROOT, "colab", "cell_2b_v4_stream.py"), encoding="utf-8").read()),
    md("## Cell 3 — Precompute 68-dim Classical Forensic Features (ELA + FFT + SRM + Chroma)"),
    code(
        """import time, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from tqdm.auto import tqdm
from forensics import CLASS_NAMES, SUBCATEGORY_NAMES
from forensics.signals import FORENSIC_FEATURE_DIM, extract_forensic_features

LABEL_TO_IDX = {k: i for i, k in enumerate(CLASS_NAMES)}
SUBCAT_TO_IDX = {k: i for i, k in enumerate(SUBCATEGORY_NAMES)}

def _extract_one_forensic(args):
    full_abs, face_abs, has_face, orig_min_dim, face_area_ratio = args
    img_path = face_abs if (has_face and os.path.isfile(face_abs)) else full_abs
    bgr = cv2.imread(img_path)
    if bgr is None:
        return np.zeros(FORENSIC_FEATURE_DIM, dtype=np.float32), np.zeros(4, dtype=np.float32)
    fvec, metrics, _ = extract_forensic_features(bgr, return_visuals=False)
    meta = np.array([
        1.0 if has_face else 0.0,
        float(face_area_ratio),
        float(np.clip(metrics["sharpness_score"] / 8.0, 0.0, 2.0)),
        float(np.clip(orig_min_dim / 1024.0, 0.0, 2.0)),
    ], dtype=np.float32)
    return fvec, meta

def load_manifest_and_forensics(split: str):
    t0 = time.time()
    with open(os.path.join(MANIFEST_DIR, f"{split}.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tasks = []
    for r in rows:
        full_abs = os.path.join(WORK_DIR, r["full_path"].replace("/", os.sep))
        face_abs = os.path.join(WORK_DIR, r["face_path"].replace("/", os.sep))
        tasks.append((full_abs, face_abs, bool(int(r["has_face"])), float(r.get("orig_min_dim", 224)), float(r["face_area_ratio"])))

    fvecs = np.zeros((len(rows), FORENSIC_FEATURE_DIM), dtype=np.float32)
    metas = np.zeros((len(rows), 4), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        for i, (fv, mv) in enumerate(tqdm(ex.map(_extract_one_forensic, tasks, chunksize=32), total=len(tasks), desc=f"Forensics {split}")):
            fvecs[i] = fv
            metas[i] = mv
    print(f"  {split}: {len(rows)} forensic vectors in {time.time()-t0:.1f}s")
    return rows, fvecs, metas

train_rows, train_fvec_raw, train_meta = load_manifest_and_forensics("train")
val_rows, val_fvec_raw, val_meta = load_manifest_and_forensics("val")
test_rows, test_fvec_raw, test_meta = load_manifest_and_forensics("test")

# Fit StandardScaler strictly on TRAIN split
for_mean = np.mean(train_fvec_raw, axis=0).astype(np.float32)
for_std = np.std(train_fvec_raw, axis=0).astype(np.float32)
for_std = np.where(for_std < 1e-6, 1.0, for_std).astype(np.float32)

def scale_forensics(arr):
    return np.clip((arr - for_mean) / for_std, -8.0, 8.0).astype(np.float32)

train_fvec = scale_forensics(train_fvec_raw)
val_fvec = scale_forensics(val_fvec_raw)
test_fvec = scale_forensics(test_fvec_raw)
print("Forensic scaler fitted on train only. Shapes:", train_fvec.shape, val_fvec.shape, test_fvec.shape)"""
    ),
    md("## Cell 4 — Dataset, Live Realistic Augmentations & Dual-Backbone End-to-End Model"),
    code(
        """import random
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from forensics.model import (
    SIGLIP_MEAN, SIGLIP_STD, DINO_MEAN, DINO_STD,
    load_vision_backbones, pool_primary_features, pool_dino_features,
    DeepGuardForensicNet,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Best Colab GPU backbones (patch16 + patch14 complementary representations)
PRIMARY_MODEL_ID = "google/siglip-base-patch16-224"
DINO_MODEL_ID = "facebook/dinov2-base"
UNFREEZE_LAST_N = 4  # Unfreeze last 4 transformer blocks + final norm in BOTH backbones

def _augment_bgr(img: np.ndarray, do_flip, alpha, beta, do_scale, scale, do_blur, blur_sigma, do_jpeg, jpeg_q):
    out = img
    if do_flip:
        out = cv2.flip(out, 1)
    if alpha != 1.0 or beta != 0.0:
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if do_scale:
        h, w = out.shape[:2]
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        out = cv2.resize(cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if do_blur:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=blur_sigma)
    if do_jpeg:
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out

def _to_dual_tensors(bgr: np.ndarray):
    if bgr.shape[0] != 224 or bgr.shape[1] != 224:
        bgr = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    p_t = torch.from_numpy(((rgb - SIGLIP_MEAN) / SIGLIP_STD).transpose(2, 0, 1))
    d_t = torch.from_numpy(((rgb - DINO_MEAN) / DINO_STD).transpose(2, 0, 1))
    return p_t, d_t

class DeepGuardDualDataset(Dataset):
    def __init__(self, rows, fvecs, metas, augment=False):
        self.rows = rows
        self.fvecs = fvecs
        self.metas = metas
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        full_abs = os.path.join(WORK_DIR, r["full_path"].replace("/", os.sep))
        face_abs = os.path.join(WORK_DIR, r["face_path"].replace("/", os.sep))
        has_face = bool(int(r["has_face"]))

        full_bgr = cv2.imread(full_abs)
        if full_bgr is None:
            full_bgr = np.zeros((224, 224, 3), dtype=np.uint8)
        if has_face and face_abs != full_abs and os.path.isfile(face_abs):
            face_bgr = cv2.imread(face_abs)
            if face_bgr is None:
                face_bgr = full_bgr
                has_face = False
        else:
            face_bgr = full_bgr

        if self.augment:
            do_flip = random.random() < 0.5
            alpha = random.uniform(0.86, 1.14) if random.random() < 0.55 else 1.0
            beta = random.uniform(-14.0, 14.0) if alpha != 1.0 else 0.0
            do_scale = random.random() < 0.60
            scale = random.uniform(0.65, 0.98)
            do_blur = random.random() < 0.25
            blur_sigma = random.uniform(0.3, 0.9)
            do_jpeg = random.random() < 0.85
            jpeg_q = random.randint(45, 95)
            full_bgr = _augment_bgr(full_bgr, do_flip, alpha, beta, do_scale, scale, do_blur, blur_sigma, do_jpeg, jpeg_q)
            face_bgr = _augment_bgr(face_bgr, do_flip, alpha, beta, do_scale, scale, do_blur, blur_sigma, do_jpeg, jpeg_q) if has_face else full_bgr

        pf, df = _to_dual_tensors(face_bgr)
        pu, du = _to_dual_tensors(full_bgr)
        return {
            "p_face": pf, "p_full": pu,
            "d_face": df, "d_full": du,
            "has_face": torch.tensor(1.0 if has_face else 0.0, dtype=torch.float32),
            "forensic": torch.from_numpy(self.fvecs[idx]),
            "meta": torch.from_numpy(self.metas[idx]),
            "y": torch.tensor(LABEL_TO_IDX[r["label"]], dtype=torch.long),
            "y_sub": torch.tensor(SUBCAT_TO_IDX[r["subcategory"]], dtype=torch.long),
        }

def unfreeze_last_blocks(backbone: nn.Module, n_blocks: int = 4):
    for p in backbone.parameters():
        p.requires_grad_(False)
    # Locate transformer encoder layer list for SigLIP / CLIP / DINOv2
    layers = None
    for path in (
        ("vision_model", "encoder", "layers"),
        ("encoder", "layers"),
        ("encoder", "layer"),
    ):
        obj = backbone
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            layers = obj
            break
    if layers is None:
        raise RuntimeError(f"Could not find transformer layers on {type(backbone).__name__}")
    for blk in layers[-n_blocks:]:
        for p in blk.parameters():
            p.requires_grad_(True)
    # Unfreeze final norms & pooling heads
    for name, p in backbone.named_parameters():
        if any(k in name for k in ("post_layernorm", "layernorm", "head")):
            if "embeddings" not in name and "encoder.layer." not in name and "encoder.layers." not in name:
                p.requires_grad_(True)
    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    print(f"  {type(backbone).__name__}: unfroze last {n_blocks} blocks ({trainable/1e6:.1f}M / {total/1e6:.1f}M params trainable)")

def get_trainable_state(backbone: nn.Module) -> dict:
    return {
        name: p.detach().cpu().half()
        for name, p in backbone.named_parameters()
        if p.requires_grad
    }

print(f"Loading backbones: {PRIMARY_MODEL_ID} + {DINO_MODEL_ID}...")
primary_bb, dino_bb, primary_dim, dino_dim, is_siglip = load_vision_backbones(PRIMARY_MODEL_ID, DINO_MODEL_ID)
unfreeze_last_blocks(primary_bb, UNFREEZE_LAST_N)
unfreeze_last_blocks(dino_bb, UNFREEZE_LAST_N)

head_net = DeepGuardForensicNet(
    clip_dim=primary_dim * 3,
    dino_dim=dino_dim * 3,
    forensic_dim=FORENSIC_FEATURE_DIM,
    meta_dim=4,
    hidden_dim=256,
    dropout=0.35,
    num_classes=len(CLASS_NAMES),
    num_subcategories=len(SUBCATEGORY_NAMES),
)

device = torch.device("cuda")
primary_bb.to(device)
dino_bb.to(device)
head_net.to(device)

def forward_end_to_end(batch):
    pf = batch["p_face"].to(device, non_blocking=True)
    pu = batch["p_full"].to(device, non_blocking=True)
    df = batch["d_face"].to(device, non_blocking=True)
    du = batch["d_full"].to(device, non_blocking=True)
    fvec = batch["forensic"].to(device, non_blocking=True)
    meta = batch["meta"].to(device, non_blocking=True)

    # Stack face + full in one forward pass per backbone for maximum GPU throughput
    bsz = pf.shape[0]
    p_all = pool_primary_features(primary_bb(pixel_values=torch.cat([pf, pu], dim=0)), is_siglip)
    p_face, p_full = p_all[:bsz], p_all[bsz:]
    p_dual = torch.cat([p_face, p_full, torch.abs(p_face - p_full)], dim=-1)

    d_all = pool_dino_features(dino_bb(pixel_values=torch.cat([df, du], dim=0)))
    d_face, d_full = d_all[:bsz], d_all[bsz:]
    d_dual = torch.cat([d_face, d_full, torch.abs(d_face - d_full)], dim=-1)

    return head_net(p_dual, d_dual, fvec, meta)

print(f"End-to-end model ready on GPU! Dual dims: primary={primary_dim*3}, dino={dino_dim*3}")"""
    ),
    md("## Cell 5 — Mixed-Precision GPU Training (Differential LR + Cosine Warmup + Early Stopping)"),
    code(
        """from sklearn.metrics import balanced_accuracy_score, f1_score

BATCH_SIZE = 16
GRAD_ACCUM = 2          # Effective batch size = 32
EPOCHS = 6
PATIENCE = 2
LR_BACKBONE = 2e-5
LR_HEAD = 5e-4
WEIGHT_DECAY = 2e-2

train_ds = DeepGuardDualDataset(train_rows, train_fvec, train_meta, augment=True)
val_ds = DeepGuardDualDataset(val_rows, val_fvec, val_meta, augment=False)
test_ds = DeepGuardDualDataset(test_rows, test_fvec, test_meta, augment=False)

num_w = min(4, os.cpu_count() or 2)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_w, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=num_w, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=num_w, pin_memory=True)

# Inverse-frequency class weights
tr_counts = Counter(LABEL_TO_IDX[r["label"]] for r in train_rows)
tot_tr = sum(tr_counts.values())
cls_weights = torch.tensor(
    [tot_tr / (len(CLASS_NAMES) * max(1, tr_counts[i])) for i in range(len(CLASS_NAMES))],
    dtype=torch.float32, device=device
)
print("Train class counts:", dict(tr_counts), "| weights:", [round(x, 3) for x in cls_weights.tolist()])

crit_main = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
crit_sub = nn.CrossEntropyLoss(label_smoothing=0.03)

bb_params = [p for p in primary_bb.parameters() if p.requires_grad] + [p for p in dino_bb.parameters() if p.requires_grad]
head_params = list(head_net.parameters())

optimizer = torch.optim.AdamW([
    {"params": bb_params, "lr": LR_BACKBONE, "weight_decay": WEIGHT_DECAY},
    {"params": head_params, "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY},
])

total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
warmup_steps = max(1, int(0.10 * total_steps))
def lr_lambda(step):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.05, 0.5 * (1.0 + np.cos(np.pi * progress)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
amp_dtype = torch.float16 if torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
print(f"Using AMP dtype: {amp_dtype} | Epochs: {EPOCHS} | Steps/epoch: {len(train_loader)//GRAD_ACCUM}")

@torch.inference_mode()
def evaluate_loader(loader):
    primary_bb.eval(); dino_bb.eval(); head_net.eval()
    all_logits, all_y, all_sub, all_mw = [], [], [], []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = forward_end_to_end(batch)
        all_logits.append(out["logits_3"].float().cpu())
        all_y.append(batch["y"])
        all_sub.append(batch["y_sub"])
        all_mw.append(out["modality_weights"].float().cpu())
    return torch.cat(all_logits), torch.cat(all_y), torch.cat(all_sub), torch.cat(all_mw)

best_f1 = -1.0
best_head_state = None
best_bb_state = None
bad_epochs = 0

for epoch in range(1, EPOCHS + 1):
    t_ep = time.time()
    primary_bb.train(); dino_bb.train(); head_net.train()
    optimizer.zero_grad(set_to_none=True)
    run_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{EPOCHS}", leave=False)
    for step, batch in enumerate(pbar, start=1):
        by = batch["y"].to(device, non_blocking=True)
        bsub = batch["y_sub"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = forward_end_to_end(batch)
            loss = (crit_main(out["logits_3"], by) + 0.30 * crit_sub(out["logits_sub"], bsub)) / GRAD_ACCUM
        scaler.scale(loss).backward()
        run_loss += float(loss.item()) * GRAD_ACCUM

        if step % GRAD_ACCUM == 0 or step == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.5)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

    va_logits, va_y, _, _ = evaluate_loader(val_loader)
    va_preds = va_logits.argmax(dim=-1).numpy()
    va_y_np = va_y.numpy()
    va_acc = float(np.mean(va_preds == va_y_np))
    va_bal = float(balanced_accuracy_score(va_y_np, va_preds))
    va_f1 = float(f1_score(va_y_np, va_preds, average="macro"))
    avg_loss = run_loss / len(train_loader)

    tag = ""
    if va_f1 > best_f1:
        best_f1 = va_f1
        best_head_state = {k: v.detach().cpu().clone() for k, v in head_net.state_dict().items()}
        best_bb_state = {
            "primary": get_trainable_state(primary_bb),
            "dino": get_trainable_state(dino_bb),
        }
        bad_epochs = 0
        tag = " *BEST*"
    else:
        bad_epochs += 1

    print(f"Epoch {epoch:02d}/{EPOCHS} ({time.time()-t_ep:.0f}s) | loss={avg_loss:.4f} | val_acc={va_acc*100:.2f}% | val_bal={va_bal*100:.2f}% | val_macro_f1={va_f1:.4f}{tag}")
    if bad_epochs >= PATIENCE:
        print(f"Early stopping triggered at epoch {epoch} (patience={PATIENCE}).")
        break

# Restore best weights
head_net.load_state_dict(best_head_state)
primary_bb.load_state_dict({k: v.float().to(device) for k, v in best_bb_state["primary"].items()}, strict=False)
dino_bb.load_state_dict({k: v.float().to(device) for k, v in best_bb_state["dino"].items()}, strict=False)
print(f"Restored best checkpoint with val_macro_f1={best_f1:.4f}")"""
    ),
    md("## Cell 6 — Validation Temperature Scaling, UNCERTAIN Threshold Calibration & Save Checkpoint"),
    code(
        """def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float32)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / len(labels)) * abs(float(np.mean(correct[m])) - float(np.mean(confs[m])))
    return float(ece)

def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    logits = logits.detach().clone()
    labels = labels.detach().clone()
    temp = nn.Parameter(torch.ones(1, dtype=torch.float32))
    opt = torch.optim.LBFGS([temp], lr=0.1, max_iter=60)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / torch.clamp(temp, 0.25, 5.0), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.clamp(temp.detach(), 0.25, 5.0).item())

def tune_uncertain(probs: np.ndarray, labels: np.ndarray):
    top2 = np.sort(probs, axis=1)[:, -2:]
    max_p, margin = top2[:, 1], top2[:, 1] - top2[:, 0]
    preds = np.argmax(probs, axis=1)
    correct = preds == labels
    best, best_score = None, -1e9
    for tc in np.arange(0.55, 0.90, 0.02):
        for tm in np.arange(0.10, 0.50, 0.02):
            um = (max_p < tc) | (margin < tm)
            ur = float(np.mean(um))
            if ur < 0.02 or ur > 0.14:
                continue
            cm = ~um
            c_bal = float(balanced_accuracy_score(labels[cm], preds[cm])) if np.any(cm) else 0.0
            c_acc = float(np.mean(correct[cm])) if np.any(cm) else 0.0
            u_err = float(1.0 - np.mean(correct[um])) if np.any(um) else 0.0
            score = 0.6 * c_bal + 0.3 * u_err + 0.1 * c_acc - abs(ur - 0.07) * 0.15
            if score > best_score:
                best_score = score
                best = (round(float(tc), 3), round(float(tm), 3), ur, c_acc, c_bal, u_err)
    return best if best else (0.70, 0.25, float(np.mean((max_p < 0.70) | (margin < 0.25))), 0.0, 0.0, 0.0)

va_logits, va_y, _, _ = evaluate_loader(val_loader)
va_probs_raw = F.softmax(va_logits, dim=-1).numpy()
temp_val = fit_temperature(va_logits, va_y)
va_probs_cal = F.softmax(va_logits / temp_val, dim=-1).numpy()
head_net.temperature.fill_(temp_val)

val_ece_raw = expected_calibration_error(va_probs_raw, va_y.numpy())
val_ece_cal = expected_calibration_error(va_probs_cal, va_y.numpy())
tau_conf, tau_margin, v_ur, v_cacc, v_cbal, v_uerr = tune_uncertain(va_probs_cal, va_y.numpy())

print(f"Temperature T = {temp_val:.3f} | Val ECE: {val_ece_raw:.4f} -> {val_ece_cal:.4f}")
print(f"UNCERTAIN thresholds: tau_conf={tau_conf:.3f}, tau_margin={tau_margin:.3f}")
print(f"  Val UNCERTAIN rate={v_ur*100:.2f}% | Confident acc={v_cacc*100:.2f}% (bal={v_cbal*100:.2f}%) | Uncert err={v_uerr*100:.2f}%")

# Save compact checkpoint (head + ONLY unfrozen backbone weights in fp16)
OUT_DIR = "/content/deepguard_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
CKPT_OUT = os.path.join(OUT_DIR, "deepguard_forensic_v3.pt")
ckpt = {
    "model_state_dict": {k: v.detach().cpu() for k, v in head_net.state_dict().items()},
    "backbone_finetuned_state_dict": best_bb_state,
    "model_config": head_net.config,
    "class_names": CLASS_NAMES,
    "subcategory_names": SUBCATEGORY_NAMES,
    "forensic_scaler_mean": for_mean,
    "forensic_scaler_std": for_std,
    "temperature": temp_val,
    "tau_conf": tau_conf,
    "tau_margin": tau_margin,
    "clip_model_id": PRIMARY_MODEL_ID,
    "dino_model_id": DINO_MODEL_ID,
    "val_metrics": {
        "best_val_macro_f1": round(best_f1, 4),
        "val_ece_before": round(val_ece_raw, 4),
        "val_ece_after": round(val_ece_cal, 4),
        "val_uncertain_rate": round(v_ur, 4),
        "val_confident_acc": round(v_cacc, 4),
    },
}
torch.save(ckpt, CKPT_OUT)
print(f"Saved compact checkpoint: {CKPT_OUT} ({os.path.getsize(CKPT_OUT)/1e6:.1f} MB)")"""
    ),
    md("## Cell 7 — Held-Out Leak-Free Test Evaluation, Reports & Export"),
    code(
        """import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

te_logits, te_y, te_sub, te_mw = evaluate_loader(test_loader)
y_true = te_y.numpy()
y_sub = te_sub.numpy()
probs_raw = F.softmax(te_logits, dim=-1).numpy()
probs_cal = F.softmax(te_logits / temp_val, dim=-1).numpy()
y_pred = np.argmax(probs_cal, axis=1)

overall_acc = float(np.mean(y_pred == y_true))
bal_acc = float(balanced_accuracy_score(y_true, y_pred))
macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
clf_str = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
clf_dict = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)

y_oh = np.eye(len(CLASS_NAMES))[y_true]
auc_macro = float(roc_auc_score(y_oh, probs_cal, average="macro", multi_class="ovr"))
auc_per_class = {CLASS_NAMES[i]: round(float(roc_auc_score(y_oh[:, i], probs_cal[:, i])), 4) for i in range(len(CLASS_NAMES))}

top2 = np.sort(probs_cal, axis=1)[:, -2:]
unc_mask = (top2[:, 1] < tau_conf) | ((top2[:, 1] - top2[:, 0]) < tau_margin)
conf_mask = ~unc_mask
unc_rate = float(np.mean(unc_mask))
conf_acc = float(np.mean(y_pred[conf_mask] == y_true[conf_mask])) if np.any(conf_mask) else 0.0
conf_bal = float(balanced_accuracy_score(y_true[conf_mask], y_pred[conf_mask])) if np.any(conf_mask) else 0.0
unc_err = float(np.mean(y_pred[unc_mask] != y_true[unc_mask])) if np.any(unc_mask) else 0.0
ece_raw = expected_calibration_error(probs_raw, y_true)
ece_cal = expected_calibration_error(probs_cal, y_true)
mean_mw = [round(float(x), 4) for x in te_mw.numpy().mean(axis=0)]

per_cat = {}
for idx, sc in enumerate(SUBCATEGORY_NAMES):
    m = y_sub == idx
    if not np.any(m):
        continue
    t_cls = int(np.bincount(y_true[m]).argmax())
    per_cat[sc] = {
        "true_class": CLASS_NAMES[t_cls],
        "count": int(m.sum()),
        "caught": int((y_pred[m] == t_cls).sum()),
        "recall": round(float(np.mean(y_pred[m] == t_cls)), 4),
        "uncertain_rate": round(float(np.mean(unc_mask[m])), 4),
        "pred_counts_REAL_DF_AI": np.bincount(y_pred[m], minlength=3).tolist(),
    }

# Confusion matrix PNG
CM_PATH = os.path.join(OUT_DIR, "confusion_matrix_v3.png")
fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
im = ax.imshow(cm, cmap=plt.cm.YlGn)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
       xlabel="Predicted Label", ylabel="True Label", title="DeepGuard AI v3 (Colab GPU) — Confusion Matrix")
th = cm.max() / 2.0
for i in range(3):
    rs = max(1, int(cm[i].sum()))
    for j in range(3):
        ax.text(j, i, f"{cm[i,j]}\\n({100*cm[i,j]/rs:.1f}%)", ha="center", va="center",
                color="black" if cm[i,j] > th else "#111", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(CM_PATH)
plt.show()

lines = [
    "=============================================================",
    "   DEEPGUARD AI v3 (COLAB GPU) - HELD-OUT TEST REPORT        ",
    "=============================================================",
    f"Backbones        : {PRIMARY_MODEL_ID} + {DINO_MODEL_ID} (last {UNFREEZE_LAST_N} blocks fine-tuned)",
    f"Calibration      : T={temp_val:.3f} | UNCERTAIN: p1<{tau_conf:.3f} or (p1-p2)<{tau_margin:.3f}",
    f"Test samples     : {len(y_true)} (REAL={(y_true==0).sum()}, DEEPFAKE={(y_true==1).sum()}, AI_EDITED={(y_true==2).sum()})",
    "",
    f"Overall Accuracy  : {overall_acc*100:.2f}%",
    f"Balanced Accuracy : {bal_acc*100:.2f}%",
    f"Macro F1          : {macro_f1:.4f}",
    f"Weighted F1       : {weighted_f1:.4f}",
    f"Macro ROC-AUC     : {auc_macro:.4f}  {auc_per_class}",
    "",
    "Confusion Matrix [REAL, DEEPFAKE, AI_EDITED]:",
    str(cm), "", clf_str,
    "--- PER-CATEGORY RECALL ---",
]
for sc, info in per_cat.items():
    lines.append(f"  {sc:16s} ({info['true_class']:8s}): {info['caught']:4d}/{info['count']:<4d} = {info['recall']*100:6.2f}% | uncert={info['uncertain_rate']*100:5.1f}% | preds={info['pred_counts_REAL_DF_AI']}")
lines.append("--- PER-SOURCE RECALL (INCLUDING MODERN GENERATORS) ---")
src_stats = {}
for src in sorted({r["source_dataset"] for r in test_rows}):
    sm = np.array([r["source_dataset"] == src for r in test_rows])
    if not np.any(sm):
        continue
    s_rec = float(np.mean(y_pred[sm] == y_true[sm]))
    s_unc = float(np.mean(unc_mask[sm]))
    src_stats[src] = {"count": int(sm.sum()), "recall": round(s_rec, 4), "uncertain_rate": round(s_unc, 4)}
    lines.append(f"  {src:16s}: {int((y_pred[sm]==y_true[sm]).sum()):4d}/{int(sm.sum()):<4d} = {s_rec*100:6.2f}% | uncert={s_unc*100:5.1f}%")
lines.extend([
    "",
    f"Test ECE         : {ece_raw:.4f} -> {ece_cal:.4f}",
    f"UNCERTAIN rate   : {unc_rate*100:.2f}% ({int(unc_mask.sum())}/{len(y_true)})",
    f"Confident acc    : {conf_acc*100:.2f}% (bal={conf_bal*100:.2f}%)",
    f"Uncertain err    : {unc_err*100:.2f}%",
    f"Modality weights : [Vision-A, DINOv2, Forensic] = {mean_mw}",
])
report_txt = "\\n".join(lines) + "\\n"
TXT_PATH = os.path.join(OUT_DIR, "evaluate_v3_multiclass.txt")
JSON_PATH = os.path.join(OUT_DIR, "evaluate_v3_multiclass.json")
with open(TXT_PATH, "w", encoding="utf-8") as f:
    f.write(report_txt)
with open(JSON_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "overall_accuracy": round(overall_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(auc_macro, 4),
        "per_class_roc_auc": auc_per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": clf_dict,
        "per_category": per_cat,
        "per_source": src_stats,
        "calibration": {"temperature": round(temp_val, 4), "ece_before": round(ece_raw, 4), "ece_after": round(ece_cal, 4)},
        "uncertainty": {"tau_conf": tau_conf, "tau_margin": tau_margin, "uncertain_rate": round(unc_rate, 4), "confident_accuracy": round(conf_acc, 4), "confident_balanced_accuracy": round(conf_bal, 4), "uncertain_error_rate": round(unc_err, 4)},
        "mean_modality_weights": {"primary": mean_mw[0], "dinov2": mean_mw[1], "forensic": mean_mw[2]},
    }, f, indent=2)

print(report_txt)

# Copy to Google Drive & trigger browser download
for path in (CKPT_OUT, TXT_PATH, JSON_PATH, CM_PATH):
    if USE_DRIVE:
        dst = os.path.join(DRIVE_OUT_DIR, os.path.basename(path))
        shutil.copy2(path, dst)
        print("Saved to Drive:", dst)

try:
    from google.colab import files
    for path in (CKPT_OUT, TXT_PATH, JSON_PATH, CM_PATH):
        files.download(path)
except Exception as e:
    print("Browser auto-download skipped:", e)"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Wrote notebook: {OUT_PATH} ({len(cells)} cells, {os.path.getsize(OUT_PATH)/1024:.1f} KB)")
