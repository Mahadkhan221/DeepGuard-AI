"""Feature extraction (CLIP + DINOv2 + classical forensics) with realistic augmentations,
DeepGuardForensicNet training, validation temperature scaling, and UNCERTAIN threshold tuning.
"""

import csv
import gc
import os
import random
import sys
import time
from collections import Counter
from typing import Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from forensics import CLASS_NAMES, CLIP_MODEL_ID, DINO_MODEL_ID, HF_CACHE_DIR, SUBCATEGORY_NAMES
from forensics.model import (
    CLIP_DUAL_DIM,
    DINO_DUAL_DIM,
    META_DIM,
    BackboneExtractor,
    DeepGuardForensicNet,
)
from forensics.signals import FORENSIC_FEATURE_DIM, extract_forensic_features

os.environ.setdefault("HF_HOME", HF_CACHE_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MANIFEST_DIR = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection", "manifests")
FEAT_DIR = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection", "features")
MODEL_DIR = os.path.join(PROJECT_ROOT, "ai_model")
CKPT_PATH = os.path.join(MODEL_DIR, "deepguard_forensic_v3.pt")

LABEL_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
SUBCAT_TO_IDX = {name: idx for idx, name in enumerate(SUBCATEGORY_NAMES)}

BATCH_SIZE_EXTRACT = 32


def _augment_pair(
    face_bgr: np.ndarray,
    full_bgr: np.ndarray,
    has_face: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply consistent realistic degradation/augmentation to face and full images."""
    do_flip = rng.random() < 0.5
    do_jpeg = rng.random() < 0.85
    jpeg_q = int(rng.integers(55, 93))
    do_scale = rng.random() < 0.65
    scale = float(rng.uniform(0.65, 0.98))
    do_blur = rng.random() < 0.25
    do_bc = rng.random() < 0.5
    alpha = float(rng.uniform(0.88, 1.12))
    beta = float(rng.uniform(-12.0, 12.0))

    def _apply(img: np.ndarray) -> np.ndarray:
        out = img
        if do_flip:
            out = cv2.flip(out, 1)
        if do_bc:
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if do_scale:
            h, w = out.shape[:2]
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            small = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if do_blur:
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
        if do_jpeg:
            ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    out = dec
        return out

    aug_full = _apply(full_bgr)
    aug_face = _apply(face_bgr) if has_face else aug_full
    return aug_face, aug_full


def _load_manifest(split: str) -> List[Dict]:
    path = os.path.join(MANIFEST_DIR, f"{split}.csv")
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _extract_split_features(
    split: str,
    extractor: BackboneExtractor,
    augment: bool = False,
    tag: str = "",
    rows_override: List[Dict] = None,
) -> Tuple[Dict[str, torch.Tensor], float]:
    rows = rows_override if rows_override is not None else _load_manifest(split)
    n = len(rows)
    desc = f"Extract {split}{' (' + tag + ')' if tag else ''}"
    print(f"\n[{desc}] {n} samples (batch={BATCH_SIZE_EXTRACT})...")

    rng = np.random.default_rng(SEED + (101 if augment else 0))

    clip_arr = np.zeros((n, CLIP_DUAL_DIM), dtype=np.float16)
    dino_arr = np.zeros((n, DINO_DUAL_DIM), dtype=np.float16)
    for_arr = np.zeros((n, FORENSIC_FEATURE_DIM), dtype=np.float32)
    meta_arr = np.zeros((n, META_DIM), dtype=np.float32)
    y_arr = np.zeros((n,), dtype=np.int64)
    y_sub_arr = np.zeros((n,), dtype=np.int64)

    t0 = time.time()
    valid_count = 0

    for start in tqdm(range(0, n, BATCH_SIZE_EXTRACT), desc=desc):
        end = min(n, start + BATCH_SIZE_EXTRACT)
        batch_rows = rows[start:end]

        face_imgs: List[np.ndarray] = []
        full_imgs: List[np.ndarray] = []
        has_flags: List[bool] = []
        batch_indices: List[int] = []

        for offset, r in enumerate(batch_rows):
            full_abs = os.path.join(PROJECT_ROOT, r["full_path"].replace("/", os.sep))
            face_abs = os.path.join(PROJECT_ROOT, r["face_path"].replace("/", os.sep))
            has_face = bool(int(r["has_face"]))

            full_bgr = cv2.imread(full_abs)
            if full_bgr is None:
                continue
            if has_face and face_abs != full_abs:
                face_bgr = cv2.imread(face_abs)
                if face_bgr is None:
                    face_bgr = full_bgr
                    has_face = False
            else:
                face_bgr = full_bgr

            if augment:
                face_bgr, full_bgr = _augment_pair(face_bgr, full_bgr, has_face, rng)

            idx = start + offset
            # Forensic features on full_img (and when face present, pass a centered face proxy ratio implicitly via face crop)
            fvec, metrics, _ = extract_forensic_features(face_bgr if has_face else full_bgr, return_visuals=False)
            for_arr[idx] = fvec

            orig_min_dim = float(r.get("orig_min_dim", 224))
            meta_arr[idx] = np.array(
                [
                    1.0 if has_face else 0.0,
                    float(r["face_area_ratio"]),
                    float(np.clip(metrics["sharpness_score"] / 8.0, 0.0, 2.0)),
                    float(np.clip(orig_min_dim / 1024.0, 0.0, 2.0)),
                ],
                dtype=np.float32,
            )
            y_arr[idx] = LABEL_TO_IDX[r["label"]]
            y_sub_arr[idx] = SUBCAT_TO_IDX[r["subcategory"]]

            face_imgs.append(face_bgr)
            full_imgs.append(full_bgr)
            has_flags.append(has_face)
            batch_indices.append(idx)

        if batch_indices:
            c_dual, d_dual = extractor.encode_dual_batch(face_imgs, full_imgs, has_flags)
            for k, idx in enumerate(batch_indices):
                clip_arr[idx] = c_dual[k].astype(np.float16)
                dino_arr[idx] = d_dual[k].astype(np.float16)
            valid_count += len(batch_indices)

    elapsed = time.time() - t0
    rate = valid_count / max(0.01, elapsed)
    print(f"  Done {desc}: {valid_count}/{n} samples in {elapsed:.1f}s ({rate:.1f} img/s)")

    return (
        {
            "clip": torch.from_numpy(clip_arr),
            "dino": torch.from_numpy(dino_arr),
            "forensic": torch.from_numpy(for_arr),
            "meta": torch.from_numpy(meta_arr),
            "y": torch.from_numpy(y_arr),
            "y_sub": torch.from_numpy(y_sub_arr),
        },
        rate,
    )


def _stratified_subset(rows: List[Dict], fraction: float = 0.5, seed: int = SEED) -> List[Dict]:
    from collections import defaultdict
    by_sub = defaultdict(list)
    for r in rows:
        by_sub[r["subcategory"]].append(r)
    local_rng = random.Random(seed)
    out = []
    for sub in sorted(by_sub.keys()):
        bucket = list(by_sub[sub])
        local_rng.shuffle(bucket)
        k = max(1, int(round(len(bucket) * fraction)))
        out.extend(bucket[:k])
    local_rng.shuffle(out)
    return out


def _load_or_extract_features() -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    os.makedirs(FEAT_DIR, exist_ok=True)
    tr_path = os.path.join(FEAT_DIR, "train_features.pt")
    va_path = os.path.join(FEAT_DIR, "val_features.pt")
    te_path = os.path.join(FEAT_DIR, "test_features.pt")

    if all(os.path.isfile(p) for p in (tr_path, va_path, te_path)):
        print("[features] Loading cached feature tensors from disk...")
        return (
            torch.load(tr_path, weights_only=True),
            torch.load(va_path, weights_only=True),
            torch.load(te_path, weights_only=True),
        )

    extractor = BackboneExtractor(clip_model_id=CLIP_MODEL_ID, dino_model_id=DINO_MODEL_ID, device="cpu")

    val_rate = 15.0
    if os.path.isfile(va_path):
        val_data = torch.load(va_path, weights_only=True)
    else:
        val_data, val_rate = _extract_split_features("val", extractor, augment=False, tag="clean")
        torch.save(val_data, va_path)

    if os.path.isfile(te_path):
        test_data = torch.load(te_path, weights_only=True)
    else:
        test_data, _ = _extract_split_features("test", extractor, augment=False, tag="clean")
        torch.save(test_data, te_path)

    if os.path.isfile(tr_path):
        train_data = torch.load(tr_path, weights_only=True)
    else:
        tr_clean, tr_rate = _extract_split_features("train", extractor, augment=False, tag="clean")
        measured_rate = min(val_rate, tr_rate) if val_rate > 0 else tr_rate
        if measured_rate < 12.0:
            aug_rows = _stratified_subset(_load_manifest("train"), fraction=0.5, seed=SEED)
            aug_tag = "aug 50% stratified"
            print(f"[features] CPU throughput {measured_rate:.1f} img/s < 12.0; using {len(aug_rows)} stratified rows for augmented pass.")
        else:
            aug_rows = None
            aug_tag = "augmented 100%"
        tr_aug, _ = _extract_split_features("train", extractor, augment=True, tag=aug_tag, rows_override=aug_rows)
        train_data = {
            k: torch.cat([tr_clean[k], tr_aug[k]], dim=0)
            for k in tr_clean.keys()
        }
        del tr_clean, tr_aug
        gc.collect()
        torch.save(train_data, tr_path)

    del extractor
    gc.collect()
    return train_data, val_data, test_data


def _fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    logits = logits.detach().clone()
    labels = labels.detach().clone()
    temp = nn.Parameter(torch.ones(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([temp], lr=0.1, max_iter=60)

    def _closure():
        optimizer.zero_grad()
        t_val = torch.clamp(temp, 0.25, 5.0)
        loss = F.cross_entropy(logits / t_val, labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.clamp(temp.detach(), 0.25, 5.0).item())


def _expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float32)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def _tune_uncertain_thresholds(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, float, Dict]:
    top2 = np.sort(probs, axis=1)[:, -2:]
    max_p = top2[:, 1]
    margin = top2[:, 1] - top2[:, 0]
    preds = np.argmax(probs, axis=1)
    correct = preds == labels

    best = None
    best_score = -1e9

    for tau_conf in np.arange(0.55, 0.86, 0.02):
        for tau_margin in np.arange(0.10, 0.45, 0.02):
            unc_mask = (max_p < tau_conf) | (margin < tau_margin)
            unc_rate = float(np.mean(unc_mask))
            if unc_rate < 0.03 or unc_rate > 0.14:
                continue
            conf_mask = ~unc_mask
            conf_acc = float(np.mean(correct[conf_mask])) if np.any(conf_mask) else 0.0
            conf_bal = float(balanced_accuracy_score(labels[conf_mask], preds[conf_mask])) if np.any(conf_mask) else 0.0
            unc_err = float(1.0 - np.mean(correct[unc_mask])) if np.any(unc_mask) else 0.0
            # Favor high confident accuracy & high error concentration in UNCERTAIN around ~8% rate
            penalty = abs(unc_rate - 0.08) * 0.15
            score = 0.6 * conf_bal + 0.3 * unc_err + 0.1 * conf_acc - penalty
            if score > best_score:
                best_score = score
                best = (
                    round(float(tau_conf), 3),
                    round(float(tau_margin), 3),
                    {
                        "val_uncertain_rate": round(unc_rate, 4),
                        "val_confident_acc": round(conf_acc, 4),
                        "val_confident_bal_acc": round(conf_bal, 4),
                        "val_uncertain_error_rate": round(unc_err, 4),
                    },
                )

    if best is None:
        return 0.65, 0.20, {"val_uncertain_rate": float(np.mean((max_p < 0.65) | (margin < 0.20)))}
    return best


def main():
    t0 = time.time()
    torch.set_num_threads(min(10, os.cpu_count() or 4))
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_data, val_data, _ = _load_or_extract_features()

    # Standardize forensic features using TRAIN split ONLY
    tr_for = train_data["forensic"].float().numpy()
    for_mean = np.mean(tr_for, axis=0).astype(np.float32)
    for_std = np.std(tr_for, axis=0).astype(np.float32)
    for_std = np.where(for_std < 1e-6, 1.0, for_std).astype(np.float32)

    def _scale_for(t: torch.Tensor) -> torch.Tensor:
        s = (t.float() - torch.from_numpy(for_mean)) / torch.from_numpy(for_std)
        return torch.clamp(s, -8.0, 8.0)

    tr_ds = TensorDataset(
        train_data["clip"].float(),
        train_data["dino"].float(),
        _scale_for(train_data["forensic"]),
        train_data["meta"].float(),
        train_data["y"].long(),
        train_data["y_sub"].long(),
    )
    va_clip = val_data["clip"].float()
    va_dino = val_data["dino"].float()
    va_for = _scale_for(val_data["forensic"])
    va_meta = val_data["meta"].float()
    va_y = val_data["y"].long()

    # Class weights (inverse frequency)
    y_counts = Counter(train_data["y"].tolist())
    total_tr = sum(y_counts.values())
    cls_weights = torch.tensor(
        [total_tr / (len(CLASS_NAMES) * max(1, y_counts.get(i, 1))) for i in range(len(CLASS_NAMES))],
        dtype=torch.float32,
    )
    print(f"\n[train] Samples: train={len(tr_ds)} (clean+aug), val={len(va_y)}")
    print(f"[train] Class counts: {dict(y_counts)} | weights: {cls_weights.tolist()}")

    model = DeepGuardForensicNet(
        clip_dim=CLIP_DUAL_DIM,
        dino_dim=DINO_DUAL_DIM,
        forensic_dim=FORENSIC_FEATURE_DIM,
        meta_dim=META_DIM,
        hidden_dim=256,
        dropout=0.35,
        num_classes=len(CLASS_NAMES),
        num_subcategories=len(SUBCATEGORY_NAMES),
    )

    train_loader = DataLoader(tr_ds, batch_size=128, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    crit_main = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    crit_sub = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_f1 = -1.0
    best_state = None
    patience = 7
    bad_epochs = 0

    print("\n[train] Starting DeepGuardForensicNet training...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bc, bd, bf, bm, by, bsub in train_loader:
            # Subtle embedding noise regularization for better out-of-distribution generalization
            bc_n = bc + 0.02 * torch.randn_like(bc)
            bd_n = bd + 0.02 * torch.randn_like(bd)
            bf_n = bf + 0.03 * torch.randn_like(bf)

            optimizer.zero_grad()
            out = model(bc_n, bd_n, bf_n, bm)
            loss_main = crit_main(out["logits_3"], by)
            loss_sub = crit_sub(out["logits_sub"], bsub)
            loss = loss_main + 0.30 * loss_sub
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)

        scheduler.step()
        avg_loss = total_loss / len(tr_ds)

        model.eval()
        with torch.inference_mode():
            va_out = model(va_clip, va_dino, va_for, va_meta)
            va_logits = va_out["logits_3"]
            va_preds = torch.argmax(va_logits, dim=-1).numpy()
            va_y_np = va_y.numpy()
            va_f1 = float(f1_score(va_y_np, va_preds, average="macro"))
            va_bal = float(balanced_accuracy_score(va_y_np, va_preds))
            va_acc = float(np.mean(va_preds == va_y_np))

        marker = ""
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            marker = " *BEST*"
        else:
            bad_epochs += 1

        print(f"  Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | val_acc={va_acc:.4f} | val_bal={va_bal:.4f} | val_macro_f1={va_f1:.4f}{marker}")
        if bad_epochs >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

    model.load_state_dict(best_state)
    model.eval()

    # Calibration: fit temperature scalar on validation logits
    with torch.inference_mode():
        va_logits = model(va_clip, va_dino, va_for, va_meta)["logits_3"]
        probs_before = F.softmax(va_logits, dim=-1).numpy()

    temp_val = _fit_temperature(va_logits, va_y)
    model.temperature.fill_(temp_val)

    with torch.inference_mode():
        probs_after = F.softmax(va_logits / temp_val, dim=-1).numpy()

    ece_before = _expected_calibration_error(probs_before, va_y.numpy())
    ece_after = _expected_calibration_error(probs_after, va_y.numpy())
    print(f"\n[calibration] Optimal temperature T={temp_val:.3f} | Val ECE: {ece_before:.4f} -> {ece_after:.4f}")

    # Tune UNCERTAIN thresholds on calibrated validation probabilities
    tau_conf, tau_margin, unc_stats = _tune_uncertain_thresholds(probs_after, va_y.numpy())
    print(f"[uncertainty] tau_conf={tau_conf:.3f}, tau_margin={tau_margin:.3f} | {unc_stats}")

    # Save complete checkpoint
    ckpt = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "class_names": CLASS_NAMES,
        "subcategory_names": SUBCATEGORY_NAMES,
        "forensic_scaler_mean": for_mean,
        "forensic_scaler_std": for_std,
        "temperature": temp_val,
        "tau_conf": tau_conf,
        "tau_margin": tau_margin,
        "clip_model_id": CLIP_MODEL_ID,
        "dino_model_id": DINO_MODEL_ID,
        "val_metrics": {
            "best_val_macro_f1": round(best_f1, 4),
            "val_ece_before": round(ece_before, 4),
            "val_ece_after": round(ece_after, 4),
            **unc_stats,
        },
    }
    torch.save(ckpt, CKPT_PATH)
    print(f"\nSaved checkpoint: {CKPT_PATH} ({os.path.getsize(CKPT_PATH)/1e6:.2f} MB)")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
