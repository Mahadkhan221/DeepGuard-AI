"""Held-out leak-free test evaluation for DeepGuard AI v3."""

import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from forensics import CLASS_NAMES, SUBCATEGORY_NAMES
from forensics.model import DeepGuardForensicNet

MANIFEST_DIR = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection", "manifests")
FEAT_DIR = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection", "features")
CKPT_PATH = os.path.join(PROJECT_ROOT, "ai_model", "deepguard_forensic_v3.pt")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
REPORT_TXT = os.path.join(REPORT_DIR, "evaluate_v3_multiclass.txt")
REPORT_JSON = os.path.join(REPORT_DIR, "evaluate_v3_multiclass.json")
CM_PNG = os.path.join(REPORT_DIR, "confusion_matrix_v3.png")


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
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


def _check_manifest_leakage() -> dict:
    groups = {}
    for sp in ("train", "val", "test"):
        p = os.path.join(MANIFEST_DIR, f"{sp}.csv")
        with open(p, "r", encoding="utf-8") as f:
            groups[sp] = {r["group_id"] for r in csv.DictReader(f)}
    return {
        "train_val_group_overlap": len(groups["train"] & groups["val"]),
        "train_test_group_overlap": len(groups["train"] & groups["test"]),
        "val_test_group_overlap": len(groups["val"] & groups["test"]),
    }


def _plot_confusion_matrix(cm: np.ndarray, class_names: list, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.YlGn)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="DeepGuard AI v3 - Test Confusion Matrix",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        row_sum = max(1, int(cm[i].sum()))
        for j in range(cm.shape[1]):
            pct = 100.0 * cm[i, j] / row_sum
            ax.text(
                j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center", va="center",
                color="black" if cm[i, j] > thresh else "#111111",
                fontsize=10, fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    class_names = ckpt["class_names"]
    subcat_names = ckpt["subcategory_names"]
    temp = float(ckpt["temperature"])
    tau_conf = float(ckpt["tau_conf"])
    tau_margin = float(ckpt["tau_margin"])
    for_mean = torch.from_numpy(ckpt["forensic_scaler_mean"]).float()
    for_std = torch.from_numpy(ckpt["forensic_scaler_std"]).float()

    model = DeepGuardForensicNet(**cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_data = torch.load(os.path.join(FEAT_DIR, "test_features.pt"), weights_only=True)
    te_clip = test_data["clip"].float()
    te_dino = test_data["dino"].float()
    te_for = torch.clamp((test_data["forensic"].float() - for_mean) / for_std, -8.0, 8.0)
    te_meta = test_data["meta"].float()
    y_true = test_data["y"].numpy()
    y_sub = test_data["y_sub"].numpy()

    with open(os.path.join(MANIFEST_DIR, "test.csv"), "r", encoding="utf-8") as f:
        test_rows = list(csv.DictReader(f))

    with torch.inference_mode():
        out = model(te_clip, te_dino, te_for, te_meta)
        logits = out["logits_3"]
        probs_raw = F.softmax(logits, dim=-1).numpy()
        probs_cal = F.softmax(logits / temp, dim=-1).numpy()
        mod_weights = out["modality_weights"].numpy()

    y_pred = np.argmax(probs_cal, axis=1)

    # Core 3-class metrics (forced prediction)
    overall_acc = float(np.mean(y_pred == y_true))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    clf_rep_str = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    clf_rep_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    # One-vs-rest ROC-AUC
    y_onehot = np.eye(len(class_names))[y_true]
    auc_macro = float(roc_auc_score(y_onehot, probs_cal, average="macro", multi_class="ovr"))
    auc_per_class = {
        class_names[i]: round(float(roc_auc_score(y_onehot[:, i], probs_cal[:, i])), 4)
        for i in range(len(class_names))
    }

    # Uncertainty-aware metrics
    top2 = np.sort(probs_cal, axis=1)[:, -2:]
    max_p = top2[:, 1]
    margin = top2[:, 1] - top2[:, 0]
    unc_mask = (max_p < tau_conf) | (margin < tau_margin)
    conf_mask = ~unc_mask
    unc_rate = float(np.mean(unc_mask))
    conf_acc = float(np.mean(y_pred[conf_mask] == y_true[conf_mask])) if np.any(conf_mask) else 0.0
    conf_bal_acc = float(balanced_accuracy_score(y_true[conf_mask], y_pred[conf_mask])) if np.any(conf_mask) else 0.0
    unc_err_rate = float(np.mean(y_pred[unc_mask] != y_true[unc_mask])) if np.any(unc_mask) else 0.0

    ece_raw = _ece(probs_raw, y_true)
    ece_cal = _ece(probs_cal, y_true)

    # Per-category recall (including breaking real_photo by source dataset)
    per_cat = {}
    for sc_idx, sc_name in enumerate(subcat_names):
        m = y_sub == sc_idx
        if not np.any(m):
            continue
        true_cls = int(np.bincount(y_true[m]).argmax())
        rec = float(np.mean(y_pred[m] == true_cls))
        u_rate = float(np.mean(unc_mask[m]))
        cm_row = np.bincount(y_pred[m], minlength=3).tolist()
        per_cat[sc_name] = {
            "true_class": class_names[true_cls],
            "count": int(np.sum(m)),
            "caught": int(np.sum(y_pred[m] == true_cls)),
            "recall": round(rec, 4),
            "uncertain_rate": round(u_rate, 4),
            "pred_counts_REAL_DF_AI": cm_row,
        }

    # Extra source breakdown for real_photo (MagicBrush vs RealArt)
    src_breakdown = {}
    for src in ("magicbrush", "hemg_aiart"):
        m = np.array([r["source_dataset"] == src and r["subcategory"] == "real_photo" for r in test_rows])
        if np.any(m):
            src_breakdown[f"real_photo ({src})"] = {
                "count": int(np.sum(m)),
                "recall": round(float(np.mean(y_pred[m] == 0)), 4),
                "uncertain_rate": round(float(np.mean(unc_mask[m])), 4),
            }

    # Face vs Non-face breakdown
    face_mask = np.array([int(r["has_face"]) == 1 for r in test_rows])
    noface_mask = ~face_mask
    face_acc = float(np.mean(y_pred[face_mask] == y_true[face_mask])) if np.any(face_mask) else 0.0
    noface_acc = float(np.mean(y_pred[noface_mask] == y_true[noface_mask])) if np.any(noface_mask) else 0.0

    leakage = _check_manifest_leakage()
    mean_mod_w = [round(float(x), 4) for x in np.mean(mod_weights, axis=0)]

    _plot_confusion_matrix(cm, class_names, CM_PNG)

    lines = [
        "=============================================================",
        "       DEEPGUARD AI v3 - HELD-OUT TEST EVALUATION REPORT     ",
        "=============================================================",
        f"Model checkpoint : {CKPT_PATH}",
        f"Backbones        : {ckpt['clip_model_id']} + {ckpt['dino_model_id']}",
        f"Calibration      : temperature T = {temp:.3f}",
        f"UNCERTAIN rule   : max_prob < {tau_conf:.3f} OR (p1 - p2) < {tau_margin:.3f}",
        "",
        "--- 1. LEAKAGE CHECK ---",
        f"train vs val group_id overlap  : {leakage['train_val_group_overlap']}",
        f"train vs test group_id overlap : {leakage['train_test_group_overlap']}",
        f"val vs test group_id overlap   : {leakage['val_test_group_overlap']}",
        "",
        "--- 2. FORCED 3-CLASS METRICS (REAL / DEEPFAKE / AI_EDITED) ---",
        f"Test samples        : {len(y_true)} (REAL={int((y_true==0).sum())}, DEEPFAKE={int((y_true==1).sum())}, AI_EDITED={int((y_true==2).sum())})",
        f"Overall Accuracy    : {overall_acc*100:.2f}%",
        f"Balanced Accuracy   : {bal_acc*100:.2f}%",
        f"Macro F1            : {macro_f1:.4f}",
        f"Weighted F1         : {weighted_f1:.4f}",
        f"Macro ROC-AUC (OvR) : {auc_macro:.4f}",
        f"Per-class ROC-AUC   : REAL={auc_per_class['REAL']:.4f}, DEEPFAKE={auc_per_class['DEEPFAKE']:.4f}, AI_EDITED={auc_per_class['AI_EDITED']:.4f}",
        "",
        "Confusion Matrix [rows=true REAL, DEEPFAKE, AI_EDITED | cols=pred]:",
        str(cm),
        "",
        clf_rep_str,
        "--- 3. PER-CATEGORY RECALL ---",
        f"{'Category':24s} {'True':10s} {'Caught':10s} {'Recall':9s} {'Uncert%':9s} {'[R, DF, AI]'}",
    ]
    for sc_name, info in per_cat.items():
        lines.append(
            f"{sc_name:24s} {info['true_class']:10s} {info['caught']:4d}/{info['count']:<5d} "
            f"{info['recall']*100:6.2f}%   {info['uncertain_rate']*100:6.2f}%   {info['pred_counts_REAL_DF_AI']}"
        )
    for k, info in src_breakdown.items():
        lines.append(f"  - {k:28s}: {info['recall']*100:6.2f}% (n={info['count']}, uncert={info['uncertain_rate']*100:.1f}%)")

    lines.extend([
        "",
        "--- 4. CALIBRATION & UNCERTAINTY METRICS ---",
        f"Test ECE (before T-scaling) : {ece_raw:.4f}",
        f"Test ECE (after  T-scaling) : {ece_cal:.4f}",
        f"UNCERTAIN rate              : {unc_rate*100:.2f}% ({int(unc_mask.sum())}/{len(y_true)})",
        f"Confident coverage          : {(1-unc_rate)*100:.2f}% ({int(conf_mask.sum())}/{len(y_true)})",
        f"Accuracy on CONFIDENT preds : {conf_acc*100:.2f}% (bal_acc={conf_bal_acc*100:.2f}%)",
        f"Error rate on UNCERTAIN     : {unc_err_rate*100:.2f}%",
        "",
        "--- 5. FACE vs FULL-IMAGE & MODALITY WEIGHTS ---",
        f"Accuracy (face detected, n={int(face_mask.sum())})   : {face_acc*100:.2f}%",
        f"Accuracy (full-image only, n={int(noface_mask.sum())}) : {noface_acc*100:.2f}%",
        f"Mean modality weights [CLIP, DINOv2, Forensic] : {mean_mod_w}",
        f"Confusion matrix plot saved : {CM_PNG}",
    ])

    report_text = "\n".join(lines) + "\n"
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_text)

    report_json = {
        "leakage": leakage,
        "overall_accuracy": round(overall_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(auc_macro, 4),
        "per_class_roc_auc": auc_per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": clf_rep_dict,
        "per_category": per_cat,
        "real_photo_source_breakdown": src_breakdown,
        "calibration": {
            "temperature": round(temp, 4),
            "ece_before": round(ece_raw, 4),
            "ece_after": round(ece_cal, 4),
        },
        "uncertainty": {
            "tau_conf": tau_conf,
            "tau_margin": tau_margin,
            "uncertain_rate": round(unc_rate, 4),
            "confident_coverage": round(1.0 - unc_rate, 4),
            "confident_accuracy": round(conf_acc, 4),
            "confident_balanced_accuracy": round(conf_bal_acc, 4),
            "uncertain_error_rate": round(unc_err_rate, 4),
        },
        "mean_modality_weights": {
            "clip": mean_mod_w[0],
            "dinov2": mean_mod_w[1],
            "forensic": mean_mod_w[2],
        },
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)

    print(report_text)
    print(f"Saved: {REPORT_TXT}")
    print(f"Saved: {REPORT_JSON}")


if __name__ == "__main__":
    main()
