"""End-to-end single-image inference engine for DeepGuard AI v3 web app."""

import base64
import os
import threading
import time
import urllib.request
from typing import Dict, List, Optional

import cv2
import numpy as np

from forensics import CLASS_NAMES, CLIP_MODEL_ID, DINO_MODEL_ID, HF_CACHE_DIR, SUBCATEGORY_NAMES

os.environ.setdefault("HF_HOME", HF_CACHE_DIR)

import torch
import torch.nn.functional as F

from forensics.face_utils import detect_and_crop_dual, preload_face_detector
from forensics.model import BackboneExtractor, DeepGuardForensicNet, _remap_dino_keys
from forensics.signals import extract_forensic_features

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = os.path.join(PROJECT_ROOT, "ai_model", "deepguard_forensic_v3.pt")
RETOUCH_CKPT = os.path.join(PROJECT_ROOT, "ai_model", "deepguard_retouch_v5.pt")
RELEASE_BASE_URL = "https://github.com/Mahadkhan221/DeepGuard-AI/releases/download/v1.0"
RETOUCH_AI_OVERRIDE = 0.80
RETOUCH_JOINT_LOW = 0.70
PRIMARY_REAL_CONFIDENT = 0.80
RETOUCH_UNCERTAIN_LOW = 0.77


def _ensure_checkpoint(path: str) -> bool:
    """Auto-download a missing model checkpoint from the GitHub v1.0 Release."""
    if os.path.isfile(path) and os.path.getsize(path) > 1024 * 1024:
        return True
    fname = os.path.basename(path)
    if fname not in ("deepguard_forensic_v3.pt", "deepguard_retouch_v5.pt"):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"{RELEASE_BASE_URL}/{fname}"
    print(f"[DeepGuardAnalyzer] Downloading {fname} from GitHub Release v1.0...")
    tmp_path = path + ".download"
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, path)
        print(f"[DeepGuardAnalyzer] Downloaded {fname} ({os.path.getsize(path)/1e6:.1f} MB)")
        return True
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"[DeepGuardAnalyzer] Could not auto-download {fname}: {exc}")
        return False


def _encode_data_uri(bgr: np.ndarray, ext: str = ".jpg", quality: int = 86) -> str:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        return ""
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _human_subcategory(subcat: str) -> str:
    mapping = {
        "real_ffpp": "Authentic Face (Video/Portrait)",
        "real_photo": "Authentic Photograph",
        "Deepfakes": "Deepfakes (Autoencoder Face Swap)",
        "Face2Face": "Face2Face (Facial Reenactment)",
        "FaceShifter": "FaceShifter (High-Fidelity Swap)",
        "FaceSwap": "FaceSwap (3D Graphics Swap)",
        "NeuralTextures": "NeuralTextures (Neural Rendering)",
        "ai_edited": "AI-Edited / Inpainted Image",
        "ai_generated": "AI-Generated Synthetic Image",
    }
    return mapping.get(subcat, subcat)


def _build_evidence_summary(
    final_result: str,
    raw_pred: str,
    has_face: bool,
    faces_detected: int,
    metrics: Dict[str, float],
    mod_weights: Dict[str, float],
    is_uncertain: bool,
    uncertainty_reason: Optional[str],
    orig_size: tuple,
) -> List[str]:
    notes: List[str] = []
    w, h = orig_size
    if has_face:
        notes.append(f"Dual-view scan active: {faces_detected} face(s) detected; analyzed context-padded face crop + full frame ({w}x{h}px).")
    else:
        notes.append(f"Full-image scan fallback: no face detected; analyzed full scene ({w}x{h}px) for AI-edit and synthetic cues.")

    if is_uncertain and uncertainty_reason:
        notes.append(f"Decision flagged UNCERTAIN: {uncertainty_reason}.")

    ela_r = metrics.get("ela_face_bg_ratio", 1.0)
    if has_face and (ela_r > 1.35 or ela_r < 0.72):
        notes.append(f"ELA compression mismatch detected between face and background (ratio {ela_r:.2f}).")
    else:
        notes.append(f"ELA residual mean (Q90): {metrics.get('ela_mean_q90', 0):.2f} (p99: {metrics.get('ela_p99_q90', 0):.2f}).")

    noise_r = metrics.get("noise_face_bg_ratio", 1.0)
    if has_face and (noise_r > 1.35 or noise_r < 0.72):
        notes.append(f"Sensor/high-pass noise inconsistency between face and background (ratio {noise_r:.2f}).")
    else:
        notes.append(f"High-pass noise energy: {metrics.get('noise_level', 0):.2f}; FFT high/low ratio: {metrics.get('fft_high_low_ratio', 0):.2f}.")

    top_mod = max(mod_weights.items(), key=lambda kv: kv[1])
    notes.append(
        f"Modality gating weights — Vision-A: {mod_weights['clip']*100:.1f}%, "
        f"DINOv2: {mod_weights['dinov2']*100:.1f}%, Forensics: {mod_weights['forensic']*100:.1f}% "
        f"(dominant: {top_mod[0].upper()})."
    )

    if final_result == "REAL":
        notes.append("No strong deepfake blending or synthetic generation artifacts exceeded decision thresholds.")
    elif final_result == "DEEPFAKE":
        notes.append("Facial boundary, texture, or representation cues align with face-manipulation patterns.")
    elif final_result == "AI_EDITED":
        notes.append("Frequency, texture, or semantic cues align with AI-edited, inpainted, or AI-generated imagery.")
    else:
        notes.append(f"Closest raw class was {raw_pred}, but evidence strength/margin was below calibration thresholds.")
    return notes


class DeepGuardAnalyzer:
    """Thread-safe lazy/eager loader for DeepGuard AI v3 PyTorch forensics pipeline."""

    def __init__(self, ckpt_path: str = DEFAULT_CKPT, device: str = "cpu"):
        if not os.path.isfile(ckpt_path):
            _ensure_checkpoint(ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        self.ckpt_path = ckpt_path
        self.device = device

        preload_face_detector()

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.class_names: List[str] = ckpt.get("class_names", CLASS_NAMES)
        self.subcat_names: List[str] = ckpt.get("subcategory_names", SUBCATEGORY_NAMES)
        self.temperature: float = float(ckpt.get("temperature", 1.0))
        self.tau_conf: float = float(ckpt.get("tau_conf", 0.65))
        self.tau_margin: float = float(ckpt.get("tau_margin", 0.20))
        self.for_mean: np.ndarray = ckpt["forensic_scaler_mean"].astype(np.float32)
        self.for_std: np.ndarray = ckpt["forensic_scaler_std"].astype(np.float32)

        clip_id = ckpt.get("clip_model_id", CLIP_MODEL_ID)
        dino_id = ckpt.get("dino_model_id", DINO_MODEL_ID)
        ft_state = ckpt.get("backbone_finetuned_state_dict", None)
        self.model_label = f"{clip_id.split('/')[-1]} + {dino_id.split('/')[-1]} + Forensics"
        self.extractor = BackboneExtractor(
            clip_model_id=clip_id,
            dino_model_id=dino_id,
            device=device,
            local_files_only=True,
            backbone_finetuned_state_dict=ft_state,
        )

        self.model = DeepGuardForensicNet(**ckpt["model_config"])
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        # Optional Facial Retouching / Makeup / Slimming Specialist (v5) sharing the frozen base backbones
        self._infer_lock = threading.Lock()
        self.has_retouch_specialist = False
        self._primary_ft_state = ft_state
        if os.path.abspath(ckpt_path) == os.path.abspath(DEFAULT_CKPT) and _ensure_checkpoint(RETOUCH_CKPT):
            try:
                rckpt = torch.load(RETOUCH_CKPT, map_location="cpu", weights_only=False)
                self._retouch_ft_state = rckpt.get("backbone_finetuned_state_dict", None)
                self._retouch_for_mean = rckpt["forensic_scaler_mean"].astype(np.float32)
                self._retouch_for_std = rckpt["forensic_scaler_std"].astype(np.float32)
                self._retouch_temp = float(rckpt.get("temperature", 1.0))
                self.retouch_model = DeepGuardForensicNet(**rckpt["model_config"])
                self.retouch_model.load_state_dict(rckpt["model_state_dict"])
                self.retouch_model.eval()
                if self._retouch_ft_state and "dino" in self._retouch_ft_state:
                    self._retouch_ft_state = {
                        "primary": self._retouch_ft_state.get("primary", {}),
                        "dino": _remap_dino_keys(self._retouch_ft_state["dino"], set(self.extractor.dino.state_dict().keys())),
                    }
                if self._primary_ft_state and "dino" in self._primary_ft_state:
                    self._primary_ft_state = {
                        "primary": self._primary_ft_state.get("primary", {}),
                        "dino": _remap_dino_keys(self._primary_ft_state["dino"], set(self.extractor.dino.state_dict().keys())),
                    }
                self.has_retouch_specialist = True
                print(
                    f"[DeepGuardAnalyzer] Loaded v5 Facial Retouching Specialist "
                    f"(T={self._retouch_temp:.3f}, override>={RETOUCH_AI_OVERRIDE*100:.0f}%)"
                )
            except Exception as exc:
                print(f"[DeepGuardAnalyzer] Retouch specialist unavailable: {exc}")

        if self.has_retouch_specialist:
            self.model_label = f"{clip_id.split('/')[-1]} + {dino_id.split('/')[-1]} + Retouch Specialist"
        print(
            f"[DeepGuardAnalyzer] Ready | T={self.temperature:.3f}, "
            f"tau_conf={self.tau_conf:.3f}, tau_margin={self.tau_margin:.3f}, "
            f"retouch_fusion={self.has_retouch_specialist}"
        )

    def _run_retouch_specialist(
        self,
        face_img: np.ndarray,
        full_img: np.ndarray,
        has_face: bool,
        fvec_cls: np.ndarray,
        meta: np.ndarray,
    ) -> np.ndarray:
        """Swap only the 4 fine-tuned backbone blocks in-place to save ~650 MB RAM, then restore primary."""
        with self._infer_lock:
            try:
                if self._retouch_ft_state:
                    self.extractor.clip.load_state_dict(self._retouch_ft_state["primary"], strict=False)
                    self.extractor.dino.load_state_dict(self._retouch_ft_state["dino"], strict=False)
                c_dual, d_dual = self.extractor.encode_dual_batch([face_img], [full_img], [has_face])
                f_sc = np.clip((fvec_cls - self._retouch_for_mean) / self._retouch_for_std, -8.0, 8.0).astype(np.float32)
                with torch.inference_mode():
                    out = self.retouch_model(
                        torch.from_numpy(c_dual).float(),
                        torch.from_numpy(d_dual).float(),
                        torch.from_numpy(f_sc).unsqueeze(0),
                        torch.from_numpy(meta).unsqueeze(0),
                    )
                    probs = F.softmax(out["logits_3"] / self._retouch_temp, dim=-1)[0].numpy()
                return probs
            finally:
                if self._primary_ft_state:
                    self.extractor.clip.load_state_dict(self._primary_ft_state["primary"], strict=False)
                    self.extractor.dino.load_state_dict(self._primary_ft_state["dino"], strict=False)

    def analyze_image(self, image_path: str) -> Dict:
        t0 = time.time()
        bgr = cv2.imread(image_path)
        if bgr is None or bgr.size == 0:
            raise ValueError("Could not decode image file.")

        orig_h, orig_w = bgr.shape[:2]
        orig_min_dim = min(orig_w, orig_h)
        gray_std = float(np.std(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))

        dual = detect_and_crop_dual(bgr, out_size=224, pad_scale=1.45, conf_thresh=0.5)
        has_face = bool(dual["has_face"])
        face_box = dual["face_box"]
        ctx_box = dual["context_box"]
        faces_detected = int(dual["faces_detected"])

        # Forensic features & crisp UI visual evidence maps
        fvec, metrics, visuals = extract_forensic_features(
            bgr, face_box=face_box, context_box=ctx_box, return_visuals=True
        )
        # Match training distribution: extract classifier forensic vector from 224x224 view
        fvec_cls, metrics_cls, _ = extract_forensic_features(
            dual["face_img"] if has_face else dual["full_img"], return_visuals=False
        )
        # Keep full-image face-vs-bg ratios for reporting
        metrics_out = dict(metrics_cls)
        metrics_out["ela_face_bg_ratio"] = metrics["ela_face_bg_ratio"]
        metrics_out["noise_face_bg_ratio"] = metrics["noise_face_bg_ratio"]
        metrics_out["sharpness_face_ratio"] = metrics["sharpness_face_ratio"]

        # Backbone embeddings (single pass if no face!)
        with self._infer_lock:
            c_dual, d_dual = self.extractor.encode_dual_batch(
                [dual["face_img"]], [dual["full_img"]], [has_face]
            )

        f_scaled = np.clip((fvec_cls - self.for_mean) / self.for_std, -8.0, 8.0).astype(np.float32)
        meta = np.array(
            [
                1.0 if has_face else 0.0,
                float(dual["face_area_ratio"]),
                float(np.clip(metrics_cls["sharpness_score"] / 8.0, 0.0, 2.0)),
                float(np.clip(orig_min_dim / 1024.0, 0.0, 2.0)),
            ],
            dtype=np.float32,
        )

        with torch.inference_mode():
            out = self.model(
                torch.from_numpy(c_dual).float(),
                torch.from_numpy(d_dual).float(),
                torch.from_numpy(f_scaled).unsqueeze(0),
                torch.from_numpy(meta).unsqueeze(0),
            )
            probs = F.softmax(out["logits_3"] / self.temperature, dim=-1)[0].numpy()
            sub_probs = F.softmax(out["logits_sub"], dim=-1)[0].numpy()
            mw = out["modality_weights"][0].numpy()

        sorted_idx = np.argsort(probs)[::-1]
        top1_idx, top2_idx = int(sorted_idx[0]), int(sorted_idx[1])
        top1_p, top2_p = float(probs[top1_idx]), float(probs[top2_idx])
        margin = top1_p - top2_p
        raw_pred = self.class_names[top1_idx]

        # Quality guard + calibrated uncertainty rule
        is_uncertain = False
        uncertainty_reason: Optional[str] = None
        if orig_min_dim < 64:
            is_uncertain = True
            uncertainty_reason = f"Image resolution too low ({orig_w}x{orig_h}px; minimum 64px recommended)"
        elif gray_std < 6.0:
            is_uncertain = True
            uncertainty_reason = "Image is nearly uniform/blank and lacks usable forensic texture"
        elif top1_p < self.tau_conf:
            is_uncertain = True
            uncertainty_reason = f"Calibrated confidence ({top1_p*100:.1f}%) below threshold ({self.tau_conf*100:.1f}%)"
        elif margin < self.tau_margin:
            is_uncertain = True
            uncertainty_reason = (
                f"Conflicting class scores ({raw_pred} vs {self.class_names[top2_idx]} "
                f"margin {margin*100:.1f}% < {self.tau_margin*100:.1f}%)"
            )

        final_result = "UNCERTAIN" if is_uncertain else raw_pred

        # Best subcategory hint aligned with raw predicted class
        allowed_sub = {
            "REAL": {"real_ffpp", "real_photo"},
            "DEEPFAKE": {"Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"},
            "AI_EDITED": {"ai_edited", "ai_generated"},
        }[raw_pred]
        best_sub = max(
            ((self.subcat_names[i], float(sub_probs[i])) for i in range(len(self.subcat_names)) if self.subcat_names[i] in allowed_sub),
            key=lambda kv: kv[1],
        )
        sub_hint_dict = {
            "code": best_sub[0],
            "label": _human_subcategory(best_sub[0]),
            "score": round(best_sub[1] * 100.0, 2),
        }

        # Dual-Specialist Late Fusion: check v5 Facial Retouching / Makeup / Slimming Specialist
        retouch_note: Optional[str] = None
        if self.has_retouch_specialist and has_face and raw_pred != "DEEPFAKE" and final_result != "AI_EDITED":
            p_v4_real = float(probs[0])
            r_probs = self._run_retouch_specialist(dual["face_img"], dual["full_img"], has_face, fvec_cls, meta)
            p_retouch_ai = float(r_probs[2])
            metrics_out["retouch_specialist_prob"] = round(p_retouch_ai * 100.0, 2)
            joint_hit = (p_retouch_ai >= RETOUCH_JOINT_LOW) and (p_v4_real < PRIMARY_REAL_CONFIDENT)
            if p_retouch_ai >= RETOUCH_AI_OVERRIDE or joint_hit:
                probs = r_probs
                sorted_idx = np.argsort(probs)[::-1]
                top1_idx, top2_idx = int(sorted_idx[0]), int(sorted_idx[1])
                top1_p, top2_p = float(probs[top1_idx]), float(probs[top2_idx])
                margin = top1_p - top2_p
                raw_pred = "AI_EDITED"
                final_result = "AI_EDITED"
                is_uncertain = False
                uncertainty_reason = None
                sub_hint_dict = {
                    "code": "ai_retouch",
                    "label": "AI Facial Retouch / Makeup / Slimming Edit",
                    "score": round(p_retouch_ai * 100.0, 2),
                }
                if joint_hit and p_retouch_ai < RETOUCH_AI_OVERRIDE:
                    retouch_note = (
                        f"Joint fusion triggered AI_EDITED: primary REAL confidence was uncertain "
                        f"({p_v4_real*100:.1f}% < {PRIMARY_REAL_CONFIDENT*100:.0f}%) while facial-retouching "
                        f"specialist flagged {p_retouch_ai*100:.1f}% AI_EDITED (>= {RETOUCH_JOINT_LOW*100:.0f}%)."
                    )
                else:
                    retouch_note = (
                        f"Facial-retouching specialist (v5) detected strong makeup/beauty/retouching edits "
                        f"({p_retouch_ai*100:.1f}% AI_EDITED >= {RETOUCH_AI_OVERRIDE*100:.0f}% threshold)."
                    )
            elif p_retouch_ai >= RETOUCH_UNCERTAIN_LOW and final_result == "REAL":
                final_result = "UNCERTAIN"
                is_uncertain = True
                uncertainty_reason = (
                    f"Branch disagreement: primary model predicted REAL while facial-retouching specialist "
                    f"flagged moderate retouching cues ({p_retouch_ai*100:.1f}%)"
                )
                retouch_note = uncertainty_reason
            else:
                retouch_note = (
                    f"Facial-retouching specialist (v5) checked face: {p_retouch_ai*100:.1f}% AI_EDITED "
                    f"(below {RETOUCH_AI_OVERRIDE*100:.0f}% override threshold)."
                )

        mod_weights = {
            "clip": round(float(mw[0]), 4),
            "dinov2": round(float(mw[1]), 4),
            "forensic": round(float(mw[2]), 4),
        }

        probs_pct = {
            "REAL": round(float(probs[0]) * 100.0, 2),
            "DEEPFAKE": round(float(probs[1]) * 100.0, 2),
            "AI_EDITED": round(float(probs[2]) * 100.0, 2),
        }

        evidence_summary = _build_evidence_summary(
            final_result=final_result,
            raw_pred=raw_pred,
            has_face=has_face,
            faces_detected=faces_detected,
            metrics=metrics_out,
            mod_weights=mod_weights,
            is_uncertain=is_uncertain,
            uncertainty_reason=uncertainty_reason,
            orig_size=(orig_w, orig_h),
        )
        if retouch_note:
            evidence_summary.insert(1, retouch_note)

        visual_evidence = {
            "annotated_image": _encode_data_uri(visuals["annotated_image"], ".jpg", 86),
            "ela_heatmap": _encode_data_uri(visuals["ela_heatmap"], ".jpg", 86),
            "noise_map": _encode_data_uri(visuals["noise_map"], ".jpg", 86),
        }

        elapsed_ms = round((time.time() - t0) * 1000.0, 1)

        return {
            "message": "AI forensic analysis completed",
            "result": final_result,
            "raw_prediction": raw_pred,
            "is_uncertain": is_uncertain,
            "uncertainty_reason": uncertainty_reason,
            "confidence": round(top1_p * 100.0, 2),
            "margin": round(margin * 100.0, 2),
            "probabilities": probs_pct,
            "real_probability": probs_pct["REAL"],
            "deepfake_probability": probs_pct["DEEPFAKE"],
            "ai_edited_probability": probs_pct["AI_EDITED"],
            "subcategory_hint": sub_hint_dict,
            "faces_detected": faces_detected,
            "has_face": has_face,
            "analysis_mode": "dual_face_full" if has_face else "full_image_only",
            "detector": dual["detector"],
            "image_size": {"width": orig_w, "height": orig_h},
            "forensic_metrics": metrics_out,
            "modality_weights": mod_weights,
            "evidence_summary": evidence_summary,
            "visual_evidence": visual_evidence,
            "inference_ms": elapsed_ms,
            "model_version": f"DeepGuard v3 ({self.model_label})",
        }
