"""PyTorch vision backbone extractor (SigLIP/CLIP + DINOv2) and gated multi-modal forensics classifier."""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure HF cache stays on D: before importing transformers
from forensics import CLASS_NAMES, CLIP_MODEL_ID, DINO_MODEL_ID, HF_CACHE_DIR, SUBCATEGORY_NAMES
from forensics.signals import FORENSIC_FEATURE_DIM

os.environ.setdefault("HF_HOME", HF_CACHE_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(1, 1, 3)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 1, 3)

SIGLIP_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 1, 3)
SIGLIP_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 1, 3)

DINO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
DINO_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

CLIP_SINGLE_DIM = 768
DINO_SINGLE_DIM = 384
CLIP_DUAL_DIM = CLIP_SINGLE_DIM * 3  # [face, full, |face-full|]
DINO_DUAL_DIM = DINO_SINGLE_DIM * 3  # [face, full, |face-full|]
META_DIM = 4  # [has_face, face_area_ratio, log_sharpness_norm, min_dim_norm]


def _is_siglip(model_id: str) -> bool:
    return "siglip" in model_id.lower()


def _preprocess_batch(bgr_images: List[np.ndarray], mean: np.ndarray, std: np.ndarray, size: int = 224) -> torch.Tensor:
    arr = np.empty((len(bgr_images), 3, size, size), dtype=np.float32)
    for i, bgr in enumerate(bgr_images):
        if bgr.shape[0] != size or bgr.shape[1] != size:
            bgr = cv2.resize(
                bgr,
                (size, size),
                interpolation=cv2.INTER_AREA if max(bgr.shape[:2]) > size else cv2.INTER_CUBIC,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - mean) / std
        arr[i] = norm.transpose(2, 0, 1)
    return torch.from_numpy(arr)


def load_vision_backbones(
    primary_model_id: str = CLIP_MODEL_ID,
    dino_model_id: str = DINO_MODEL_ID,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> Tuple[nn.Module, nn.Module, int, int, bool]:
    """Load SigLIP or CLIP vision encoder + DINOv2 encoder with automatic online fallback.

    Returns: (primary_model, dino_model, primary_dim, dino_dim, is_siglip)
    """
    is_siglip = _is_siglip(primary_model_id)
    PrimaryCls = SiglipVisionModel if is_siglip else CLIPVisionModel
    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    def _load(cls, model_id: str):
        if local_files_only:
            try:
                return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
            except Exception as exc:
                print(f"[model] Local cache miss for {model_id} ({exc}); downloading into {cache_dir or 'default cache'}...")
        return cls.from_pretrained(model_id, **kwargs)

    primary = _load(PrimaryCls, primary_model_id)
    dino = _load(AutoModel, dino_model_id)

    primary_dim = int(primary.config.hidden_size)
    dino_dim = int(dino.config.hidden_size)
    return primary, dino, primary_dim, dino_dim, is_siglip


def pool_primary_features(primary_out, is_siglip: bool) -> torch.Tensor:
    if hasattr(primary_out, "pooler_output") and primary_out.pooler_output is not None:
        return primary_out.pooler_output.float()
    # Fallback mean pool if a variant lacks pooler_output
    return primary_out.last_hidden_state.float().mean(dim=1)


def pool_dino_features(dino_out) -> torch.Tensor:
    tokens = dino_out.last_hidden_state.float()
    cls_tok = tokens[:, 0, :]
    patch_mean = tokens[:, 1:, :].mean(dim=1)
    return 0.5 * (cls_tok + patch_mean)


def _remap_dino_keys(state: Dict[str, torch.Tensor], target_keys: set) -> Dict[str, torch.Tensor]:
    """Handle DINOv2 attention naming differences across transformers versions."""
    pairs = [
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
    ]
    remapped = {}
    for k, v in state.items():
        if k in target_keys:
            remapped[k] = v
            continue
        new_k = k
        for src, dst in pairs:
            if src in k and k.replace(src, dst) in target_keys:
                new_k = k.replace(src, dst)
                break
            if dst in k and k.replace(dst, src) in target_keys:
                new_k = k.replace(dst, src)
                break
        remapped[new_k] = v
    return remapped


def load_finetuned_backbone_weights(
    primary: nn.Module,
    dino: nn.Module,
    finetuned_state: Optional[Dict[str, Dict[str, torch.Tensor]]],
) -> None:
    """Apply optional partial fine-tuned backbone weights saved from Colab GPU training."""
    if not finetuned_state:
        return
    if "primary" in finetuned_state and finetuned_state["primary"]:
        missing, unexpected = primary.load_state_dict(finetuned_state["primary"], strict=False)
        print(f"[model] Loaded fine-tuned primary backbone layers ({len(finetuned_state['primary'])} tensors, unexpected={len(unexpected)})")
    if "dino" in finetuned_state and finetuned_state["dino"]:
        dino_sd = _remap_dino_keys(finetuned_state["dino"], set(dino.state_dict().keys()))
        missing, unexpected = dino.load_state_dict(dino_sd, strict=False)
        print(f"[model] Loaded fine-tuned DINOv2 backbone layers ({len(dino_sd)} tensors, unexpected={len(unexpected)})")


class BackboneExtractor:
    """CPU/GPU dual-view feature extractor supporting SigLIP/CLIP + DINOv2 (base/small/large)."""

    def __init__(
        self,
        clip_model_id: str = CLIP_MODEL_ID,
        dino_model_id: str = DINO_MODEL_ID,
        device: str = "cpu",
        local_files_only: bool = False,
        backbone_finetuned_state_dict: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(10, os.cpu_count() or 4))

        cache_hub = os.path.join(HF_CACHE_DIR, "hub")
        print(f"[BackboneExtractor] Loading {clip_model_id} + {dino_model_id} (cache={cache_hub})...")
        self.clip, self.dino, self.primary_dim, self.dino_dim, self.is_siglip = load_vision_backbones(
            primary_model_id=clip_model_id,
            dino_model_id=dino_model_id,
            cache_dir=cache_hub,
            local_files_only=local_files_only,
        )
        load_finetuned_backbone_weights(self.clip, self.dino, backbone_finetuned_state_dict)

        self.clip = self.clip.to(self.device).eval()
        self.dino = self.dino.to(self.device).eval()
        self.primary_mean = SIGLIP_MEAN if self.is_siglip else CLIP_MEAN
        self.primary_std = SIGLIP_STD if self.is_siglip else CLIP_STD

        for p in self.clip.parameters():
            p.requires_grad_(False)
        for p in self.dino.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def encode_single_views(self, bgr_images: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Encode a batch of 224x224 BGR images -> (primary_feats [N,D1], dino_feats [N,D2])."""
        if not bgr_images:
            return (
                np.zeros((0, self.primary_dim), dtype=np.float32),
                np.zeros((0, self.dino_dim), dtype=np.float32),
            )
        p_in = _preprocess_batch(bgr_images, self.primary_mean, self.primary_std, size=224).to(self.device)
        d_in = _preprocess_batch(bgr_images, DINO_MEAN, DINO_STD, size=224).to(self.device)

        p_vec = pool_primary_features(self.clip(pixel_values=p_in), self.is_siglip).cpu().numpy()
        d_vec = pool_dino_features(self.dino(pixel_values=d_in)).cpu().numpy()
        return p_vec, d_vec

    @torch.inference_mode()
    def encode_dual_batch(
        self,
        face_imgs: List[np.ndarray],
        full_imgs: List[np.ndarray],
        has_face_flags: List[bool],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode dual views, running backbones only once when has_face is False."""
        c_full, d_full = self.encode_single_views(full_imgs)

        face_indices = [i for i, flag in enumerate(has_face_flags) if flag]
        c_face = c_full.copy()
        d_face = d_full.copy()
        if face_indices:
            sub_faces = [face_imgs[i] for i in face_indices]
            cf_sub, df_sub = self.encode_single_views(sub_faces)
            for k, idx in enumerate(face_indices):
                c_face[idx] = cf_sub[k]
                d_face[idx] = df_sub[k]

        clip_dual = np.concatenate([c_face, c_full, np.abs(c_face - c_full)], axis=1).astype(np.float32)
        dino_dual = np.concatenate([d_face, d_full, np.abs(d_face - d_full)], axis=1).astype(np.float32)
        return clip_dual, dino_dual


class _ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepGuardForensicNet(nn.Module):
    """Multi-modal gated-attention classifier fusing SigLIP/CLIP, DINOv2, and classical forensic features."""

    def __init__(
        self,
        clip_dim: int = CLIP_DUAL_DIM,
        dino_dim: int = DINO_DUAL_DIM,
        forensic_dim: int = FORENSIC_FEATURE_DIM,
        meta_dim: int = META_DIM,
        hidden_dim: int = 256,
        dropout: float = 0.35,
        num_classes: int = len(CLASS_NAMES),
        num_subcategories: int = len(SUBCATEGORY_NAMES),
    ):
        super().__init__()
        self.config = {
            "clip_dim": clip_dim,
            "dino_dim": dino_dim,
            "forensic_dim": forensic_dim,
            "meta_dim": meta_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "num_classes": num_classes,
            "num_subcategories": num_subcategories,
        }

        self.clip_enc = _ModalityEncoder(clip_dim, hidden_dim, dropout)
        self.dino_enc = _ModalityEncoder(dino_dim, hidden_dim, dropout)
        self.forensic_enc = _ModalityEncoder(forensic_dim + meta_dim, hidden_dim, dropout=dropout * 0.8)

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3 + meta_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 3),
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.85),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.85),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.res_norm = nn.LayerNorm(hidden_dim)

        self.head_3 = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )
        self.head_sub = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_subcategories),
        )

        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        clip_vec: torch.Tensor,
        dino_vec: torch.Tensor,
        forensic_vec: torch.Tensor,
        meta_vec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        hc = self.clip_enc(clip_vec)
        hd = self.dino_enc(dino_vec)
        hf = self.forensic_enc(torch.cat([forensic_vec, meta_vec], dim=-1))

        gate_in = torch.cat([hc, hd, hf, meta_vec], dim=-1)
        weights = F.softmax(self.gate(gate_in), dim=-1)

        stacked = torch.stack([hc, hd, hf], dim=1)
        weighted_sum = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        concat = torch.cat([weighted_sum, 0.5 * (hc + hd) + 0.5 * hf], dim=-1)
        h = self.fuse_proj(concat)
        h = self.res_norm(h + self.res_block(h))

        logits_3 = self.head_3(h)
        logits_sub = self.head_sub(h)
        return {
            "logits_3": logits_3,
            "logits_sub": logits_sub,
            "modality_weights": weights,
        }
