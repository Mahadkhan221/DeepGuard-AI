# DeepGuard AI — Multi-Class Image Forensics (PyTorch, v4 + v5 Dual-Specialist)

Evidence-aware image forensics web app detecting **3 manipulation classes + calibrated `UNCERTAIN`**:
- **`REAL`** — authentic photographs and unmanipulated portraits
- **`DEEPFAKE`** — FaceForensics++ C23 face manipulations (`Deepfakes`, `Face2Face`, `FaceSwap`, `FaceShifter`, `NeuralTextures`)
- **`AI_EDITED`** — AI-inpainted/edited images (`MagicBrush`), modern AI-generated portraits (`Flux`, `Hemg`), and facial retouching/makeup edits (`FFHQ-Makeup-Blended`, `Photoshopped-faces`)
- **`UNCERTAIN`** — low-confidence, low-margin, low-resolution, or disagreeing-branch predictions

## Architecture (Zero Extra Backbone RAM)
- **Dual-View Vision Encoders**: `google/siglip-base-patch16-224` + `facebook/dinov2-base` (last 4 transformer blocks fine-tuned on Tesla T4 GPU), encoding `[face, full, |face - full|]`
- **Classical Forensics Branch (68 dims)**: Error Level Analysis (Q90/Q75), 2D FFT radial power spectrum & slope, SRM high-pass noise residuals, YCbCr chroma energy, sharpness, and JPEG blocking proxy
- **Dual-Specialist Late Fusion** (`forensics/inference.py`):
  - **Primary Engine (`v4`)**: `ai_model/deepguard_forensic_v3.pt` (general authenticity, FF++ deepfakes, Flux portraits, MagicBrush edits)
  - **Facial Retouching / Makeup Specialist (`v5`)**: `ai_model/deepguard_retouch_v5.pt` (shares frozen base layers in-place; overrides to `AI_EDITED` when `>= 80%`, or `>= 70%` when primary `REAL < 80%`; flags `UNCERTAIN` on moderate disagreement `77–80%`)
- **Face Detector**: OpenCV DNN SSD ResNet-10 (`ai_model/face_detector/`) with automatic Haar fallback and seamless **full-image scan mode** when no face is present

## Leak-Free Held-Out Test Results
| Model | Test Set | Overall Acc | Confident Acc | Balanced Acc | Macro ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline `EfficientNetB0 V2` | 4,484 | 40.90% | — | 57.53% | 0.6173 |
| **DeepGuard v4 (Primary)** | **2,714** | **88.21%** | **89.43%** | **87.93%** | **0.9730** |
| **DeepGuard v5 (Retouch Specialist)** | **3,178** | **86.88%** | **89.13%** | **86.53%** | **0.9704** |

Key recall highlights:
- **Flux portraits** (`flux_persona` / `flux_dev`): **100.00%** / **97.44–100.00%**
- **AI inpainting** (`MagicBrush`): **100.00%** (v4) / **99.17%** (v5)
- **Makeup edits** (`ffhq_makeup_edit`): **98.00%** (v5) · **Photoshopped faces**: **85.71%** (v5)
- **Real photos** (`ffhq_real` / `real_photo`): **99.33%** / **97.09%** (v4)
- **FF++ Deepfakes**: `Deepfakes` **96.7%**, `Face2Face` **90.0%**, `FaceSwap` **86.7–89.3%**, `FaceShifter` **80.7–84.0%**, `NeuralTextures` **62.7–64.7%**

## Quick Start (Clone & Run)
```bash
git clone https://github.com/Mahadkhan221/DeepGuard-AI.git
cd DeepGuard-AI
pip install -r requirements.txt
python website/app.py
```
Open **http://127.0.0.1:5000** in your browser and upload any `.jpg`, `.jpeg`, `.png`, or `.webp` image.

> **First run note**: Trained checkpoints (`deepguard_forensic_v3.pt`, `deepguard_retouch_v5.pt`) auto-download once from [GitHub Release v1.0](https://github.com/Mahadkhan221/DeepGuard-AI/releases/tag/v1.0), and base `google/siglip-base-patch16-224` + `facebook/dinov2-base` weights auto-cache into `ai_model/hf_cache/` for offline use afterward.

## Large Assets (`v1.0` Release)
- [`deepguard_forensic_v3.pt`](https://github.com/Mahadkhan221/DeepGuard-AI/releases/download/v1.0/deepguard_forensic_v3.pt) — DeepGuard v4 Primary Model (128.8 MB)
- [`deepguard_retouch_v5.pt`](https://github.com/Mahadkhan221/DeepGuard-AI/releases/download/v1.0/deepguard_retouch_v5.pt) — DeepGuard v5 Facial Retouch / Makeup Specialist (128.8 MB)
- [`deepguard_evaluation_dataset.zip`](https://github.com/Mahadkhan221/DeepGuard-AI/releases/download/v1.0/deepguard_evaluation_dataset.zip) — Full 12,250-sample leak-free evaluation dataset (286 MB)

## Included Datasets (for Evaluation & Reproduction)
- **`datasets/advanced_detection/`** (included): **12,250 leak-free images** (`train=7,700`, `val=2,250`, `test=2,300`) + CSV manifests (`manifests/train.csv`, `val.csv`, `test.csv`) covering:
  - **FaceForensics++ C23** (`original` + `Deepfakes`, `Face2Face`, `FaceShifter`, `FaceSwap`, `NeuralTextures`, strict `video_split_v3` group split)
  - **`osunlp/MagicBrush`** (`ai_edited` + `turn_index == 1` real photos)
  - **`Hemg/AI-Generated-vs-Real-Images-Datasets`** (`ai_generated` + `RealArt`)
- **Additional v4/v5 modern datasets** (streamed on-the-fly in Colab via `colab/cell_2b_v4_stream.py` and `colab/cell_2c_v5_retouch.py`):
  - `retowyss/Persona-Fluxed-10k-2608` (Flux 1024px portraits), `LukasT9/Flux-1-Dev-Images-1k`, `sayakpaul/OmniEdit-mini`, `bitmind/ffhq-256`
  - `youkoutyou/FFHQ-Makeup-Blended` (paired bare vs makeup-edited portraits), `LeeWlving/Photoshopped-faces`

## Folder Structure
```text
DeepGuard_AI_Final/
├── website/              # Flask backend (app.py) & UI (templates/, static/)
├── forensics/            # Face detection, ELA/FFT/SRM signals, model & v4+v5 fusion
├── ai_model/             # Trained v4 & v5 checkpoints + OpenCV DNN face detector
├── reports/              # Held-out evaluation reports & confusion matrices
├── colab/                # Google Colab T4 GPU training notebook & streaming scripts
├── datasets/             # 12,250 leak-free FF++, MagicBrush & Hemg images + manifests
├── scripts/              # Dataset prep, training, evaluation & webapp verification
├── demo_test_images/     # 10 clean held-out demo images (REAL, DEEPFAKE, AI_EDITED)
├── uploads/              # Runtime upload directory
├── requirements.txt      # Python dependencies
└── README.md             # Setup & results documentation
```
