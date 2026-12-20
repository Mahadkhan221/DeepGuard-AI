"""Multi-stage face detection and dual face + full-image preprocessing."""

import os
import threading
import urllib.request
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTOR_DIR = os.path.join(PROJECT_ROOT, "ai_model", "face_detector")
PROTOTXT_PATH = os.path.join(DETECTOR_DIR, "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(DETECTOR_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
)
CAFFEMODEL_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
    "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
)

_lock = threading.Lock()
_thread_local = threading.local()
_dnn_available: Optional[bool] = None
_haar_frontal = None
_haar_profile = None


def _ensure_dnn_models() -> bool:
    """Download OpenCV SSD ResNet-10 face detector files if missing."""
    os.makedirs(DETECTOR_DIR, exist_ok=True)
    ok = True
    for path, url in ((PROTOTXT_PATH, PROTOTXT_URL), (CAFFEMODEL_PATH, CAFFEMODEL_URL)):
        if not os.path.isfile(path) or os.path.getsize(path) < 1024:
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as exc:
                print(f"[face_utils] Could not download {os.path.basename(path)}: {exc}")
                ok = False
    return ok and os.path.isfile(PROTOTXT_PATH) and os.path.isfile(CAFFEMODEL_PATH)


def _get_detectors():
    global _dnn_available, _haar_frontal, _haar_profile
    if _dnn_available is None:
        with _lock:
            if _dnn_available is None:
                try:
                    if _ensure_dnn_models():
                        _dnn_available = True
                        print("[face_utils] OpenCV DNN SSD ResNet-10 face detector ready (thread-local).")
                    else:
                        _dnn_available = False
                except Exception as exc:
                    print(f"[face_utils] DNN detector unavailable, falling back to Haar: {exc}")
                    _dnn_available = False

                try:
                    _haar_frontal = cv2.CascadeClassifier(
                        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                    )
                    _haar_profile = cv2.CascadeClassifier(
                        cv2.data.haarcascades + "haarcascade_profileface.xml"
                    )
                except Exception as exc:
                    print(f"[face_utils] Haar fallback unavailable: {exc}")

    net = getattr(_thread_local, "dnn_net", None)
    if _dnn_available and net is None:
        try:
            net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
            _thread_local.dnn_net = net
        except Exception:
            net = None
    return net, _haar_frontal, _haar_profile


def _detect_with_dnn(bgr: np.ndarray, net, conf_thresh: float = 0.5) -> List[Tuple[int, int, int, int, float]]:
    h, w = bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(bgr, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
    )
    net.setInput(blob)
    detections = net.forward()

    boxes: List[Tuple[int, int, int, int, float]] = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w, x2))
        y2 = max(0, min(h, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw >= 24 and bh >= 24:
            boxes.append((x1, y1, bw, bh, conf))
    return boxes


def _detect_with_haar(bgr: np.ndarray, frontal, profile) -> List[Tuple[int, int, int, int, float]]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    boxes: List[Tuple[int, int, int, int, float]] = []
    if frontal is not None and not frontal.empty():
        dets = frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for (x, y, bw, bh) in dets:
            boxes.append((int(x), int(y), int(bw), int(bh), 0.7))
    if not boxes and profile is not None and not profile.empty():
        dets = profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        for (x, y, bw, bh) in dets:
            boxes.append((int(x), int(y), int(bw), int(bh), 0.55))
        if not boxes:
            flipped = cv2.flip(gray, 1)
            dets = profile.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            w = gray.shape[1]
            for (x, y, bw, bh) in dets:
                boxes.append((int(w - x - bw), int(y), int(bw), int(bh), 0.55))
    return boxes


def detect_faces(bgr_image: np.ndarray, conf_thresh: float = 0.5) -> Tuple[List[Tuple[int, int, int, int, float]], str]:
    """Detect faces using DNN SSD ResNet-10 with automatic Haar fallback."""
    net, frontal, profile = _get_detectors()
    if net is not None:
        try:
            boxes = _detect_with_dnn(bgr_image, net, conf_thresh=conf_thresh)
            if boxes:
                return boxes, "dnn_ssd"
        except Exception:
            pass
    boxes = _detect_with_haar(bgr_image, frontal, profile)
    if boxes:
        return boxes, "haar_fallback"
    return [], "none"


def make_square_context_box(
    face_box: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad_scale: float = 1.45,
) -> Tuple[int, int, int, int]:
    """Expand a face box into a square context-padded ROI clamped to image bounds."""
    x, y, bw, bh = face_box
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    side = max(bw, bh) * pad_scale
    side = min(side, float(max(img_w, img_h)))
    half = side / 2.0
    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = int(round(cx + half))
    y2 = int(round(cy + half))

    # Shift inside bounds without shrinking unnecessarily
    if x1 < 0:
        x2 = min(img_w, x2 - x1)
        x1 = 0
    if y1 < 0:
        y2 = min(img_h, y2 - y1)
        y1 = 0
    if x2 > img_w:
        x1 = max(0, x1 - (x2 - img_w))
        x2 = img_w
    if y2 > img_h:
        y1 = max(0, y1 - (y2 - img_h))
        y2 = img_h

    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))
    return (x1, y1, x2 - x1, y2 - y1)


def letterbox_resize(bgr_image: np.ndarray, out_size: int = 224) -> np.ndarray:
    """Resize preserving aspect ratio with replicate/black border padding to square."""
    h, w = bgr_image.shape[:2]
    if h == w:
        interp = cv2.INTER_AREA if h > out_size else cv2.INTER_CUBIC
        return cv2.resize(bgr_image, (out_size, out_size), interpolation=interp)
    scale = out_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=interp)
    pad_top = (out_size - new_h) // 2
    pad_bottom = out_size - new_h - pad_top
    pad_left = (out_size - new_w) // 2
    pad_right = out_size - new_w - pad_left
    return cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def detect_and_crop_dual(
    bgr_image: np.ndarray,
    out_size: int = 224,
    pad_scale: float = 1.45,
    conf_thresh: float = 0.5,
) -> Dict:
    """Return dual context-padded face crop and full-image view without failing when no face is found."""
    h, w = bgr_image.shape[:2]
    full_img = letterbox_resize(bgr_image, out_size=out_size)
    boxes, detector_used = detect_faces(bgr_image, conf_thresh=conf_thresh)

    if not boxes:
        return {
            "face_img": full_img,
            "full_img": full_img,
            "has_face": False,
            "faces_detected": 0,
            "face_box": None,
            "context_box": None,
            "face_area_ratio": 0.0,
            "detector": detector_used,
            "orig_size": (w, h),
        }

    # Select largest valid face by area
    bx, by, bw, bh, bconf = max(boxes, key=lambda b: b[2] * b[3])
    face_box = (bx, by, bw, bh)
    ctx_box = make_square_context_box(face_box, w, h, pad_scale=pad_scale)
    cx, cy, cw, ch = ctx_box
    crop = bgr_image[cy : cy + ch, cx : cx + cw]
    interp = cv2.INTER_AREA if max(cw, ch) > out_size else cv2.INTER_CUBIC
    face_img = cv2.resize(crop, (out_size, out_size), interpolation=interp)

    return {
        "face_img": face_img,
        "full_img": full_img,
        "has_face": True,
        "faces_detected": len(boxes),
        "face_box": face_box,
        "context_box": ctx_box,
        "face_area_ratio": float((bw * bh) / max(1.0, w * h)),
        "face_confidence": float(bconf),
        "detector": detector_used,
        "orig_size": (w, h),
    }


def preload_face_detector() -> None:
    """Warm up and cache the face detector weights eagerly (call on main thread before ThreadPool)."""
    _get_detectors()
