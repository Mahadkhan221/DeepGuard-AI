"""End-to-end verification of the Flask /analyze endpoint on held-out test samples."""

import csv
import io
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from website.app import app

MANIFEST_TEST = os.path.join(PROJECT_ROOT, "datasets", "advanced_detection", "manifests", "test.csv")

REQUIRED_KEYS = {
    "result",
    "raw_prediction",
    "is_uncertain",
    "confidence",
    "probabilities",
    "real_probability",
    "deepfake_probability",
    "ai_edited_probability",
    "subcategory_hint",
    "faces_detected",
    "analysis_mode",
    "forensic_metrics",
    "modality_weights",
    "evidence_summary",
    "visual_evidence",
}


def _pick_samples():
    with open(MANIFEST_TEST, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    targets = [
        ("REAL (ffpp face)", lambda r: r["subcategory"] == "real_ffpp" and int(r["has_face"]) == 1),
        ("REAL (real_photo)", lambda r: r["subcategory"] == "real_photo" and int(r["has_face"]) == 1),
        ("DEEPFAKE (Deepfakes)", lambda r: r["subcategory"] == "Deepfakes"),
        ("DEEPFAKE (Face2Face)", lambda r: r["subcategory"] == "Face2Face"),
        ("DEEPFAKE (FaceShifter)", lambda r: r["subcategory"] == "FaceShifter"),
        ("DEEPFAKE (FaceSwap)", lambda r: r["subcategory"] == "FaceSwap"),
        ("DEEPFAKE (NeuralTextures)", lambda r: r["subcategory"] == "NeuralTextures"),
        ("AI_EDITED (ai_edited)", lambda r: r["subcategory"] == "ai_edited"),
        ("AI_EDITED (ai_generated)", lambda r: r["subcategory"] == "ai_generated"),
        ("NON-FACE (full-image fallback)", lambda r: int(r["has_face"]) == 0),
    ]

    picked = []
    for desc, pred in targets:
        match = next((r for r in rows if pred(r)), None)
        if match:
            picked.append((desc, match))
    return picked


def main():
    client = app.test_client()

    # Check health and home page
    r_home = client.get("/")
    assert r_home.status_code == 200, f"GET / failed: {r_home.status_code}"
    r_health = client.get("/health")
    assert r_health.status_code == 200, f"GET /health failed: {r_health.status_code}"
    print("GET / -> 200 | GET /health ->", r_health.get_json())

    samples = _pick_samples()
    print(f"\nVerifying /analyze on {len(samples)} test cases:\n")
    correct_raw = 0
    total = 0

    for desc, row in samples:
        img_abs = os.path.join(PROJECT_ROOT, row["full_path"].replace("/", os.sep))
        assert os.path.isfile(img_abs), f"Missing test file: {img_abs}"
        with open(img_abs, "rb") as f:
            data = f.read()

        t0 = time.time()
        resp = client.post(
            "/analyze",
            data={"media": (io.BytesIO(data), os.path.basename(img_abs))},
            content_type="multipart/form-data",
        )
        dt_ms = (time.time() - t0) * 1000.0
        assert resp.status_code == 200, f"/analyze failed for {desc}: {resp.status_code} {resp.get_data(as_text=True)}"

        js = resp.get_json()
        missing = REQUIRED_KEYS - set(js.keys())
        assert not missing, f"Missing JSON keys for {desc}: {missing}"
        for vk in ("annotated_image", "ela_heatmap", "noise_map"):
            val = js["visual_evidence"].get(vk, "")
            assert val.startswith("data:image/"), f"Invalid visual evidence {vk} for {desc}"

        hit = js["raw_prediction"] == row["label"]
        correct_raw += int(hit)
        total += 1
        print(
            f"  [{'OK' if hit else 'MISS'}] {desc:32s} | true={row['label']:9s} | "
            f"verdict={js['result']:9s} (raw={js['raw_prediction']:9s}, {js['confidence']:5.1f}%) | "
            f"mode={js['analysis_mode']:15s} | faces={js['faces_detected']} | {dt_ms:6.0f}ms"
        )

    print(f"\nWeb app verification complete: {correct_raw}/{total} raw matches, ALL HTTP 200 & valid schema/visuals!")


if __name__ == "__main__":
    main()
