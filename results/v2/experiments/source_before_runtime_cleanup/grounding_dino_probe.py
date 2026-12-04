"""Fixed-prompt Grounding DINO comparison in an isolated dependency directory.

Downloads only public upstream model files at an immutable revision. Inference
uses source image pixels and the fixed prompt, never the reference annotations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".cache/grounding_runtime"
MODEL = ROOT / "models/grounding_dino_tiny"
OUT = ROOT / "outputs/grounding_dino_probe"
sys.path.insert(0, str(RUNTIME))
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"
REPO = "IDEA-Research/grounding-dino-tiny"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def download():
    from huggingface_hub import HfApi, snapshot_download

    metadata_path = MODEL / "verified_upstream.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for name, sha in metadata["file_sha256"].items():
            if digest(MODEL / name) != sha:
                raise ValueError(f"Model checksum mismatch: {name}")
        return metadata
    info = HfApi().model_info(REPO, files_metadata=True, token=False)
    revision = info.sha
    upstream = {s.rfilename: s.lfs for s in info.siblings if s.lfs}
    snapshot_download(REPO, revision=revision, local_dir=MODEL,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"], token=False,
                      max_workers=2)
    hashes = {str(p.relative_to(MODEL)).replace("\\", "/"): digest(p) for p in MODEL.iterdir() if p.is_file()}
    expected = upstream["model.safetensors"].sha256
    if hashes.get("model.safetensors") != expected:
        raise ValueError("Safetensors checksum differs from upstream LFS sha256")
    metadata = {"repo_id": REPO, "revision": revision, "license": "apache-2.0", "file_sha256": hashes,
                "upstream_safetensors_sha256": expected, "safetensors_only": True}
    write(metadata_path, metadata)
    return metadata


class GroundingCatDetector:
    """Image-only fixed-prompt detector; no image IDs or reference labels."""

    def __init__(self, model_dir=MODEL, device="cuda"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).to(device).eval()
        self.last_queries = None

    def predict(self, image, threshold=.25, text_threshold=.25, *, prompt="a cat."):
        from PIL import Image

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=threshold, text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        labels = result.get("text_labels", result.get("labels"))
        self.last_queries = {"logits": output.logits.cpu().numpy(),
                             "pred_boxes": output.pred_boxes.cpu().numpy()}
        return [{"category": "cat", "bbox": box, "score": score, "text_label": label}
                for box, score, label in zip(result["boxes"].cpu().tolist(),
                                             result["scores"].cpu().tolist(), labels)]


def load_detector(model_dir=MODEL, device="cuda"):
    return GroundingCatDetector(model_dir, device)


def detect_cats(detector, image, threshold=.25, text_threshold=.25):
    return detector.predict(image, threshold, text_threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "repo_id": REPO, "prompt": "a cat.", "threshold": .25, "text_threshold": .25,
                "image_ids": [555705, 333772], "device": "cuda", "precision": "float32",
                "reference_labels_used_for_inference": False, "new_blind_test": False,
                "postprocessing": "official HF grounded detection; no additional NMS or count rules",
                "script_sha256": digest(Path(__file__)),
                "isolated_packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(RUNTIME)])}}
    if not protocol_path.exists():
        write(protocol_path, protocol)
    else:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metadata = download()
    write(OUT / "model_provenance.json", metadata)
    if args.download_only:
        print(json.dumps(metadata), flush=True)
        return
    import torch
    from PIL import Image
    detector = load_detector()
    results = []
    for image_id in protocol["image_ids"]:
        path = ROOT / f"data/images/{image_id:012d}.jpg"
        image = Image.open(path).convert("RGB")
        detections = detect_cats(detector, image, protocol["threshold"], protocol["text_threshold"])
        boxes = [d["bbox"] for d in detections]
        scores = [d["score"] for d in detections]
        labels = [d["text_label"] for d in detections]
        record = {"image_id": image_id, "image_sha256": digest(path), "image_size": list(image.size),
                  "count": len(boxes), "boxes": boxes, "scores": scores, "labels": labels}
        write(OUT / f"{image_id}.json", record)
        # Preserve unfiltered query probabilities/boxes for later audit, without labels.
        import numpy as np
        np.savez_compressed(OUT / f"{image_id}_raw_queries.npz", **detector.last_queries)
        results.append(record)
        print(json.dumps(record), flush=True)
    write(OUT / "summary.json", {"protocol": protocol, "model": metadata, "torch": torch.__version__, "inference_script_sha256":digest(Path(__file__)), "results": results})


if __name__ == "__main__":
    main()
