"""Fixed-prompt Grounding DINO comparison using the installed project runtime.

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
MODEL = ROOT / "models/grounding_dino_tiny"
OUT = ROOT / "outputs/grounding_dino_probe_reproduction"
os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["HF_HUB_DISABLE_XET"] = "1"
REPO = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
SAFETENSORS_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"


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
        if (
            metadata.get("repo_id") != REPO or metadata.get("revision") != REVISION
            or metadata.get("upstream_safetensors_sha256") != SAFETENSORS_SHA256
            or metadata.get("file_sha256", {}).get("model.safetensors") != SAFETENSORS_SHA256
        ):
            raise ValueError("Cached model metadata differs from the frozen Grounding DINO version")
        for name, sha in metadata["file_sha256"].items():
            if digest(MODEL / name) != sha:
                raise ValueError(f"Model checksum mismatch: {name}")
        return metadata
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False)
    if info.sha != REVISION:
        raise ValueError("Upstream model revision differs from the frozen version")
    upstream = {s.rfilename: s.lfs for s in info.siblings if s.lfs}
    expected = upstream["model.safetensors"].sha256
    if expected != SAFETENSORS_SHA256:
        raise ValueError("Upstream model checksum differs from the frozen version")
    snapshot_download(REPO, revision=REVISION, local_dir=MODEL,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"], token=False,
                      max_workers=2)
    hashes = {str(p.relative_to(MODEL)).replace("\\", "/"): digest(p) for p in MODEL.iterdir() if p.is_file()}
    if hashes.get("model.safetensors") != expected:
        raise ValueError("Safetensors checksum differs from upstream LFS sha256")
    metadata = {"repo_id": REPO, "revision": REVISION, "license": "apache-2.0", "file_sha256": hashes,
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
        labels = result["text_labels"] if "text_labels" in result else result["labels"]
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
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "repo_id": REPO, "revision": REVISION, "prompt": "a cat.", "threshold": .25, "text_threshold": .25,
                "image_ids": [555705, 333772], "device": "cuda", "precision": "float32",
                "reference_labels_used_for_inference": False, "new_blind_test": False,
                "postprocessing": "official HF grounded detection; no additional NMS or count rules",
                "script_sha256": digest(Path(__file__)),
                "python_executable": sys.executable,
                "installed_packages": {name: importlib.metadata.version(name) for name in
                    ("transformers", "huggingface-hub", "tokenizers", "safetensors", "torch", "numpy")}}
    write(protocol_path, protocol)
    metadata = download()
    write(output / "model_provenance.json", metadata)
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
        write(output / f"{image_id}.json", record)
        # Preserve unfiltered query probabilities/boxes for later audit, without labels.
        import numpy as np
        np.savez_compressed(output / f"{image_id}_raw_queries.npz", **detector.last_queries)
        results.append(record)
        print(json.dumps(record), flush=True)
    write(output / "summary.json", {"protocol": protocol, "model": metadata, "torch": torch.__version__, "inference_script_sha256":digest(Path(__file__)), "results": results})


if __name__ == "__main__":
    main()
