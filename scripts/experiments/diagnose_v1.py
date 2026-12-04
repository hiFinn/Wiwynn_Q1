"""Bounded offline v1 diagnostics; oracle runs are NOT automatic results.

This script never changes production configuration or historical artifacts.
Reference-assisted experiments are explicitly labelled. Image 333772 is an
already-observed failure and is not treated as an untouched test here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from animal_metrology.evaluation import evaluate_instances  # noqa: E402
from animal_metrology.geometry import mask_centroid, mask_iou, measure_animals  # noqa: E402
from animal_metrology.pipeline import AutomaticPipeline  # noqa: E402
from animal_metrology.reference import load_reference_instances  # noqa: E402

OUT = ROOT / "outputs/v2_diagnosis"
STRATEGIES = {
    "baseline": {"box": True, "half_width": .23, "half_height": .20},
    "wide_box": {"box": True, "half_width": .40, "half_height": .35},
    "point_only": {"box": False, "half_width": .23, "half_height": .20},
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def infer_eyes(pipeline, rgb, bodies, strategy, refs=None, oracle_eyes=False):
    result = copy.deepcopy(bodies)
    strategy_config = STRATEGIES[strategy]
    previous_config = copy.deepcopy(pipeline.config)
    previous_predict = pipeline.eye_predictor.predict
    pipeline.config["eye_box_half_width_in_eye_distances"] = strategy_config["half_width"]
    pipeline.config["eye_box_half_height_in_eye_distances"] = strategy_config["half_height"]
    if not strategy_config["box"]:
        def point_only(*args, **kwargs):
            kwargs["box"] = None
            return previous_predict(*args, **kwargs)
        pipeline.eye_predictor.predict = point_only
    try:
        for i, animal in enumerate(result):
            pose = pipeline.pose.predict(rgb, animal["bbox"])
            points = {side: np.asarray(pose["eyes"][side]["point"]) for side in ("left", "right")}
            if oracle_eyes:
                points = {side: np.asarray(mask_centroid(refs[i]["eyes"][side])) for side in points}
            separation = float(np.linalg.norm(points["left"] - points["right"]))
            pair_valid = oracle_eyes or all(pose["eyes"][side]["valid"] and pose["eyes"][side]["score"] >= pipeline.config["pose_score_threshold"] for side in points)
            animal["eyes"], animal["eye_details"] = {}, {}
            for side, point in points.items():
                if pair_valid and separation >= pipeline.config["minimum_eye_distance_px"]:
                    mask, details = pipeline._eye_mask(rgb, point, separation)
                else:
                    mask, details = None, {"status": "unmeasurable", "reason": "eye_pair_not_resolved"}
                animal["eyes"][side] = mask
                animal["eye_details"][side] = {**details, "prompt_point": point.tolist(), "pose_response_score": pose["eyes"][side]["score"], "box_prompt_used": strategy_config["box"], "oracle_eye_point": oracle_eyes}
            if all(animal["eyes"][side] is not None for side in points):
                overlap = np.logical_and(animal["eyes"]["left"], animal["eyes"]["right"]).sum()
                smaller = min(animal["eyes"][side].sum() for side in points)
                if overlap / max(1, smaller) > .25:
                    for side in points:
                        animal["eyes"][side] = None
                        animal["eye_details"][side].update(status="unmeasurable", reason="eye_masks_overlap")
    finally:
        pipeline.config = previous_config
        pipeline.eye_predictor.predict = previous_predict
    return result


def save_run(image_id, name, predictions, refs, reference_assisted):
    folder = OUT / str(image_id) / name
    arrays = {}
    serialized = []
    for p in predictions:
        arrays[f'{p["id"]}_body'] = p["mask"]
        eyes = {}
        for side, mask in p["eyes"].items():
            if mask is not None:
                arrays[f'{p["id"]}_{side}'] = mask
            eyes[side] = {**p["eye_details"][side], "centroid": mask_centroid(mask)}
        serialized.append({"id": p["id"], "bbox": p["bbox"], "score": p["score"], "eyes": eyes})
    evaluation = evaluate_instances(predictions, refs, min_match_iou=.1)
    report = {"image_id": image_id, "experiment": name, "reference_assisted": reference_assisted, "eligible_as_automatic_result": not reference_assisted, "new_blind_test": False, "animals": serialized, "measurements": measure_animals(predictions), "evaluation": evaluation}
    write(folder / "report.json", report)
    np.savez_compressed(folder / "masks.npz", **arrays)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Separate detection, pose, and eye-mask errors; not new held-out scoring",
        "images": [555705, 333772],
        "eye_strategy_candidates_fixed_before_run": STRATEGIES,
        "body_candidates": ["default post-NMS predictions", "score_threshold=.01,nms=.5,max_detections=100", "score_threshold=.01,nms=.9,max_detections=100"],
        "oracle_runs": ["reference body boxes and masks, predicted eye points", "reference body boxes and masks plus reference eye centroid prompts"],
        "production_inputs_unchanged": True,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write(OUT / "protocol.json", protocol)
    pipeline = AutomaticPipeline(ROOT / "models", "cuda", ROOT / "baselines/frozen_v1/configs/pipeline.json")
    coco = json.loads((ROOT / "data/annotations/coco_instances.json").read_text(encoding="utf-8"))
    summary = []
    for image_id in protocol["images"]:
        rgb = np.asarray(Image.open(ROOT / f"data/images/{image_id:012d}.jpg").convert("RGB"))
        refs = load_reference_instances(ROOT / "data/manifest.json", image_id)
        annotations = {a["id"]: a for a in coco["annotations"] if a["image_id"] == image_id}
        tensor = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div(255).to(pipeline.device)
        original_roi = {key: getattr(pipeline.body.roi_heads, key) for key in ("score_thresh", "nms_thresh", "detections_per_img")}
        candidates = []
        for label, score, nms, maximum in [("default", original_roi["score_thresh"], original_roi["nms_thresh"], original_roi["detections_per_img"]), ("low_score", .01, .5, 100), ("low_score_high_nms", .01, .9, 100)]:
            pipeline.body.roi_heads.score_thresh = score
            pipeline.body.roi_heads.nms_thresh = nms
            pipeline.body.roi_heads.detections_per_img = maximum
            with torch.inference_mode():
                output = pipeline.body([tensor])[0]
            cats = []
            for index in range(len(output["scores"])):
                if int(output["labels"][index]) != 17:
                    continue
                mask = output["masks"][index, 0].detach().cpu().numpy() >= .5
                cats.append({"score": float(output["scores"][index]), "box": output["boxes"][index].tolist(), "kept_by_application_065": float(output["scores"][index]) >= .65, "body_iou_by_reference": {str(ref["id"]): mask_iou(mask, ref["mask"]) for ref in refs}})
            candidates.append({"mode": label, "roi_score_threshold": score, "roi_nms_threshold": nms, "max_detections": maximum, "cats": cats})
        for key, value in original_roi.items():
            setattr(pipeline.body.roi_heads, key, value)
        write(OUT / str(image_id) / "body_candidates.json", candidates)
        predicted_bodies = pipeline.detect(rgb)
        oracle_bodies = []
        for i, ref in enumerate(refs):
            x, y, w, h = annotations[ref["id"]]["bbox"]
            oracle_bodies.append({"id": f"oracle_animal_{i+1}", "category": "cat", "score": 1., "bbox": [x, y, x+w, y+h], "mask": ref["mask"]})
        for strategy in STRATEGIES:
            predictions = infer_eyes(pipeline, rgb, predicted_bodies, strategy)
            report = save_run(image_id, "automatic_" + strategy, predictions, refs, False)
            summary.append({"image_id": image_id, "experiment": report["experiment"], "reference_assisted": False, "animals": len(predictions), "evaluation": report["evaluation"]})
        for name, oracle_points in [("oracle_body", False), ("oracle_body_and_eye_points", True)]:
            predictions = infer_eyes(pipeline, rgb, oracle_bodies, "baseline", refs, oracle_points)
            report = save_run(image_id, name, predictions, refs, True)
            summary.append({"image_id": image_id, "experiment": name, "reference_assisted": True, "animals": len(predictions), "evaluation": report["evaluation"]})
        print(f"Finished {image_id}", flush=True)
    write(OUT / "summary.json", {"protocol": protocol, "runs": summary})


if __name__ == "__main__":
    main()
