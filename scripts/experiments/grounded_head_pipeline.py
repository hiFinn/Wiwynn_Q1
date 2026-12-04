"""Image-only grounded-head/SAM prototype and a bounded eight-variant study.

The pipeline class never reads reference data or image IDs. Its main experiment
runner evaluates completed predictions afterwards on already-observed cases.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from grounding_dino_probe import load_detector  # noqa: E402
from PIL import Image  # noqa: E402

from animal_metrology.pipeline import AutomaticPipeline  # noqa: E402

OUT = ROOT / "outputs/grounded_head_pipeline"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def area(box):
    return max(0., box[2]-box[0]) * max(0., box[3]-box[1])


def intersection(a, b):
    return max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))


def contains(big, small):
    return area(small) > 0 and intersection(big, small) / area(small) >= .9 and area(big) >= 1.8 * area(small)


def filter_heads(candidates, width, height):
    valid = []
    for i, candidate in enumerate(candidates):
        row = copy.deepcopy(candidate)
        box = row["bbox"]
        if not np.isfinite(box).all() or not np.isfinite(row["score"]):
            continue
        row["bbox"] = [max(0., min(width, box[0])), max(0., min(height, box[1])),
                       max(0., min(width, box[2])), max(0., min(height, box[3]))]
        if area(row["bbox"]) > 0:
            row["candidate_index"] = i
            valid.append(row)
    small = [row for row in valid if not any(other is not row and contains(row["bbox"], other["bbox"]) for other in valid)]
    kept = []
    for row in sorted(small, key=lambda r: r["score"], reverse=True):
        if any(intersection(row["bbox"], other["bbox"]) / (area(row["bbox"])+area(other["bbox"])-intersection(row["bbox"], other["bbox"])) > .5 for other in kept):
            continue
        kept.append(row)
    kept.sort(key=lambda row: (row["bbox"][0], row["bbox"][1]))
    return valid, kept


class GroundedHeadPipeline(AutomaticPipeline):
    def __init__(self, device="cuda", body_selection="score", body_box_mode="smallest_outer"):
        super().__init__(ROOT / "models", device, ROOT / "baselines/frozen_v1/configs/pipeline.json")
        # The inherited detector is only an initialization artifact and is never
        # used for inference in this prototype. Release it before Grounding DINO.
        del self.body
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.detector = load_detector(device=self.device)
        self.body_selection = body_selection
        self.body_box_mode = body_box_mode
        self.body_cache = {}
        self.last_body_diagnostics = None
        self.last_predictions = None
        self.config["body_model"] = "grounding_dino_tiny_heads_sam2"
        self.config["body_selection"] = body_selection
        self.config["body_box_mode"] = body_box_mode
        self.model_info.update({
            "body": "Grounding DINO tiny fixed cat head prompt + SAM 2.1 Hiera Tiny body masks",
            "body_model": "grounding_dino_tiny_heads_sam2",
            "body_weights_file": "grounding_dino_tiny/model.safetensors + sam2.1_hiera_tiny.pt",
            "body_prompt": "cat head.", "body_box_threshold": .25, "body_text_threshold": .25,
            "body_selection": body_selection,
            "body_box_mode": body_box_mode,
            "experimental": True,
        })
        self.configure("body", "original", False)

    def configure(self, pose_box, background, flip):
        self.config.update(pose_bbox_source=pose_box, pose_background=background,
                           pose_flip_test=flip, pose_mask_dilation_radius=5)
        self.pose.flip_test = flip
        self.model_info.update(pose_bbox_source=pose_box, pose_background=background,
                               pose_flip_test=flip, pose_mask_dilation_radius=5)
        raw = json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()
        self.config_sha256 = hashlib.sha256(raw).hexdigest()

    def detect(self, image_rgb):
        key = hashlib.sha256(image_rgb.tobytes()).hexdigest()
        if key not in self.body_cache:
            height, width = image_rgb.shape[:2]
            raw = self.detector.predict(image_rgb, threshold=.25, text_threshold=.25, prompt="cat head.")
            candidates, heads = filter_heads(raw, width, height)
            points = [np.asarray([(h["bbox"][0]+h["bbox"][2])/2, (h["bbox"][1]+h["bbox"][3])/2], np.float32) for h in heads]
            bodies, audit, all_masks, all_logits = [], [], {}, {}
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
            with torch.inference_mode(), autocast:
                self.eye_predictor.set_image(image_rgb)
                for i, head in enumerate(heads):
                    outers = [row for row in candidates if contains(row["bbox"], head["bbox"])]
                    outer = min(outers, key=lambda row: area(row["bbox"])) if outers else None
                    proposed_outer = None if outer is None else outer["bbox"]
                    heads_in_outer = [] if outer is None else [j for j,p in enumerate(points) if outer["bbox"][0] <= p[0] <= outer["bbox"][2] and outer["bbox"][1] <= p[1] <= outer["bbox"][3]]
                    if self.body_box_mode == "unambiguous_outer" and len(heads_in_outer) > 1:
                        outer = None
                    point_coords = np.asarray([points[i]]+[p for j,p in enumerate(points) if j != i], np.float32)
                    point_labels = np.asarray([1]+[0]*(len(points)-1), np.int32)
                    logits, scores, lowres_logits = self.eye_predictor.predict(point_coords=point_coords,
                        point_labels=point_labels, box=None if outer is None else np.asarray(outer["bbox"],np.float32), multimask_output=True, return_logits=True)
                    masks = logits > self.eye_predictor.mask_threshold
                    for k in range(len(masks)):
                        all_logits[f"head_{i}_candidate_{k}_fullres"] = logits[k]
                        all_logits[f"head_{i}_candidate_{k}_lowres"] = lowres_logits[k]
                    options = []
                    for k,(mask,score) in enumerate(zip(masks,scores)):
                        all_masks[f"head_{i}_candidate_{k}"] = mask.astype(bool)
                        inclusion = []
                        for point in points:
                            x = min(width-1,max(0,int(round(float(point[0])))))
                            y = min(height-1,max(0,int(round(float(point[1])))))
                            inclusion.append(bool(mask[y,x]))
                        consistent = inclusion[i] and not any(value for j,value in enumerate(inclusion) if j != i)
                        reasons = []
                        if not np.isfinite(score):
                            reasons.append("nonfinite_sam_score")
                        if not inclusion[i]:
                            reasons.append("positive_head_center_excluded")
                        if any(value for j,value in enumerate(inclusion) if j != i):
                            reasons.append("negative_head_center_included")
                        if mask.sum() <= area(head["bbox"]):
                            reasons.append("mask_not_larger_than_head_box")
                        options.append({"index":k,"sam_score":float(score),"area_px":int(mask.sum()),"head_center_inclusion":inclusion,
                                        "prompt_consistent_and_larger_than_head_box":bool(consistent and mask.sum()>area(head["bbox"])),
                                        "prompt_consistency_rejection_reasons":reasons})
                    eligible = [o for o in options if np.isfinite(o["sam_score"]) and o["area_px"]>0]
                    if self.body_selection == "prompt_consistent":
                        eligible = [o for o in eligible if o["prompt_consistent_and_larger_than_head_box"]]
                    selection = max(eligible,key=lambda o:o["sam_score"]) if eligible else None
                    audit.append({"head":head,"outer_box":None if outer is None else outer["bbox"],
                                  "proposed_outer_box":proposed_outer,"head_indices_inside_proposed_outer":heads_in_outer,
                                  "box_omission_reason":"outer_contains_multiple_heads" if proposed_outer is not None and outer is None else None,
                                  "points":point_coords.tolist(),"labels":point_labels.tolist(),
                                  "mask_candidates":options,"selected_mask_index":None if selection is None else selection["index"],
                                  "body_status":"available" if selection else "unavailable",
                                  "body_unavailable_reason":None if selection else "no_valid_body_mask"})
                    if selection is None:
                        continue
                    mask = masks[selection["index"]].astype(bool)
                    ys,xs = np.nonzero(mask)
                    body_box = [float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)]
                    bodies.append({"id":f"animal_{len(bodies)+1}","category":"cat","score":head["score"],
                                   "mask":mask,"body_bbox":body_box,"head_bbox":head["bbox"]})
            self.body_cache[key] = {"bodies":bodies,"candidate_masks":all_masks,"candidate_logits":all_logits,"diagnostics":{"raw_candidates":raw,"filtered_heads":heads,"body_prompts":audit}}
        cached = self.body_cache[key]
        self.last_body_diagnostics = copy.deepcopy(cached["diagnostics"])
        self.last_body_candidate_masks = cached["candidate_masks"]
        self.last_body_candidate_logits = cached["candidate_logits"]
        result = copy.deepcopy(cached["bodies"])
        for row in result:
            row["bbox"] = row["head_bbox"] if self.config["pose_bbox_source"]=="head" else row["body_bbox"]
        return result

    def predict(self, image_rgb):
        result = super().predict(image_rgb)
        for row in result:
            row["pose"]["input_bbox_xyxy"] = row["bbox"]
            row["pose"]["input_bbox_source"] = self.config["pose_bbox_source"]
            row["bbox"] = row["body_bbox"]
        self.last_predictions = result
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body-selection", choices=["score", "prompt_consistent"], default="score")
    parser.add_argument("--body-box-mode", choices=["smallest_outer", "unambiguous_outer"], default="smallest_outer")
    args = parser.parse_args()
    output = OUT if args.body_selection == "score" else ROOT/"outputs/grounded_head_consistent"
    if args.body_box_mode == "unambiguous_outer":
        output = ROOT/"outputs/grounded_head_unambiguous"
    variants = [{"pose_box":b,"background":g,"flip":f} for b,g,f in product(("body","head"),("original","black"),(False,True))]
    if args.body_selection == "prompt_consistent":
        variants = [{"pose_box":"head","background":"original","flip":False}]
    protocol = {"created_at_utc":datetime.now(timezone.utc).isoformat(),"image_ids":[555705,333772],
                "body_prompt":"cat head.","threshold":.25,"text_threshold":.25,
                "outer_suppression":{"minimum_small_coverage":.9,"minimum_area_ratio":1.8},"nms_iou":.5,
                "body_sam":"positive head center, other head centers negative, smallest containing outer box, maximum SAM score",
                "body_selection":args.body_selection,
                "body_box_mode":args.body_box_mode,
                "unambiguous_box_rule":"Omit proposed outer box when it contains multiple detected head centers; keep positive/negative points unchanged",
                "prompt_consistent_rule":"Require positive head center inside, all negative centers outside, mask area greater than head box area; otherwise unavailable",
                "variants_fixed_before_run":variants,"reference_assisted":False,"new_blind_test":False,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(output/"protocol.json",protocol)
    pipeline = GroundedHeadPipeline(body_selection=args.body_selection,body_box_mode=args.body_box_mode)
    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_reference_instances
    from animal_metrology.service import AnalysisService
    service = AnalysisService.__new__(AnalysisService)
    service.pipeline = pipeline
    summary = []
    for variant in variants:
        pipeline.configure(variant["pose_box"],variant["background"],variant["flip"])
        name = f"{variant['pose_box']}_{variant['background']}_flip{int(variant['flip'])}"
        for image_id in protocol["image_ids"]:
            folder = output/name/str(image_id)
            image = Image.open(ROOT/f"data/images/{image_id:012d}.jpg").convert("RGB")
            result = service.analyze(image,folder)
            write(folder/"experiment_config.json",pipeline.config)
            write(folder/"body_diagnostics.json",pipeline.last_body_diagnostics)
            np.savez_compressed(folder/"body_candidate_masks.npz",**pipeline.last_body_candidate_masks)
            np.savez_compressed(folder/"body_candidate_logits.npz",**pipeline.last_body_candidate_logits)
            refs = load_reference_instances(ROOT/"data/manifest.json",image_id)
            report = evaluate_instances(pipeline.last_predictions,refs,min_match_iou=.1)
            write(folder/"evaluation.json",report)
            entry = {"variant":name,"image_id":image_id,"status":result["status"],"animal_count":result["animal_count"],
                     "body":report["body"],"eye_iou":report["eyes"]["mean_iou_all_reference_eyes"],
                     "eye_max_error":report["eyes"]["max_centroid_error_px"],"distances":report["distances"]["all"]}
            summary.append(entry)
            print(json.dumps({k:v for k,v in entry.items() if k!='body'}),flush=True)
    write(output/"summary.json",{"protocol":protocol,"runs":summary})


if __name__ == "__main__":
    main()
