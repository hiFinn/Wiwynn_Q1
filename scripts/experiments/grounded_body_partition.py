"""Three fixed body partitions from image/model predictions, never references.

The third is explicitly a geometry-only control, not a segmentation model.
Prediction caches are consumed by the experiment harness; the partition
functions accept arrays/heads only and contain no image-specific coordinates.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from animal_metrology.pipeline import AutomaticPipeline  # noqa: E402

OUT = ROOT / "outputs/grounded_body_partition"
SAM_SOURCE = ROOT / "outputs/grounded_head_unambiguous/head_original_flip0"
V2_SOURCE = ROOT / "outputs/v2_body_baseline"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def centers(heads):
    return np.asarray([[(h["bbox"][0]+h["bbox"][2])/2, (h["bbox"][1]+h["bbox"][3])/2] for h in heads], np.float32)


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def check_masks(masks, heads):
    points = centers(heads)
    checked, audit = [], []
    for i, mask in enumerate(masks):
        h,w = mask.shape
        inclusion = [bool(mask[min(h-1,max(0,int(round(float(p[1]))))),min(w-1,max(0,int(round(float(p[0])))))]) for p in points]
        reasons = []
        if not inclusion[i]:
            reasons.append("positive_head_center_excluded")
        if any(value for j,value in enumerate(inclusion) if j != i):
            reasons.append("negative_head_center_included")
        if mask.sum() <= area(heads[i]["bbox"]):
            reasons.append("mask_not_larger_than_head_box")
        audit.append({"head_index":i,"head_center_inclusion":inclusion,"area_px":int(mask.sum()),"rejection_reasons":reasons})
        checked.append(None if reasons else mask)
    return checked, audit


def partition_logits(heads, prompts, source_masks, source_logits):
    chosen, diagnostics = [], []
    shape = source_masks[source_masks.files[0]].shape
    for i, prompt in enumerate(prompts):
        eligible = [c for c in prompt["mask_candidates"] if np.isfinite(c["sam_score"]) and c["area_px"] > area(heads[i]["bbox"])]
        pick = max(eligible,key=lambda c:c["sam_score"]) if eligible else None
        diagnostics.append({"head_index":i,"selected_sam_candidate":pick})
        chosen.append(pick)
    stack = np.stack([source_logits[f"head_{i}_candidate_{p['index']}_fullres"] if p else np.full(shape,-np.inf,np.float32) for i,p in enumerate(chosen)])
    union = np.logical_or.reduce([source_masks[f"head_{i}_candidate_{p['index']}"] if p else np.zeros(shape,bool) for i,p in enumerate(chosen)])
    winners = np.argmax(stack,axis=0)
    masks = [union & (winners==i) for i in range(len(heads))]
    checked, validity = check_masks(masks,heads)
    return checked,{"candidate_selection":diagnostics,"validity":validity,"union_area_px":int(union.sum())},masks


def partition_watershed(rgb, heads, foreground):
    markers = np.zeros(foreground.shape,np.int32)
    markers[~foreground] = 1
    points = centers(heads)
    seed_records = []
    for i,(head,point) in enumerate(zip(heads,points)):
        radius = max(1,int(round(.15*min(head["bbox"][2]-head["bbox"][0],head["bbox"][3]-head["bbox"][1]))))
        circle = np.zeros(foreground.shape,np.uint8)
        cv2.circle(circle,(int(round(float(point[0]))),int(round(float(point[1])))),radius,1,-1)
        seed = (circle!=0)&foreground
        markers[seed] = i+2
        seed_records.append({"head_index":i,"radius":radius,"seed_pixels":int(seed.sum())})
    labels = cv2.watershed(np.ascontiguousarray(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)),markers)
    masks = [(labels==i+2)&foreground for i in range(len(heads))]
    checked,validity = check_masks(masks,heads)
    return checked,{"seed_records":seed_records,"validity":validity,"unassigned_foreground_pixels":int((foreground & (labels<2)).sum())},masks


def partition_geometry(heads, foreground):
    yy,xx = np.indices(foreground.shape)
    distances = np.stack([(xx-p[0])**2+(yy-p[1])**2 for p in centers(heads)])
    owners = np.argmin(distances,axis=0)
    masks = [foreground & (owners==i) for i in range(len(heads))]
    checked,validity = check_masks(masks,heads)
    return checked,{"geometry_only_control":True,"validity":validity},masks


class CachedPartitionPipeline(AutomaticPipeline):
    """Rerun automatic eyes using supplied model-only body/head proposals."""

    def __init__(self):
        super().__init__(ROOT/"models","cuda",ROOT/"baselines/frozen_v1/configs/pipeline.json")
        del self.body
        torch.cuda.empty_cache()
        self.proposals = []
        self.last_predictions = None
        self.config.update(pose_background="original",pose_flip_test=False,pose_bbox_source="head")
        self.pose.flip_test = False
        self.model_info.update(pose_background="original",pose_flip_test=False,pose_bbox_source="head",
                               body_weights_file="cached Grounding DINO head predictions, SAM2 body logits, or Mask R-CNN v2 foreground",experimental=True)

    def configure(self, method, heads, masks):
        self.proposals = []
        for i,(head,mask) in enumerate(zip(heads,masks)):
            if mask is None:
                continue
            yy,xx = np.nonzero(mask)
            self.proposals.append({"id":f"animal_{i+1}","category":"cat","score":head["score"],
                                   "mask":mask,"bbox":head["bbox"],"body_bbox":[float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1)]})
        self.config["body_model"] = method
        self.model_info.update(body=method,body_model=method)
        self.config_sha256 = hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()

    def detect(self,image_rgb):
        return copy.deepcopy(self.proposals)

    def predict(self,image_rgb):
        result = super().predict(image_rgb)
        for row in result:
            row["pose"]["input_bbox_xyxy"] = row["bbox"]
            row["pose"]["input_bbox_source"] = "predicted_head"
            row["bbox"] = row["body_bbox"]
        self.last_predictions = result
        return result


def main():
    protocol = {"created_at_utc":datetime.now(timezone.utc).isoformat(),"image_ids":[555705,333772],
                "methods":["A_sam_logit_competition","B_rgb_watershed_v2_foreground","C_geometry_only_control"],
                "A_rule":"For each head choose maximum SAM score among masks larger than its head box. Restrict to candidate union; assign each pixel to greatest full-resolution logit. Reject masks violating head ownership or size.",
                "B_rule":"Union accepted Mask R-CNN v2 body masks as foreground. Head-center circular seeds radius round(.15*min(head_width,head_height)); outside foreground is background seed. OpenCV watershed uses original RGB color gradients. Restrict output to foreground and validate head ownership/size.",
                "C_rule":"Euclidean nearest-head partition of same v2 foreground; explicitly geometry-only control, not model segmentation success.",
                "pose":"predicted head box, original RGB, flip=False", "reference_assisted":False,"new_blind_test":False,
                "cached_proposals_source":str(SAM_SOURCE.relative_to(ROOT)),"v2_foreground_source":str(V2_SOURCE.relative_to(ROOT)),
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(OUT/"protocol.json",protocol)
    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_reference_instances
    from animal_metrology.service import AnalysisService
    pipeline = CachedPartitionPipeline()
    service = AnalysisService.__new__(AnalysisService)
    service.pipeline = pipeline
    summary = []
    for image_id in protocol["image_ids"]:
        image = Image.open(ROOT/f"data/images/{image_id:012d}.jpg").convert("RGB")
        rgb = np.asarray(image)
        diag = json.loads((SAM_SOURCE/str(image_id)/"body_diagnostics.json").read_text(encoding="utf-8"))
        heads = diag["filtered_heads"]
        masks = np.load(SAM_SOURCE/str(image_id)/"body_candidate_masks.npz",allow_pickle=False)
        logits = np.load(SAM_SOURCE/str(image_id)/"body_candidate_logits.npz",allow_pickle=False)
        v2 = np.load(V2_SOURCE/str(image_id)/"masks.npz",allow_pickle=False)
        foreground = np.logical_or.reduce([v2[key] for key in v2.files if key.endswith("_body")])
        candidates = [partition_logits(heads,diag["body_prompts"],masks,logits),
                      partition_watershed(rgb,heads,foreground),partition_geometry(heads,foreground)]
        for name,(accepted,audit,raw_masks) in zip(protocol["methods"],candidates):
            folder = OUT/name/str(image_id)
            pipeline.configure(name,heads,accepted)
            result = service.analyze(image,folder)
            write(folder/"partition_diagnostics.json",audit)
            np.savez_compressed(folder/"raw_partition_masks.npz",**{f"head_{i}":m for i,m in enumerate(raw_masks)})
            references = load_reference_instances(ROOT/"data/manifest.json",image_id)
            evaluation = evaluate_instances(pipeline.last_predictions,references,min_match_iou=.1)
            write(folder/"evaluation.json",evaluation)
            entry = {"method":name,"image_id":image_id,"animals":result["animal_count"],"status":result["status"],
                     "body_iou":evaluation["body"]["mean_iou_all_references"],"eye_iou":evaluation["eyes"]["mean_iou_all_reference_eyes"],
                     "distance_coverage":evaluation["distances"]["all"]["coverage"],"distance_mae_px":evaluation["distances"]["all"]["mae_px"]}
            summary.append(entry)
            print(json.dumps(entry),flush=True)
    write(OUT/"summary.json",{"protocol":protocol,"runs":summary})


if __name__ == "__main__":
    main()
