"""Compare a larger body segmenter while keeping the validated eye stage fixed."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from grounded_head_pipeline import GroundedHeadPipeline  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


class LargerBodyPipeline(GroundedHeadPipeline):
    def __init__(self, checkpoint, config_name, body_box_mode):
        super().__init__(body_selection='prompt_consistent', body_box_mode=body_box_mode)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.body_sam = SAM2ImagePredictor(build_sam2(
            config_name, str(checkpoint), device=self.device, apply_postprocessing=False
        ), mask_threshold=0.0, max_hole_area=0, max_sprinkle_area=0)
        self.config.update(body_sam_checkpoint=checkpoint.name, body_sam_config=config_name)
        self.model_info.update(body='Grounding DINO heads + SAM 2.1 ' + checkpoint.stem,
                               body_sam_checkpoint=checkpoint.name,
                               eyes='SAM 2.1 Hiera Tiny / automatic pose point and box')
        self.configure('head', 'original', False)

    def detect(self, image_rgb):
        eye_predictor = self.eye_predictor
        self.eye_predictor = self.body_sam
        try:
            return super().detect(image_rgb)
        finally:
            self.eye_predictor = eye_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/sam2.1_hiera_base_plus.pt')
    parser.add_argument('--sam-config', default='configs/sam2.1/sam2.1_hiera_b+.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/body_sam_base_plus')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Previous results must be preserved; select a new directory.')
    with args.checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    protocol = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'role': 'known_development_comparison_not_blind_test',
        'image_ids': [555705, 333772], 'checkpoint_sha256': digest,
        'sam_config': args.sam_config, 'body_box_modes': ['smallest_outer', 'unambiguous_outer'],
        'body_selection': 'prompt_consistent', 'pose_region': 'automatic_head',
        'pose_background': 'original', 'pose_flip_test': False,
        'eye_sam': 'unchanged SAM 2.1 Tiny', 'inference_uses_reference_data': False,
    }
    write(args.output / 'protocol.json', protocol)
    from PIL import Image

    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_reference_instances
    from animal_metrology.service import AnalysisService

    pipeline = LargerBodyPipeline(args.checkpoint, args.sam_config, 'smallest_outer')
    service = AnalysisService.__new__(AnalysisService)
    service.pipeline = pipeline
    rows = []
    for mode in protocol['body_box_modes']:
        pipeline.body_box_mode = mode
        pipeline.config['body_box_mode'] = mode
        pipeline.model_info['body_box_mode'] = mode
        pipeline.body_cache.clear()
        pipeline.configure('head', 'original', False)
        for image_id in protocol['image_ids']:
            folder = args.output / mode / str(image_id)
            with Image.open(ROOT / 'data/images' / f'{image_id:012d}.jpg') as image:
                result = service.analyze(image, folder)
            write(folder / 'body_diagnostics.json', pipeline.last_body_diagnostics)
            write(folder / 'experiment_config.json', pipeline.config)
            references = load_reference_instances(ROOT / 'data/manifest.json', image_id)
            report = evaluate_instances(pipeline.last_predictions, references, min_match_iou=0.1)
            write(folder / 'evaluation.json', report)
            row = {'mode': mode, 'image_id': image_id, 'status': result['status'],
                   'animals': result['animal_count'],
                   'body_iou': report['body']['mean_iou_all_references'],
                   'eye_iou': report['eyes']['mean_iou_all_reference_eyes'],
                   'distances': report['distances']['all']}
            rows.append(row)
            print(json.dumps(row), flush=True)
    write(args.output / 'summary.json', {'protocol': protocol, 'runs': rows})


if __name__ == '__main__':
    main()
