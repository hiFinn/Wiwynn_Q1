"""Run an image-only candidate on the two previously observed development cases.

Both images are known cases in v2. This is NOT a fresh held-out evaluation.
Reference loading occurs only after all predictions have been saved.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory; previous experiments are preserved.')
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(ROOT / 'scripts'))
    from download_models import file_records, required_model_names, verify

    config = json.loads(args.config.read_text(encoding='utf-8'))
    manifest_path = ROOT / 'configs/models.json'
    required = required_model_names(config)
    model_files = {}
    for item in json.loads(manifest_path.read_text(encoding='utf-8'))['models']:
        if item['name'] in required:
            for record in file_records(item):
                path = ROOT / 'models' / record['path']
                model_files[path.relative_to(ROOT).as_posix()] = verify(path, record)
    sources = sorted((ROOT / 'src/animal_metrology').glob('*.py')) + [Path(__file__)]
    source_hashes = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        payload = source.read_bytes()
        source_hashes[relative.as_posix()] = hashlib.sha256(payload).hexdigest()
        target = args.output / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (args.output / 'config.json').write_bytes(args.config.read_bytes())
    protocol = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'role': 'known_development_regression_not_new_blind_test',
        'image_ids': [555705, 333772],
        'config': config,
        'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'reference_data_used_for_inference': False,
        'device': args.device,
        'source_sha256': source_hashes,
        'model_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'model_files_sha256': model_files,
        'runtime': {name: importlib.metadata.version(name) for name in (
            'torch', 'torchvision', 'numpy', 'Pillow', 'onnxruntime', 'sam-2', 'transformers')},
    }
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    from PIL import Image

    from animal_metrology.service import AnalysisService

    service = AnalysisService(ROOT / 'models', args.device, args.config)
    results = {}
    for image_id in protocol['image_ids']:
        with Image.open(ROOT / 'data/images' / f'{image_id:012d}.jpg') as image:
            result = service.analyze(image, args.output / str(image_id))
        results[image_id] = result
        print(json.dumps({'image_id': image_id, 'status': result['status'],
                          'animals': result['animal_count']}), flush=True)

    # No reference annotations have been opened by this script before this point.
    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_prediction_instances, load_reference_instances

    rows = []
    manifest = ROOT / 'data/manifest.json'
    for image_id in protocol['image_ids']:
        prediction_dir = args.output / str(image_id)
        predictions, _ = load_prediction_instances(prediction_dir, manifest, image_id)
        references = load_reference_instances(manifest, image_id)
        report = evaluate_instances(predictions, references, min_match_iou=0.1)
        report['evaluation_metadata'] = {
            'role': protocol['role'], 'new_blind_test': False,
            'reference_data_used_for_inference': False,
            'config_sha256': protocol['config_sha256'],
        }
        (prediction_dir / 'evaluation.json').write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8'
        )
        row = {
            'image_id': image_id, 'status': results[image_id]['status'],
            'body': report['body'], 'eyes': report['eyes'], 'distances': report['distances'],
        }
        rows.append(row)
        print(json.dumps({
            'image_id': image_id, 'body_recall': report['body']['recall'],
            'body_iou': report['body']['mean_iou_all_references'],
            'eye_iou': report['eyes']['mean_iou_all_reference_eyes'],
            'distance_coverage': report['distances']['all']['coverage'],
            'mae_px': report['distances']['all']['mae_px'],
        }), flush=True)
    (args.output / 'summary.json').write_text(
        json.dumps({'protocol': protocol, 'runs': rows}, indent=2, allow_nan=False), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
