"""Re-evaluate saved v2 known cases without loading models or changing v1 records.

Both images were used for v2 development. This report is never a new blind test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, default=ROOT / "results/v2/known_cases")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; saved evaluations are never overwritten.")
    from animal_metrology.evaluation import evaluate_instances
    from animal_metrology.reference import load_prediction_instances, load_reference_instances

    rows = []
    for image_id in (555705, 333772):
        predictions, _ = load_prediction_instances(
            args.prediction_root / str(image_id), ROOT / "data/manifest.json", image_id)
        references = load_reference_instances(ROOT / "data/manifest.json", image_id)
        report = evaluate_instances(predictions, references, min_match_iou=0.1)
        rows.append({"image_id": image_id, "evaluation": report})
    result = {"role": "known_development_regression_not_new_blind_test",
              "inference_performed": False, "min_match_iou": 0.1, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "known_cases": len(rows)}))


if __name__ == "__main__":
    main()
