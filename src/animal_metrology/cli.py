"""Command line entry point for reproducible image-only inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    args = parser.parse_args()
    from .service import AnalysisService

    service = AnalysisService(args.model_dir, args.device, args.config)
    with Image.open(args.image) as image:
        result = service.analyze(image, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "animal_count": result["animal_count"],
                "status": result["status"],
                "completion": result["completion"],
                "warnings": result["warnings"],
                "inference_seconds": result["inference_seconds"],
                "measurements": result["measurements"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
