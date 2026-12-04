"""Download public official weights, checking recorded hashes before use."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, item: dict) -> str:
    digest = sha256(path)
    expected = item.get("sha256") or item.get("sha256_prefix")
    if expected and not digest.startswith(expected):
        raise ValueError(f"Checksum mismatch for {path.name}: {digest}")
    return digest


def file_records(item: dict) -> list[dict]:
    """Expand a versioned multi-file model into individually verified files."""
    if "files" not in item:
        return [item]
    records = []
    base = Path(item["path"])
    if base.is_absolute() or ".." in base.parts:
        raise ValueError("Model directory must be relative and contained")
    for part in item["files"]:
        relative = Path(part["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Model member must be relative and contained")
        records.append({**part, "name": item["name"] + "/" + part["path"],
                        "path": str(base / relative)})
    if not records:
        raise ValueError("A multi-file model must declare its files")
    return records


def required_model_names(config: dict) -> set[str]:
    """Select runtime weights without importing Torch or constructing models."""
    body_names = {
        "maskrcnn_resnet50_fpn": "maskrcnn_resnet50_fpn_coco",
        "maskrcnn_resnet50_fpn_v2": "maskrcnn_resnet50_fpn_v2_coco",
    }
    body = config.get("body_model", "maskrcnn_resnet50_fpn")
    if body not in body_names:
        raise ValueError(f"Unsupported body model: {body}")
    names = {body_names[body], "sam2.1_hiera_tiny", "rtmpose_m_ap10k"}
    if config.get("head_guidance", False):
        names.update({"grounding_dino_tiny", "sam2.1_hiera_large"})
    return names


def main(argv: list[str] | None = None) -> None:
    manifest = json.loads((ROOT / "configs/models.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--only",
        choices=[item["name"] for item in manifest["models"]],
        help="Download or verify only one named model.",
    )
    group.add_argument("--all", action="store_true", help="Include historical comparison models.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pipeline.json",
                        help="Default: download only models required by this runtime config.")
    args = parser.parse_args(argv)
    available = {item["name"] for item in manifest["models"]}
    selected = available if args.all else ({args.only} if args.only else required_model_names(
        json.loads(args.config.read_text(encoding="utf-8"))))
    if selected - available:
        parser.error(f"Required models missing from manifest: {sorted(selected - available)}")
    records = []
    jobs = []
    for model in manifest["models"]:
        if model["name"] not in selected:
            continue
        jobs.extend(file_records(model))
    for item in jobs:
        target = args.model_dir / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            temp = target.with_suffix(target.suffix + ".download")
            print(f"Downloading {item['name']} from its official source...", flush=True)
            request = urllib.request.Request(
                item["url"], headers={"User-Agent": "animal-eye-metrology/0.1"}
            )
            try:
                with (
                    urllib.request.urlopen(request, timeout=120) as response,
                    temp.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                if "archive_member" in item:
                    if sha256(temp) != item["archive_sha256"]:
                        raise ValueError("Model archive checksum mismatch")
                    with zipfile.ZipFile(temp) as archive:
                        # Read only the declared member; never extract arbitrary archive paths.
                        with (
                            archive.open(item["archive_member"]) as source,
                            target.open("wb") as out,
                        ):
                            shutil.copyfileobj(source, out)
                    temp.unlink()
                else:
                    verify(temp, item)
                    temp.replace(target)
            finally:
                if temp.exists():
                    temp.unlink()
        digest = verify(target, item)
        records.append({"name": item["name"], "path": str(target), "sha256": digest})
        print(f"Verified {item['name']}: {digest}", flush=True)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
