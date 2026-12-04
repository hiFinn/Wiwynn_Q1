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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--only", choices=["maskrcnn_resnet50_fpn_coco", "sam2.1_hiera_tiny", "rtmpose_m_ap10k"]
    )
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/models.json").read_text(encoding="utf-8"))
    records = []
    for item in manifest["models"]:
        if args.only and item["name"] != args.only:
            continue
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
