"""Smoke-test a running API using two known COCO development regressions.

This checks packaging and inference availability, not scientific accuracy or
held-out performance. No reference masks, keypoints, or distance labels are read.
Run inside the built container, or provide APP_USERNAME / APP_PASSWORD locally.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from itertools import combinations

from PIL import Image

SAMPLE_IDS = ("555705", "333772")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def strict_json(payload: bytes) -> dict:
    result = json.loads(payload)
    # This also rejects overflowing JSON exponents (e.g. 1e400).
    json.dumps(result, allow_nan=False)
    require(isinstance(result, dict), "The API must return a JSON object")
    return result


def check_measurements(result: dict, csv_payload: bytes, sample: bytes) -> dict:
    """Independently recompute reported distances and compare exported CSV."""
    with Image.open(io.BytesIO(sample)) as source:
        rgb = source.convert("RGB")
    width, height = rgb.size
    require(result["image"] == {"width": width, "height": height}, "Image dimensions changed")
    require(
        result["image_rgb_sha256"] == hashlib.sha256(rgb.tobytes()).hexdigest(),
        "Inference did not use the original development-image pixels",
    )
    measurements = result["measurements"]
    require(measurements["coordinate_space"] == "original_image_pixels", "Wrong coordinates")
    require(measurements["calibration"] is None, "Uncalibrated sample must use pixels")
    animals = {row["animal_id"]: row for row in measurements["animals"]}
    require(
        len(animals) == len(measurements["animals"]) == 2,
        "Each known regression image must produce exactly two distinct animals",
    )
    require(result["animal_count"] == len(animals), "Animal count is inconsistent")
    require(result["status"] == "complete", "The development sample must be complete")
    completion = result["completion"]
    require(completion["requirements_met"] is True, "Completion requirements are not met")
    require(
        completion["detected_animals"] == len(animals)
        and completion["measurable_animals"] == len(animals)
        and completion["available_right_eye_pairs"] >= 1
        and completion["missing_requirements"] == [],
        "Completion metadata contradicts measurements",
    )
    require(
        completion["scope"] == "detected_instances_only"
        and completion["accuracy_verified"] is False,
        "Completeness must not claim verified accuracy",
    )
    guidance = result.get("instance_guidance", {})
    require(
        guidance.get("status") != "unresolved"
        and not guidance.get("unresolved_groups") and not guidance.get("unmatched_heads"),
        "Unresolved instance guidance cannot be a complete result",
    )
    segmented = {row["id"]: row for row in result["animals"]}
    require(len(result["animals"]) == 2 and set(segmented) == set(animals),
            "Segmented animal identities differ from measurement identities")
    expected = {}
    for animal_id, animal in animals.items():
        prediction = segmented[animal_id]
        require(prediction["category"] == "cat", "Regression animals must be cats")
        for side in ("left", "right"):
            eye = prediction["eyes"][side]
            require(eye.get("status") == "ok" and bool(eye.get("mask_path")),
                    "All four eyes must have segmented mask artifacts")
            require(eye.get("centroid_px") == animal[f"{side}_eye_center"],
                    "Eye-mask centroid differs from measurement endpoint")
        for key in ("left_eye_center", "right_eye_center"):
            point = animal[key]
            require(point is not None and len(point) == 2, f"Missing {key}")
            require(
                all(math.isfinite(value) for value in point)
                and 0 <= point[0] < width
                and 0 <= point[1] < height,
                "An eye center is outside the original image",
            )
        distance = math.dist(animal["left_eye_center"], animal["right_eye_center"])
        require(animal["status"] == "ok", "Unavailable inter-eye measurement")
        require(math.isclose(animal["inter_eye_distance_px"], distance), "Wrong eye distance")
        expected[("inter_eye", str(animal_id), str(animal_id))] = distance
    pairs = measurements["right_eye_pairs"]
    required_pairs = {frozenset(pair) for pair in combinations(animals, 2)}
    actual_pairs = {frozenset((p["animal_a_id"], p["animal_b_id"])) for p in pairs}
    require(
        len(pairs) == len(required_pairs) and actual_pairs == required_pairs,
        "Missing or duplicated right-eye pairs",
    )
    for pair in pairs:
        first, second = pair["animal_a_id"], pair["animal_b_id"]
        distance = math.dist(
            animals[first]["right_eye_center"], animals[second]["right_eye_center"]
        )
        require(pair["status"] == "ok", "Unavailable cross-animal measurement")
        require(math.isclose(pair["right_eye_distance_px"], distance), "Wrong right-eye distance")
        expected[("cross_animal_right_eye", str(first), str(second))] = distance
    rows = list(csv.DictReader(io.StringIO(csv_payload.decode("utf-8-sig"))))
    require(len(rows) == len(expected), "CSV lost or duplicated measurements")
    seen = set()
    for row in rows:
        key = row["measurement_type"], row["animal_a_id"], row["animal_b_id"]
        require(key in expected and key not in seen, "CSV measurement identity is inconsistent")
        require(row["status"] == "ok" and row["unit"] == "px", "CSV status or unit is wrong")
        require(math.isclose(float(row["distance_px"]), expected[key]), "CSV distance changed")
        seen.add(key)
    return {"animals": len(animals), "eyes": 2 * len(animals), "measurements": len(rows)}


class SmokeClient:
    def __init__(self, base_url: str, username: str, password: str, timeout: float):
        parsed = urllib.parse.urlsplit(base_url)
        require(
            parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"},
            "CI smoke sends test credentials only to a local HTTP server",
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = base64.b64encode(f"{username}:{password}".encode()).decode()

    def request(
        self,
        path: str,
        method: str = "GET",
        *,
        auth: bool = True,
        expected: int = 200,
        token: str | None = None,
    ) -> bytes:
        require(path.startswith("/") and not path.startswith("//"), "Expected local API path")
        headers = {"Authorization": f"Basic {token or self.token}"} if auth else {}
        request = urllib.request.Request(self.base_url + path, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                status, payload = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, payload = exc.code, exc.read()
        require(status == expected, f"{method} {path}: HTTP {status}, expected {expected}")
        return payload

    def wait_ready(self) -> None:
        deadline = time.monotonic() + 60
        while True:
            try:
                health = strict_json(self.request("/health", auth=False))
                require(health["status"] == "ok", "Health is not ready")
                return
            except (urllib.error.URLError, TimeoutError, AssertionError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)


def run_smoke(client: SmokeClient) -> dict:
    client.wait_ready()
    for path in ("/", "/docs", "/openapi.json", "/api/samples"):
        client.request(path, auth=False, expected=401)
    bad_token = base64.b64encode(b"invalid-ci-user:invalid-ci-password").decode()
    client.request("/api/samples", token=bad_token, expected=401)
    require(b"html" in client.request("/").lower(), "Web UI is missing from the wheel")
    require("openapi" in strict_json(client.request("/openapi.json")), "OpenAPI is unavailable")
    samples = strict_json(client.request("/api/samples"))["samples"]
    require(tuple(sample["id"] for sample in samples) == SAMPLE_IDS, "Unexpected exposed samples")
    summaries = []
    for sample_info in samples:
        sample_id = sample_info["id"]
        require(sample_info.get("role") == "known_development_regression",
                "Known development samples must not be presented as blind tests")
        sample = client.request(f"/api/samples/{sample_id}/image")
        print(f"Running real inference on known development regression {sample_id}...", flush=True)
        response = strict_json(client.request(f"/api/analyze/sample/{sample_id}", method="POST"))
        result, artifacts = response["result"], response["artifacts"]
        persisted = strict_json(client.request(artifacts["result_url"]))
        require(persisted == result, "Downloaded JSON differs from the analysis response")
        csv_payload = client.request(artifacts["csv_url"])
        summary = check_measurements(result, csv_payload, sample)
        overlay = client.request(artifacts["overlay_url"])
        with Image.open(io.BytesIO(overlay)) as image:
            require(image.format == "PNG", "Overlay must be a PNG")
            require(
                image.size == (result["image"]["width"], result["image"]["height"]),
                "Overlay changed original-image dimensions",
            )
            image.load()
        for path in artifacts.values():
            client.request(path, auth=False, expected=401)
        summaries.append({"sample_id": sample_id, **summary})
    health = strict_json(client.request("/health", auth=False))
    require(health["inference_initialized"] and not health["busy"], "Inference did not finish")
    return {"status": "ok", "role": "known_development_regression", "samples": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=1200)
    args = parser.parse_args()
    client = SmokeClient(
        args.base_url, os.environ["APP_USERNAME"], os.environ["APP_PASSWORD"], args.timeout
    )
    print(json.dumps(run_smoke(client), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
