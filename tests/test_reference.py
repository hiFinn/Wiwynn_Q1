"""Synthetic file fixtures; no project development or held-out data is opened."""

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from animal_metrology.geometry import mask_centroid
from animal_metrology.reference import (
    load_prediction_instances,
    load_reference_instances,
    rasterize_polygons,
    sha256_file,
    verify_frozen_pipeline,
    verify_historical_run,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.data = self.base / "data"
        (self.data / "images").mkdir(parents=True)
        pixels = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
        self.image_path = self.data / "images/sample.png"
        Image.fromarray(pixels).save(self.image_path)
        self.rgb_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        self.body_path = self.data / "annotations/bodies.json"
        self.eye_path = self.data / "annotations/eyes.json"
        self.manifest_path = self.data / "manifest.json"
        self.body = {
            "images": [{"id": 1001, "width": 12, "height": 10}],
            "annotations": [
                {
                    "id": 10,
                    "image_id": 1001,
                    "category_id": 17,
                    "iscrowd": 0,
                    "segmentation": [[0, 0, 5, 0, 5, 9, 0, 9]],
                },
                {
                    "id": 20,
                    "image_id": 1001,
                    "category_id": 17,
                    "iscrowd": 0,
                    "segmentation": [[6, 0, 11, 0, 11, 9, 6, 9]],
                },
            ],
        }
        regions = []
        for animal, side, x in (
            ("cat_A", "left", 1),
            ("cat_A", "right", 3),
            ("cat_B", "left", 7),
            ("cat_B", "right", 9),
        ):
            regions.append(
                {
                    "shape_attributes": {
                        "name": "polygon",
                        "all_points_x": [x, x + 1, x + 1, x],
                        "all_points_y": [2, 2, 3, 3],
                    },
                    "region_attributes": {
                        "eye_label": f"{animal}_{side}_eye",
                        "review_status": "human_reviewed",
                    },
                }
            )
        self.via = {
            "_via_img_metadata": {"synthetic": {"filename": "sample.png", "regions": regions}}
        }
        write_json(self.body_path, self.body)
        write_json(self.eye_path, self.via)
        self.manifest = {
            "official_body_annotation_file": "annotations/bodies.json",
            "official_body_annotation_sha256": sha256_file(self.body_path),
            "split_policy": {"held_out_image_ids": [1002]},
            "images": [
                {
                    "coco_image_id": 1001,
                    "split": "development_demo",
                    "image_file": "images/sample.png",
                    "image_sha256": sha256_file(self.image_path),
                    "width": 12,
                    "height": 10,
                    "reviewed_eye_annotation_file": "annotations/eyes.json",
                    "eye_annotation_sha256": sha256_file(self.eye_path),
                    "animal_annotation_ids": {"cat_A": 10, "cat_B": 20},
                    "animal_count": 2,
                    "eye_count": 4,
                    "human_review_status": "confirmed",
                }
            ],
        }
        write_json(self.manifest_path, self.manifest)

    def update_eye_hash(self):
        write_json(self.eye_path, self.via)
        self.manifest["images"][0]["eye_annotation_sha256"] = sha256_file(self.eye_path)
        write_json(self.manifest_path, self.manifest)

    def make_prediction(self):
        refs = load_reference_instances(self.manifest_path, 1001)
        self.prediction_dir = self.base / "prediction"
        self.prediction_dir.mkdir()
        self.result = {
            "image": {"width": 12, "height": 10},
            "image_rgb_sha256": self.rgb_hash,
            "pipeline_config_sha256": "c" * 64,
            "animals": [{"id": "animal_1"}, {"id": "animal_2"}],
        }
        self.masks = {}
        for index, ref in enumerate(refs, 1):
            self.masks[f"animal_{index}_body"] = ref["mask"]
            for side in ("left", "right"):
                self.masks[f"animal_{index}_{side}"] = ref["eyes"][side]
        write_json(self.prediction_dir / "result.json", self.result)
        np.savez_compressed(self.prediction_dir / "masks.npz", **self.masks)

    def make_freeze(self):
        self.config = self.base / "configs/pipeline.json"
        self.code = self.base / "src/animal_metrology/pipeline.py"
        self.code.parent.mkdir(parents=True)
        self.code.write_text("# synthetic source\n", encoding="utf-8")
        write_json(self.config, {"threshold": 0.5})
        write_json(self.base / "configs/models.json", {"models": []})
        self.frozen_path = self.base / "configs/frozen_pipeline.json"
        self.frozen = {
            "pipeline_config_path": "configs/pipeline.json",
            "pipeline_config_sha256": sha256_file(self.config),
            "source_files_sha256": {"src/animal_metrology/pipeline.py": sha256_file(self.code)},
            "models_manifest_sha256": sha256_file(self.base / "configs/models.json"),
            "data_manifest_sha256": sha256_file(self.manifest_path),
        }
        write_json(self.frozen_path, self.frozen)
        return {"pipeline_config_sha256": self.frozen["pipeline_config_sha256"]}

    def make_history(self, held_out=False):
        if held_out:
            self.manifest["images"][0]["split"] = "held_out_test"
            self.manifest["split_policy"]["held_out_image_ids"] = [1001]
            write_json(self.manifest_path, self.manifest)
        self.make_prediction()
        self.result.update(self.make_freeze())
        write_json(self.prediction_dir / "result.json", self.result)
        archive = self.base / "results" / ("held_out" if held_out else "development") / "1001"
        archive.parent.mkdir(parents=True)
        self.prediction_dir.rename(archive)
        self.prediction_dir = archive
        repository = Path(__file__).resolve().parents[1]
        for name in ("geometry", "evaluation", "reference"):
            relative = f"src/animal_metrology/{name}.py"
            shutil.copyfile(repository / relative, self.base / relative)
            self.frozen["source_files_sha256"][relative] = sha256_file(self.base / relative)
        write_json(self.frozen_path, self.frozen)
        self.snapshot = self.base / "baselines/frozen_v1"
        shutil.copytree(self.base / "src", self.snapshot / "src")
        shutil.copytree(self.base / "configs", self.snapshot / "configs")
        self.original_evaluation = archive / "evaluation.json"
        write_json(
            self.original_evaluation,
            {
                "evaluation_metadata": {
                    "image_id": 1001,
                    "prediction_result_sha256": sha256_file(archive / "result.json"),
                    "prediction_masks_sha256": sha256_file(archive / "masks.npz"),
                    "manifest_sha256": sha256_file(self.manifest_path),
                    "pipeline_config_sha256": self.result["pipeline_config_sha256"],
                }
            },
        )
        write_json(
            self.snapshot / "baseline.json",
            {
                "schema_version": 1,
                "baseline_id": "synthetic_frozen_v1",
                "source_commit": "synthetic",
                "freeze_sha256": sha256_file(self.frozen_path),
                "additional_files_sha256": {},
                "saved_runs": {
                    "1001": {
                        "prediction_path": archive.relative_to(self.base).as_posix(),
                        "result_sha256": sha256_file(archive / "result.json"),
                        "masks_sha256": sha256_file(archive / "masks.npz"),
                        "evaluation_sha256": sha256_file(self.original_evaluation),
                    }
                },
            },
        )

    def history_validation(self):
        return verify_historical_run(
            self.result, self.prediction_dir, 1001, self.snapshot, self.base, self.manifest_path
        )

    def load_cli(self):
        cli_path = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
        spec = importlib.util.spec_from_file_location("evaluation_cli_history_test", cli_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def history_arguments(self, output=None):
        return [
            "--prediction-dir",
            str(self.prediction_dir),
            "--manifest",
            str(self.manifest_path),
            "--image-id",
            "1001",
            "--output",
            str(output or self.base / "outputs/rechecked.json"),
        ]

    def test_loader_preserves_animal_ids_anatomical_sides_and_image_frame(self):
        refs = load_reference_instances(self.manifest_path, 1001)
        self.assertEqual([row["id"] for row in refs], [10, 20])
        self.assertEqual(refs[0]["mask"].shape, (10, 12))
        self.assertEqual(refs[0]["mask"].dtype, np.bool_)
        self.assertEqual(mask_centroid(refs[0]["eyes"]["left"]), (1.5, 2.5))
        self.assertEqual(mask_centroid(refs[0]["eyes"]["right"]), (3.5, 2.5))

    def test_pixel_center_rounding_and_inclusive_boundaries_are_explicit(self):
        mask = rasterize_polygons([[1.49, 1.49, 3.49, 1.49, 3.49, 3.49, 1.49, 3.49]], 6, 6)
        self.assertEqual(int(mask.sum()), 9)
        self.assertEqual(mask_centroid(mask), (2.0, 2.0))
        with self.assertRaises(ValueError):
            rasterize_polygons([[0, 0, float("nan"), 1, 2, 0]], 5, 5)

    def test_changed_reference_file_fails_digest_verification(self):
        self.eye_path.write_text(self.eye_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            load_reference_instances(self.manifest_path, 1001)

    def test_unreviewed_and_duplicate_eye_labels_are_rejected(self):
        region = self.via["_via_img_metadata"]["synthetic"]["regions"][0]
        region["region_attributes"]["review_status"] = "pending_human_review"
        self.update_eye_hash()
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            load_reference_instances(self.manifest_path, 1001)
        region["region_attributes"]["review_status"] = "human_reviewed"
        self.via["_via_img_metadata"]["synthetic"]["regions"].append(copy.deepcopy(region))
        self.update_eye_hash()
        with self.assertRaisesRegex(ValueError, "unique"):
            load_reference_instances(self.manifest_path, 1001)

    def test_rle_is_rejected_instead_of_silently_drawing_wrong_body(self):
        self.body["annotations"][0]["segmentation"] = {"counts": "abc", "size": [10, 12]}
        write_json(self.body_path, self.body)
        self.manifest["official_body_annotation_sha256"] = sha256_file(self.body_path)
        write_json(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, "polygon segmentation"):
            load_reference_instances(self.manifest_path, 1001)

    def test_eye_vertices_are_not_silently_clipped_into_the_image(self):
        region = self.via["_via_img_metadata"]["synthetic"]["regions"][0]
        region["shape_attributes"]["all_points_x"][0] = -1
        self.update_eye_hash()
        with self.assertRaisesRegex(ValueError, "inside the original image"):
            load_reference_instances(self.manifest_path, 1001)

    def test_npz_prediction_loader_checks_pixel_identity_and_missing_eyes(self):
        self.make_prediction()
        del self.masks["animal_1_left"]
        np.savez_compressed(self.prediction_dir / "masks.npz", **self.masks)
        predictions, metadata = load_prediction_instances(
            self.prediction_dir, self.manifest_path, 1001
        )
        self.assertIsNone(predictions[0]["eyes"]["left"])
        self.assertEqual(metadata["image_rgb_sha256"], self.rgb_hash)
        # A compressed-file digest is not a decoded RGB-pixel digest.
        self.result["image_rgb_sha256"] = sha256_file(self.image_path)
        with self.assertRaisesRegex(ValueError, "RGB pixel hash"):
            load_prediction_instances(self.prediction_dir, self.manifest_path, 1001, self.result)

    def test_npz_object_arrays_are_never_unpickled(self):
        self.make_prediction()
        self.masks["animal_1_body"] = np.array([{"not": "a mask"}], dtype=object)
        np.savez_compressed(self.prediction_dir / "masks.npz", **self.masks)
        with self.assertRaises(ValueError):
            load_prediction_instances(self.prediction_dir, self.manifest_path, 1001)

    def test_missing_body_and_wrong_sized_eye_masks_fail(self):
        self.make_prediction()
        del self.masks["animal_1_body"]
        np.savez_compressed(self.prediction_dir / "masks.npz", **self.masks)
        with self.assertRaisesRegex(ValueError, "Missing predicted animal mask"):
            load_prediction_instances(self.prediction_dir, self.manifest_path, 1001)
        self.masks["animal_1_body"] = np.ones((10, 12), bool)
        self.masks["animal_1_left"] = np.ones((2, 2), bool)
        np.savez_compressed(self.prediction_dir / "masks.npz", **self.masks)
        with self.assertRaisesRegex(ValueError, "original-image dimensions"):
            load_prediction_instances(self.prediction_dir, self.manifest_path, 1001)

    def test_frozen_config_prediction_and_source_are_all_verified(self):
        result = self.make_freeze()
        checked = verify_frozen_pipeline(result, self.frozen_path, self.base)
        self.assertEqual(checked["verified_source_file_count"], 1)
        self.assertTrue(checked["models_manifest_verified"])
        self.assertTrue(checked["data_manifest_verified"])
        with self.assertRaisesRegex(ValueError, "configuration hash"):
            verify_frozen_pipeline(
                {"pipeline_config_sha256": "0" * 64}, self.frozen_path, self.base
            )
        self.code.write_text("# changed after freeze\n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            verify_frozen_pipeline(result, self.frozen_path, self.base)

    def test_frozen_data_manifest_digest_is_enforced(self):
        result = self.make_freeze()
        self.manifest_path.write_text(self.manifest_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch.*manifest.json"):
            verify_frozen_pipeline(result, self.frozen_path, self.base)

    def test_historical_cli_replays_frozen_code_after_current_sources_change(self):
        self.make_history(held_out=True)
        original_bytes = self.original_evaluation.read_bytes()
        self.code.write_text("# live pipeline changed after original evaluation\n")
        module = self.load_cli()
        with (
            patch.object(module, "ROOT", self.base),
            patch.object(
                module, "evaluate_instances", side_effect=AssertionError("Used live evaluator")
            ),
        ):
            code = module.main(self.history_arguments() + ["--allow-heldout"])
        self.assertEqual(code, 0)
        report = json.loads((self.base / "outputs/rechecked.json").read_text())
        self.assertEqual(report["distances"]["all"]["mae_px"], 0)
        self.assertEqual(report["eyes"]["coverage"], 1)
        metadata = report["evaluation_metadata"]
        self.assertTrue(metadata["historical_re_evaluation"])
        self.assertFalse(metadata["new_blind_test"])
        self.assertTrue(metadata["held_out_guard"]["saved_prediction_hashes_verified"])
        self.assertEqual(self.original_evaluation.read_bytes(), original_bytes)

    def test_explicit_historical_source_accepts_copied_original_prediction_bytes(self):
        self.make_history()
        copied = self.base / "copied_predictions"
        shutil.copytree(self.prediction_dir, copied)
        self.prediction_dir = copied
        module = self.load_cli()
        with patch.object(module, "ROOT", self.base):
            self.assertEqual(
                module.main(self.history_arguments() + ["--source-root", str(self.snapshot)]), 0
            )

    def test_historical_snapshot_tampering_is_rejected_before_loading_evaluator(self):
        self.make_history(held_out=True)
        source = self.snapshot / "src/animal_metrology/evaluation.py"
        source.write_text(source.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
        module = self.load_cli()
        with (
            patch.object(module, "ROOT", self.base),
            patch.object(module, "_historical_modules") as load_modules,
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit),
        ):
            module.main(self.history_arguments() + ["--allow-heldout"])
        self.assertIn("SHA256 mismatch", errors.getvalue())
        load_modules.assert_not_called()

    def test_historical_result_masks_evaluation_manifest_and_freeze_are_bound(self):
        self.make_history()
        for path in (
            self.prediction_dir / "result.json",
            self.prediction_dir / "masks.npz",
            self.original_evaluation,
            self.manifest_path,
            self.frozen_path,
        ):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    self.history_validation()
                path.write_bytes(original)
        self.assertTrue(self.history_validation()["saved_prediction_hashes_verified"])

    def test_same_config_new_inference_cannot_impersonate_historical_heldout(self):
        self.make_history(held_out=True)
        later = copy.deepcopy(self.result)
        later["status"] = "insufficient_animals"
        write_json(self.prediction_dir / "result.json", later)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch.*result.json"):
            self.history_validation()

    def test_historical_cli_will_not_overwrite_original_evaluation(self):
        self.make_history()
        original = self.original_evaluation.read_bytes()
        module = self.load_cli()
        with (
            patch.object(module, "ROOT", self.base),
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit),
        ):
            module.main(self.history_arguments(self.original_evaluation))
        self.assertIn("preserved results", errors.getvalue())
        self.assertEqual(self.original_evaluation.read_bytes(), original)

    def test_historical_cli_will_not_overwrite_original_freeze_or_manifest(self):
        self.make_history()
        module = self.load_cli()
        for protected in (self.frozen_path, self.manifest_path):
            with self.subTest(file=protected.name):
                original = protected.read_bytes()
                with (
                    patch.object(module, "ROOT", self.base),
                    redirect_stderr(io.StringIO()) as errors,
                    self.assertRaises(SystemExit),
                ):
                    module.main(self.history_arguments(protected))
                self.assertIn("cannot overwrite", errors.getvalue())
                self.assertEqual(protected.read_bytes(), original)

    def test_missing_freeze_and_path_escape_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "frozen_pipeline"):
            verify_frozen_pipeline({}, self.base / "missing.json", self.base)
        self.manifest["images"][0]["image_file"] = "../outside.png"
        write_json(self.manifest_path, self.manifest)
        with self.assertRaisesRegex(ValueError, "escapes"):
            load_reference_instances(self.manifest_path, 1001)

    def test_cli_refuses_synthetic_heldout_before_opening_prediction_or_labels(self):
        cli_path = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
        spec = importlib.util.spec_from_file_location("evaluation_cli_test", cli_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        heldout = copy.deepcopy(self.manifest["images"][0])
        heldout.update(
            coco_image_id=1002,
            split="held_out_test",
            reviewed_eye_annotation_file="annotations/does_not_exist.json",
        )
        self.manifest["images"].append(heldout)
        write_json(self.manifest_path, self.manifest)
        with (
            patch.object(module, "load_reference_instances") as load_ref,
            patch.object(module, "load_prediction_instances") as load_pred,
        ):
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped:
                module.main(
                    [
                        "--prediction-dir",
                        str(self.base / "absent_prediction"),
                        "--manifest",
                        str(self.manifest_path),
                        "--image-id",
                        "1002",
                        "--output",
                        str(self.base / "eval.json"),
                    ]
                )
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("--allow-heldout", errors.getvalue())
            load_ref.assert_not_called()
            load_pred.assert_not_called()

    def test_cli_evaluates_a_saved_synthetic_run_without_model_imports(self):
        self.make_prediction()
        cli_path = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
        spec = importlib.util.spec_from_file_location("evaluation_cli_success_test", cli_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.base / "synthetic_evaluation.json"
        code = module.main(
            [
                "--prediction-dir",
                str(self.prediction_dir),
                "--manifest",
                str(self.manifest_path),
                "--image-id",
                "1001",
                "--output",
                str(output),
            ]
        )
        self.assertEqual(code, 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["eyes"]["coverage"], 1)
        self.assertEqual(report["distances"]["all"]["mae_px"], 0)
        self.assertFalse(report["evaluation_metadata"]["model_inference_performed_by_evaluator"])


if __name__ == "__main__":
    unittest.main()
