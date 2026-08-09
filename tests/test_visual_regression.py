import csv
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mythos_light.application.evaluate_visual_regression import EvaluateVisualRegression
from mythos_light.application.prepare_visual_regression_suite import (
    PrepareVisualRegressionSuite,
)
from mythos_light.domain.models import (
    VisualRegressionEvaluationConfig,
    VisualRegressionEvaluationResult,
    VisualRegressionSuiteArtifact,
    VisualRegressionSuiteConfig,
)
from mythos_light.domain.repositories import VisualRegressionSuiteRepository
from mythos_light.domain.runtime import VisualRegressionEvaluationEngine
from mythos_light.infrastructure.visual_regression_evaluation import (
    SegformerVisualRegressionEvaluationEngine,
    bootstrap_mean_ci,
    image_mae,
    verify_suite_assets,
)
from mythos_light.infrastructure.visual_regression_suite import (
    HashedVisualRegressionSuiteRepository,
    balanced_regression_records,
)


def _records(count: int = 6) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task in range(3):
        for index in range(count):
            records.append(
                {
                    "id": f"{task}-{index}",
                    "task": task,
                    "seed": index,
                    "object_a_label": f"class-{index % 3}",
                    "object_b_label": f"class-{(index + 1) % 3}",
                }
            )
    return records


def test_balanced_selection_is_deterministic_and_covers_tasks_and_classes() -> None:
    first = balanced_regression_records(_records(), samples_per_task=3, seed=91)
    second = balanced_regression_records(_records(), samples_per_task=3, seed=91)

    assert [record["id"] for record in first] == [record["id"] for record in second]
    assert {task: sum(int(record["task"]) == task for record in first) for task in range(3)} == {
        0: 3,
        1: 3,
        2: 3,
    }
    assert len({record["object_a_label"] for record in first if record["task"] == 1}) == 3
    assert len({record["object_b_label"] for record in first if record["task"] == 2}) == 3


def _task_manifest(path: Path) -> Path:
    assets = path.parent / "assets"
    assets.mkdir()
    files = {}
    for name, color in (
        ("content", (10, 20, 30)),
        ("style", (30, 20, 10)),
        ("object_a", (255, 0, 0, 128)),
        ("object_b", (0, 255, 0, 128)),
    ):
        mode = "RGBA" if name.startswith("object") else "RGB"
        file_path = assets / f"{name}.png"
        Image.new(mode, (8, 8), color).save(file_path)
        files[name] = str(file_path)
    records = []
    for task in range(3):
        records.append(
            {
                "id": f"sample-{task}",
                "task": task,
                "seed": task,
                "object_a_label": "a",
                "object_b_label": "b",
                **files,
            }
        )
    path.write_text(json.dumps({"records": {"test": records}}))
    return path


def test_suite_repository_freezes_hashes_and_detects_changed_asset(tmp_path: Path) -> None:
    manifest = _task_manifest(tmp_path / "task-manifest.json")
    artifact = HashedVisualRegressionSuiteRepository().prepare(
        VisualRegressionSuiteConfig(
            manifest_path=manifest,
            output_directory=tmp_path / "regression",
            samples_per_task=1,
        )
    )

    payload = json.loads(artifact.manifest_path.read_text())
    records = payload["records"]["test"]
    assert artifact.samples == 3
    assert len(artifact.fingerprint) == 64
    assert all(len(record["asset_sha256"]) == 4 for record in records)
    verify_suite_assets(records)

    Image.new("RGB", (8, 8), "white").save(records[0]["content"])
    with pytest.raises(ValueError, match="cambió"):
        verify_suite_assets(records)


def test_bootstrap_and_pixel_difference_are_bounded(tmp_path: Path) -> None:
    lower, upper = bootstrap_mean_ci([0.0, 0.5, 1.0], seed=7, resamples=200)
    assert 0 <= lower <= 0.5 <= upper <= 1
    black = tmp_path / "black.png"
    gray = tmp_path / "gray.png"
    Image.new("RGB", (4, 4), (0, 0, 0)).save(black)
    Image.new("RGB", (4, 4), (128, 128, 128)).save(gray)

    mean, maximum = image_mae(black, gray)

    assert mean == pytest.approx(128 / 255)
    assert maximum == pytest.approx(128 / 255)


def test_human_review_package_keeps_mapping_outside_blind_directory(
    tmp_path: Path,
) -> None:
    review = tmp_path / "human-review"
    review.mkdir()
    mapping = tmp_path / "review-mapping.json"
    records = [
        {"regression_id": "R000001", "task": 0},
        {"regression_id": "R000002", "task": 2},
    ]
    assignments = {"R000001": "review-00002", "R000002": "review-00001"}

    SegformerVisualRegressionEvaluationEngine._write_review_files(
        review, mapping, records, assignments
    )

    assert mapping.is_file()
    assert not (review / "review-mapping.json").exists()
    with (review / "scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["review_id"] for row in rows] == ["review-00001", "review-00002"]
    assert rows[0]["instruction"].startswith("Reemplazar")
    assert rows[0]["realism_1_5"] == ""


class _FakeSuiteRepository(VisualRegressionSuiteRepository):
    def prepare(
        self, config: VisualRegressionSuiteConfig
    ) -> VisualRegressionSuiteArtifact:
        return VisualRegressionSuiteArtifact(
            config.suite_name,
            config.output_directory,
            config.output_directory / "manifest.json",
            "abc",
            3,
        )


class _FakeRegressionEngine(VisualRegressionEvaluationEngine):
    def __init__(self) -> None:
        self.config: VisualRegressionEvaluationConfig | None = None

    def evaluate(
        self, config: VisualRegressionEvaluationConfig
    ) -> VisualRegressionEvaluationResult:
        self.config = config
        return VisualRegressionEvaluationResult(
            "cpu",
            config.output_directory / "results.json",
            config.output_directory / "predictions",
            config.output_directory / "comparisons",
            config.output_directory / "human-review",
            config.output_directory / "human-review/scores.csv",
            config.output_directory / "review-mapping.json",
            3,
            "abc",
            None,
            None,
            None,
        )


def test_regression_use_cases_validate_and_normalize_paths(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    suite = PrepareVisualRegressionSuite(_FakeSuiteRepository()).execute(
        VisualRegressionSuiteConfig(manifest, tmp_path / "suite")
    )
    assert suite.path == (tmp_path / "suite").resolve()

    model = tmp_path / "model"
    model.mkdir()
    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.touch()
    engine = _FakeRegressionEngine()
    result = EvaluateVisualRegression(engine).execute(
        VisualRegressionEvaluationConfig(
            model,
            checkpoint,
            manifest,
            tmp_path / "evaluation",
            image_size=64,
        )
    )
    assert result.samples == 3
    assert engine.config is not None
    assert engine.config.checkpoint_path == checkpoint.resolve()


def test_baseline_initialization_requires_separate_directory(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    with pytest.raises(ValueError, match="requiere baseline_directory"):
        EvaluateVisualRegression(_FakeRegressionEngine()).execute(
            VisualRegressionEvaluationConfig(
                model,
                checkpoint,
                manifest,
                tmp_path / "output",
                image_size=64,
                initialize_baseline=True,
            )
        )
