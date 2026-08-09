from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from mythos_light.application.evaluate_edit_tasks import EvaluateEditTasks  # noqa: E402
from mythos_light.domain.models import (  # noqa: E402
    EditTaskEvaluationConfig,
    EditTaskEvaluationMetrics,
    EditTaskEvaluationResult,
)
from mythos_light.domain.runtime import TaskEditEvaluationEngine  # noqa: E402
from mythos_light.infrastructure.edit_task_evaluation import (  # noqa: E402
    masked_region_crops,
    masked_semantic_miou,
    pose_pck_01,
)


def test_masked_region_crops_focus_on_requested_area() -> None:
    prediction = torch.zeros(1, 3, 64, 64)
    target = torch.zeros_like(prediction)
    prediction[:, :, 24:40, 20:36] = 1.0
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 24:40, 20:36] = 1.0

    prediction_crop, target_crop = masked_region_crops(
        prediction, target, mask, output_size=32
    )

    assert prediction_crop.shape == (1, 3, 32, 32)
    assert float(prediction_crop.mean()) > 0.4
    assert float(target_crop.max()) == 0.0


def test_masked_semantic_miou_is_one_only_for_matching_labels() -> None:
    target = torch.tensor([[[0, 0], [1, 1]]])
    prediction = target.clone()
    mask = torch.ones(1, 1, 2, 2)

    perfect = masked_semantic_miou(prediction, target, mask)
    prediction[:, 1, 1] = 0
    changed = masked_semantic_miou(prediction, target, mask)

    assert float(perfect[0]) == 1.0
    assert 0 < float(changed[0]) < 1.0


def _pose_detection(offset: float) -> dict[str, torch.Tensor]:
    keypoints = torch.zeros(1, 17, 3)
    keypoints[:, :, 0] = 50 + offset
    keypoints[:, :, 1] = 50
    keypoints[:, :, 2] = 1
    return {
        "scores": torch.tensor([0.95]),
        "boxes": torch.tensor([[0.0, 0.0, 100.0, 100.0]]),
        "keypoints": keypoints,
    }


def test_pose_pck_uses_person_scale_and_detection_threshold() -> None:
    target = _pose_detection(0)

    assert pose_pck_01(_pose_detection(5), target, 0.7) == 1.0
    assert pose_pck_01(_pose_detection(20), target, 0.7) == 0.0
    target["scores"] = torch.tensor([0.2])
    assert pose_pck_01(_pose_detection(0), target, 0.7) is None


class _FakeEvaluationEngine(TaskEditEvaluationEngine):
    def __init__(self) -> None:
        self.config: EditTaskEvaluationConfig | None = None

    def evaluate(self, config: EditTaskEvaluationConfig) -> EditTaskEvaluationResult:
        self.config = config
        metrics = EditTaskEvaluationMetrics(
            samples=3,
            masked_semantic_miou=0.8,
            lpips=None,
            fid=None,
            kid_mean=None,
            kid_std=None,
            pose_pck_01=None,
            pose_detection_rate=None,
            per_task={},
        )
        return EditTaskEvaluationResult(
            "cpu", config.output_directory / "metrics.json", metrics
        )


def test_evaluation_use_case_validates_and_normalizes_paths(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    engine = _FakeEvaluationEngine()

    result = EvaluateEditTasks(engine).execute(
        EditTaskEvaluationConfig(
            model_path=model,
            checkpoint_path=checkpoint,
            manifest_path=manifest,
            output_directory=tmp_path / "output",
            image_size=64,
            samples=3,
            kid_subset_size=2,
        )
    )

    assert result.metrics.masked_semantic_miou == 0.8
    assert engine.config is not None
    assert engine.config.checkpoint_path == checkpoint.resolve()
