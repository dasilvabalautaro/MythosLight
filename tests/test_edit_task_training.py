from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from mythos_light.application.train_edit_tasks import TrainEditTasks  # noqa: E402
from mythos_light.domain.models import (  # noqa: E402
    EditTaskEpochMetrics,
    EditTaskTrainingConfig,
    EditTaskTrainingResult,
)
from mythos_light.domain.runtime import TaskEditTrainingEngine  # noqa: E402
from mythos_light.infrastructure.edit_task_training import (  # noqa: E402
    EditTaskObjective,
    masked_style_distance,
)


class FakeTaskTrainingEngine(TaskEditTrainingEngine):
    def __init__(self) -> None:
        self.config: EditTaskTrainingConfig | None = None

    def train(self, config: EditTaskTrainingConfig) -> EditTaskTrainingResult:
        self.config = config
        metrics = EditTaskEpochMetrics(
            1, 0.2, 0.1, 0.05, 0.0, 0.8, 0.2, 0.04, 0.05, 0.06, 1.0
        )
        return EditTaskTrainingResult(
            "cpu",
            config.output_directory / "model",
            config.output_directory / "samples",
            config.output_directory / "metrics",
            (metrics,),
        )


def test_task_objective_is_zero_for_identical_images() -> None:
    image = torch.rand(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1.0

    loss, masked, outside, ssim, style = EditTaskObjective(0.1, 10.0, 0.0)(
        image,
        image,
        mask,
        image,
    )

    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert float(masked) == 0.0
    assert float(outside) == 0.0
    assert float(ssim) == pytest.approx(1.0, abs=1e-6)
    assert float(style) >= 0.0


def test_style_distance_detects_a_different_reference() -> None:
    prediction = torch.zeros(1, 3, 32, 32)
    style = torch.ones_like(prediction)
    mask = torch.ones(1, 1, 32, 32)

    distance = masked_style_distance(prediction, style, mask)

    assert float(distance) > 1.0


def test_train_edit_tasks_validates_and_normalizes_paths(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    engine = FakeTaskTrainingEngine()
    config = EditTaskTrainingConfig(
        model_path=tmp_path,
        manifest_path=manifest,
        output_directory=tmp_path / "output",
        image_size=64,
    )

    result = TrainEditTasks(engine).execute(config)

    assert result.history[0].outside_mae == 0.0
    assert engine.config is not None
    assert engine.config.manifest_path == manifest.resolve()
