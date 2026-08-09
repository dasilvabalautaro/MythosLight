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
    SegformerEditTaskTrainingEngine,
    TaskConditionedPatchDiscriminator,
    masked_patch_lsgan_loss,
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


def test_task_discriminator_is_conditioned_and_backpropagates() -> None:
    discriminator = TaskConditionedPatchDiscriminator(base_channels=8, task_channels=4)
    candidate = torch.rand(3, 3, 64, 64, requires_grad=True)
    source = torch.rand_like(candidate)
    mask = torch.zeros(3, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1.0
    tasks = torch.tensor([0, 1, 2])

    logits = discriminator(candidate, source, mask, tasks)
    loss = masked_patch_lsgan_loss(logits, mask, real=True)
    loss.backward()

    assert logits.shape == (3, 1, 6, 6)
    assert candidate.grad is not None
    assert float(candidate.grad.abs().sum()) > 0
    assert discriminator.task_embedding.weight.grad is not None


def test_adversarial_loss_prioritizes_edited_patches() -> None:
    mask = torch.zeros(1, 1, 2, 2)
    mask[:, :, 0, 0] = 1.0
    error_inside = torch.ones(1, 1, 2, 2)
    error_inside[:, :, 0, 0] = 0.0
    error_outside = torch.ones(1, 1, 2, 2)
    error_outside[:, :, 1, 1] = 0.0

    inside_loss = masked_patch_lsgan_loss(error_inside, mask, real=True)
    outside_loss = masked_patch_lsgan_loss(error_outside, mask, real=True)

    assert float(inside_loss) > float(outside_loss) * 5


def test_task_cost_chart_contains_all_three_panels(tmp_path: Path) -> None:
    metrics = EditTaskEpochMetrics(
        epoch=1,
        train_loss=0.4,
        eval_loss=0.3,
        masked_mae=0.2,
        outside_mae=0.0,
        ssim=0.7,
        style_distance=0.1,
        inpaint_mae=0.2,
        remove_mae=0.3,
        replace_mae=0.4,
        seconds=1.0,
        generator_adversarial=0.8,
        discriminator_loss=0.5,
        eval_adversarial=0.7,
    )
    chart = tmp_path / "costs.svg"

    SegformerEditTaskTrainingEngine._write_cost_chart([metrics], chart)

    content = chart.read_text()
    assert "Reconstrucción" in content
    assert "Adversarial local" in content
    assert "MAE por tarea" in content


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
