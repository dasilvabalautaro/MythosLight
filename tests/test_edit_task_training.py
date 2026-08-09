import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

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
    SegformerMultiScalePerceptualLoss,
    TaskConditionedPatchDiscriminator,
    balanced_sampling_weights,
    masked_edge_distance,
    masked_patch_lsgan_loss,
    masked_style_distance,
)
from mythos_light.infrastructure.hybrid_segformer_generator import (  # noqa: E402
    TaskConditionedSegformerGenerator,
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

    loss, masked, outside, ssim, style, edge, replacement = EditTaskObjective(
        0.1, 10.0, 0.0, 0.1, 0.25
    )(
        image,
        image,
        mask,
        image,
        torch.tensor([0, 2]),
    )

    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert float(masked) == 0.0
    assert float(outside) == 0.0
    assert float(ssim) == pytest.approx(1.0, abs=1e-6)
    assert float(style) >= 0.0
    assert float(edge) == 0.0
    assert float(replacement) == 0.0


def test_edge_distance_and_replacement_weight_penalize_blurred_objects() -> None:
    prediction = torch.zeros(2, 3, 32, 32)
    target = torch.zeros_like(prediction)
    target[:, :, 8:24, 8:24] = 1.0
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1.0

    edge = masked_edge_distance(prediction, target, mask)
    objective = EditTaskObjective(0.0, 0.0, 0.0, 0.0, 1.0)
    loss, *_, replacement = objective(
        prediction,
        target,
        mask,
        target,
        torch.tensor([0, 2]),
    )

    assert float(edge) > 0.0
    assert float(replacement) > 0.0
    assert float(loss) > 1.0


def test_style_distance_detects_a_different_reference() -> None:
    prediction = torch.zeros(1, 3, 32, 32)
    style = torch.ones_like(prediction)
    mask = torch.ones(1, 1, 32, 32)

    distance = masked_style_distance(prediction, style, mask)

    assert float(distance) > 1.0


def test_style_statistics_remain_finite_with_amp_sized_half_tensors() -> None:
    prediction = torch.ones(1, 3, 256, 256, dtype=torch.float16)
    style = torch.zeros_like(prediction)
    mask = torch.ones(1, 1, 256, 256, dtype=torch.float16)

    distance = masked_style_distance(prediction, style, mask)

    assert distance.dtype == torch.float32
    assert bool(torch.isfinite(distance))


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


def test_balanced_sampling_inverts_task_class_frequency() -> None:
    weights = balanced_sampling_weights(
        ("remove:shoe", "remove:shoe", "remove:bag", "replace:bag")
    )

    assert weights == [0.25, 0.25, 0.5, 1.0]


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
    assert "Bordes" in content
    assert "Fidelidad reemplazo" in content


class _FeaturePyramid(torch.nn.Module):
    def forward(  # type: ignore[no-untyped-def]
        self,
        image,
        output_hidden_states=True,
        return_dict=True,
    ):
        del output_hidden_states, return_dict
        return SimpleNamespace(
            hidden_states=(
                torch.nn.functional.avg_pool2d(image, 2),
                torch.nn.functional.avg_pool2d(image, 4),
            )
        )


class _TinyTaskGenerator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FeaturePyramid()
        self.decoder = torch.nn.Conv2d(3, 3, kernel_size=1)
        self.register_buffer("image_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("image_std", torch.ones(1, 3, 1, 1))

    def forward(self, source, mask, task, condition, style):  # type: ignore[no-untyped-def]
        del task, condition, style
        generated = torch.sigmoid(self.decoder(source))
        return SimpleNamespace(image=source * (1 - mask) + generated * mask)


class _CpuDevice:
    def select(self) -> str:
        return "cpu"


def test_multiscale_perceptual_loss_is_masked_and_differentiable() -> None:
    prediction = torch.zeros(1, 3, 32, 32, requires_grad=True)
    target = torch.zeros_like(prediction)
    with torch.no_grad():
        target[:, :, 8:24, 8:24] = 1.0
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1.0
    objective = SegformerMultiScalePerceptualLoss(
        _FeaturePyramid(),
        torch.zeros(1, 3, 1, 1),
        torch.ones(1, 3, 1, 1),
    )

    distance = objective(prediction, target, mask)
    distance.backward()

    assert float(distance) > 0
    assert prediction.grad is not None
    assert float(prediction.grad.abs().sum()) > 0


def test_training_state_round_trip_restores_models_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.nn.Conv2d(3, 3, kernel_size=1)
    discriminator = TaskConditionedPatchDiscriminator(base_channels=8)
    generator_optimizer = torch.optim.AdamW(generator.parameters(), lr=1e-3)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    loader_generator = torch.Generator().manual_seed(42)
    config = EditTaskTrainingConfig(
        model_path=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        output_directory=tmp_path,
        image_size=64,
        epochs=2,
        discriminator_base_channels=8,
    )
    metrics = EditTaskEpochMetrics(
        1, 0.2, 0.1, 0.05, 0.0, 0.8, 0.2, 0.04, 0.05, 0.06, 1.0
    )
    expected = {name: value.detach().clone() for name, value in generator.state_dict().items()}
    state_path = tmp_path / "training-state-latest.pt"

    SegformerEditTaskTrainingEngine._save_training_state(
        state_path,
        config,
        epoch=1,
        best_loss=0.1,
        history=[metrics],
        model=generator,  # type: ignore[arg-type]
        discriminator=discriminator,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        loader_generator=loader_generator,
    )
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    saved["cuda_rng_states"] = [torch.arange(16, dtype=torch.uint8)]
    torch.save(saved, state_path)
    restored_cuda_states: list[tuple[torch.Tensor, int]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state",
        lambda state, device: restored_cuda_states.append((state, device)),
    )
    with torch.no_grad():
        generator.weight.zero_()

    start_epoch, best_loss, history = (
        SegformerEditTaskTrainingEngine._restore_training_state(
            state_path,
            config,
            generator,  # type: ignore[arg-type]
            discriminator,
            generator_optimizer,
            discriminator_optimizer,
            loader_generator,
            "cpu",
        )
    )

    assert start_epoch == 2
    assert best_loss == pytest.approx(0.1)
    assert history == [metrics]
    assert len(restored_cuda_states) == 1
    assert restored_cuda_states[0][0].device.type == "cpu"
    assert restored_cuda_states[0][0].dtype == torch.uint8
    assert restored_cuda_states[0][1] == 0
    for name, value in generator.state_dict().items():
        assert torch.equal(value, expected[name])
    assert not (tmp_path / ".training-state-latest.pt.tmp").exists()

    with pytest.raises(ValueError, match="configuración completa"):
        SegformerEditTaskTrainingEngine._restore_training_state(
            state_path,
            replace(config, edge_weight=0.2),
            generator,  # type: ignore[arg-type]
            discriminator,
            generator_optimizer,
            discriminator_optimizer,
            loader_generator,
            "cpu",
        )


def test_training_engine_creates_and_resumes_complete_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = tmp_path / "content.png"
    style = tmp_path / "style.png"
    Image.new("RGB", (64, 64), (80, 100, 120)).save(content)
    Image.new("RGB", (64, 64), (150, 90, 60)).save(style)
    record = {
        "id": "inpaint-1",
        "task": 0,
        "content": str(content),
        "style": str(style),
        "object_a": str(content),
        "object_b": str(style),
        "seed": 42,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": {"train": [record], "test": [record]}}))
    monkeypatch.setattr(
        TaskConditionedSegformerGenerator,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: _TinyTaskGenerator()),
    )
    output = tmp_path / "output"
    config = EditTaskTrainingConfig(
        model_path=tmp_path,
        manifest_path=manifest,
        output_directory=output,
        image_size=64,
        epochs=1,
        batch_size=1,
        train_samples=1,
        eval_samples=1,
        discriminator_base_channels=8,
    )

    first = SegformerEditTaskTrainingEngine(_CpuDevice()).train(config)

    assert first.training_state_path is not None
    assert first.training_state_path.is_file()
    assert first.checkpoint_path.is_file()
    assert first.discriminator_checkpoint_path is not None
    assert first.discriminator_checkpoint_path.is_file()
    assert first.cost_chart_path is not None
    assert first.cost_chart_path.is_file()

    resumed = SegformerEditTaskTrainingEngine(_CpuDevice()).train(
        replace(config, epochs=2, resume_from=first.training_state_path)
    )

    assert [metrics.epoch for metrics in resumed.history] == [1, 2]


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


def test_gpu_only_training_refuses_cpu_before_loading_data(tmp_path: Path) -> None:
    config = EditTaskTrainingConfig(
        model_path=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        output_directory=tmp_path / "output",
        require_cuda=True,
    )

    with pytest.raises(RuntimeError, match="exige CUDA"):
        SegformerEditTaskTrainingEngine(_CpuDevice()).train(config)

    assert not config.output_directory.exists()


def test_mixed_precision_requires_explicit_cuda_guard(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    with pytest.raises(ValueError, match="mixed_precision requiere require_cuda"):
        TrainEditTasks(FakeTaskTrainingEngine()).execute(
            EditTaskTrainingConfig(
                model_path=tmp_path,
                manifest_path=manifest,
                output_directory=tmp_path / "output",
                image_size=64,
                mixed_precision=True,
            )
        )
