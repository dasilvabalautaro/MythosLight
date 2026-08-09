from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mythos_light.application.train_cycle_gan import TrainSemanticCycleGan  # noqa: E402
from mythos_light.domain.models import (  # noqa: E402
    CycleGanEpochMetrics,
    CycleGanTrainingConfig,
    CycleGanTrainingResult,
)
from mythos_light.domain.runtime import CycleGanTrainingEngine  # noqa: E402
from mythos_light.infrastructure.hybrid_segformer_generator import (  # noqa: E402
    HybridSegformerGenerator,
)
from mythos_light.infrastructure.segformer_image_to_image import (  # noqa: E402
    SegformerImageToImage,
)
from mythos_light.infrastructure.semantic_cycle_gan import (  # noqa: E402
    SemanticCycleGan,
    SemanticGenerator,
)


def tiny_generator() -> SemanticGenerator:
    config = transformers.SegformerConfig(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[1, 1, 1, 1],
        hidden_sizes=[8, 16, 32, 64],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 1, 2, 4],
        sr_ratios=[8, 4, 2, 1],
        mlp_ratios=[2, 2, 2, 2],
    )
    core = SegformerImageToImage(
        transformers.SegformerModel(config),
        decoder_channels=32,
        freeze_encoder=True,
    )
    return SemanticGenerator(core)


def test_semantic_cycle_gan_preserves_image_shapes() -> None:
    model = SemanticCycleGan(tiny_generator(), tiny_generator()).eval()
    real_a = torch.rand(1, 3, 64, 64)
    real_b = torch.rand(1, 3, 64, 64)

    with torch.inference_mode():
        output = model.translate_cycle(real_a, real_b)

    assert output.fake_a.shape == real_a.shape
    assert output.fake_b.shape == real_b.shape
    assert output.reconstructed_a.shape == real_a.shape
    assert model.discriminator_a(real_a).shape[1] == 1


def test_hybrid_generator_starts_as_identity_and_keeps_encoder_frozen() -> None:
    config = transformers.SegformerConfig(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[1, 1, 1, 1],
        hidden_sizes=[8, 16, 32, 64],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        num_attention_heads=[1, 1, 2, 4],
        sr_ratios=[8, 4, 2, 1],
        mlp_ratios=[2, 2, 2, 2],
    )
    model = HybridSegformerGenerator(
        transformers.SegformerModel(config),
        local_channels=16,
        semantic_channels=16,
        residual_blocks=1,
    ).eval()
    image = torch.rand(1, 3, 64, 64)

    with torch.inference_mode():
        output = model(image)

    assert torch.equal(output, image)
    assert not model.encoder_trainable
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())


class FakeCycleEngine(CycleGanTrainingEngine):
    def train(self, config: CycleGanTrainingConfig) -> CycleGanTrainingResult:
        metrics = CycleGanEpochMetrics(1, 1.0, 0.2, 0.5, 0.3, 0.4, 0.4, 0.1, 1.0)
        return CycleGanTrainingResult(
            "cpu",
            config.output_directory / "model",
            config.output_directory / "samples",
            config.output_directory / "chart",
            config.output_directory / "metrics",
            (metrics,),
        )


def test_cycle_gan_use_case_validates_and_delegates(tmp_path: Path) -> None:
    config = CycleGanTrainingConfig(tmp_path, tmp_path / "data", tmp_path / "output")

    result = TrainSemanticCycleGan(FakeCycleEngine()).execute(config)

    assert result.history[0].eval_cycle_mae == 0.1


def test_cycle_gan_rejects_too_small_images(tmp_path: Path) -> None:
    config = CycleGanTrainingConfig(
        tmp_path,
        tmp_path / "data",
        tmp_path / "output",
        image_size=32,
    )

    with pytest.raises(ValueError, match=">= 64"):
        TrainSemanticCycleGan(FakeCycleEngine()).execute(config)
