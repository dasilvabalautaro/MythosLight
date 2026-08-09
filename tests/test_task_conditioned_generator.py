import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mythos_light.infrastructure.hybrid_segformer_generator import (  # noqa: E402
    TaskConditionedSegformerGenerator,
)


def _model() -> TaskConditionedSegformerGenerator:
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
    return TaskConditionedSegformerGenerator(
        transformers.SegformerModel(config),
        local_channels=16,
        semantic_channels=16,
        residual_blocks=1,
        task_channels=4,
        condition_channels=4,
        style_channels=4,
    )


def test_task_generator_preserves_every_pixel_outside_mask() -> None:
    model = _model().eval()
    source = torch.rand(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 20:44] = 1.0
    tasks = torch.tensor([0, 2], dtype=torch.long)
    condition = torch.rand_like(source)
    style = torch.rand_like(source)

    with torch.inference_mode():
        output = model(source, mask, tasks, condition, style)

    assert output.image.shape == source.shape
    outside = (1.0 - mask).expand_as(source).bool()
    assert torch.equal(output.image[outside], source[outside])
    assert not model.encoder_trainable


def test_task_generator_backward_updates_conditioned_decoder() -> None:
    model = _model().train()
    source = torch.rand(1, 3, 64, 64)
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 8:56, 8:56] = 1.0
    task = torch.tensor([1], dtype=torch.long)

    output = model(source, mask, task)
    loss = output.image.mean()
    loss.backward()

    assert model.task_embedding.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
