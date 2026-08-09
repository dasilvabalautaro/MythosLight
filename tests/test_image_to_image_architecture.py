import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mythos_light.infrastructure.segformer_image_to_image import (  # noqa: E402
    SegformerImageToImage,
)


def build_tiny_model() -> SegformerImageToImage:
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
    encoder = transformers.SegformerModel(config)
    return SegformerImageToImage(encoder, decoder_channels=32, freeze_encoder=True)


def test_adapted_model_returns_rgb_and_preserves_initial_identity() -> None:
    model = build_tiny_model().eval()
    pixel_values = torch.randn(1, 3, 64, 64)
    source_image = torch.rand(1, 3, 64, 64)
    edit_mask = torch.zeros(1, 1, 64, 64)
    edit_mask[:, :, 16:48, 16:48] = 1.0

    with torch.inference_mode():
        output = model(pixel_values, source_image, edit_mask)

    assert output.image.shape == source_image.shape
    assert output.delta.shape == source_image.shape
    assert torch.equal(output.image, source_image)
    assert model.decoder.fusion[0].in_channels == 129
    assert not model.encoder_trainable
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())


def test_encoder_can_be_unfrozen_for_fine_tuning() -> None:
    model = build_tiny_model()

    model.set_encoder_trainable(True)

    assert model.encoder_trainable
    assert all(parameter.requires_grad for parameter in model.encoder.parameters())
