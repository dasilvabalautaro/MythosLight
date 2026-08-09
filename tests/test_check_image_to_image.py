from pathlib import Path

from mythos_light.application.check_image_to_image import (
    CheckImageToImage,
    CheckImageToImageCommand,
)
from mythos_light.domain.models import ImageToImageCheckResult
from mythos_light.domain.runtime import ImageToImageRuntime


class FakeImageToImageRuntime(ImageToImageRuntime):
    def check(self, model_path: Path, image_size: int) -> ImageToImageCheckResult:
        return ImageToImageCheckResult(
            device="cpu",
            total_parameters=10,
            trainable_parameters=5,
            encoder_frozen=True,
            input_shape=(1, 3, image_size, image_size),
            output_shape=(1, 3, image_size, image_size),
            inference_seconds=0.1,
        )


def test_check_image_to_image_returns_runtime_result(tmp_path: Path) -> None:
    result = CheckImageToImage(FakeImageToImageRuntime()).execute(
        CheckImageToImageCommand(tmp_path, 512)
    )

    assert result.encoder_frozen
    assert result.output_shape == (1, 3, 512, 512)
