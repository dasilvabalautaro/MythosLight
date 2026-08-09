from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mythos_light.domain.models import ImageToImageCheckResult
from mythos_light.domain.runtime import ImageToImageRuntime


@dataclass(frozen=True, slots=True)
class CheckImageToImageCommand:
    model_path: Path
    image_size: int = 512


class CheckImageToImage:
    """Valida el encoder SegFormer y el nuevo decoder RGB en conjunto."""

    def __init__(self, runtime: ImageToImageRuntime) -> None:
        self._runtime = runtime

    def execute(self, command: CheckImageToImageCommand) -> ImageToImageCheckResult:
        model_path = command.model_path.expanduser().resolve()
        if not model_path.is_dir():
            raise ValueError(f"No existe el directorio del modelo: {model_path}")
        if command.image_size <= 0 or command.image_size % 32 != 0:
            raise ValueError("image_size debe ser positivo y divisible entre 32.")
        return self._runtime.check(model_path, command.image_size)

