from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mythos_light.domain.models import RuntimeCheckResult
from mythos_light.domain.runtime import ModelRuntime


@dataclass(frozen=True, slots=True)
class CheckModelCommand:
    model_path: Path
    image_size: int = 512


class CheckModel:
    """Comprueba que los pesos locales funcionan en el runtime disponible."""

    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime

    def execute(self, command: CheckModelCommand) -> RuntimeCheckResult:
        model_path = command.model_path.expanduser().resolve()
        if not model_path.is_dir():
            raise ValueError(f"No existe el directorio del modelo: {model_path}")
        if command.image_size <= 0 or command.image_size % 32 != 0:
            raise ValueError("image_size debe ser positivo y divisible entre 32.")
        return self._runtime.check(model_path, command.image_size)

