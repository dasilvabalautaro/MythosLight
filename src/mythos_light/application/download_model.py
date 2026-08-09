from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mythos_light.domain.models import ModelArtifact, ModelSpec
from mythos_light.domain.repositories import ModelRepository


@dataclass(frozen=True, slots=True)
class DownloadModelCommand:
    spec: ModelSpec
    destination: Path


class DownloadModel:
    """Caso de uso independiente del proveedor que materializa el modelo base."""

    def __init__(self, repository: ModelRepository) -> None:
        self._repository = repository

    def execute(self, command: DownloadModelCommand) -> ModelArtifact:
        destination = command.destination.expanduser().resolve()
        if destination.exists() and not destination.is_dir():
            raise ValueError(f"El destino no es un directorio: {destination}")
        return self._repository.download(command.spec, destination)

