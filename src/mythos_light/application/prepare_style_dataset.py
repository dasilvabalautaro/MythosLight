from __future__ import annotations

from pathlib import Path

from mythos_light.domain.models import StyleDatasetArtifact
from mythos_light.domain.repositories import StyleDatasetRepository


class PrepareStyleDataset:
    def __init__(self, repository: StyleDatasetRepository) -> None:
        self._repository = repository

    def execute(self, data_directory: Path, preset: str) -> StyleDatasetArtifact:
        if not preset.strip():
            raise ValueError("preset no puede estar vacío.")
        return self._repository.prepare(data_directory.expanduser().resolve(), preset)
