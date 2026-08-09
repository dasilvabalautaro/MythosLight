from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mythos_light.domain.models import CycleGanDatasetArtifact
from mythos_light.domain.repositories import CycleGanDatasetRepository


@dataclass(frozen=True, slots=True)
class PrepareCycleGanDatasetCommand:
    data_directory: Path
    dataset_name: str


class PrepareCycleGanDataset:
    """Descarga o registra un dataset y exige una auditoría reproducible."""

    def __init__(self, repository: CycleGanDatasetRepository) -> None:
        self._repository = repository

    def execute(self, command: PrepareCycleGanDatasetCommand) -> CycleGanDatasetArtifact:
        if not command.dataset_name.strip():
            raise ValueError("dataset_name no puede estar vacío.")
        return self._repository.prepare(
            command.data_directory.expanduser().resolve(),
            command.dataset_name,
        )
