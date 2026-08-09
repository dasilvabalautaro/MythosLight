from __future__ import annotations

from mythos_light.domain.models import (
    EditorDatasetArtifact,
    EditorDatasetConfig,
)
from mythos_light.domain.repositories import EditorDatasetRepository


class PrepareEditorDataset:
    """Caso de uso independiente de COCO, torchvision y el sistema de archivos."""

    def __init__(self, repository: EditorDatasetRepository) -> None:
        self._repository = repository

    def execute(self, config: EditorDatasetConfig) -> EditorDatasetArtifact:
        return self._repository.prepare(config)
