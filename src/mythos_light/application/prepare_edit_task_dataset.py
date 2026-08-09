from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    EditTaskDatasetArtifact,
    EditTaskDatasetConfig,
)
from mythos_light.domain.repositories import EditTaskDatasetRepository


class PrepareEditTaskDataset:
    def __init__(self, repository: EditTaskDatasetRepository) -> None:
        self._repository = repository

    def execute(self, config: EditTaskDatasetConfig) -> EditTaskDatasetArtifact:
        normalized = replace(
            config,
            source_dataset_path=config.source_dataset_path.expanduser().resolve(),
            cutout_train_directory=config.cutout_train_directory.expanduser().resolve(),
            cutout_test_directory=config.cutout_test_directory.expanduser().resolve(),
            output_directory=config.output_directory.expanduser().resolve(),
        )
        return self._repository.prepare(normalized)
