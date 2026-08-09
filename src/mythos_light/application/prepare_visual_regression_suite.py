from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    VisualRegressionSuiteArtifact,
    VisualRegressionSuiteConfig,
)
from mythos_light.domain.repositories import VisualRegressionSuiteRepository


class PrepareVisualRegressionSuite:
    def __init__(self, repository: VisualRegressionSuiteRepository) -> None:
        self._repository = repository

    def execute(
        self, config: VisualRegressionSuiteConfig
    ) -> VisualRegressionSuiteArtifact:
        manifest = config.manifest_path.expanduser().resolve()
        if not manifest.is_file():
            raise ValueError(f"No existe manifest_path: {config.manifest_path}")
        if not config.suite_name.strip():
            raise ValueError("suite_name no puede estar vacío.")
        if config.samples_per_task <= 0:
            raise ValueError("samples_per_task debe ser positivo.")
        return self._repository.prepare(
            replace(
                config,
                manifest_path=manifest,
                output_directory=config.output_directory.expanduser().resolve(),
                suite_name=config.suite_name.strip(),
            )
        )
