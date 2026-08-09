from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    OpenImagesCutoutArtifact,
    OpenImagesCutoutConfig,
)
from mythos_light.domain.repositories import OpenImagesCutoutRepository


class PrepareOpenImagesCutouts:
    def __init__(self, repository: OpenImagesCutoutRepository) -> None:
        self._repository = repository

    def execute(self, config: OpenImagesCutoutConfig) -> OpenImagesCutoutArtifact:
        return self._repository.prepare(
            replace(
                config,
                images_directory=config.images_directory.expanduser().resolve(),
                masks_directory=config.masks_directory.expanduser().resolve(),
                annotations_csv=config.annotations_csv.expanduser().resolve(),
                output_directory=config.output_directory.expanduser().resolve(),
                image_metadata_csv=(
                    config.image_metadata_csv.expanduser().resolve()
                    if config.image_metadata_csv is not None
                    else None
                ),
                class_descriptions_csv=(
                    config.class_descriptions_csv.expanduser().resolve()
                    if config.class_descriptions_csv is not None
                    else None
                ),
            )
        )
