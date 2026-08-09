from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from mythos_light.domain.models import StyleDatasetArtifact
from mythos_light.domain.repositories import CycleGanDatasetRepository, StyleDatasetRepository
from mythos_light.infrastructure.cycle_gan_dataset import CycleGanDatasetDownloader


@dataclass(frozen=True, slots=True)
class StylePreset:
    name: str
    movement: str
    source_dataset: str
    train_split: str
    test_split: str
    expected_domain: str
    citation_url: str
    license_note: str


STYLE_PRESETS = {
    "impressionist-monet": StylePreset(
        name="impressionist-monet",
        movement="Impressionism",
        source_dataset="monet2photo",
        train_split="trainA",
        test_split="testA",
        expected_domain="Claude Monet painting",
        citation_url="https://github.com/junyanz/CycleGAN",
        license_note=(
            "Monet paintings collected through WikiArt. Research use only until "
            "asset-level provenance and rights are independently verified."
        ),
    )
}


class LocalStyleDatasetRepository(StyleDatasetRepository):
    def __init__(self, downloader: CycleGanDatasetRepository | None = None) -> None:
        self._downloader = downloader or CycleGanDatasetDownloader()

    def prepare(self, data_directory: Path, preset: str) -> StyleDatasetArtifact:
        definition = STYLE_PRESETS.get(preset)
        if definition is None:
            available = ", ".join(sorted(STYLE_PRESETS))
            raise ValueError(f"Preset desconocido: {preset}. Disponibles: {available}")
        source = self._downloader.prepare(data_directory, definition.source_dataset)
        if source.domain_a != definition.expected_domain:
            raise RuntimeError(
                f"El dominio artístico esperado era '{definition.expected_domain}', "
                f"pero el dataset declara '{source.domain_a}'."
            )
        split_stats = {split.name: split for split in source.splits}
        train_stats = split_stats[definition.train_split]
        test_stats = split_stats[definition.test_split]
        output = data_directory / "styles" / definition.name
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "style-manifest.json"
        payload = {
            "schema_version": 1,
            "preset": definition.name,
            "movement": definition.movement,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset": definition.source_dataset,
            "source_manifest": str(source.manifest_path),
            "citation_url": definition.citation_url,
            "license_note": definition.license_note,
            "train": {
                "path": str((source.path / definition.train_split).resolve()),
                "images": train_stats.images,
            },
            "test": {
                "path": str((source.path / definition.test_split).resolve()),
                "images": test_stats.images,
            },
        }
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return StyleDatasetArtifact(
            name=definition.name,
            movement=definition.movement,
            train_directory=source.path / definition.train_split,
            test_directory=source.path / definition.test_split,
            manifest_path=manifest_path,
            train_images=train_stats.images,
            test_images=test_stats.images,
            source_dataset=definition.source_dataset,
        )
