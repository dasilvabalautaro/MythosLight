import json
from pathlib import Path

from mythos_light.domain.models import CycleGanDatasetArtifact, DatasetSplitStats
from mythos_light.infrastructure.style_dataset import LocalStyleDatasetRepository


def _stats(name: str, domain: str, images: int) -> DatasetSplitStats:
    return DatasetSplitStats(name, domain, images, images * 100, 256, 256, 256, 256, ())


class FakeCycleDatasetDownloader:
    def prepare(self, data_directory: Path, dataset_name: str) -> CycleGanDatasetArtifact:
        path = data_directory / "cyclegan" / dataset_name
        (path / "trainA").mkdir(parents=True)
        (path / "testA").mkdir()
        manifest = path / "dataset-manifest.json"
        manifest.write_text("{}")
        return CycleGanDatasetArtifact(
            dataset_name,
            path,
            manifest,
            "official",
            "Claude Monet painting",
            "landscape photograph",
            (
                _stats("trainA", "Claude Monet painting", 1072),
                _stats("trainB", "landscape photograph", 6287),
                _stats("testA", "Claude Monet painting", 121),
                _stats("testB", "landscape photograph", 751),
            ),
        )


def test_impressionist_preset_uses_only_monet_splits(tmp_path: Path) -> None:
    repository = LocalStyleDatasetRepository(FakeCycleDatasetDownloader())

    artifact = repository.prepare(tmp_path, "impressionist-monet")

    assert artifact.movement == "Impressionism"
    assert artifact.train_directory.name == "trainA"
    assert artifact.test_directory.name == "testA"
    assert artifact.train_images == 1072
    payload = json.loads(artifact.manifest_path.read_text())
    assert payload["train"]["images"] == 1072
    assert "trainB" not in payload["train"]["path"]
