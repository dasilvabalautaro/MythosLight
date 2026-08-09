import zipfile
from pathlib import Path

import pytest
from PIL import Image

from mythos_light.infrastructure.cycle_gan_dataset import CycleGanDatasetDownloader


def test_dataset_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "unsafe")

    with pytest.raises(RuntimeError, match="Ruta insegura"):
        CycleGanDatasetDownloader._safe_extract(archive, tmp_path / "destination")


def test_downloader_accepts_an_installed_custom_dataset(tmp_path: Path) -> None:
    dataset = tmp_path / "cyclegan" / "custom-style"
    for domain in ("trainA", "trainB", "testA", "testB"):
        (dataset / domain).mkdir(parents=True)
        Image.new("RGB", (32, 24)).save(dataset / domain / "sample.png")

    artifact = CycleGanDatasetDownloader().prepare(tmp_path, "custom-style")

    assert artifact.path == dataset
    assert artifact.manifest_path.is_file()
    assert all(split.images == 1 for split in artifact.splits)
