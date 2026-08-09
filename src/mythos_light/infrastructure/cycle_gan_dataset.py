from __future__ import annotations

import hashlib
import json
import random
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.nn import functional as functional
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor  # type: ignore[import-untyped]

from mythos_light.domain.models import (
    CycleGanDatasetArtifact,
    DatasetSplitStats,
)
from mythos_light.domain.repositories import CycleGanDatasetRepository

Batch = dict[str, Tensor]
DATASET_BASE_URL = "https://efrosgans.eecs.berkeley.edu/cyclegan/datasets"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


@dataclass(frozen=True, slots=True)
class DatasetDefinition:
    name: str
    domain_a: str
    domain_b: str
    source_url: str
    citation_url: str
    license_note: str


DATASET_REGISTRY = {
    "summer2winter_yosemite": DatasetDefinition(
        name="summer2winter_yosemite",
        domain_a="summer landscape photo",
        domain_b="winter landscape photo",
        source_url=f"{DATASET_BASE_URL}/summer2winter_yosemite.zip",
        citation_url="https://github.com/junyanz/CycleGAN",
        license_note=(
            "Research dataset collected through Flickr. Verify each source asset's "
            "rights before commercial use."
        ),
    ),
    "monet2photo": DatasetDefinition(
        name="monet2photo",
        domain_a="Claude Monet painting",
        domain_b="landscape photograph",
        source_url=f"{DATASET_BASE_URL}/monet2photo.zip",
        citation_url="https://github.com/junyanz/CycleGAN",
        license_note=(
            "Paintings were collected from WikiArt and photographs from Flickr. "
            "The archive does not provide a uniform commercial license; use it for "
            "research until asset-level rights are verified."
        ),
    ),
    "photographic_editor_v1": DatasetDefinition(
        name="photographic_editor_v1",
        domain_a="photographic content: people and objects",
        domain_b="target artistic style references",
        source_url="",
        citation_url=(
            "https://cocodataset.org/ | "
            "https://github.com/junyanz/CycleGAN | "
            "https://storage.googleapis.com/openimages/web/index.html"
        ),
        license_note=(
            "Composite dataset. Preserve the license and provenance of every COCO, "
            "Open Images, Fashion-MNIST and artistic reference asset. Research use "
            "does not automatically grant commercial rights over source images."
        ),
    ),
}


class CycleGanDatasetDownloader(CycleGanDatasetRepository):
    def prepare(
        self,
        data_directory: Path,
        dataset_name: str,
    ) -> CycleGanDatasetArtifact:
        root = data_directory / "cyclegan"
        dataset_path = root / dataset_name
        required = ("trainA", "trainB", "testA", "testB")
        definition = DATASET_REGISTRY.get(dataset_name)
        archive: Path | None = None
        if not all((dataset_path / name).is_dir() for name in required):
            if definition is None or not definition.source_url:
                raise ValueError(
                    f"Dataset '{dataset_name}' no está instalado. Crea trainA, "
                    f"trainB, testA y testB dentro de {dataset_path}."
                )
            root.mkdir(parents=True, exist_ok=True)
            archive = root / f"{dataset_name}.zip"
            if not archive.is_file():
                urllib.request.urlretrieve(definition.source_url, archive)
            self._safe_extract(archive, root)
        if not all((dataset_path / name).is_dir() for name in required):
            raise RuntimeError("El archivo descargado no contiene los cuatro dominios esperados.")
        if definition is None:
            definition = DatasetDefinition(
                name=dataset_name,
                domain_a="custom domain A",
                domain_b="custom domain B",
                source_url="local",
                citation_url="",
                license_note="License and provenance must be supplied by the dataset owner.",
            )
        if archive is None:
            candidate = root / f"{dataset_name}.zip"
            archive = candidate if candidate.is_file() else None
        return self._audit(dataset_path, definition, archive)

    def _audit(
        self,
        dataset_path: Path,
        definition: DatasetDefinition,
        archive: Path | None,
    ) -> CycleGanDatasetArtifact:
        domains = {
            "trainA": definition.domain_a,
            "trainB": definition.domain_b,
            "testA": definition.domain_a,
            "testB": definition.domain_b,
        }
        splits = tuple(
            self._profile_split(dataset_path / name, name, domain)
            for name, domain in domains.items()
        )
        empty = [split.name for split in splits if split.images == 0]
        corrupt = [
            f"{split.name}/{name}"
            for split in splits
            for name in split.corrupt_files
        ]
        manifest_path = dataset_path / "dataset-manifest.json"
        payload = {
            "schema_version": 1,
            "dataset": definition.name,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "source_url": definition.source_url,
            "citation_url": definition.citation_url,
            "license_note": definition.license_note,
            "domain_mapping": {"A": definition.domain_a, "B": definition.domain_b},
            "archive_sha256": self._sha256(archive) if archive else None,
            "splits": [asdict(split) for split in splits],
        }
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
        if empty:
            raise RuntimeError("Particiones vacías: " + ", ".join(empty))
        if corrupt:
            raise RuntimeError("Archivos corruptos: " + ", ".join(corrupt[:10]))
        return CycleGanDatasetArtifact(
            name=definition.name,
            path=dataset_path,
            manifest_path=manifest_path,
            source_url=definition.source_url,
            domain_a=definition.domain_a,
            domain_b=definition.domain_b,
            splits=splits,
        )

    @staticmethod
    def _profile_split(directory: Path, name: str, domain: str) -> DatasetSplitStats:
        paths = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        widths: list[int] = []
        heights: list[int] = []
        corrupt: list[str] = []
        total_bytes = 0
        for path in paths:
            total_bytes += path.stat().st_size
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
                widths.append(width)
                heights.append(height)
            except (OSError, ValueError):
                corrupt.append(path.name)
        return DatasetSplitStats(
            name=name,
            domain=domain,
            images=len(widths),
            total_bytes=total_bytes,
            min_width=min(widths, default=0),
            min_height=min(heights, default=0),
            max_width=max(widths, default=0),
            max_height=max(heights, default=0),
            corrupt_files=tuple(corrupt),
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_extract(archive: Path, destination: Path) -> None:
        destination = destination.resolve()
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination):
                    raise RuntimeError(f"Ruta insegura en el ZIP: {member.filename}")
            bundle.extractall(destination)


class UnpairedPhotoDataset(Dataset[Batch]):
    def __init__(
        self,
        dataset_path: Path,
        phase: str,
        image_size: int,
        max_samples: int,
        seed: int,
        augment: bool,
    ) -> None:
        if phase not in {"train", "test"}:
            raise ValueError("phase debe ser 'train' o 'test'.")
        self._image_size = image_size
        self._seed = seed
        self._augment = augment
        self._paths_a = self._select_images(dataset_path / f"{phase}A", max_samples, seed)
        self._paths_b = self._select_images(
            dataset_path / f"{phase}B", max_samples, seed + 1
        )
        if not self._paths_a or not self._paths_b:
            raise RuntimeError("Uno de los dominios no contiene imágenes.")

    @staticmethod
    def _select_images(directory: Path, maximum: int, seed: int) -> list[Path]:
        paths = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        random.Random(seed).shuffle(paths)
        return paths[:maximum]

    def __len__(self) -> int:
        return max(len(self._paths_a), len(self._paths_b))

    def __getitem__(self, index: int) -> Batch:
        generator = random.Random(self._seed + index)
        path_a = self._paths_a[index % len(self._paths_a)]
        path_b = self._paths_b[generator.randrange(len(self._paths_b))]
        return {
            "real_a": self._load(path_a, generator.random() < 0.5),
            "real_b": self._load(path_b, generator.random() < 0.5),
        }

    def _load(self, path: Path, flip: bool) -> Tensor:
        with Image.open(path) as image:
            tensor = pil_to_tensor(image.convert("RGB")).float().div(255.0).unsqueeze(0)
        tensor = functional.interpolate(
            tensor,
            size=(self._image_size, self._image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        if self._augment and flip:
            tensor = tensor.flip(-1)
        result: Tensor = tensor
        return result
