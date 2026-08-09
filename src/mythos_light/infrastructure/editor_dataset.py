from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from PIL import Image

from mythos_light.domain.models import (
    DatasetSourceStats,
    EditorDatasetArtifact,
    EditorDatasetConfig,
)
from mythos_light.domain.repositories import EditorDatasetRepository
from mythos_light.infrastructure.cycle_gan_dataset import (
    IMAGE_EXTENSIONS,
    CycleGanDatasetDownloader,
)


@dataclass(frozen=True, slots=True)
class StagedImage:
    file: str
    source: str
    original: str
    metadata: dict[str, int | str]


class ImageSource(ABC):
    """Strategy para adaptar una fuente sin contaminar el caso de uso."""

    source_name: str

    @abstractmethod
    def stage(self, destination: Path, maximum: int, seed: int) -> tuple[StagedImage, ...]:
        """Selecciona determinísticamente y materializa imágenes RGB legibles."""


def _image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"No existe el directorio de imágenes: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _select(paths: list[Path], maximum: int, seed: int) -> list[Path]:
    selected = list(paths)
    random.Random(seed).shuffle(selected)
    return selected[:maximum]


def _link_image(source: Path, destination: Path, prefix: str, index: int) -> Path:
    suffix = source.suffix.lower() or ".png"
    target = destination / f"{prefix}-{index:07d}{suffix}"
    target.symlink_to(source.resolve())
    return target


class DirectoryImageSource(ImageSource):
    def __init__(self, directory: Path, source_name: str) -> None:
        self._directory = directory
        self.source_name = source_name

    def stage(self, destination: Path, maximum: int, seed: int) -> tuple[StagedImage, ...]:
        paths = _select(_image_paths(self._directory), maximum, seed)
        if not paths:
            raise ValueError(f"La fuente {self.source_name} no contiene imágenes.")
        return tuple(
            StagedImage(
                file=_link_image(path, destination, self.source_name, index).name,
                source=self.source_name,
                original=str(path.resolve()),
                metadata={},
            )
            for index, path in enumerate(paths)
        )


class CocoPersonKeypointsSource(ImageSource):
    source_name = "coco-person-keypoints"

    def __init__(
        self,
        images_directory: Path,
        annotations_path: Path,
        min_visible_keypoints: int,
    ) -> None:
        self._images_directory = images_directory
        self._annotations_path = annotations_path
        self._min_visible_keypoints = min_visible_keypoints

    def stage(self, destination: Path, maximum: int, seed: int) -> tuple[StagedImage, ...]:
        records = self._records()
        random.Random(seed).shuffle(records)
        selected = records[:maximum]
        if not selected:
            raise ValueError(
                f"COCO no contiene personas válidas en {self._annotations_path}."
            )
        staged: list[StagedImage] = []
        for index, (path, image_id, visible_keypoints) in enumerate(selected):
            target = _link_image(path, destination, self.source_name, index)
            staged.append(
                StagedImage(
                    file=target.name,
                    source=self.source_name,
                    original=str(path.resolve()),
                    metadata={
                        "coco_image_id": image_id,
                        "max_visible_keypoints": visible_keypoints,
                    },
                )
            )
        return tuple(staged)

    def _records(self) -> list[tuple[Path, int, int]]:
        if not self._annotations_path.is_file():
            raise ValueError(f"No existe la anotación COCO: {self._annotations_path}")
        if not self._images_directory.is_dir():
            raise ValueError(f"No existe el directorio COCO: {self._images_directory}")
        payload = cast(dict[str, Any], json.loads(self._annotations_path.read_text()))
        categories = cast(list[dict[str, Any]], payload.get("categories", []))
        person_ids = {
            int(category["id"])
            for category in categories
            if str(category.get("name", "")).lower() == "person"
        }
        if not person_ids:
            person_ids = {1}
        images = {
            int(item["id"]): str(item["file_name"])
            for item in cast(list[dict[str, Any]], payload.get("images", []))
        }
        visible_by_image: dict[int, int] = {}
        for annotation in cast(list[dict[str, Any]], payload.get("annotations", [])):
            if int(annotation.get("category_id", -1)) not in person_ids:
                continue
            visible = int(annotation.get("num_keypoints", 0))
            if visible < self._min_visible_keypoints:
                continue
            image_id = int(annotation["image_id"])
            visible_by_image[image_id] = max(visible_by_image.get(image_id, 0), visible)
        result: list[tuple[Path, int, int]] = []
        for image_id, visible in sorted(visible_by_image.items()):
            file_name = images.get(image_id)
            if file_name is None:
                continue
            path = self._images_directory / file_name
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                result.append((path, image_id, visible))
        return result


class FashionMnistSource(ImageSource):
    source_name = "fashion-mnist"

    def __init__(self, root: Path, train: bool, download: bool) -> None:
        self._root = root
        self._train = train
        self._download = download

    def stage(self, destination: Path, maximum: int, seed: int) -> tuple[StagedImage, ...]:
        try:
            from torchvision.datasets import FashionMNIST  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "Instala el extra training para preparar Fashion-MNIST."
            ) from exc
        dataset = FashionMNIST(
            root=str(self._root),
            train=self._train,
            download=self._download,
        )
        indices = list(range(len(dataset)))
        random.Random(seed).shuffle(indices)
        selected = indices[:maximum]
        if not selected:
            raise ValueError("Fashion-MNIST no contiene imágenes.")
        staged: list[StagedImage] = []
        for output_index, dataset_index in enumerate(selected):
            raw_image, raw_label = cast(tuple[Any, Any], dataset[dataset_index])
            target = destination / f"{self.source_name}-{output_index:07d}.png"
            cast(Image.Image, raw_image).convert("RGB").save(target)
            staged.append(
                StagedImage(
                    file=target.name,
                    source=self.source_name,
                    original=f"FashionMNIST/{'train' if self._train else 'test'}/{dataset_index}",
                    metadata={"label": int(raw_label), "dataset_index": dataset_index},
                )
            )
        return tuple(staged)


class CompositeEditorDatasetRepository(EditorDatasetRepository):
    """Builder/Repository que proyecta tres fuentes sobre los dos dominios CycleGAN."""

    def __init__(self, auditor: CycleGanDatasetDownloader | None = None) -> None:
        self._auditor = auditor or CycleGanDatasetDownloader()

    def prepare(self, config: EditorDatasetConfig) -> EditorDatasetArtifact:
        data_directory = config.data_directory.resolve()
        dataset_path = data_directory / "cyclegan" / config.dataset_name
        if dataset_path.exists():
            raise ValueError(
                f"El destino ya existe: {dataset_path}. Usa otro dataset_name para "
                "evitar mezclar versiones."
            )
        split_directories = {
            name: dataset_path / name for name in ("trainA", "trainB", "testA", "testB")
        }
        for directory in split_directories.values():
            directory.mkdir(parents=True)

        train_object_source, test_object_source = self._object_sources(config)
        jobs: tuple[tuple[str, ImageSource, int, int], ...] = (
            (
                "trainA",
                CocoPersonKeypointsSource(
                    config.coco_train_images,
                    config.coco_train_keypoints,
                    config.min_visible_keypoints,
                ),
                config.train_people,
                config.seed,
            ),
            ("trainA", train_object_source, config.train_objects, config.seed + 1),
            (
                "trainB",
                DirectoryImageSource(config.style_train_directory, "art-style"),
                config.train_styles,
                config.seed + 2,
            ),
            (
                "testA",
                CocoPersonKeypointsSource(
                    config.coco_val_images,
                    config.coco_val_keypoints,
                    config.min_visible_keypoints,
                ),
                config.eval_people,
                config.seed + 3,
            ),
            ("testA", test_object_source, config.eval_objects, config.seed + 4),
            (
                "testB",
                DirectoryImageSource(config.style_test_directory, "art-style"),
                config.eval_styles,
                config.seed + 5,
            ),
        )
        records: dict[str, list[dict[str, object]]] = {
            split: [] for split in split_directories
        }
        source_stats: list[DatasetSourceStats] = []
        for split, source, maximum, seed in jobs:
            staged = source.stage(split_directories[split], maximum, seed)
            records[split].extend(asdict(item) for item in staged)
            source_stats.append(DatasetSourceStats(source.source_name, split, len(staged)))

        source_manifest_path = dataset_path / "source-manifest.json"
        source_manifest = {
            "schema_version": 1,
            "dataset": config.dataset_name,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "architecture": {
                "domain_a": "COCO Person Keypoints + object source",
                "domain_b": "artistic style references",
                "pairing": "unpaired",
            },
            "object_source": config.object_source,
            "min_visible_keypoints": config.min_visible_keypoints,
            "seed": config.seed,
            "sources": [asdict(item) for item in source_stats],
            "records": records,
        }
        source_manifest_path.write_text(
            json.dumps(source_manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        dataset = self._auditor.prepare(data_directory, config.dataset_name)
        return EditorDatasetArtifact(dataset, source_manifest_path, tuple(source_stats))

    @staticmethod
    def _object_sources(config: EditorDatasetConfig) -> tuple[ImageSource, ImageSource]:
        if config.object_source == "fashion-mnist":
            assert config.fashion_mnist_directory is not None
            return (
                FashionMnistSource(
                    config.fashion_mnist_directory,
                    train=True,
                    download=config.download_fashion_mnist,
                ),
                FashionMnistSource(
                    config.fashion_mnist_directory,
                    train=False,
                    download=config.download_fashion_mnist,
                ),
            )
        assert config.object_train_directory is not None
        assert config.object_test_directory is not None
        return (
            DirectoryImageSource(config.object_train_directory, "open-images"),
            DirectoryImageSource(config.object_test_directory, "open-images"),
        )
