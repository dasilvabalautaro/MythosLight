from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor  # type: ignore[import-untyped]

from mythos_light.domain.models import (
    EditTask,
    EditTaskDatasetArtifact,
    EditTaskDatasetConfig,
    EditTaskSplitStats,
)
from mythos_light.domain.repositories import EditTaskDatasetRepository
from mythos_light.infrastructure.cycle_gan_dataset import IMAGE_EXTENSIONS

EditBatch = dict[str, Tensor]
TASK_NAMES = {
    EditTask.INPAINT: "inpaint",
    EditTask.REMOVE: "remove",
    EditTask.REPLACE: "replace",
}


@dataclass(frozen=True, slots=True)
class ObjectPlacement:
    maximum_side: int
    horizontal_fraction: float
    vertical_fraction: float


def _cutout_labels(directory: Path) -> dict[str, str]:
    manifest_path = directory / "cutout-manifest.json"
    if not manifest_path.is_file():
        return {}
    payload = cast(dict[str, Any], json.loads(manifest_path.read_text()))
    records = cast(list[dict[str, Any]], payload.get("records", []))
    return {
        str(record["cutout"]): str(record.get("label_id") or "unknown")
        for record in records
        if record.get("cutout")
    }


def _images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"No existe el directorio: {directory}")
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _valid_cutouts(directory: Path) -> list[Path]:
    valid: list[Path] = []
    for path in _images(directory):
        try:
            with Image.open(path) as image:
                if image.mode != "RGBA":
                    continue
                minimum, maximum = cast(
                    tuple[int, int], image.getchannel("A").getextrema()
                )
                if minimum < maximum:
                    valid.append(path)
        except (OSError, ValueError):
            continue
    return valid


class EditTaskManifestRepository(EditTaskDatasetRepository):
    """Deriva recetas supervisadas sin duplicar los datasets originales."""

    def prepare(self, config: EditTaskDatasetConfig) -> EditTaskDatasetArtifact:
        source = config.source_dataset_path
        required = ("trainA", "trainB", "testA", "testB")
        if not all((source / split).is_dir() for split in required):
            raise ValueError(
                "source_dataset_path debe contener trainA, trainB, testA y testB."
            )
        target = config.output_directory / config.dataset_name
        if target.exists():
            raise ValueError(
                f"El destino ya existe: {target}. Usa otro dataset_name para versionar."
            )
        manifest_path = target / "task-manifest.json"
        split_definitions = (
            (
                "train",
                source / "trainA",
                source / "trainB",
                config.cutout_train_directory,
                config.train_samples_per_task,
                config.seed,
            ),
            (
                "test",
                source / "testA",
                source / "testB",
                config.cutout_test_directory,
                config.eval_samples_per_task,
                config.seed + 1_000_000,
            ),
        )
        records: dict[str, list[dict[str, Any]]] = {}
        stats: list[EditTaskSplitStats] = []
        for split, content_dir, style_dir, cutout_dir, count, seed in split_definitions:
            content = _images(content_dir)
            styles = _images(style_dir)
            cutouts = _valid_cutouts(cutout_dir)
            cutout_labels = _cutout_labels(cutout_dir)
            if not content or not styles:
                raise ValueError(f"{split}: contenido y estilos no pueden estar vacíos.")
            if len(cutouts) < 2:
                raise ValueError(
                    f"{split}: se necesitan al menos dos PNG RGBA con transparencia."
                )
            split_records = self._records(
                content, styles, cutouts, cutout_labels, count, seed
            )
            records[split] = split_records
            stats.append(
                EditTaskSplitStats(
                    split=split,
                    inpaint=count,
                    remove=count,
                    replace=count,
                    content_images=len(content),
                    style_images=len(styles),
                    cutout_images=len(cutouts),
                )
            )
        payload = {
            "schema_version": 3,
            "dataset": config.dataset_name,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset": str(source),
            "sample_contract": [
                "source_image",
                "edit_mask",
                "task_id",
                "condition_image",
                "style_image",
                "target_image",
            ],
            "task_mapping": {name: int(task) for task, name in TASK_NAMES.items()},
            "splits": [asdict(item) for item in stats],
            "records": records,
        }
        target.mkdir(parents=True)
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return EditTaskDatasetArtifact(
            name=config.dataset_name,
            path=target,
            manifest_path=manifest_path,
            splits=tuple(stats),
        )

    @staticmethod
    def _records(
        content: list[Path],
        styles: list[Path],
        cutouts: list[Path],
        cutout_labels: dict[str, str],
        samples_per_task: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        generator = random.Random(seed)
        result: list[dict[str, Any]] = []
        for task in EditTask:
            for index in range(samples_per_task):
                object_a = generator.randrange(len(cutouts))
                object_b = generator.randrange(len(cutouts) - 1)
                if object_b >= object_a:
                    object_b += 1
                result.append(
                    {
                        "id": f"{TASK_NAMES[task]}-{index:07d}",
                        "task": int(task),
                        "content": str(content[generator.randrange(len(content))].resolve()),
                        "style": str(styles[generator.randrange(len(styles))].resolve()),
                        "object_a": str(cutouts[object_a].resolve()),
                        "object_b": str(cutouts[object_b].resolve()),
                        "object_a_label": cutout_labels.get(
                            cutouts[object_a].name, "unknown"
                        ),
                        "object_b_label": cutout_labels.get(
                            cutouts[object_b].name, "unknown"
                        ),
                        "seed": generator.randrange(2**31),
                    }
                )
        generator.shuffle(result)
        return result


class FreeFormMaskGenerator:
    """Máscaras geométricas y de pincel deterministas para inpainting."""

    def __init__(self, minimum_fraction: float = 0.08) -> None:
        if not 0 < minimum_fraction < 0.5:
            raise ValueError("minimum_fraction debe estar entre 0 y 0.5.")
        self._minimum_fraction = minimum_fraction

    def generate(self, image_size: int, seed: int) -> Tensor:
        generator = random.Random(seed)
        mask = Image.new("L", (image_size, image_size), 0)
        draw = ImageDraw.Draw(mask)
        minimum = max(4, int(image_size * 0.18))
        maximum = max(minimum + 1, int(image_size * 0.55))
        width = generator.randint(minimum, maximum)
        height = generator.randint(minimum, maximum)
        left = generator.randint(0, image_size - width)
        top = generator.randint(0, image_size - height)
        draw.rectangle((left, top, left + width, top + height), fill=255)
        for _ in range(generator.randint(1, 4)):
            points = [
                (generator.randrange(image_size), generator.randrange(image_size))
                for _ in range(generator.randint(2, 5))
            ]
            draw.line(
                points,
                fill=255,
                width=generator.randint(max(2, image_size // 24), max(3, image_size // 10)),
                joint="curve",
            )
        tensor: Tensor = pil_to_tensor(mask).float().div(255.0)
        if float(tensor.mean()) < self._minimum_fraction:
            tensor[:, top : top + height, left : left + width] = 1.0
        return tensor


class PhotometricHarmonizer:
    """Adapta color y bordes del objeto al fondo sintético conocido."""

    def __init__(
        self,
        minimum_strength: float = 0.55,
        maximum_strength: float = 0.85,
    ) -> None:
        if not 0 <= minimum_strength <= maximum_strength <= 1:
            raise ValueError("La intensidad de armonización debe estar entre 0 y 1.")
        self._minimum_strength = minimum_strength
        self._maximum_strength = maximum_strength

    def apply(
        self,
        cutout: Image.Image,
        background_crop: Image.Image,
        seed: int,
    ) -> Image.Image:
        rgba = cutout.convert("RGBA")
        background = background_crop.convert("RGB").resize(
            rgba.size, Image.Resampling.BILINEAR
        )
        foreground_tensor = pil_to_tensor(rgba.convert("RGB")).float().div(255.0)
        background_tensor = pil_to_tensor(background).float().div(255.0)
        alpha = pil_to_tensor(rgba.getchannel("A")).float().div(255.0)
        denominator = alpha.sum(dim=(1, 2)).clamp_min(1.0)
        foreground_mean = (foreground_tensor * alpha).sum(dim=(1, 2)) / denominator
        foreground_variance = (
            (foreground_tensor - foreground_mean[:, None, None]).square() * alpha
        ).sum(dim=(1, 2)) / denominator
        background_mean = background_tensor.mean(dim=(1, 2))
        background_std = background_tensor.std(dim=(1, 2)).clamp_min(0.02)
        foreground_std = foreground_variance.sqrt().clamp_min(0.02)
        scale = (background_std / foreground_std).clamp(0.5, 2.0)
        matched = (
            (foreground_tensor - foreground_mean[:, None, None])
            * scale[:, None, None]
            + background_mean[:, None, None]
        ).clamp(0.0, 1.0)
        strength = random.Random(seed).uniform(
            self._minimum_strength, self._maximum_strength
        )
        harmonized = foreground_tensor.lerp(matched, strength)
        rgb_array = harmonized.mul(255).byte().permute(1, 2, 0).numpy()
        feather_radius = max(0.5, max(rgba.size) / 128)
        feathered_alpha = rgba.getchannel("A").filter(
            ImageFilter.GaussianBlur(radius=feather_radius)
        )
        result = Image.fromarray(rgb_array).convert("RGBA")
        result.putalpha(feathered_alpha)
        return result


class TaskAwareEditDataset(Dataset[EditBatch]):
    def __init__(
        self,
        manifest_path: Path,
        split: str,
        image_size: int,
        max_samples: int | None = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("split debe ser 'train' o 'test'.")
        if image_size < 32:
            raise ValueError("image_size debe ser al menos 32.")
        payload = cast(dict[str, Any], json.loads(manifest_path.read_text()))
        records = cast(list[dict[str, Any]], payload["records"][split])
        self._records = records if max_samples is None else records[:max_samples]
        if not self._records:
            raise ValueError(f"El split {split} no contiene muestras.")
        self._image_size = image_size
        self._mask_generator = FreeFormMaskGenerator()
        self._harmonizer = PhotometricHarmonizer()

    def __len__(self) -> int:
        return len(self._records)

    @property
    def sampling_groups(self) -> tuple[str, ...]:
        groups: list[str] = []
        for record in self._records:
            task = EditTask(int(record["task"]))
            if task == EditTask.INPAINT:
                label = "none"
            elif task == EditTask.REMOVE:
                label = str(record.get("object_a_label", "unknown"))
            else:
                label = str(record.get("object_b_label", "unknown"))
            groups.append(f"{TASK_NAMES[task]}:{label}")
        return tuple(groups)

    def __getitem__(self, index: int) -> EditBatch:
        record = self._records[index]
        task = EditTask(int(record["task"]))
        seed = int(record["seed"])
        background = self._load_rgb(Path(str(record["content"])))
        style = self._load_rgb(Path(str(record["style"])))
        condition = torch.zeros_like(background)
        if task == EditTask.INPAINT:
            mask = self._mask_generator.generate(self._image_size, seed)
            target = background
            source = background * (1.0 - mask)
        elif task == EditTask.REMOVE:
            placement = self._placement(seed)
            source, mask, _ = self._composite(
                background,
                Path(str(record["object_a"])),
                seed,
                placement,
            )
            target = background
        else:
            placement = self._placement(seed)
            source, source_mask, _ = self._composite(
                background,
                Path(str(record["object_a"])),
                seed,
                placement,
            )
            target, target_mask, condition = self._composite(
                background,
                Path(str(record["object_b"])),
                seed,
                placement,
            )
            mask = torch.maximum(source_mask, target_mask)
        return {
            "source_image": source,
            "edit_mask": mask,
            "task_id": torch.tensor(int(task), dtype=torch.long),
            "condition_image": condition,
            "style_image": style,
            "target_image": target,
        }

    def _load_rgb(self, path: Path) -> Tensor:
        with Image.open(path) as image:
            fitted = ImageOps.fit(
                image.convert("RGB"),
                (self._image_size, self._image_size),
                method=Image.Resampling.LANCZOS,
            )
            tensor: Tensor = pil_to_tensor(fitted).float().div(255.0)
            return tensor

    def _composite(
        self,
        background: Tensor,
        cutout_path: Path,
        seed: int,
        placement: ObjectPlacement,
    ) -> tuple[Tensor, Tensor, Tensor]:
        background_image = self._to_pil(background).convert("RGBA")
        with Image.open(cutout_path) as raw:
            cutout = raw.convert("RGBA")
        ratio = min(
            placement.maximum_side / cutout.width,
            placement.maximum_side / cutout.height,
        )
        resized = cutout.resize(
            (
                max(1, round(cutout.width * ratio)),
                max(1, round(cutout.height * ratio)),
            ),
            Image.Resampling.LANCZOS,
        )
        left = round(
            (self._image_size - resized.width) * placement.horizontal_fraction
        )
        top = round((self._image_size - resized.height) * placement.vertical_fraction)
        background_crop = background_image.crop(
            (left, top, left + resized.width, top + resized.height)
        )
        harmonized = self._harmonizer.apply(resized, background_crop, seed)
        layer = Image.new("RGBA", background_image.size, (0, 0, 0, 0))
        layer.alpha_composite(harmonized, (left, top))
        composed = Image.alpha_composite(background_image, layer).convert("RGB")
        mask = (pil_to_tensor(layer.getchannel("A")) > 0).float()
        condition_canvas = Image.new("RGBA", background_image.size, (0, 0, 0, 0))
        condition_canvas.alpha_composite(
            resized,
            (left, top),
        )
        condition = pil_to_tensor(condition_canvas.convert("RGB")).float().div(255.0)
        return (
            pil_to_tensor(composed).float().div(255.0),
            mask,
            condition,
        )

    def _placement(self, seed: int) -> ObjectPlacement:
        generator = random.Random(seed)
        return ObjectPlacement(
            maximum_side=generator.randint(
                max(8, self._image_size // 4),
                max(9, self._image_size // 2),
            ),
            horizontal_fraction=generator.random(),
            vertical_fraction=generator.random(),
        )

    @staticmethod
    def _to_pil(tensor: Tensor) -> Image.Image:
        array = tensor.clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
        return Image.fromarray(array)
