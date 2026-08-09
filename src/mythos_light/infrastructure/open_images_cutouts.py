from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from mythos_light.domain.models import (
    OpenImagesCutoutArtifact,
    OpenImagesCutoutConfig,
)
from mythos_light.domain.repositories import OpenImagesCutoutRepository
from mythos_light.infrastructure.cycle_gan_dataset import IMAGE_EXTENSIONS

REQUIRED_COLUMNS = {
    "MaskPath",
    "ImageID",
    "LabelName",
    "BoxID",
    "BoxXMin",
    "BoxXMax",
    "BoxYMin",
    "BoxYMax",
}


class OpenImagesSegmentationCutoutRepository(OpenImagesCutoutRepository):
    """Convierte máscaras binarias oficiales en recortes RGBA por instancia."""

    def prepare(self, config: OpenImagesCutoutConfig) -> OpenImagesCutoutArtifact:
        self._validate_sources(config)
        target = config.output_directory / config.split
        if target.exists():
            raise ValueError(
                f"El destino ya existe: {target}. Elige otro output para versionar."
            )
        target.mkdir(parents=True)

        labels = set(config.labels)
        records: list[dict[str, Any]] = []
        missing_images = 0
        missing_masks = 0
        rejected_masks = 0
        with config.annotations_csv.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            columns = set(reader.fieldnames or ())
            missing_columns = REQUIRED_COLUMNS - columns
            if missing_columns:
                joined = ", ".join(sorted(missing_columns))
                raise ValueError(f"Faltan columnas en masks_data.csv: {joined}")

            for row in reader:
                label = row["LabelName"].strip()
                if labels and label not in labels:
                    continue
                image_path = self._image_path(config.images_directory, row["ImageID"])
                if image_path is None:
                    missing_images += 1
                    continue
                mask_path = config.masks_directory / Path(row["MaskPath"]).name
                if not mask_path.is_file():
                    missing_masks += 1
                    continue
                record = self._write_cutout(
                    config=config,
                    row=row,
                    image_path=image_path,
                    mask_path=mask_path,
                    target=target,
                )
                if record is None:
                    rejected_masks += 1
                    continue
                records.append(record)
                if len(records) >= config.max_cutouts:
                    break

        if not records:
            raise ValueError(
                "No se produjo ningún recorte. Revisa imágenes, máscaras, labels y umbral."
            )
        self._attach_class_names(records, config.class_descriptions_csv)
        self._attach_image_metadata(records, config.image_metadata_csv)
        manifest_path = target / "cutout-manifest.json"
        payload = {
            "schema_version": 1,
            "dataset": "Open Images V7 instance segmentations",
            "split": config.split,
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "sources": {
                "images_directory": str(config.images_directory),
                "masks_directory": str(config.masks_directory),
                "annotations_csv": str(config.annotations_csv),
                "image_metadata_csv": (
                    str(config.image_metadata_csv)
                    if config.image_metadata_csv is not None
                    else None
                ),
                "class_descriptions_csv": (
                    str(config.class_descriptions_csv)
                    if config.class_descriptions_csv is not None
                    else None
                ),
            },
            "filters": {
                "labels": sorted(labels),
                "max_cutouts": config.max_cutouts,
                "minimum_mask_pixels": config.minimum_mask_pixels,
            },
            "statistics": {
                "cutouts": len(records),
                "missing_images": missing_images,
                "missing_masks": missing_masks,
                "rejected_masks": rejected_masks,
            },
            "records": records,
        }
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return OpenImagesCutoutArtifact(
            split=config.split,
            path=target,
            manifest_path=manifest_path,
            cutouts=len(records),
            missing_images=missing_images,
            missing_masks=missing_masks,
            rejected_masks=rejected_masks,
        )

    @staticmethod
    def _validate_sources(config: OpenImagesCutoutConfig) -> None:
        if not config.images_directory.is_dir():
            raise ValueError(f"No existe images_directory: {config.images_directory}")
        if not config.masks_directory.is_dir():
            raise ValueError(f"No existe masks_directory: {config.masks_directory}")
        if not config.annotations_csv.is_file():
            raise ValueError(f"No existe annotations_csv: {config.annotations_csv}")
        for optional in (config.image_metadata_csv, config.class_descriptions_csv):
            if optional is not None and not optional.is_file():
                raise ValueError(f"No existe el CSV opcional: {optional}")

    @staticmethod
    def _image_path(directory: Path, image_id: str) -> Path | None:
        for extension in sorted(IMAGE_EXTENSIONS):
            candidate = directory / f"{image_id}{extension}"
            if candidate.is_file():
                return candidate
            uppercase = directory / f"{image_id}{extension.upper()}"
            if uppercase.is_file():
                return uppercase
        return None

    @staticmethod
    def _write_cutout(
        config: OpenImagesCutoutConfig,
        row: dict[str, str],
        image_path: Path,
        mask_path: Path,
        target: Path,
    ) -> dict[str, Any] | None:
        try:
            with Image.open(image_path) as raw_image:
                image = raw_image.convert("RGB")
            with Image.open(mask_path) as raw_mask:
                mask = raw_mask.convert("L")
        except OSError:
            return None

        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        mask = mask.point(lambda value: 255 if value > 0 else 0)
        histogram = mask.histogram()
        mask_pixels = sum(histogram[1:])
        bounding_box = mask.getbbox()
        if mask_pixels < config.minimum_mask_pixels or bounding_box is None:
            return None

        left, top, right, bottom = bounding_box
        padding = max(1, round(max(right - left, bottom - top) * 0.02))
        crop_box = (
            max(0, left - padding),
            max(0, top - padding),
            min(image.width, right + padding),
            min(image.height, bottom + padding),
        )
        rgba = image.convert("RGBA")
        rgba.putalpha(mask)
        cutout = rgba.crop(crop_box)
        output_name = f"{config.split}_{mask_path.stem}.png"
        output_path = target / output_name
        cutout.save(output_path, format="PNG", optimize=True)
        return {
            "cutout": output_name,
            "image_id": row["ImageID"],
            "label_id": row["LabelName"],
            "box_id": row["BoxID"],
            "source_image": str(image_path),
            "source_mask": str(mask_path),
            "mask_pixels": mask_pixels,
            "original_size": [image.width, image.height],
            "crop_box_pixels": list(crop_box),
            "source_box_normalized": [
                float(row["BoxXMin"]),
                float(row["BoxYMin"]),
                float(row["BoxXMax"]),
                float(row["BoxYMax"]),
            ],
            "predicted_iou": (
                float(row["PredictedIoU"])
                if row.get("PredictedIoU", "").strip()
                else None
            ),
        }

    @staticmethod
    def _attach_class_names(
        records: list[dict[str, Any]], descriptions_csv: Path | None
    ) -> None:
        if descriptions_csv is None:
            return
        wanted = {str(record["label_id"]) for record in records}
        names: dict[str, str] = {}
        with descriptions_csv.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.reader(source):
                if len(row) >= 2 and row[0] in wanted:
                    names[row[0]] = row[1]
        for record in records:
            record["label_name"] = names.get(str(record["label_id"]))

    @staticmethod
    def _attach_image_metadata(
        records: list[dict[str, Any]], metadata_csv: Path | None
    ) -> None:
        if metadata_csv is None:
            return
        wanted = {str(record["image_id"]) for record in records}
        metadata: dict[str, dict[str, str | None]] = {}
        with metadata_csv.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                image_id = row.get("ImageID", "")
                if image_id in wanted:
                    metadata[image_id] = {
                        "license": row.get("License") or None,
                        "author": row.get("Author") or None,
                        "original_url": row.get("OriginalURL") or None,
                        "landing_url": row.get("OriginalLandingURL") or None,
                    }
        for record in records:
            record["image_metadata"] = metadata.get(str(record["image_id"]))
