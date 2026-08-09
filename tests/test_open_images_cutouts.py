import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from mythos_light.domain.models import OpenImagesCutoutConfig
from mythos_light.infrastructure.open_images_cutouts import (
    OpenImagesSegmentationCutoutRepository,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_open_images_masks_become_auditable_rgba_cutouts(tmp_path: Path) -> None:
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (40, 32), (120, 80, 40)).save(images / "abc123.jpg")
    mask = Image.new("L", (10, 8), 0)
    ImageDraw.Draw(mask).ellipse((2, 1, 8, 7), fill=255)
    mask.save(masks / "abc123_m01_box.png")

    annotations = tmp_path / "masks_data.csv"
    fields = [
        "MaskPath",
        "ImageID",
        "LabelName",
        "BoxID",
        "BoxXMin",
        "BoxXMax",
        "BoxYMin",
        "BoxYMax",
        "PredictedIoU",
        "Clicks",
    ]
    _write_csv(
        annotations,
        fields,
        [
            {
                "MaskPath": "abc123_m01_box.png",
                "ImageID": "abc123",
                "LabelName": "/m/01",
                "BoxID": "box",
                "BoxXMin": "0.2",
                "BoxXMax": "0.8",
                "BoxYMin": "0.1",
                "BoxYMax": "0.9",
                "PredictedIoU": "0.94",
                "Clicks": "",
            },
            {
                "MaskPath": "missing.png",
                "ImageID": "abc123",
                "LabelName": "/m/01",
                "BoxID": "missing",
                "BoxXMin": "0",
                "BoxXMax": "1",
                "BoxYMin": "0",
                "BoxYMax": "1",
                "PredictedIoU": "",
                "Clicks": "",
            },
        ],
    )
    descriptions = tmp_path / "classes.csv"
    descriptions.write_text("/m/01,Handbag\n", encoding="utf-8")
    metadata = tmp_path / "metadata.csv"
    _write_csv(
        metadata,
        ["ImageID", "License", "Author", "OriginalURL", "OriginalLandingURL"],
        [
            {
                "ImageID": "abc123",
                "License": "https://creativecommons.org/licenses/by/2.0/",
                "Author": "Example Author",
                "OriginalURL": "https://example.test/image.jpg",
                "OriginalLandingURL": "https://example.test/landing",
            }
        ],
    )

    artifact = OpenImagesSegmentationCutoutRepository().prepare(
        OpenImagesCutoutConfig(
            images_directory=images,
            masks_directory=masks,
            annotations_csv=annotations,
            output_directory=tmp_path / "cutouts",
            split="train",
            image_metadata_csv=metadata,
            class_descriptions_csv=descriptions,
            labels=("/m/01",),
            max_cutouts=10,
            minimum_mask_pixels=4,
        )
    )

    assert artifact.cutouts == 1
    assert artifact.missing_masks == 1
    output = artifact.path / "train_abc123_m01_box.png"
    with Image.open(output) as cutout:
        assert cutout.mode == "RGBA"
        assert cutout.getchannel("A").getextrema() == (0, 255)
    manifest = json.loads(artifact.manifest_path.read_text())
    record = manifest["records"][0]
    assert record["label_name"] == "Handbag"
    assert record["image_metadata"]["author"] == "Example Author"
    assert record["predicted_iou"] == 0.94
