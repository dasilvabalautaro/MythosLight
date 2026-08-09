import json
from pathlib import Path

import pytest
from PIL import Image

from mythos_light.domain.models import EditorDatasetConfig
from mythos_light.infrastructure.cycle_gan_dataset import UnpairedPhotoDataset
from mythos_light.infrastructure.editor_dataset import (
    CompositeEditorDatasetRepository,
)


def _image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 32), color).save(path)


def _coco_split(root: Path, name: str) -> tuple[Path, Path]:
    images = root / name
    _image(images / "person.jpg", (100, 20, 20))
    _image(images / "ignored.jpg", (20, 100, 20))
    annotations = root / f"{name}.json"
    annotations.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "person"}],
                "images": [
                    {"id": 10, "file_name": "person.jpg"},
                    {"id": 11, "file_name": "ignored.jpg"},
                ],
                "annotations": [
                    {"image_id": 10, "category_id": 1, "num_keypoints": 12},
                    {"image_id": 11, "category_id": 1, "num_keypoints": 2},
                ],
            }
        ),
        encoding="utf-8",
    )
    return images, annotations


def test_composite_editor_dataset_maps_three_sources_to_two_domains(
    tmp_path: Path,
) -> None:
    coco_train_images, coco_train_annotations = _coco_split(tmp_path, "coco-train")
    coco_val_images, coco_val_annotations = _coco_split(tmp_path, "coco-val")
    style_train = tmp_path / "styles-train"
    style_test = tmp_path / "styles-test"
    objects_train = tmp_path / "objects-train"
    objects_test = tmp_path / "objects-test"
    _image(style_train / "style.png", (10, 10, 200))
    _image(style_test / "style.png", (20, 20, 220))
    _image(objects_train / "object.png", (200, 200, 10))
    _image(objects_test / "object.png", (220, 220, 20))

    result = CompositeEditorDatasetRepository().prepare(
        EditorDatasetConfig(
            data_directory=tmp_path / "data",
            dataset_name="photographic_editor_v1",
            coco_train_images=coco_train_images,
            coco_train_keypoints=coco_train_annotations,
            coco_val_images=coco_val_images,
            coco_val_keypoints=coco_val_annotations,
            style_train_directory=style_train,
            style_test_directory=style_test,
            object_source="open-images",
            object_train_directory=objects_train,
            object_test_directory=objects_test,
            train_people=1,
            eval_people=1,
            train_objects=1,
            eval_objects=1,
            train_styles=1,
            eval_styles=1,
            min_visible_keypoints=5,
        )
    )

    split_counts = {split.name: split.images for split in result.dataset.splits}
    assert split_counts == {"trainA": 2, "trainB": 1, "testA": 2, "testB": 1}
    assert result.dataset.domain_a == "photographic content: people and objects"
    assert result.dataset.domain_b == "target artistic style references"
    source_manifest = json.loads(result.source_manifest_path.read_text())
    assert source_manifest["architecture"]["pairing"] == "unpaired"
    assert {record["source"] for record in source_manifest["records"]["trainA"]} == {
        "coco-person-keypoints",
        "open-images",
    }
    assert source_manifest["records"]["trainA"][0]["metadata"][
        "max_visible_keypoints"
    ] == 12
    training_dataset = UnpairedPhotoDataset(
        result.dataset.path,
        phase="train",
        image_size=64,
        max_samples=8,
        seed=42,
        augment=False,
    )
    sample = training_dataset[0]
    assert sample["real_a"].shape == (3, 64, 64)
    assert sample["real_b"].shape == (3, 64, 64)


def test_open_images_configuration_requires_both_splits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Open Images requiere"):
        EditorDatasetConfig(
            data_directory=tmp_path,
            dataset_name="editor",
            coco_train_images=tmp_path,
            coco_train_keypoints=tmp_path / "train.json",
            coco_val_images=tmp_path,
            coco_val_keypoints=tmp_path / "val.json",
            style_train_directory=tmp_path,
            style_test_directory=tmp_path,
            object_source="open-images",
        )
