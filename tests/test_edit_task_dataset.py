import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, PngImagePlugin
from torchvision.transforms.functional import pil_to_tensor

from mythos_light.domain.models import EditTask, EditTaskDatasetConfig
from mythos_light.infrastructure.edit_task_dataset import (
    EditTaskManifestRepository,
    FreeFormMaskGenerator,
    PhotometricHarmonizer,
    TaskAwareEditDataset,
)

torch = pytest.importorskip("torch")


def _rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color).save(path)


def _cutout(path: Path, color: tuple[int, int, int], ellipse: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (32, 24), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    shape = (4, 3, 28, 21)
    if ellipse:
        draw.ellipse(shape, fill=(*color, 255))
    else:
        draw.rectangle(shape, fill=(*color, 255))
    image.save(path)


def _cutout_with_oversized_text(path: Path) -> None:
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text(
        "oversized",
        "x" * (PngImagePlugin.MAX_TEXT_CHUNK + 1),
        zip=True,
    )
    Image.new("RGBA", (32, 24), (255, 0, 0, 255)).save(path, pnginfo=metadata)


def _source_dataset(root: Path) -> Path:
    for split, color in (
        ("trainA", (50, 80, 100)),
        ("trainB", (100, 50, 80)),
        ("testA", (70, 90, 110)),
        ("testB", (110, 70, 90)),
    ):
        _rgb(root / split / "sample.png", color)
    return root


def test_task_manifest_and_loader_cover_all_three_tasks(tmp_path: Path) -> None:
    source = _source_dataset(tmp_path / "source")
    cutout_train = tmp_path / "cutout-train"
    cutout_test = tmp_path / "cutout-test"
    for directory in (cutout_train, cutout_test):
        _cutout(directory / "one.png", (255, 0, 0), ellipse=False)
        _cutout(directory / "two.png", (0, 255, 0), ellipse=True)
        _cutout_with_oversized_text(directory / "oversized.png")
        (directory / "cutout-manifest.json").write_text(
            json.dumps(
                {
                    "records": [
                        {"cutout": "one.png", "label_id": "/m/one"},
                        {"cutout": "two.png", "label_id": "/m/two"},
                    ]
                }
            )
        )
    artifact = EditTaskManifestRepository().prepare(
        EditTaskDatasetConfig(
            source_dataset_path=source,
            cutout_train_directory=cutout_train,
            cutout_test_directory=cutout_test,
            output_directory=tmp_path / "tasks",
            train_samples_per_task=2,
            eval_samples_per_task=1,
        )
    )

    manifest = json.loads(artifact.manifest_path.read_text())
    assert len(manifest["records"]["train"]) == 6
    assert {record["task"] for record in manifest["records"]["train"]} == {0, 1, 2}
    assert all(split["cutout_images"] == 2 for split in manifest["splits"])
    dataset = TaskAwareEditDataset(artifact.manifest_path, "train", image_size=64)
    assert "inpaint:none" in dataset.sampling_groups
    assert all("unknown" not in group for group in dataset.sampling_groups)
    assert all(
        group == "inpaint:none" or group.endswith(("/m/one", "/m/two"))
        for group in dataset.sampling_groups
    )
    samples = [dataset[index] for index in range(len(dataset))]
    assert {int(sample["task_id"]) for sample in samples} == {
        int(EditTask.INPAINT),
        int(EditTask.REMOVE),
        int(EditTask.REPLACE),
    }
    for sample in samples:
        assert sample["source_image"].shape == (3, 64, 64)
        assert sample["edit_mask"].shape == (1, 64, 64)
        assert sample["target_image"].shape == (3, 64, 64)
        outside = 1.0 - sample["edit_mask"]
        assert torch.allclose(
            sample["source_image"] * outside,
            sample["target_image"] * outside,
            atol=2 / 255,
        )
    replacement = next(
        sample
        for sample in samples
        if int(sample["task_id"]) == int(EditTask.REPLACE)
    )
    condition_pixels = replacement["condition_image"].abs().sum(dim=0) > 0
    assert bool(condition_pixels.any())
    assert bool(
        torch.all(condition_pixels <= replacement["edit_mask"].squeeze(0).bool())
    )


def test_failed_manifest_preparation_does_not_leave_partial_target(tmp_path: Path) -> None:
    source = _source_dataset(tmp_path / "source")
    cutout_train = tmp_path / "cutout-train"
    cutout_test = tmp_path / "cutout-test"
    for directory in (cutout_train, cutout_test):
        directory.mkdir()
        _cutout_with_oversized_text(directory / "oversized.png")

    with pytest.raises(ValueError, match="al menos dos PNG RGBA"):
        EditTaskManifestRepository().prepare(
            EditTaskDatasetConfig(
                source_dataset_path=source,
                cutout_train_directory=cutout_train,
                cutout_test_directory=cutout_test,
                output_directory=tmp_path / "tasks",
                dataset_name="failed",
                train_samples_per_task=2,
                eval_samples_per_task=1,
            )
        )

    assert not (tmp_path / "tasks" / "failed").exists()


def test_free_form_masks_are_reproducible_and_non_empty() -> None:
    generator = FreeFormMaskGenerator()

    first = generator.generate(64, 123)
    second = generator.generate(64, 123)

    assert torch.equal(first, second)
    assert 0.05 < float(first.mean()) < 0.8


def test_photometric_harmonization_matches_background_and_is_reproducible() -> None:
    cutout = Image.new("RGBA", (32, 24), (220, 30, 20, 0))
    ImageDraw.Draw(cutout).rectangle((4, 3, 27, 20), fill=(220, 30, 20, 255))
    background = Image.new("RGB", cutout.size, (80, 100, 120))
    harmonizer = PhotometricHarmonizer(minimum_strength=0.8, maximum_strength=0.8)

    first = harmonizer.apply(cutout, background, seed=42)
    second = harmonizer.apply(cutout, background, seed=42)

    assert first.tobytes() == second.tobytes()
    original = pil_to_tensor(cutout.convert("RGB")).float().mean(dim=(1, 2))
    adapted = pil_to_tensor(first.convert("RGB")).float().mean(dim=(1, 2))
    background_mean = pil_to_tensor(background).float().mean(dim=(1, 2))
    assert float((adapted - background_mean).abs().mean()) < float(
        (original - background_mean).abs().mean()
    )
    assert first.getchannel("A").getextrema() == (0, 255)
