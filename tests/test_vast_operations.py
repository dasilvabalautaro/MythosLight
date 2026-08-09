import json
import os
import runpy
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast


def _audit_function() -> Callable[[Path, int, int], dict[str, Any]]:
    script = Path(__file__).parents[1] / "scripts/preflight_vast.py"
    namespace = runpy.run_path(str(script))
    return cast(Callable[[Path, int, int], dict[str, Any]], namespace["audit_manifest"])


def _open_images_functions() -> dict[str, Any]:
    script = Path(__file__).parents[1] / "scripts/plan_open_images_subset.py"
    return runpy.run_path(str(script))


def _mask_extraction_functions() -> dict[str, Any]:
    script = Path(__file__).parents[1] / "scripts/extract_open_images_masks.py"
    return runpy.run_path(str(script))


def test_vast_manifest_audit_checks_counts_tasks_and_assets(tmp_path: Path) -> None:
    assets = []
    for index in range(4):
        asset = tmp_path / f"asset-{index}.png"
        asset.touch()
        assets.append(str(asset))
    records = [
        {
            "id": f"sample-{task}",
            "task": task,
            "content": assets[0],
            "style": assets[1],
            "object_a": assets[2],
            "object_b": assets[3],
            "seed": task,
        }
        for task in range(3)
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": {"train": records, "test": records}}))

    report = _audit_function()(manifest, 3, 3)

    assert report["valid"] is True
    assert report["splits"]["train"]["task_counts"] == {
        "inpaint": 1,
        "remove": 1,
        "replace": 1,
    }
    assert len(report["sha256"]) == 64


def test_vast_manifest_audit_rejects_missing_files_and_excess_samples(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.png"
    record = {
        "id": "broken",
        "task": 0,
        "content": str(missing),
        "style": str(missing),
        "object_a": str(missing),
        "object_b": str(missing),
        "seed": 1,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": {"train": [record], "test": [record]}}))

    report = _audit_function()(manifest, 2, 2)

    assert report["valid"] is False
    assert report["missing_assets_preview"]
    assert any("se solicitaron 2" in error for error in report["invalid_records_preview"])


def test_vast_launcher_dry_run_exposes_gpu_safety_options(tmp_path: Path) -> None:
    project = Path(__file__).parents[1]
    environment = os.environ.copy()
    environment.update(
        {
            "MYTHOS_PROJECT_DIR": str(project),
            "MYTHOS_OUTPUT_DIR": str(tmp_path / "run"),
            "MYTHOS_RUN_NAME": "test-run",
            "MYTHOS_DRY_RUN": "1",
        }
    )

    completed = subprocess.run(
        ["bash", "scripts/train_vast.sh"],
        cwd=project,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--require-cuda" in completed.stdout
    assert "--mixed-precision" in completed.stdout
    assert "--num-workers" in completed.stdout
    assert "--checkpoint-every 1" in completed.stdout
    assert "Python:" in completed.stdout
    assert "-m mythos_light train-edit-tasks" in completed.stdout
    assert "--style-weight 0" in completed.stdout
    assert "--edge-weight 0.1" in completed.stdout
    assert "--replacement-weight 0.25" in completed.stdout
    assert "--discriminator-learning-rate 0.00005" in completed.stdout
    assert "--discriminator-base-channels 16" in completed.stdout
    assert "--pipeline-version 2" in completed.stdout


def test_vast_launcher_rejects_an_unavailable_python(tmp_path: Path) -> None:
    project = Path(__file__).parents[1]
    environment = os.environ.copy()
    environment.update(
        {
            "MYTHOS_PROJECT_DIR": str(project),
            "MYTHOS_OUTPUT_DIR": str(tmp_path / "run"),
            "MYTHOS_RUN_NAME": "test-run",
            "MYTHOS_DRY_RUN": "1",
            "MYTHOS_PYTHON": "python-that-does-not-exist",
        }
    )

    completed = subprocess.run(
        ["bash", "scripts/train_vast.sh"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "no se encontró un ejecutable" in completed.stderr


def test_open_images_plan_balances_classes_and_writes_download_inputs(
    tmp_path: Path,
) -> None:
    descriptions = tmp_path / "classes.csv"
    descriptions.write_text("/m/shirt,Shirt\n/m/shoe,Shoe\n")
    annotations = tmp_path / "annotations.csv"
    fields = ["ImageID", "LabelName", "MaskPath"]
    with annotations.open("w", newline="") as stream:
        import csv

        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(8):
            mid = "/m/shirt" if index < 6 else "/m/shoe"
            writer.writerow(
                {
                    "ImageID": f"{index:x}000000000000000",
                    "LabelName": mid,
                    "MaskPath": f"mask-{index}.png",
                }
            )
    functions = _open_images_functions()
    select = cast(Any, functions["select_annotations"])
    write = cast(Any, functions["write_plan"])

    fieldnames, records, available = select(
        annotations, {"/m/shirt", "/m/shoe"}, 2, 42
    )
    manifest = write(
        tmp_path / "plan",
        "train",
        fieldnames,
        records,
        {"/m/shirt": "Shirt", "/m/shoe": "Shoe"},
        available,
        2,
        42,
    )

    assert len(records) == 4
    assert manifest["records"] == 4
    image_ids = (tmp_path / "plan/image-ids.txt").read_text().splitlines()
    assert len(image_ids) == 4
    assert all(image_id.startswith("train/") for image_id in image_ids)
    assert manifest["split"] == "train"
    assert json.loads((tmp_path / "plan/subset-plan.json").read_text())["seed"] == 42


def test_extract_open_images_masks_only_materializes_planned_files(
    tmp_path: Path,
) -> None:
    plan = tmp_path / "masks_data.csv"
    plan.write_text(
        "ImageID,MaskPath\n0abc,mask-a.png\n1def,nested/mask-b.png\n"
    )
    archives = tmp_path / "archives"
    archives.mkdir()
    with zipfile.ZipFile(archives / "0.zip", "w") as archive:
        archive.writestr("mask-a.png", b"selected-a")
        archive.writestr("unused.png", b"unused")
    with zipfile.ZipFile(archives / "1.zip", "w") as archive:
        archive.writestr("nested/mask-b.png", b"selected-b")

    extract = cast(Any, _mask_extraction_functions()["extract_selected_masks"])
    output = tmp_path / "masks"
    result = extract(plan, archives, output)

    assert result == {"archives": 2, "requested": 2, "extracted": 2}
    assert (output / "mask-a.png").read_bytes() == b"selected-a"
    assert (output / "mask-b.png").read_bytes() == b"selected-b"
    assert not (output / "unused.png").exists()
