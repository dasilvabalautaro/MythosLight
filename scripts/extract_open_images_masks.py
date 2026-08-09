#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


def selected_masks(plan_csv: Path) -> dict[str, set[str]]:
    masks_by_suffix: dict[str, set[str]] = defaultdict(set)
    with plan_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"ImageID", "MaskPath"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("El plan debe contener ImageID y MaskPath.")
        for row in reader:
            image_id = row["ImageID"].strip().lower()
            mask_name = Path(row["MaskPath"].strip()).name
            if not image_id or not mask_name:
                raise ValueError("El plan contiene ImageID o MaskPath vacío.")
            masks_by_suffix[image_id[0]].add(mask_name)
    return dict(masks_by_suffix)


def extract_selected_masks(
    plan_csv: Path,
    archives_directory: Path,
    output_directory: Path,
) -> dict[str, int]:
    masks_by_suffix = selected_masks(plan_csv)
    if output_directory.exists() and any(output_directory.iterdir()):
        raise ValueError(f"El destino no está vacío: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    requested = sum(len(names) for names in masks_by_suffix.values())
    extracted = 0
    for suffix, names in sorted(masks_by_suffix.items()):
        archive_path = archives_directory / f"{suffix}.zip"
        if not archive_path.is_file():
            raise ValueError(f"Falta el archivo de máscaras: {archive_path}")
        with zipfile.ZipFile(archive_path) as archive:
            members = {
                Path(info.filename).name: info
                for info in archive.infolist()
                if not info.is_dir()
            }
            missing = sorted(names - members.keys())
            if missing:
                preview = ", ".join(missing[:5])
                raise ValueError(
                    f"Faltan {len(missing)} máscaras en {archive_path.name}: {preview}"
                )
            for name in sorted(names):
                target = output_directory / name
                with archive.open(members[name]) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted += 1
    return {
        "archives": len(masks_by_suffix),
        "requested": requested,
        "extracted": extracted,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extrae únicamente las máscaras incluidas en un plan Open Images."
    )
    parser.add_argument("--plan-csv", type=Path, required=True)
    parser.add_argument("--archives-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        result = extract_selected_masks(
            arguments.plan_csv,
            arguments.archives_dir,
            arguments.output_dir,
        )
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Error: {error}") from error
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
