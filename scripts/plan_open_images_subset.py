#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def class_descriptions(path: Path) -> dict[str, list[str]]:
    result: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2:
                result[row[1].strip().casefold()].append(row[0].strip())
    return dict(result)


def select_annotations(
    annotations_path: Path,
    selected_mids: set[str],
    maximum_per_class: int,
    seed: int,
) -> tuple[list[str], list[dict[str, str]], dict[str, int]]:
    generator = random.Random(seed)
    reservoirs: dict[str, list[dict[str, str]]] = {
        mid: [] for mid in selected_mids
    }
    seen: Counter[str] = Counter()
    with annotations_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or ())
        required = {"ImageID", "LabelName", "MaskPath"}
        if not required.issubset(fieldnames):
            raise ValueError(
                "El CSV de segmentaciones no contiene ImageID, LabelName y MaskPath."
            )
        for row in reader:
            mid = row["LabelName"].strip()
            if mid not in selected_mids:
                continue
            seen[mid] += 1
            reservoir = reservoirs[mid]
            if len(reservoir) < maximum_per_class:
                reservoir.append(dict(row))
                continue
            replacement = generator.randrange(seen[mid])
            if replacement < maximum_per_class:
                reservoir[replacement] = dict(row)
    selected = [record for reservoir in reservoirs.values() for record in reservoir]
    selected.sort(key=lambda row: (row["ImageID"], row["MaskPath"]))
    return fieldnames, selected, dict(seen)


def write_plan(
    output_directory: Path,
    split: str,
    fieldnames: list[str],
    records: list[dict[str, str]],
    names_by_mid: dict[str, str],
    available_counts: dict[str, int],
    maximum_per_class: int,
    seed: int,
) -> dict[str, Any]:
    if output_directory.exists():
        raise ValueError(f"El destino ya existe: {output_directory}")
    output_directory.mkdir(parents=True)
    annotations = output_directory / "masks_data.csv"
    with annotations.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    image_ids = sorted({record["ImageID"] for record in records})
    (output_directory / "image-ids.txt").write_text(
        "\n".join(f"{split}/{image_id}" for image_id in image_ids) + "\n",
        encoding="utf-8",
    )
    suffixes = sorted({image_id[0].lower() for image_id in image_ids})
    (output_directory / "mask-archives.txt").write_text(
        "\n".join(suffixes) + "\n", encoding="utf-8"
    )
    selected_counts = Counter(record["LabelName"] for record in records)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "seed": seed,
        "maximum_per_class": maximum_per_class,
        "records": len(records),
        "images": len(image_ids),
        "mask_archive_suffixes": suffixes,
        "classes": [
            {
                "mid": mid,
                "name": names_by_mid[mid],
                "available": available_counts.get(mid, 0),
                "selected": selected_counts[mid],
            }
            for mid in sorted(names_by_mid)
        ],
    }
    (output_directory / "subset-plan.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resuelve nombres y planifica un subconjunto segmentado Open Images."
    )
    parser.add_argument("--class-descriptions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--class-name", action="append", default=[])
    parser.add_argument("--search-class")
    parser.add_argument("--maximum-per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    descriptions = class_descriptions(arguments.class_descriptions)
    if arguments.search_class:
        query = arguments.search_class.casefold()
        matches = [
            {"name": name, "mids": mids}
            for name, mids in descriptions.items()
            if query in name
        ]
        print(json.dumps(matches[:100], indent=2, ensure_ascii=False))
        return 0
    if (
        arguments.annotations is None
        or arguments.output is None
        or arguments.split is None
    ):
        raise SystemExit(
            "--annotations, --output y --split son obligatorios al crear un plan."
        )
    if not arguments.class_name:
        raise SystemExit("Repite --class-name al menos una vez.")
    if arguments.maximum_per_class <= 0:
        raise SystemExit("--maximum-per-class debe ser positivo.")
    names_by_mid: dict[str, str] = {}
    for requested_name in arguments.class_name:
        mids = descriptions.get(requested_name.strip().casefold(), [])
        if not mids:
            raise SystemExit(f"Clase Open Images desconocida: {requested_name!r}.")
        if len(mids) > 1:
            raise SystemExit(f"Nombre de clase ambiguo: {requested_name!r}: {mids}")
        names_by_mid[mids[0]] = requested_name.strip()
    fieldnames, records, available = select_annotations(
        arguments.annotations,
        set(names_by_mid),
        arguments.maximum_per_class,
        arguments.seed,
    )
    absent = [name for mid, name in names_by_mid.items() if available.get(mid, 0) == 0]
    if absent:
        raise SystemExit("Clases sin segmentaciones: " + ", ".join(absent))
    manifest = write_plan(
        arguments.output,
        arguments.split,
        fieldnames,
        records,
        names_by_mid,
        available,
        arguments.maximum_per_class,
        arguments.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
