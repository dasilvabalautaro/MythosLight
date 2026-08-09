from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from mythos_light.domain.models import (
    EditTask,
    VisualRegressionSuiteArtifact,
    VisualRegressionSuiteConfig,
)
from mythos_light.domain.repositories import VisualRegressionSuiteRepository
from mythos_light.infrastructure.edit_task_dataset import TASK_NAMES

ASSET_FIELDS = ("content", "style", "object_a", "object_b")
SELECTION_ALGORITHM = "balanced-task-class-round-robin-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regression_class(record: dict[str, Any]) -> str:
    task = EditTask(int(record["task"]))
    if task == EditTask.INPAINT:
        return "none"
    if task == EditTask.REMOVE:
        return str(record.get("object_a_label") or "unknown")
    return str(record.get("object_b_label") or "unknown")


def balanced_regression_records(
    records: list[dict[str, Any]], samples_per_task: int, seed: int
) -> list[dict[str, Any]]:
    """Selecciona cada tarea por turnos entre sus clases disponibles."""

    selected: list[dict[str, Any]] = []
    for task in EditTask:
        task_records = [record for record in records if int(record["task"]) == int(task)]
        if len(task_records) < samples_per_task:
            raise ValueError(
                f"{TASK_NAMES[task]} sólo contiene {len(task_records)} casos; "
                f"se solicitaron {samples_per_task}."
            )
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in task_records:
            buckets[regression_class(record)].append(record)
        generator = random.Random(seed + int(task) * 100_003)
        labels = sorted(buckets)
        generator.shuffle(labels)
        for bucket in buckets.values():
            bucket.sort(key=lambda item: str(item.get("id", "")))
            generator.shuffle(bucket)
        task_selection: list[dict[str, Any]] = []
        while len(task_selection) < samples_per_task:
            progressed = False
            for label in labels:
                if buckets[label]:
                    task_selection.append(buckets[label].pop())
                    progressed = True
                    if len(task_selection) == samples_per_task:
                        break
            if not progressed:
                raise RuntimeError("La selección balanceada se agotó inesperadamente.")
        selected.extend(task_selection)
    random.Random(seed + 900_001).shuffle(selected)
    return selected


def suite_fingerprint(records: list[dict[str, Any]], source_sha256: str) -> str:
    identity = {
        "algorithm": SELECTION_ALGORITHM,
        "source_manifest_sha256": source_sha256,
        "records": [
            {
                "regression_id": record["regression_id"],
                "source_id": record.get("id"),
                "task": record["task"],
                "seed": record["seed"],
                "class": regression_class(record),
                "asset_sha256": record["asset_sha256"],
            }
            for record in records
        ],
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class HashedVisualRegressionSuiteRepository(VisualRegressionSuiteRepository):
    """Congela recetas exactas sin copiar los datasets voluminosos."""

    def prepare(
        self, config: VisualRegressionSuiteConfig
    ) -> VisualRegressionSuiteArtifact:
        target = config.output_directory / config.suite_name
        if target.exists():
            raise ValueError(
                f"El destino ya existe: {target}. Usa otro suite_name para versionar."
            )
        payload = cast(
            dict[str, Any], json.loads(config.manifest_path.read_text(encoding="utf-8"))
        )
        records = cast(list[dict[str, Any]], payload.get("records", {}).get("test", []))
        if not records:
            raise ValueError("El manifiesto no contiene records.test.")
        selected = balanced_regression_records(
            [dict(record) for record in records], config.samples_per_task, config.seed
        )
        hash_cache: dict[Path, str] = {}
        frozen: list[dict[str, Any]] = []
        for index, record in enumerate(selected, start=1):
            asset_hashes: dict[str, str] = {}
            for field in ASSET_FIELDS:
                asset = Path(str(record[field])).expanduser().resolve()
                if not asset.is_file():
                    raise ValueError(f"No existe el insumo {field}: {asset}")
                if asset not in hash_cache:
                    hash_cache[asset] = sha256_file(asset)
                asset_hashes[field] = hash_cache[asset]
                record[field] = str(asset)
            record["regression_id"] = f"R{index:06d}"
            record["regression_class"] = regression_class(record)
            record["asset_sha256"] = asset_hashes
            frozen.append(record)
        source_hash = sha256_file(config.manifest_path)
        fingerprint = suite_fingerprint(frozen, source_hash)
        counts = Counter(TASK_NAMES[EditTask(int(record["task"]))] for record in frozen)
        class_counts = Counter(
            f"{TASK_NAMES[EditTask(int(record['task']))]}:{record['regression_class']}"
            for record in frozen
        )
        target.mkdir(parents=True)
        manifest_path = target / "regression-manifest.json"
        frozen_payload = {
            "schema_version": 1,
            "suite": config.suite_name,
            "purpose": "development visual regression; not an inference contract",
            "prepared_at": datetime.now(timezone.utc).isoformat(),
            "selection": {
                "algorithm": SELECTION_ALGORITHM,
                "seed": config.seed,
                "samples_per_task": config.samples_per_task,
                "task_counts": dict(sorted(counts.items())),
                "class_counts": dict(sorted(class_counts.items())),
            },
            "source_manifest": str(config.manifest_path),
            "source_manifest_sha256": source_hash,
            "suite_fingerprint": fingerprint,
            "records": {"test": frozen},
        }
        manifest_path.write_text(
            json.dumps(frozen_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return VisualRegressionSuiteArtifact(
            config.suite_name, target, manifest_path, fingerprint, len(frozen)
        )
