#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_MODEL_FILES = (
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
)
REQUIRED_RECORD_FIELDS = (
    "task",
    "content",
    "style",
    "object_a",
    "object_b",
    "seed",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(
    manifest_path: Path,
    train_samples: int,
    eval_samples: int,
) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("La raíz del manifiesto debe ser un objeto JSON.")
    records = payload.get("records", {})
    if not isinstance(records, dict):
        raise ValueError("records debe ser un objeto con splits train y test.")
    result: dict[str, Any] = {"sha256": sha256_file(manifest_path), "splits": {}}
    missing_assets: list[str] = []
    invalid_records: list[str] = []
    for split, requested in (("train", train_samples), ("test", eval_samples)):
        split_records = records.get(split, [])
        if not isinstance(split_records, list):
            raise ValueError(f"records.{split} debe ser una lista.")
        task_counts = {"inpaint": 0, "remove": 0, "replace": 0}
        for index, record in enumerate(split_records):
            identifier = str(record.get("id", f"{split}:{index}"))
            absent = [field for field in REQUIRED_RECORD_FIELDS if field not in record]
            if absent:
                invalid_records.append(f"{identifier}: {','.join(absent)}")
                continue
            task = int(record["task"])
            if task not in (0, 1, 2):
                invalid_records.append(f"{identifier}: task={task}")
                continue
            task_counts[("inpaint", "remove", "replace")[task]] += 1
            for field in ("content", "style", "object_a", "object_b"):
                asset = Path(str(record[field]))
                if not asset.is_file() and len(missing_assets) < 20:
                    missing_assets.append(f"{identifier}:{field}:{asset}")
        result["splits"][split] = {
            "records": len(split_records),
            "requested": requested,
            "task_counts": task_counts,
        }
        if len(split_records) < requested:
            invalid_records.append(
                f"{split}: contiene {len(split_records)} y se solicitaron {requested}"
            )
        if any(count == 0 for count in task_counts.values()):
            invalid_records.append(f"{split}: no cubre las tres tareas")
    result["missing_assets_preview"] = missing_assets
    result["invalid_records_preview"] = invalid_records[:20]
    result["valid"] = not missing_assets and not invalid_records
    return result


def _command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audita una instancia Vast.ai antes del entrenamiento Mythos Light."
    )
    parser.add_argument(
        "--model-path", type=Path, default=Path("models/segformer-b0-ade-512")
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--train-samples", type=int, default=1)
    parser.add_argument("--eval-samples", type=int, default=1)
    parser.add_argument("--min-vram-gib", type=float, default=20.0)
    parser.add_argument("--min-free-disk-gib", type=float, default=80.0)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/environment/vast-preflight.json")
    )
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    project = Path.cwd().resolve()
    errors: list[str] = []
    if not (project / "pyproject.toml").is_file():
        errors.append("Ejecuta el preflight desde la raíz del repositorio.")
    disk = shutil.disk_usage(project)
    free_disk_gib = disk.free / 2**30
    if free_disk_gib < arguments.min_free_disk_gib:
        errors.append(
            f"Disco libre insuficiente: {free_disk_gib:.1f} GiB; "
            f"mínimo {arguments.min_free_disk_gib:.1f} GiB."
        )

    model_path = arguments.model_path.expanduser().resolve()
    missing_model_files = [
        name for name in REQUIRED_MODEL_FILES if not (model_path / name).is_file()
    ]
    if missing_model_files:
        errors.append("SegFormer incompleto: " + ", ".join(missing_model_files))
    model_hash = (
        sha256_file(model_path / "model.safetensors")
        if not missing_model_files
        else None
    )

    manifest_report: dict[str, Any] | None = None
    if arguments.manifest is not None:
        manifest = arguments.manifest.expanduser().resolve()
        if not manifest.is_file():
            errors.append(f"No existe el manifiesto: {manifest}")
        else:
            try:
                manifest_report = audit_manifest(
                    manifest, arguments.train_samples, arguments.eval_samples
                )
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"Manifiesto inválido: {exc}")
            else:
                if not manifest_report["valid"]:
                    errors.append(
                        "El manifiesto no cubre la corrida o referencia archivos ausentes."
                    )

    torch_report: dict[str, Any] = {}
    try:
        import torch
        import torchvision
    except (ImportError, RuntimeError, OSError) as exc:
        errors.append(f"No se pudo importar torch/torchvision: {exc}")
    else:
        torch_report = {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
        }
        if not torch.cuda.is_available():
            errors.append("torch.cuda.is_available() devolvió False.")
        else:
            properties = torch.cuda.get_device_properties(0)
            total_vram_gib = properties.total_memory / 2**30
            torch_report["gpu"] = {
                "name": properties.name,
                "compute_capability": [properties.major, properties.minor],
                "total_vram_gib": total_vram_gib,
            }
            if total_vram_gib < arguments.min_vram_gib:
                errors.append(
                    f"VRAM insuficiente: {total_vram_gib:.1f} GiB; "
                    f"mínimo {arguments.min_vram_gib:.1f} GiB."
                )
            try:
                first = torch.randn((1024, 1024), device="cuda")
                second = first @ first
                torch.cuda.synchronize()
                torch_report["cuda_compute_smoke"] = float(second[0, 0])
                del first, second
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                errors.append(f"Falló una operación CUDA real: {exc}")

    report = {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "ready": not errors,
        "errors": errors,
        "project": {
            "path": str(project),
            "git_commit": _command_output(["git", "rev-parse", "HEAD"]),
            "git_status": _command_output(["git", "status", "--short"]),
        },
        "system": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "disk_total_gib": disk.total / 2**30,
            "disk_free_gib": free_disk_gib,
            "nvidia_smi": _command_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,temperature.gpu",
                    "--format=csv,noheader",
                ]
            ),
        },
        "runtime": torch_report,
        "model": {"path": str(model_path), "weights_sha256": model_hash},
        "manifest": manifest_report,
        "thresholds": {
            "min_vram_gib": arguments.min_vram_gib,
            "min_free_disk_gib": arguments.min_free_disk_gib,
        },
    }
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ready": report["ready"], "report": str(output), "errors": errors}))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
