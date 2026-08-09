from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageChops, ImageDraw, ImageStat
from safetensors.torch import load_model
from torch import Tensor
from torch.utils.data import DataLoader

from mythos_light.domain.models import (
    EditTask,
    VisualRegressionEvaluationConfig,
    VisualRegressionEvaluationResult,
)
from mythos_light.domain.runtime import VisualRegressionEvaluationEngine
from mythos_light.infrastructure.edit_task_dataset import TASK_NAMES, TaskAwareEditDataset
from mythos_light.infrastructure.hybrid_segformer_generator import (
    TaskConditionedSegformerGenerator,
)
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)
from mythos_light.infrastructure.visual_regression_suite import (
    ASSET_FIELDS,
    sha256_file,
    suite_fingerprint,
)

HUMAN_EVALUATION_COLUMNS = (
    "review_id",
    "instruction",
    "realism_1_5",
    "task_success_1_5",
    "boundary_continuity_1_5",
    "semantic_consistency_1_5",
    "pose_preservation_1_5",
    "failure_flags",
    "reviewer_id",
    "comments",
)
TASK_INSTRUCTIONS = {
    EditTask.INPAINT: "Rellenar la región marcada",
    EditTask.REMOVE: "Eliminar el objeto de la región marcada",
    EditTask.REPLACE: "Reemplazar el objeto por la condición mostrada",
}


def bootstrap_mean_ci(
    values: list[float], seed: int, resamples: int = 1_000
) -> tuple[float, float]:
    if not values:
        raise ValueError("No se puede calcular un intervalo sin valores.")
    if len(values) == 1:
        return values[0], values[0]
    generator = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    )
    lower = means[max(0, round(0.025 * (resamples - 1)))]
    upper = means[min(resamples - 1, round(0.975 * (resamples - 1)))]
    return lower, upper


def image_mae(first: Path, second: Path) -> tuple[float, float]:
    with Image.open(first) as first_image, Image.open(second) as second_image:
        first_rgb = first_image.convert("RGB")
        second_rgb = second_image.convert("RGB")
        if first_rgb.size != second_rgb.size:
            raise ValueError(
                f"Las predicciones tienen tamaños distintos: {first_rgb.size} y "
                f"{second_rgb.size}."
            )
        difference = ImageChops.difference(first_rgb, second_rgb)
        mean = sum(ImageStat.Stat(difference).mean) / (3 * 255)
        extrema = cast(list[tuple[int, int]], difference.getextrema())
        maximum = max(high for _, high in extrema) / 255
        return mean, maximum


def verify_suite_assets(records: list[dict[str, Any]]) -> None:
    cache: dict[Path, str] = {}
    for record in records:
        hashes = cast(dict[str, str], record.get("asset_sha256", {}))
        for field in ASSET_FIELDS:
            path = Path(str(record[field]))
            if not path.is_file():
                raise ValueError(f"Falta el insumo congelado {field}: {path}")
            if path not in cache:
                cache[path] = sha256_file(path)
            actual = cache[path]
            if hashes.get(field) != actual:
                raise ValueError(
                    f"El insumo congelado cambió ({field}, {record.get('regression_id')}): "
                    f"{path}"
                )


def _to_image(tensor: Tensor) -> Image.Image:
    array = tensor.detach().cpu().clamp(0, 1).mul(255).round().byte()
    if array.shape[0] == 1:
        return Image.fromarray(array[0].numpy(), mode="L").convert("RGB")
    return Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")


def _labeled_panel(images: list[tuple[str, Image.Image]]) -> Image.Image:
    width, height = images[0][1].size
    header = 24
    panel = Image.new("RGB", (width * len(images), height + header), "white")
    draw = ImageDraw.Draw(panel)
    for index, (label, image) in enumerate(images):
        left = index * width
        panel.paste(image.convert("RGB"), (left, header))
        draw.text((left + 5, 6), label, fill="black")
    return panel


def _metric_summary(
    values: list[float], seed: int, resamples: int
) -> dict[str, float | list[float] | int]:
    lower, upper = bootstrap_mean_ci(values, seed, resamples)
    return {
        "samples": len(values),
        "mean": sum(values) / len(values),
        "maximum": max(values),
        "ci95": [lower, upper],
    }


class SegformerVisualRegressionEvaluationEngine(VisualRegressionEvaluationEngine):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def evaluate(
        self, config: VisualRegressionEvaluationConfig
    ) -> VisualRegressionEvaluationResult:
        payload = cast(
            dict[str, Any],
            json.loads(config.suite_manifest_path.read_text(encoding="utf-8")),
        )
        records = cast(list[dict[str, Any]], payload.get("records", {}).get("test", []))
        if not records:
            raise ValueError("El conjunto de regresión no contiene records.test.")
        expected_fingerprint = str(payload.get("suite_fingerprint", ""))
        source_hash = str(payload.get("source_manifest_sha256", ""))
        actual_fingerprint = suite_fingerprint(records, source_hash)
        if not expected_fingerprint or actual_fingerprint != expected_fingerprint:
            raise ValueError("El manifiesto de regresión fue modificado o está incompleto.")
        verify_suite_assets(records)
        self._validate_destinations(config, expected_fingerprint)

        output = config.output_directory
        predictions = output / "predictions"
        comparisons = output / "comparisons"
        review = output / "human-review"
        for directory in (predictions, comparisons, review):
            directory.mkdir(parents=True, exist_ok=True)

        review_assignments = self._review_assignments(records, config.review_seed)
        review_mapping_path = output / "review-mapping.json"
        self._write_review_files(
            review, review_mapping_path, records, review_assignments
        )
        device = self._device_selector.select()
        dataset = TaskAwareEditDataset(
            config.suite_manifest_path, "test", image_size=config.image_size
        )
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
        generator = TaskConditionedSegformerGenerator.from_pretrained(
            config.model_path, freeze_encoder=True
        ).to(device)
        load_model(generator, str(config.checkpoint_path), device=device)
        generator.eval()

        item_results: list[dict[str, Any]] = []
        offset = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = {name: value.to(device) for name, value in raw_batch.items()}
                prediction = generator(
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                    batch["condition_image"],
                    batch["style_image"],
                ).image
                for index in range(prediction.shape[0]):
                    record = records[offset + index]
                    item_results.append(
                        self._save_item(
                            record,
                            batch,
                            prediction[index],
                            index,
                            predictions,
                            comparisons,
                            review,
                            review_assignments[str(record["regression_id"])],
                        )
                    )
                offset += prediction.shape[0]

        baseline_values = self._handle_baseline(
            config,
            expected_fingerprint,
            predictions,
            item_results,
        )
        metrics = self._metrics(
            item_results,
            baseline_values,
            config.review_seed,
            config.bootstrap_resamples,
        )
        baseline_mean = (
            sum(baseline_values) / len(baseline_values) if baseline_values else None
        )
        baseline_max = max(baseline_values) if baseline_values else None
        passed = (
            baseline_max <= config.maximum_baseline_mae
            if baseline_max is not None and config.maximum_baseline_mae is not None
            else None
        )
        results_path = output / "regression-results.json"
        serialized_config = asdict(config)
        for name in (
            "model_path",
            "checkpoint_path",
            "suite_manifest_path",
            "output_directory",
            "baseline_directory",
        ):
            value = serialized_config[name]
            serialized_config[name] = str(value) if value is not None else None
        results_payload = {
            "schema_version": 1,
            "purpose": "development visual regression; not an inference contract",
            "suite_fingerprint": expected_fingerprint,
            "checkpoint_sha256": sha256_file(config.checkpoint_path),
            "device": device,
            "config": serialized_config,
            "metrics": metrics,
            "threshold": {
                "maximum_baseline_mae": config.maximum_baseline_mae,
                "passed": passed,
            },
            "items": item_results,
        }
        results_path.write_text(
            json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return VisualRegressionEvaluationResult(
            device=device,
            results_path=results_path,
            predictions_directory=predictions,
            comparisons_directory=comparisons,
            review_directory=review,
            review_csv_path=review / "scores.csv",
            review_mapping_path=review_mapping_path,
            samples=len(item_results),
            suite_fingerprint=expected_fingerprint,
            baseline_mean_mae=baseline_mean,
            baseline_max_mae=baseline_max,
            passed=passed,
        )

    @staticmethod
    def _validate_destinations(
        config: VisualRegressionEvaluationConfig, fingerprint: str
    ) -> None:
        if config.output_directory.exists():
            raise ValueError(
                f"El output_directory ya existe: {config.output_directory}. "
                "Usa un directorio por corrida."
            )
        baseline = config.baseline_directory
        if config.initialize_baseline:
            assert baseline is not None
            if baseline.exists():
                raise ValueError(
                    f"La línea base ya existe: {baseline}. No se sobrescribe automáticamente."
                )
        elif baseline is not None:
            manifest_path = baseline / "baseline-manifest.json"
            if not manifest_path.is_file():
                raise ValueError(f"Falta la línea base: {manifest_path}")
            baseline_payload = cast(
                dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8"))
            )
            if baseline_payload.get("suite_fingerprint") != fingerprint:
                raise ValueError("La línea base pertenece a otro conjunto de regresión.")
            predictions = cast(dict[str, str], baseline_payload.get("predictions", {}))
            for identifier, expected_hash in predictions.items():
                prediction = baseline / f"{identifier}.png"
                if not prediction.is_file() or sha256_file(prediction) != expected_hash:
                    raise ValueError(f"La predicción base cambió o falta: {prediction}")

    @staticmethod
    def _review_assignments(
        records: list[dict[str, Any]], seed: int
    ) -> dict[str, str]:
        identifiers = [str(record["regression_id"]) for record in records]
        random.Random(seed).shuffle(identifiers)
        return {
            regression_id: f"review-{index:05d}"
            for index, regression_id in enumerate(identifiers, start=1)
        }

    @staticmethod
    def _write_review_files(
        review: Path,
        mapping_path: Path,
        records: list[dict[str, Any]],
        assignments: dict[str, str],
    ) -> None:
        records_by_id = {str(record["regression_id"]): record for record in records}
        mapping = {
            "blind": True,
            "instructions": (
                "Entregar scores.csv y los paneles al evaluador; retener este mapa "
                "hasta finalizar la puntuación."
            ),
            "mapping": [
                {
                    "review_id": review_id,
                    "regression_id": regression_id,
                    "task": TASK_NAMES[
                        EditTask(int(records_by_id[regression_id]["task"]))
                    ],
                }
                for regression_id, review_id in sorted(assignments.items())
            ],
        }
        mapping_path.write_text(
            json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with (review / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=HUMAN_EVALUATION_COLUMNS)
            writer.writeheader()
            for regression_id, review_id in sorted(
                assignments.items(), key=lambda item: item[1]
            ):
                task = EditTask(int(records_by_id[regression_id]["task"]))
                writer.writerow(
                    {
                        "review_id": review_id,
                        "instruction": TASK_INSTRUCTIONS[task],
                    }
                )

    @staticmethod
    def _save_item(
        record: dict[str, Any],
        batch: dict[str, Tensor],
        prediction: Tensor,
        batch_index: int,
        predictions: Path,
        comparisons: Path,
        review: Path,
        review_id: str,
    ) -> dict[str, Any]:
        regression_id = str(record["regression_id"])
        task = EditTask(int(record["task"]))
        source = batch["source_image"][batch_index]
        mask = batch["edit_mask"][batch_index]
        condition = batch["condition_image"][batch_index]
        style = batch["style_image"][batch_index]
        target = batch["target_image"][batch_index]
        prediction_path = predictions / f"{regression_id}.png"
        prediction_image = _to_image(prediction)
        prediction_image.save(prediction_path)
        source_image = _to_image(source)
        mask_image = _to_image(mask)
        condition_image = _to_image(condition)
        _labeled_panel(
            [
                ("source", source_image),
                ("mask", mask_image),
                ("condition", condition_image),
                ("style", _to_image(style)),
                ("output", prediction_image),
                ("target", _to_image(target)),
            ]
        ).save(comparisons / f"{regression_id}.png")
        _labeled_panel(
            [
                ("source", source_image),
                ("mask", mask_image),
                ("condition", condition_image),
                ("output", prediction_image),
            ]
        ).save(review / f"{review_id}.png")
        mask_sum = mask.sum().clamp_min(1.0)
        masked_mae = float(((prediction - target).abs() * mask).sum() / (3 * mask_sum))
        outside = 1.0 - mask
        outside_max = float(((prediction - source).abs() * outside).max())
        return {
            "regression_id": regression_id,
            "review_id": review_id,
            "task": TASK_NAMES[task],
            "class": record.get("regression_class", "unknown"),
            "prediction": str(prediction_path),
            "prediction_sha256": sha256_file(prediction_path),
            "masked_mae": masked_mae,
            "outside_max_error": outside_max,
            "baseline_mae": None,
            "baseline_max_error": None,
        }

    @staticmethod
    def _handle_baseline(
        config: VisualRegressionEvaluationConfig,
        fingerprint: str,
        predictions: Path,
        items: list[dict[str, Any]],
    ) -> list[float]:
        baseline = config.baseline_directory
        if baseline is None:
            return []
        if config.initialize_baseline:
            baseline.mkdir(parents=True)
            for item in items:
                source = predictions / f"{item['regression_id']}.png"
                shutil.copy2(source, baseline / source.name)
            manifest = {
                "schema_version": 1,
                "suite_fingerprint": fingerprint,
                "checkpoint_sha256": sha256_file(config.checkpoint_path),
                "image_size": config.image_size,
                "predictions": {
                    str(item["regression_id"]): str(item["prediction_sha256"])
                    for item in items
                },
            }
            (baseline / "baseline-manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            return []
        values: list[float] = []
        for item in items:
            regression_id = str(item["regression_id"])
            current = predictions / f"{regression_id}.png"
            reference = baseline / f"{regression_id}.png"
            if not reference.is_file():
                raise ValueError(f"Falta la predicción base: {reference}")
            mean, maximum = image_mae(current, reference)
            item["baseline_mae"] = mean
            item["baseline_max_error"] = maximum
            values.append(mean)
        return values

    @staticmethod
    def _metrics(
        items: list[dict[str, Any]],
        baseline_values: list[float],
        seed: int,
        resamples: int,
    ) -> dict[str, Any]:
        masked = [float(item["masked_mae"]) for item in items]
        outside = [float(item["outside_max_error"]) for item in items]
        per_task_values: dict[str, list[float]] = defaultdict(list)
        for item in items:
            per_task_values[str(item["task"])].append(float(item["masked_mae"]))
        result: dict[str, Any] = {
            "masked_mae": _metric_summary(masked, seed, resamples),
            "outside_max_error": max(outside),
            "per_task_masked_mae": {
                task: _metric_summary(values, seed + index + 1, resamples)
                for index, (task, values) in enumerate(sorted(per_task_values.items()))
            },
            "baseline_mae": None,
        }
        if baseline_values:
            result["baseline_mae"] = _metric_summary(
                baseline_values, seed + 10_000, resamples
            )
        return result
