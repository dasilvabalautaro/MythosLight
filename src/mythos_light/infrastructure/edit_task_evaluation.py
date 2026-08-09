from __future__ import annotations

import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from safetensors.torch import load_model
from torch import Tensor, nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from mythos_light.domain.models import (
    EditTask,
    EditTaskEvaluationConfig,
    EditTaskEvaluationMetrics,
    EditTaskEvaluationResult,
)
from mythos_light.domain.runtime import TaskEditEvaluationEngine
from mythos_light.infrastructure.edit_task_dataset import TASK_NAMES, TaskAwareEditDataset
from mythos_light.infrastructure.hybrid_segformer_generator import (
    TaskConditionedSegformerGenerator,
)
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)


class StandardImageMetricSuite(Protocol):
    def update(self, prediction: Tensor, target: Tensor) -> Tensor: ...

    def compute(self) -> dict[str, float]: ...


class PoseMetricSuite(Protocol):
    def update(self, prediction: Tensor, target: Tensor) -> list[float | None]: ...


class TorchMetricsImageSuite:
    """Adaptador opcional para LPIPS, FID y KID estándar."""

    def __init__(self, device: str, kid_subset_size: int) -> None:
        try:
            FrechetInceptionDistance = import_module(
                "torchmetrics.image.fid"
            ).FrechetInceptionDistance
            KernelInceptionDistance = import_module(
                "torchmetrics.image.kid"
            ).KernelInceptionDistance
            LearnedPerceptualImagePatchSimilarity = import_module(
                "torchmetrics.image.lpip"
            ).LearnedPerceptualImagePatchSimilarity
        except ImportError as exc:
            raise RuntimeError(
                "Las métricas estándar requieren el extra 'evaluation'."
            ) from exc
        self._lpips: Any = LearnedPerceptualImagePatchSimilarity(
            net_type="alex",
            reduction="none",
            normalize=True,
        ).to(device)
        self._fid: Any = FrechetInceptionDistance(
            feature=2048,
            normalize=True,
        ).to(device)
        self._fid.set_dtype(torch.float64)
        self._kid: Any = KernelInceptionDistance(
            feature=2048,
            subsets=50,
            subset_size=kid_subset_size,
            normalize=True,
        ).to(device)

    def update(self, prediction: Tensor, target: Tensor) -> Tensor:
        lpips_values = cast(Tensor, self._lpips(prediction, target))
        self._fid.update(target, real=True)
        self._fid.update(prediction, real=False)
        self._kid.update(target, real=True)
        self._kid.update(prediction, real=False)
        return lpips_values.flatten()

    def compute(self) -> dict[str, float]:
        fid = cast(Tensor, self._fid.compute())
        kid_mean, kid_std = cast(tuple[Tensor, Tensor], self._kid.compute())
        return {
            "fid": float(fid),
            "kid_mean": float(kid_mean),
            "kid_std": float(kid_std),
        }


class KeypointRcnnPoseSuite:
    """Compara poses detectadas mediante PCK@0.1 sobre pares de personas."""

    def __init__(self, device: str, score_threshold: float) -> None:
        try:
            from torchvision.models.detection import (  # type: ignore[import-untyped]
                KeypointRCNN_ResNet50_FPN_Weights,
                keypointrcnn_resnet50_fpn,
            )
        except ImportError as exc:
            raise RuntimeError("La evaluación de pose requiere torchvision.") from exc
        self._model: Any = keypointrcnn_resnet50_fpn(
            weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        ).eval()
        self._model.to(device)
        self._score_threshold = score_threshold

    def update(self, prediction: Tensor, target: Tensor) -> list[float | None]:
        images = [*prediction.unbind(0), *target.unbind(0)]
        outputs = cast(list[dict[str, Tensor]], self._model(images))
        size = prediction.shape[0]
        return [
            pose_pck_01(
                outputs[index],
                outputs[index + size],
                self._score_threshold,
            )
            for index in range(size)
        ]


def masked_region_crops(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    output_size: int = 128,
) -> tuple[Tensor, Tensor]:
    predictions: list[Tensor] = []
    targets: list[Tensor] = []
    for index in range(prediction.shape[0]):
        coordinates = torch.nonzero(mask[index, 0] > 0.0, as_tuple=False)
        if coordinates.numel() == 0:
            top, left, bottom, right = 0, 0, mask.shape[-2], mask.shape[-1]
        else:
            top = int(coordinates[:, 0].min())
            bottom = int(coordinates[:, 0].max()) + 1
            left = int(coordinates[:, 1].min())
            right = int(coordinates[:, 1].max()) + 1
            padding = max(2, round(max(bottom - top, right - left) * 0.1))
            top = max(0, top - padding)
            left = max(0, left - padding)
            bottom = min(mask.shape[-2], bottom + padding)
            right = min(mask.shape[-1], right + padding)
        predictions.append(
            functional.interpolate(
                prediction[index : index + 1, :, top:bottom, left:right],
                size=(output_size, output_size),
                mode="bilinear",
                align_corners=False,
            )[0]
        )
        targets.append(
            functional.interpolate(
                target[index : index + 1, :, top:bottom, left:right],
                size=(output_size, output_size),
                mode="bilinear",
                align_corners=False,
            )[0]
        )
    return torch.stack(predictions), torch.stack(targets)


def masked_semantic_miou(
    prediction_labels: Tensor,
    target_labels: Tensor,
    mask: Tensor,
) -> Tensor:
    values: list[Tensor] = []
    for index in range(prediction_labels.shape[0]):
        valid = mask[index, 0] > 0.0
        if not bool(valid.any()):
            values.append(torch.ones((), device=mask.device))
            continue
        prediction = prediction_labels[index][valid]
        target = target_labels[index][valid]
        classes = torch.unique(torch.cat((prediction, target)))
        class_ious: list[Tensor] = []
        for class_id in classes:
            prediction_class = prediction == class_id
            target_class = target == class_id
            intersection = (prediction_class & target_class).sum().float()
            union = (prediction_class | target_class).sum().float().clamp_min(1.0)
            class_ious.append(intersection / union)
        values.append(torch.stack(class_ious).mean())
    return torch.stack(values)


def pose_pck_01(
    prediction: dict[str, Tensor],
    target: dict[str, Tensor],
    score_threshold: float,
) -> float | None:
    prediction_indices = torch.nonzero(
        prediction["scores"] >= score_threshold, as_tuple=False
    ).flatten()
    target_indices = torch.nonzero(
        target["scores"] >= score_threshold, as_tuple=False
    ).flatten()
    if prediction_indices.numel() == 0 or target_indices.numel() == 0:
        return None
    best_pair: tuple[int, int] | None = None
    best_iou = -1.0
    for prediction_index in prediction_indices.tolist():
        for target_index in target_indices.tolist():
            value = float(
                _box_iou(
                    prediction["boxes"][prediction_index],
                    target["boxes"][target_index],
                )
            )
            if value > best_iou:
                best_iou = value
                best_pair = (prediction_index, target_index)
    assert best_pair is not None
    prediction_index, target_index = best_pair
    prediction_keypoints = prediction["keypoints"][prediction_index, :, :2]
    target_keypoints = target["keypoints"][target_index, :, :2]
    target_box = target["boxes"][target_index]
    scale = torch.maximum(
        target_box[2] - target_box[0], target_box[3] - target_box[1]
    ).clamp_min(1.0)
    distances = torch.linalg.vector_norm(prediction_keypoints - target_keypoints, dim=1)
    return float((distances <= 0.1 * scale).float().mean())


def _box_iou(first: Tensor, second: Tensor) -> Tensor:
    top_left = torch.maximum(first[:2], second[:2])
    bottom_right = torch.minimum(first[2:], second[2:])
    intersection = (bottom_right - top_left).clamp_min(0).prod()
    first_area = (first[2:] - first[:2]).clamp_min(0).prod()
    second_area = (second[2:] - second[:2]).clamp_min(0).prod()
    return intersection / (first_area + second_area - intersection).clamp_min(1e-6)


class AdvancedEditTaskEvaluationEngine(TaskEditEvaluationEngine):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def evaluate(self, config: EditTaskEvaluationConfig) -> EditTaskEvaluationResult:
        device = self._device_selector.select()
        config.output_directory.mkdir(parents=True, exist_ok=True)
        dataset = TaskAwareEditDataset(
            config.manifest_path,
            split="test",
            image_size=config.image_size,
            max_samples=config.samples,
        )
        if config.standard_metrics and len(dataset) < 2:
            raise ValueError("FID/KID requieren al menos dos muestras reales.")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
        generator = TaskConditionedSegformerGenerator.from_pretrained(
            config.model_path, freeze_encoder=True
        ).to(device)
        load_model(generator, str(config.checkpoint_path), device=device)
        generator.eval()
        segmenter = SegformerForSemanticSegmentation.from_pretrained(
            config.model_path,
            local_files_only=True,
            use_safetensors=True,
        ).to(device)
        segmenter.eval()
        standard_suite: StandardImageMetricSuite | None = (
            TorchMetricsImageSuite(device, min(config.kid_subset_size, len(dataset)))
            if config.standard_metrics
            else None
        )
        pose_suite: PoseMetricSuite | None = (
            KeypointRcnnPoseSuite(device, config.pose_score_threshold)
            if config.pose_metrics
            else None
        )
        task_totals = {
            task: {
                "count": 0,
                "semantic": 0.0,
                "lpips": 0.0,
                "pose": 0.0,
                "pose_pairs": 0,
            }
            for task in EditTask
        }
        semantic_total = 0.0
        lpips_total = 0.0
        pose_total = 0.0
        pose_pairs = 0
        samples = 0
        mean = generator.image_mean
        std = generator.image_std
        with torch.inference_mode():
            for raw_batch in loader:
                batch = {name: value.to(device) for name, value in raw_batch.items()}
                output = generator(
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                    batch["condition_image"],
                    batch["style_image"],
                )
                prediction = output.image
                target = batch["target_image"]
                semantic_values = self._semantic_values(
                    segmenter,
                    prediction,
                    target,
                    batch["edit_mask"],
                    mean,
                    std,
                )
                lpips_values: Tensor | None = None
                if standard_suite is not None:
                    prediction_crops, target_crops = masked_region_crops(
                        prediction, target, batch["edit_mask"]
                    )
                    lpips_values = standard_suite.update(
                        prediction_crops, target_crops
                    )
                pose_values = (
                    pose_suite.update(prediction, target)
                    if pose_suite is not None
                    else [None] * prediction.shape[0]
                )
                for index in range(prediction.shape[0]):
                    task = EditTask(int(batch["task_id"][index]))
                    semantic_value = float(semantic_values[index])
                    task_totals[task]["count"] += 1
                    task_totals[task]["semantic"] += semantic_value
                    semantic_total += semantic_value
                    if lpips_values is not None:
                        lpips_value = float(lpips_values[index])
                        task_totals[task]["lpips"] += lpips_value
                        lpips_total += lpips_value
                    pose_value = pose_values[index]
                    if pose_value is not None:
                        task_totals[task]["pose"] += pose_value
                        task_totals[task]["pose_pairs"] += 1
                        pose_total += pose_value
                        pose_pairs += 1
                    samples += 1
        standard = standard_suite.compute() if standard_suite is not None else {}
        per_task = self._per_task_metrics(
            task_totals,
            standard_metrics=config.standard_metrics,
            pose_metrics=config.pose_metrics,
        )
        metrics = EditTaskEvaluationMetrics(
            samples=samples,
            masked_semantic_miou=semantic_total / samples,
            lpips=lpips_total / samples if config.standard_metrics else None,
            fid=standard.get("fid"),
            kid_mean=standard.get("kid_mean"),
            kid_std=standard.get("kid_std"),
            pose_pck_01=pose_total / pose_pairs if pose_pairs else None,
            pose_detection_rate=(
                pose_pairs / samples if config.pose_metrics else None
            ),
            per_task=per_task,
        )
        metrics_path = config.output_directory / "advanced-evaluation.json"
        self._write_metrics(config, metrics, metrics_path)
        return EditTaskEvaluationResult(device, metrics_path, metrics)

    @staticmethod
    def _semantic_values(
        segmenter: nn.Module,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor,
        mean: Tensor,
        std: Tensor,
    ) -> Tensor:
        combined = torch.cat((prediction, target))
        output = cast(Any, segmenter((combined - mean) / std))
        logits = functional.interpolate(
            output.logits,
            size=prediction.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        labels = logits.argmax(dim=1)
        size = prediction.shape[0]
        return masked_semantic_miou(labels[:size], labels[size:], mask)

    @staticmethod
    def _per_task_metrics(
        totals: dict[EditTask, dict[str, float | int]],
        standard_metrics: bool,
        pose_metrics: bool,
    ) -> dict[str, dict[str, float | int | None]]:
        result: dict[str, dict[str, float | int | None]] = {}
        for task, values in totals.items():
            count = int(values["count"])
            pairs = int(values["pose_pairs"])
            result[TASK_NAMES[task]] = {
                "samples": count,
                "masked_semantic_miou": float(values["semantic"]) / max(count, 1),
                "lpips": (
                    float(values["lpips"]) / max(count, 1)
                    if standard_metrics
                    else None
                ),
                "pose_pck_01": (
                    float(values["pose"]) / pairs if pairs else None
                ),
                "pose_detection_rate": (
                    pairs / max(count, 1) if pose_metrics else None
                ),
            }
        return result

    @staticmethod
    def _write_metrics(
        config: EditTaskEvaluationConfig,
        metrics: EditTaskEvaluationMetrics,
        target: Path,
    ) -> None:
        serialized_config = asdict(config)
        for name in ("model_path", "checkpoint_path", "manifest_path", "output_directory"):
            serialized_config[name] = str(serialized_config[name])
        payload = {
            "config": serialized_config,
            "metrics": asdict(metrics),
            "scope": {
                "lpips_fid_kid": "bounding crop of the requested edit region",
                "semantic": "ADE20K mean IoU inside the requested edit mask",
                "pose": "Keypoint R-CNN PCK@0.1 between generated image and target",
            },
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
