from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_model
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from mythos_light.domain.models import (
    EditTask,
    EditTaskEpochMetrics,
    EditTaskTrainingConfig,
    EditTaskTrainingResult,
)
from mythos_light.domain.runtime import TaskEditTrainingEngine
from mythos_light.infrastructure.edit_task_dataset import (
    EditBatch,
    TaskAwareEditDataset,
)
from mythos_light.infrastructure.fashion_mnist_training import masked_mean, masked_ssim
from mythos_light.infrastructure.hybrid_segformer_generator import (
    TaskConditionedSegformerGenerator,
)
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)


class EditTaskObjective(nn.Module):
    def __init__(
        self,
        ssim_weight: float,
        outside_weight: float,
        style_weight: float,
    ) -> None:
        super().__init__()
        self._ssim_weight = ssim_weight
        self._outside_weight = outside_weight
        self._style_weight = style_weight

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor,
        style: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        absolute_error = (prediction - target).abs()
        masked_mae = masked_mean(absolute_error, mask)
        outside_mae = masked_mean(absolute_error, 1.0 - mask)
        ssim = masked_ssim(prediction, target, mask)
        style_distance = masked_style_distance(prediction, style, mask)
        loss = (
            masked_mae
            + self._ssim_weight * (1.0 - ssim)
            + self._outside_weight * outside_mae
            + self._style_weight * style_distance
        )
        return loss, masked_mae, outside_mae, ssim, style_distance


def _masked_stats(image: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    expanded = mask.expand_as(image)
    denominator = expanded.sum(dim=(2, 3)).clamp_min(1.0)
    mean = (image * expanded).sum(dim=(2, 3)) / denominator
    centered = (image - mean[:, :, None, None]) * expanded
    standard_deviation = torch.sqrt(
        centered.square().sum(dim=(2, 3)) / denominator + 1e-6
    )
    flattened = (image * expanded.sqrt()).flatten(2)
    gram = torch.bmm(flattened, flattened.transpose(1, 2))
    gram = gram / denominator[:, :1, None]
    return mean, standard_deviation, gram


def masked_style_distance(prediction: Tensor, style: Tensor, mask: Tensor) -> Tensor:
    reference_mask = torch.ones_like(mask)
    prediction_mean, prediction_std, prediction_gram = _masked_stats(prediction, mask)
    style_mean, style_std, style_gram = _masked_stats(style, reference_mask)
    distance = (
        (prediction_mean - style_mean).abs().mean()
        + (prediction_std - style_std).abs().mean()
        + (prediction_gram - style_gram).abs().mean()
    )
    result: Tensor = distance
    return result


class SegformerEditTaskTrainingEngine(TaskEditTrainingEngine):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def train(self, config: EditTaskTrainingConfig) -> EditTaskTrainingResult:
        self._seed_everything(config.seed)
        device = self._device_selector.select()
        config.output_directory.mkdir(parents=True, exist_ok=True)
        train_loader, eval_loader = self._loaders(config)
        model = TaskConditionedSegformerGenerator.from_pretrained(
            config.model_path,
            freeze_encoder=True,
        ).to(device)
        objective = EditTaskObjective(
            config.ssim_weight,
            config.outside_weight,
            config.style_weight,
        )
        optimizer = AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=config.learning_rate,
            weight_decay=1e-4,
        )
        checkpoint_path = config.output_directory / "task-editor.safetensors"
        samples_path = config.output_directory / "evaluation-samples.png"
        metrics_path = config.output_directory / "training-metrics.json"
        history: list[EditTaskEpochMetrics] = []
        best_loss = math.inf
        for epoch in range(1, config.epochs + 1):
            started = perf_counter()
            train_loss = self._train_epoch(model, train_loader, objective, optimizer, device)
            evaluation = self._evaluate(model, eval_loader, objective, device)
            metrics = EditTaskEpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                eval_loss=evaluation["loss"],
                masked_mae=evaluation["masked_mae"],
                outside_mae=evaluation["outside_mae"],
                ssim=evaluation["ssim"],
                style_distance=evaluation["style_distance"],
                inpaint_mae=evaluation["inpaint_mae"],
                remove_mae=evaluation["remove_mae"],
                replace_mae=evaluation["replace_mae"],
                seconds=perf_counter() - started,
            )
            history.append(metrics)
            print(json.dumps(asdict(metrics)), flush=True)
            if metrics.eval_loss < best_loss:
                best_loss = metrics.eval_loss
                save_model(model, str(checkpoint_path))
                self._save_samples(model, eval_loader, samples_path, device)
            self._write_metrics(config, history, metrics_path)
        return EditTaskTrainingResult(
            device=device,
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            metrics_path=metrics_path,
            history=tuple(history),
        )

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _loaders(
        config: EditTaskTrainingConfig,
    ) -> tuple[DataLoader[EditBatch], DataLoader[EditBatch]]:
        train = TaskAwareEditDataset(
            config.manifest_path,
            "train",
            config.image_size,
            max_samples=config.train_samples,
        )
        evaluation = TaskAwareEditDataset(
            config.manifest_path,
            "test",
            config.image_size,
            max_samples=config.eval_samples,
        )
        generator = torch.Generator().manual_seed(config.seed)
        return (
            DataLoader(
                train,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=0,
                generator=generator,
            ),
            DataLoader(
                evaluation,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
            ),
        )

    @staticmethod
    def _move(batch: EditBatch, device: str) -> EditBatch:
        return {name: tensor.to(device) for name, tensor in batch.items()}

    def _train_epoch(
        self,
        model: TaskConditionedSegformerGenerator,
        loader: DataLoader[EditBatch],
        objective: EditTaskObjective,
        optimizer: AdamW,
        device: str,
    ) -> float:
        model.train()
        total = 0.0
        samples = 0
        for raw_batch in loader:
            batch = self._move(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                batch["source_image"],
                batch["edit_mask"],
                batch["task_id"],
                batch["condition_image"],
                batch["style_image"],
            )
            loss, _, _, _, _ = objective(
                output.image,
                batch["target_image"],
                batch["edit_mask"],
                batch["style_image"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                max_norm=1.0,
            )
            optimizer.step()
            batch_size = batch["source_image"].shape[0]
            total += float(loss.detach()) * batch_size
            samples += batch_size
        return total / samples

    def _evaluate(
        self,
        model: TaskConditionedSegformerGenerator,
        loader: DataLoader[EditBatch],
        objective: EditTaskObjective,
        device: str,
    ) -> dict[str, float]:
        model.eval()
        totals = {
            "loss": 0.0,
            "masked_mae": 0.0,
            "outside_mae": 0.0,
            "ssim": 0.0,
            "style_distance": 0.0,
        }
        task_totals = {task: 0.0 for task in EditTask}
        task_counts = {task: 0 for task in EditTask}
        samples = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = self._move(raw_batch, device)
                output = model(
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                    batch["condition_image"],
                    batch["style_image"],
                )
                loss, mae, outside, ssim, style_distance = objective(
                    output.image,
                    batch["target_image"],
                    batch["edit_mask"],
                    batch["style_image"],
                )
                batch_size = batch["source_image"].shape[0]
                for name, value in (
                    ("loss", loss),
                    ("masked_mae", mae),
                    ("outside_mae", outside),
                    ("ssim", ssim),
                    ("style_distance", style_distance),
                ):
                    totals[name] += float(value) * batch_size
                self._accumulate_task_mae(output.image, batch, task_totals, task_counts)
                samples += batch_size
        averaged = {name: value / samples for name, value in totals.items()}
        for task, name in (
            (EditTask.INPAINT, "inpaint_mae"),
            (EditTask.REMOVE, "remove_mae"),
            (EditTask.REPLACE, "replace_mae"),
        ):
            averaged[name] = task_totals[task] / max(task_counts[task], 1)
        return averaged

    @staticmethod
    def _accumulate_task_mae(
        prediction: Tensor,
        batch: EditBatch,
        totals: dict[EditTask, float],
        counts: dict[EditTask, int],
    ) -> None:
        for index in range(prediction.shape[0]):
            task = EditTask(int(batch["task_id"][index]))
            value = masked_mean(
                (prediction[index : index + 1] - batch["target_image"][index : index + 1]).abs(),
                batch["edit_mask"][index : index + 1],
            )
            totals[task] += float(value)
            counts[task] += 1

    def _save_samples(
        self,
        model: TaskConditionedSegformerGenerator,
        loader: DataLoader[EditBatch],
        target: Path,
        device: str,
    ) -> None:
        batch = self._move(next(iter(loader)), device)
        with torch.inference_mode():
            output = model(
                batch["source_image"],
                batch["edit_mask"],
                batch["task_id"],
                batch["condition_image"],
                batch["style_image"],
            )
        count = min(6, batch["source_image"].shape[0])
        size = batch["source_image"].shape[-1]
        canvas = Image.new("RGB", (size * 6, size * count))
        for row in range(count):
            images = (
                batch["source_image"][row],
                batch["edit_mask"][row].repeat(3, 1, 1),
                batch["condition_image"][row],
                batch["style_image"][row],
                output.image[row],
                batch["target_image"][row],
            )
            for column, tensor in enumerate(images):
                canvas.paste(self._tensor_image(tensor), (column * size, row * size))
        canvas.save(target)

    @staticmethod
    def _tensor_image(tensor: Tensor) -> Image.Image:
        array = tensor.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(array)

    @staticmethod
    def _write_metrics(
        config: EditTaskTrainingConfig,
        history: list[EditTaskEpochMetrics],
        target: Path,
    ) -> None:
        serializable: dict[str, Any] = asdict(config)
        for key in ("model_path", "manifest_path", "output_directory"):
            serializable[key] = str(serializable[key])
        target.write_text(
            json.dumps(
                {"config": serializable, "history": [asdict(item) for item in history]},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
