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
from torch.nn import functional as functional
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import FashionMNIST  # type: ignore[import-untyped]
from torchvision.transforms.functional import pil_to_tensor  # type: ignore[import-untyped]

from mythos_light.domain.models import (
    EpochMetrics,
    FashionTrainingConfig,
    TrainingResult,
)
from mythos_light.domain.runtime import ImageToImageTrainingEngine
from mythos_light.infrastructure.segformer_image_to_image import SegformerImageToImage
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)

Batch = dict[str, Tensor]
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


class MaskedFashionMnist(Dataset[Batch]):
    """Adapta Fashion-MNIST a pares corrupto→original con máscara reproducible."""

    def __init__(
        self,
        root: Path,
        train: bool,
        image_size: int,
        seed: int,
        download: bool = True,
    ) -> None:
        self._dataset = FashionMNIST(root=root, train=train, download=download)
        self._image_size = image_size
        self._seed = seed

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Batch:
        image, _ = self._dataset[index]
        grayscale = pil_to_tensor(image).float().div(255.0).unsqueeze(0)
        resized = functional.interpolate(
            grayscale,
            size=(self._image_size, self._image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
        target = resized.repeat(3, 1, 1)

        generator = torch.Generator().manual_seed(self._seed + index)
        minimum = self._image_size // 4
        maximum = self._image_size // 2
        height = int(torch.randint(minimum, maximum + 1, (1,), generator=generator))
        width = int(torch.randint(minimum, maximum + 1, (1,), generator=generator))
        top = int(
            torch.randint(0, self._image_size - height + 1, (1,), generator=generator)
        )
        left = int(
            torch.randint(0, self._image_size - width + 1, (1,), generator=generator)
        )
        mask = torch.zeros((1, self._image_size, self._image_size))
        mask[:, top : top + height, left : left + width] = 1.0
        noise = torch.rand(target.shape, generator=generator)
        source = target * (1.0 - mask) + noise * mask
        pixel_values = (source - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "pixel_values": pixel_values,
            "source_image": source,
            "edit_mask": mask,
            "target_image": target,
        }


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    expanded = mask.expand_as(values)
    return (values * expanded).sum() / expanded.sum().clamp_min(1.0)


def masked_ssim(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    window = 7
    padding = window // 2
    mu_prediction = functional.avg_pool2d(prediction, window, stride=1, padding=padding)
    mu_target = functional.avg_pool2d(target, window, stride=1, padding=padding)
    prediction_variance = functional.avg_pool2d(
        prediction.square(), window, stride=1, padding=padding
    ) - mu_prediction.square()
    target_variance = functional.avg_pool2d(
        target.square(), window, stride=1, padding=padding
    ) - mu_target.square()
    covariance = functional.avg_pool2d(
        prediction * target, window, stride=1, padding=padding
    ) - mu_prediction * mu_target
    c1 = 0.01**2
    c2 = 0.03**2
    score = (
        (2 * mu_prediction * mu_target + c1) * (2 * covariance + c2)
    ) / (
        (mu_prediction.square() + mu_target.square() + c1)
        * (prediction_variance + target_variance + c2)
    ).clamp_min(1e-8)
    return masked_mean(score, mask)


class ReconstructionObjective(nn.Module):
    def __init__(self, ssim_weight: float) -> None:
        super().__init__()
        self._ssim_weight = ssim_weight

    def forward(
        self, prediction: Tensor, target: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        mae = masked_mean((prediction - target).abs(), mask)
        ssim = masked_ssim(prediction, target, mask)
        loss = mae + self._ssim_weight * (1.0 - ssim)
        return loss, mae, ssim


class FashionMnistTrainingEngine(ImageToImageTrainingEngine):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def train(self, config: FashionTrainingConfig) -> TrainingResult:
        self._seed_everything(config.seed)
        device = self._device_selector.select()
        config.data_directory.mkdir(parents=True, exist_ok=True)
        config.output_directory.mkdir(parents=True, exist_ok=True)
        train_loader, eval_loader = self._build_loaders(config)
        model = SegformerImageToImage.from_pretrained(
            config.model_path,
            freeze_encoder=True,
        ).to(device)
        objective = ReconstructionObjective(config.ssim_weight)
        optimizer = AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=config.learning_rate,
            weight_decay=1e-4,
        )

        history: list[EpochMetrics] = []
        best_loss = math.inf
        best_epoch = 0
        checkpoint_path = config.output_directory / "model.safetensors"
        samples_path = config.output_directory / "evaluation-samples.png"

        for epoch in range(1, config.epochs + 1):
            epoch_started = perf_counter()
            train_loss = self._train_epoch(model, train_loader, objective, optimizer, device)
            evaluation = self._evaluate(model, eval_loader, objective, device)
            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                eval_loss=evaluation["loss"],
                mae=evaluation["mae"],
                psnr=evaluation["psnr"],
                ssim=evaluation["ssim"],
                seconds=perf_counter() - epoch_started,
            )
            history.append(metrics)
            print(json.dumps(asdict(metrics)), flush=True)
            if metrics.eval_loss < best_loss:
                best_loss = metrics.eval_loss
                best_epoch = epoch
                save_model(model, str(checkpoint_path))
                self._save_samples(model, eval_loader, samples_path, device)
                self._write_metadata(config, history, best_epoch)

        return TrainingResult(
            device=device,
            best_epoch=best_epoch,
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            history=tuple(history),
        )

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _build_loaders(
        config: FashionTrainingConfig,
    ) -> tuple[DataLoader[Batch], DataLoader[Batch]]:
        train_dataset = MaskedFashionMnist(
            config.data_directory,
            train=True,
            image_size=config.image_size,
            seed=config.seed,
        )
        eval_dataset = MaskedFashionMnist(
            config.data_directory,
            train=False,
            image_size=config.image_size,
            seed=config.seed + 1_000_000,
        )
        train_count = min(config.train_samples, len(train_dataset))
        eval_count = min(config.eval_samples, len(eval_dataset))
        train_subset = Subset(train_dataset, range(train_count))
        eval_subset = Subset(eval_dataset, range(eval_count))
        generator = torch.Generator().manual_seed(config.seed)
        return (
            DataLoader(
                train_subset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=0,
                generator=generator,
            ),
            DataLoader(
                eval_subset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
            ),
        )

    @staticmethod
    def _move_batch(batch: Batch, device: str) -> Batch:
        return {name: tensor.to(device) for name, tensor in batch.items()}

    def _train_epoch(
        self,
        model: SegformerImageToImage,
        loader: DataLoader[Batch],
        objective: ReconstructionObjective,
        optimizer: AdamW,
        device: str,
    ) -> float:
        model.train()
        total = 0.0
        samples = 0
        for raw_batch in loader:
            batch = self._move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                batch["pixel_values"],
                batch["source_image"],
                batch["edit_mask"],
            )
            loss, _, _ = objective(
                output.image,
                batch["target_image"],
                batch["edit_mask"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=1.0)
            optimizer.step()
            batch_size = batch["source_image"].shape[0]
            total += float(loss.detach()) * batch_size
            samples += batch_size
        return total / samples

    def _evaluate(
        self,
        model: SegformerImageToImage,
        loader: DataLoader[Batch],
        objective: ReconstructionObjective,
        device: str,
    ) -> dict[str, float]:
        model.eval()
        totals = {"loss": 0.0, "mae": 0.0, "mse": 0.0, "ssim": 0.0}
        samples = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = self._move_batch(raw_batch, device)
                output = model(
                    batch["pixel_values"],
                    batch["source_image"],
                    batch["edit_mask"],
                )
                loss, mae, ssim = objective(
                    output.image,
                    batch["target_image"],
                    batch["edit_mask"],
                )
                mse = masked_mean(
                    (output.image - batch["target_image"]).square(),
                    batch["edit_mask"],
                )
                batch_size = batch["source_image"].shape[0]
                totals["loss"] += float(loss) * batch_size
                totals["mae"] += float(mae) * batch_size
                totals["mse"] += float(mse) * batch_size
                totals["ssim"] += float(ssim) * batch_size
                samples += batch_size
        averaged = {name: value / samples for name, value in totals.items()}
        averaged["psnr"] = 10.0 * math.log10(1.0 / max(averaged["mse"], 1e-12))
        return averaged

    def _save_samples(
        self,
        model: SegformerImageToImage,
        loader: DataLoader[Batch],
        target: Path,
        device: str,
    ) -> None:
        batch = self._move_batch(next(iter(loader)), device)
        with torch.inference_mode():
            output = model(
                batch["pixel_values"],
                batch["source_image"],
                batch["edit_mask"],
            )
        count = min(6, batch["source_image"].shape[0])
        size = batch["source_image"].shape[-1]
        canvas = Image.new("RGB", (size * 4, size * count))
        for row in range(count):
            images = (
                batch["source_image"][row],
                batch["edit_mask"][row].repeat(3, 1, 1),
                output.image[row],
                batch["target_image"][row],
            )
            for column, tensor in enumerate(images):
                array = (
                    tensor.detach()
                    .clamp(0, 1)
                    .mul(255)
                    .byte()
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                canvas.paste(Image.fromarray(array), (column * size, row * size))
        canvas.save(target)

    @staticmethod
    def _write_metadata(
        config: FashionTrainingConfig,
        history: list[EpochMetrics],
        best_epoch: int,
    ) -> None:
        serializable_config: dict[str, Any] = asdict(config)
        for key in ("model_path", "data_directory", "output_directory"):
            serializable_config[key] = str(serializable_config[key])
        payload = {
            "config": serializable_config,
            "best_epoch": best_epoch,
            "history": [asdict(metrics) for metrics in history],
        }
        (config.output_directory / "training-metrics.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
