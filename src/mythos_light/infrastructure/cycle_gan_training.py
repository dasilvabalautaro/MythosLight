from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_model
from torch import Tensor, nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from mythos_light.domain.models import (
    CycleGanEpochMetrics,
    CycleGanTrainingConfig,
    CycleGanTrainingResult,
)
from mythos_light.domain.runtime import CycleGanTrainingEngine
from mythos_light.infrastructure.cycle_gan_dataset import (
    Batch,
    CycleGanDatasetDownloader,
    UnpairedPhotoDataset,
)
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)
from mythos_light.infrastructure.semantic_cycle_gan import SemanticCycleGan


class ImagePool:
    """Replay buffer usado por CycleGAN para estabilizar los discriminadores."""

    def __init__(self, capacity: int = 50, seed: int = 42) -> None:
        self._capacity = capacity
        self._images: list[Tensor] = []
        self._random = random.Random(seed)

    def query(self, images: Tensor) -> Tensor:
        selected: list[Tensor] = []
        for image in images.detach():
            image = image.unsqueeze(0)
            if len(self._images) < self._capacity:
                self._images.append(image)
                selected.append(image)
            elif self._random.random() > 0.5:
                index = self._random.randrange(self._capacity)
                historical = self._images[index].clone()
                self._images[index] = image
                selected.append(historical)
            else:
                selected.append(image)
        result: Tensor = torch.cat(selected, dim=0)
        return result


class CycleGanLoss:
    def __init__(self, lambda_cycle: float, lambda_identity: float) -> None:
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.adversarial = nn.MSELoss()
        self.reconstruction = nn.L1Loss()

    def discriminator(self, real_prediction: Tensor, fake_prediction: Tensor) -> Tensor:
        real_loss = self.adversarial(real_prediction, torch.ones_like(real_prediction))
        fake_loss = self.adversarial(fake_prediction, torch.zeros_like(fake_prediction))
        return cast(Tensor, 0.5 * (real_loss + fake_loss))


class SemanticCycleGanTrainingEngine(CycleGanTrainingEngine):
    def __init__(
        self,
        device_selector: DeviceSelector | None = None,
        downloader: CycleGanDatasetDownloader | None = None,
    ) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()
        self._downloader = downloader or CycleGanDatasetDownloader()

    def train(self, config: CycleGanTrainingConfig) -> CycleGanTrainingResult:
        self._seed_everything(config.seed)
        device = self._device_selector.select()
        config.output_directory.mkdir(parents=True, exist_ok=True)
        dataset = self._downloader.prepare(config.data_directory, config.dataset_name)
        train_loader, eval_loader = self._build_loaders(config, dataset.path)
        model = SemanticCycleGan.from_pretrained(
            config.model_path,
            architecture=config.generator_architecture,
        ).to(device)
        loss_functions = CycleGanLoss(config.lambda_cycle, config.lambda_identity)

        generator_parameters = [
            *(
                parameter
                for parameter in model.generator_a_to_b.parameters()
                if parameter.requires_grad
            ),
            *(
                parameter
                for parameter in model.generator_b_to_a.parameters()
                if parameter.requires_grad
            ),
        ]
        discriminator_parameters = [
            *model.discriminator_a.parameters(),
            *model.discriminator_b.parameters(),
        ]
        generator_optimizer = Adam(
            generator_parameters,
            lr=config.learning_rate,
            betas=(0.5, 0.999),
        )
        discriminator_optimizer = Adam(
            discriminator_parameters,
            lr=config.discriminator_learning_rate,
            betas=(0.5, 0.999),
        )
        pool_a = ImagePool(seed=config.seed)
        pool_b = ImagePool(seed=config.seed + 1)

        history: list[CycleGanEpochMetrics] = []
        checkpoint_path = config.output_directory / "semantic-cyclegan.safetensors"
        checkpoint_directory = config.output_directory / "checkpoints"
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        samples_path = config.output_directory / "evaluation-samples.png"
        chart_path = config.output_directory / "cost-curves.svg"
        metrics_path = config.output_directory / "training-metrics.json"

        for epoch in range(1, config.epochs + 1):
            started = perf_counter()
            costs = self._train_epoch(
                model,
                train_loader,
                loss_functions,
                generator_optimizer,
                discriminator_optimizer,
                pool_a,
                pool_b,
                device,
            )
            eval_cycle_mae = self._evaluate(model, eval_loader, device)
            metrics = CycleGanEpochMetrics(
                epoch=epoch,
                generator_total=costs["generator_total"],
                generator_adversarial=costs["generator_adversarial"],
                cycle=costs["cycle"],
                identity=costs["identity"],
                discriminator_a=costs["discriminator_a"],
                discriminator_b=costs["discriminator_b"],
                eval_cycle_mae=eval_cycle_mae,
                seconds=perf_counter() - started,
            )
            history.append(metrics)
            print(json.dumps(asdict(metrics)), flush=True)
            save_model(model, str(checkpoint_path))
            save_model(
                model,
                str(checkpoint_directory / f"epoch-{epoch:04d}.safetensors"),
            )
            self._save_samples(model, eval_loader, samples_path, device)
            self._write_metrics(config, history, metrics_path)
            self._write_cost_chart(history, chart_path)

        return CycleGanTrainingResult(
            device=device,
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            cost_chart_path=chart_path,
            metrics_path=metrics_path,
            history=tuple(history),
        )

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    @staticmethod
    def _build_loaders(
        config: CycleGanTrainingConfig,
        dataset_path: Path,
    ) -> tuple[DataLoader[Batch], DataLoader[Batch]]:
        train_dataset = UnpairedPhotoDataset(
            dataset_path,
            phase="train",
            image_size=config.image_size,
            max_samples=config.train_samples,
            seed=config.seed,
            augment=True,
        )
        eval_dataset = UnpairedPhotoDataset(
            dataset_path,
            phase="test",
            image_size=config.image_size,
            max_samples=config.eval_samples,
            seed=config.seed + 1_000_000,
            augment=False,
        )
        generator = torch.Generator().manual_seed(config.seed)
        return (
            DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=0,
                generator=generator,
            ),
            DataLoader(
                eval_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
            ),
        )

    @staticmethod
    def _set_requires_grad(modules: tuple[nn.Module, ...], enabled: bool) -> None:
        for module in modules:
            module.requires_grad_(enabled)

    @staticmethod
    def _move_batch(batch: Batch, device: str) -> Batch:
        return {name: tensor.to(device) for name, tensor in batch.items()}

    def _train_epoch(
        self,
        model: SemanticCycleGan,
        loader: DataLoader[Batch],
        losses: CycleGanLoss,
        generator_optimizer: Adam,
        discriminator_optimizer: Adam,
        pool_a: ImagePool,
        pool_b: ImagePool,
        device: str,
    ) -> dict[str, float]:
        model.train()
        totals = {
            "generator_total": 0.0,
            "generator_adversarial": 0.0,
            "cycle": 0.0,
            "identity": 0.0,
            "discriminator_a": 0.0,
            "discriminator_b": 0.0,
        }
        samples = 0
        for raw_batch in loader:
            batch = self._move_batch(raw_batch, device)
            real_a, real_b = batch["real_a"], batch["real_b"]
            batch_size = real_a.shape[0]

            self._set_requires_grad((model.discriminator_a, model.discriminator_b), False)
            generator_optimizer.zero_grad(set_to_none=True)
            translated = model.translate_cycle(real_a, real_b)
            identity_a = model.generator_b_to_a(real_a)
            identity_b = model.generator_a_to_b(real_b)
            prediction_fake_b = model.discriminator_b(translated.fake_b)
            prediction_fake_a = model.discriminator_a(translated.fake_a)
            adversarial = losses.adversarial(
                prediction_fake_b,
                torch.ones_like(prediction_fake_b),
            ) + losses.adversarial(
                prediction_fake_a,
                torch.ones_like(prediction_fake_a),
            )
            cycle = losses.lambda_cycle * (
                losses.reconstruction(translated.reconstructed_a, real_a)
                + losses.reconstruction(translated.reconstructed_b, real_b)
            )
            identity = losses.lambda_identity * (
                losses.reconstruction(identity_a, real_a)
                + losses.reconstruction(identity_b, real_b)
            )
            generator_total = adversarial + cycle + identity
            generator_total.backward()
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for generator in (
                        model.generator_a_to_b,
                        model.generator_b_to_a,
                    )
                    for parameter in generator.parameters()
                    if parameter.requires_grad
                ],
                max_norm=5.0,
            )
            generator_optimizer.step()

            self._set_requires_grad((model.discriminator_a, model.discriminator_b), True)
            discriminator_optimizer.zero_grad(set_to_none=True)
            fake_a = pool_a.query(translated.fake_a)
            fake_b = pool_b.query(translated.fake_b)
            discriminator_a = losses.discriminator(
                model.discriminator_a(real_a),
                model.discriminator_a(fake_a),
            )
            discriminator_b = losses.discriminator(
                model.discriminator_b(real_b),
                model.discriminator_b(fake_b),
            )
            discriminator_total: Tensor = discriminator_a + discriminator_b
            discriminator_total.backward()  # type: ignore[no-untyped-call]
            discriminator_optimizer.step()

            values = {
                "generator_total": generator_total,
                "generator_adversarial": adversarial,
                "cycle": cycle,
                "identity": identity,
                "discriminator_a": discriminator_a,
                "discriminator_b": discriminator_b,
            }
            for name, value in values.items():
                totals[name] += float(value.detach()) * batch_size
            samples += batch_size
        return {name: value / samples for name, value in totals.items()}

    def _evaluate(
        self,
        model: SemanticCycleGan,
        loader: DataLoader[Batch],
        device: str,
    ) -> float:
        model.eval()
        total = 0.0
        samples = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = self._move_batch(raw_batch, device)
                output = model.translate_cycle(batch["real_a"], batch["real_b"])
                mae = 0.5 * (
                    (output.reconstructed_a - batch["real_a"]).abs().mean()
                    + (output.reconstructed_b - batch["real_b"]).abs().mean()
                )
                batch_size = batch["real_a"].shape[0]
                total += float(mae) * batch_size
                samples += batch_size
        return total / samples

    def _save_samples(
        self,
        model: SemanticCycleGan,
        loader: DataLoader[Batch],
        target: Path,
        device: str,
    ) -> None:
        batch = self._move_batch(next(iter(loader)), device)
        with torch.inference_mode():
            output = model.translate_cycle(batch["real_a"], batch["real_b"])
        count = min(4, batch["real_a"].shape[0])
        size = batch["real_a"].shape[-1]
        canvas = Image.new("RGB", (size * 6, size * count))
        for row in range(count):
            images = (
                batch["real_a"][row],
                output.fake_b[row],
                output.reconstructed_a[row],
                batch["real_b"][row],
                output.fake_a[row],
                output.reconstructed_b[row],
            )
            for column, tensor in enumerate(images):
                canvas.paste(self._tensor_to_image(tensor), (column * size, row * size))
        canvas.save(target)

    @staticmethod
    def _tensor_to_image(tensor: Tensor) -> Image.Image:
        array = (
            tensor.detach()
            .clamp(0, 1)
            .mul(255)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return Image.fromarray(array)

    @staticmethod
    def _write_metrics(
        config: CycleGanTrainingConfig,
        history: list[CycleGanEpochMetrics],
        target: Path,
    ) -> None:
        serialized_config: dict[str, Any] = asdict(config)
        for name in ("model_path", "data_directory", "output_directory"):
            serialized_config[name] = str(serialized_config[name])
        payload = {
            "config": serialized_config,
            "history": [asdict(metrics) for metrics in history],
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def _write_cost_chart(
        cls,
        history: list[CycleGanEpochMetrics],
        target: Path,
    ) -> None:
        width, height = 1200, 480
        panels = (
            (
                "Costos del generador",
                (
                    ("G total", "generator_total", "#2563eb"),
                    ("Ciclo", "cycle", "#059669"),
                    ("Identidad", "identity", "#d97706"),
                    ("Adversarial", "generator_adversarial", "#7c3aed"),
                ),
            ),
            (
                "Costos de discriminadores",
                (
                    ("D verano", "discriminator_a", "#dc2626"),
                    ("D invierno", "discriminator_b", "#0891b2"),
                ),
            ),
            (
                "Evaluación de consistencia",
                (
                    ("MAE ciclo", "eval_cycle_mae", "#4b5563"),
                ),
            ),
        )
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">',
            "<style>text{font-family:system-ui,sans-serif;fill:#1f2937}"
            ".grid{stroke:#d1d5db;stroke-width:1}.axis{stroke:#6b7280;stroke-width:1.5}"
            "@media(prefers-color-scheme:dark){text{fill:#e5e7eb}.grid{stroke:#374151}"
            ".axis{stroke:#9ca3af}}</style>",
            "<rect width='100%' height='100%' fill='transparent'/>",
        ]
        panel_width = width // len(panels)
        for panel_index, (title, series) in enumerate(panels):
            left = panel_index * panel_width + 58
            right = (panel_index + 1) * panel_width - 22
            top, bottom = 58, 390
            all_values = [
                float(getattr(metrics, key))
                for metrics in history
                for _, key, _ in series
            ]
            maximum = max(all_values, default=1.0)
            minimum = min(0.0, min(all_values, default=0.0))
            span = max(maximum - minimum, 1e-6)
            parts.append(f'<text x="{left}" y="28" font-size="18">{title}</text>')
            for tick in range(5):
                y = top + (bottom - top) * tick / 4
                value = maximum - span * tick / 4
                parts.append(
                    f'<line class="grid" x1="{left}" y1="{y:.1f}" '
                    f'x2="{right}" y2="{y:.1f}"/>'
                )
                parts.append(
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                    f'font-size="11">{value:.2f}</text>'
                )
            parts.append(
                f'<line class="axis" x1="{left}" y1="{top}" '
                f'x2="{left}" y2="{bottom}"/>'
            )
            parts.append(
                f'<line class="axis" x1="{left}" y1="{bottom}" '
                f'x2="{right}" y2="{bottom}"/>'
            )
            for epoch_index, metrics in enumerate(history):
                x = cls._chart_x(epoch_index, len(history), left, right)
                parts.append(
                    f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" '
                    f'font-size="11">E{metrics.epoch}</text>'
                )
            for legend_index, (label, key, color) in enumerate(series):
                points = []
                for epoch_index, metrics in enumerate(history):
                    x = cls._chart_x(epoch_index, len(history), left, right)
                    value = float(getattr(metrics, key))
                    y = bottom - (value - minimum) / span * (bottom - top)
                    points.append(f"{x:.1f},{y:.1f}")
                joined_points = " ".join(points)
                parts.append(
                    f'<polyline points="{joined_points}" fill="none" '
                    f'stroke="{color}" stroke-width="2.5"/>'
                )
                legend_x = left + (legend_index % 2) * 160
                legend_y = 420 + (legend_index // 2) * 22
                parts.append(
                    f'<line x1="{legend_x}" y1="{legend_y}" '
                    f'x2="{legend_x + 20}" y2="{legend_y}" '
                    f'stroke="{color}" stroke-width="3"/>'
                )
                parts.append(
                    f'<text x="{legend_x + 26}" y="{legend_y + 4}" '
                    f'font-size="12">{label}</text>'
                )
        parts.append("</svg>")
        target.write_text("\n".join(parts) + "\n", encoding="utf-8")

    @staticmethod
    def _chart_x(index: int, count: int, left: int, right: int) -> float:
        if count <= 1:
            return (left + right) / 2
        return left + (right - left) * index / (count - 1)
