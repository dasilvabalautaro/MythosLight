from __future__ import annotations

import json
import math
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
from torch.nn import functional as functional
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import SegformerModel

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
        edge_weight: float,
        replacement_weight: float,
    ) -> None:
        super().__init__()
        self._ssim_weight = ssim_weight
        self._outside_weight = outside_weight
        self._style_weight = style_weight
        self._edge_weight = edge_weight
        self._replacement_weight = replacement_weight

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor,
        style: Tensor,
        task_id: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        absolute_error = (prediction - target).abs()
        masked_mae = masked_mean(absolute_error, mask)
        outside_mae = masked_mean(absolute_error, 1.0 - mask)
        ssim = masked_ssim(prediction, target, mask)
        style_distance = masked_style_distance(prediction, style, mask)
        edge_distance = masked_edge_distance(prediction, target, mask)
        replacement_selector = (task_id == int(EditTask.REPLACE)).to(
            dtype=mask.dtype
        )[:, None, None, None]
        replacement_fidelity = masked_mean(
            absolute_error,
            mask * replacement_selector,
        )
        loss = (
            masked_mae
            + self._ssim_weight * (1.0 - ssim)
            + self._outside_weight * outside_mae
            + self._style_weight * style_distance
            + self._edge_weight * edge_distance
            + self._replacement_weight * replacement_fidelity
        )
        return (
            loss,
            masked_mae,
            outside_mae,
            ssim,
            style_distance,
            edge_distance,
            replacement_fidelity,
        )


def masked_edge_distance(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    prediction = prediction.float()
    target = target.float()
    mask = mask.float()
    horizontal = (
        (prediction[:, :, :, 1:] - prediction[:, :, :, :-1])
        - (target[:, :, :, 1:] - target[:, :, :, :-1])
    ).abs()
    vertical = (
        (prediction[:, :, 1:, :] - prediction[:, :, :-1, :])
        - (target[:, :, 1:, :] - target[:, :, :-1, :])
    ).abs()
    horizontal_mask = torch.maximum(mask[:, :, :, 1:], mask[:, :, :, :-1])
    vertical_mask = torch.maximum(mask[:, :, 1:, :], mask[:, :, :-1, :])
    result: Tensor = 0.5 * (
        masked_mean(horizontal, horizontal_mask)
        + masked_mean(vertical, vertical_mask)
    )
    return result


def _masked_stats(image: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # Las sumas de una imagen 256² pueden desbordar FP16 bajo autocast.
    image = image.float()
    mask = mask.float()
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


class TaskConditionedPatchDiscriminator(nn.Module):
    """PatchGAN local condicionado por entrada, máscara y tipo de edición."""

    def __init__(self, base_channels: int = 32, task_channels: int = 8) -> None:
        super().__init__()
        if base_channels < 8 or task_channels < 1:
            raise ValueError("Los canales del discriminador deben ser positivos.")
        self.task_embedding = nn.Embedding(len(EditTask), task_channels)

        def block(
            input_channels: int,
            output_channels: int,
            stride: int,
            normalize: bool = True,
        ) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                    bias=not normalize,
                )
            ]
            if normalize:
                layers.append(nn.InstanceNorm2d(output_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        condition_channels = 3 + 3 + 1 + task_channels
        self.network = nn.Sequential(
            *block(condition_channels, base_channels, stride=2, normalize=False),
            *block(base_channels, base_channels * 2, stride=2),
            *block(base_channels * 2, base_channels * 4, stride=2),
            *block(base_channels * 4, base_channels * 8, stride=1),
            nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=1),
        )
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        candidate: Tensor,
        source: Tensor,
        mask: Tensor,
        task_id: Tensor,
    ) -> Tensor:
        embedding = self.task_embedding(task_id).to(dtype=candidate.dtype)
        spatial_task = embedding[:, :, None, None].expand(
            -1, -1, candidate.shape[-2], candidate.shape[-1]
        )
        conditioned = torch.cat((candidate, source, mask, spatial_task), dim=1)
        logits: Tensor = self.network(conditioned)
        return logits


def masked_patch_lsgan_loss(logits: Tensor, mask: Tensor, real: bool) -> Tensor:
    """LSGAN ponderado: prioriza parches editados sin ignorar su contexto."""

    patch_mask = functional.adaptive_max_pool2d(mask, logits.shape[-2:])
    weights = 0.1 + 0.9 * patch_mask
    target = torch.ones_like(logits) if real else torch.zeros_like(logits)
    loss = (logits - target).square()
    result: Tensor = (loss * weights).sum() / weights.sum().clamp_min(1.0)
    return result


def balanced_sampling_weights(groups: tuple[str, ...]) -> list[float]:
    if not groups:
        raise ValueError("Se necesita al menos un grupo para balancear el muestreo.")
    counts: dict[str, int] = {}
    groups_by_task: dict[str, set[str]] = {}
    for group in groups:
        counts[group] = counts.get(group, 0) + 1
        task = group.partition(":")[0]
        groups_by_task.setdefault(task, set()).add(group)
    return [
        1.0 / (len(groups_by_task[group.partition(":")[0]]) * counts[group])
        for group in groups
    ]


class SegformerMultiScalePerceptualLoss(nn.Module):
    """Distancia semántica en las cuatro escalas MiT de SegFormer."""

    image_mean: Tensor
    image_std: Tensor

    def __init__(self, encoder: SegformerModel, image_mean: Tensor, image_std: Tensor) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.register_buffer("image_mean", image_mean.detach().clone(), persistent=False)
        self.register_buffer("image_std", image_std.detach().clone(), persistent=False)

    def forward(self, prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        prediction_features = self._encode(prediction)
        with torch.no_grad():
            target_features = self._encode(target)
        distances: list[Tensor] = []
        for prediction_feature, target_feature in zip(
            prediction_features, target_features, strict=True
        ):
            prediction_normalized = functional.normalize(prediction_feature, dim=1)
            target_normalized = functional.normalize(target_feature, dim=1)
            feature_mask = functional.adaptive_max_pool2d(
                mask, prediction_feature.shape[-2:]
            )
            distances.append(
                masked_mean(
                    (prediction_normalized - target_normalized).abs(),
                    feature_mask,
                )
            )
        if not distances:
            raise RuntimeError("SegFormer no devolvió escalas para la pérdida perceptual.")
        result: Tensor = torch.stack(distances).mean()
        return result

    def _encode(self, image: Tensor) -> tuple[Tensor, ...]:
        normalized = (image - self.image_mean) / self.image_std
        encoded = self.encoder(
            normalized,
            output_hidden_states=True,
            return_dict=True,
        )
        if encoded.hidden_states is None:
            raise RuntimeError("SegFormer no devolvió hidden_states.")
        return tuple(encoded.hidden_states)


class SegformerEditTaskTrainingEngine(TaskEditTrainingEngine):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def train(self, config: EditTaskTrainingConfig) -> EditTaskTrainingResult:
        self._seed_everything(config.seed)
        device = self._device_selector.select()
        if config.require_cuda and not device.startswith("cuda"):
            raise RuntimeError(
                "La corrida exige CUDA, pero PyTorch no seleccionó una GPU. "
                "Se aborta antes de entrenar en CPU."
            )
        use_amp = config.mixed_precision and device.startswith("cuda")
        grad_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        config.output_directory.mkdir(parents=True, exist_ok=True)
        train_loader, eval_loader, loader_generator = self._loaders(config, device)
        model = TaskConditionedSegformerGenerator.from_pretrained(
            config.model_path,
            freeze_encoder=True,
        ).to(device)
        objective = EditTaskObjective(
            config.ssim_weight,
            config.outside_weight,
            config.style_weight,
            config.edge_weight,
            config.replacement_weight,
        )
        discriminator = TaskConditionedPatchDiscriminator(
            base_channels=config.discriminator_base_channels
        ).to(device)
        perceptual_objective = SegformerMultiScalePerceptualLoss(
            model.encoder,
            model.image_mean,
            model.image_std,
        ).to(device)
        generator_optimizer = AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=config.learning_rate,
            weight_decay=1e-4,
        )
        discriminator_optimizer = Adam(
            discriminator.parameters(),
            lr=config.discriminator_learning_rate,
            betas=(0.5, 0.999),
        )
        checkpoint_path = config.output_directory / "task-editor.safetensors"
        discriminator_checkpoint_path = (
            config.output_directory / "task-discriminator.safetensors"
        )
        samples_path = config.output_directory / "evaluation-samples.png"
        metrics_path = config.output_directory / "training-metrics.json"
        chart_path = config.output_directory / "training-costs.svg"
        training_state_path = config.output_directory / "training-state-latest.pt"
        history: list[EditTaskEpochMetrics] = []
        best_loss = math.inf
        start_epoch = 1
        if config.resume_from is not None:
            if not checkpoint_path.is_file() or not discriminator_checkpoint_path.is_file():
                raise ValueError(
                    "La reanudación requiere task-editor.safetensors y "
                    "task-discriminator.safetensors en output_directory."
                )
            start_epoch, best_loss, history = self._restore_training_state(
                config.resume_from,
                config,
                model,
                discriminator,
                generator_optimizer,
                discriminator_optimizer,
                loader_generator,
                device,
                grad_scaler,
            )
        for epoch in range(start_epoch, config.epochs + 1):
            started = perf_counter()
            training = self._train_epoch(
                model,
                discriminator,
                train_loader,
                objective,
                perceptual_objective,
                generator_optimizer,
                discriminator_optimizer,
                config.perceptual_weight,
                config.adversarial_weight,
                device,
                grad_scaler,
                use_amp,
            )
            evaluation = self._evaluate(
                model,
                discriminator,
                eval_loader,
                objective,
                perceptual_objective,
                config.perceptual_weight,
                device,
                use_amp,
            )
            metrics = EditTaskEpochMetrics(
                epoch=epoch,
                train_loss=training["generator"],
                eval_loss=evaluation["loss"],
                masked_mae=evaluation["masked_mae"],
                outside_mae=evaluation["outside_mae"],
                ssim=evaluation["ssim"],
                style_distance=evaluation["style_distance"],
                inpaint_mae=evaluation["inpaint_mae"],
                remove_mae=evaluation["remove_mae"],
                replace_mae=evaluation["replace_mae"],
                seconds=perf_counter() - started,
                generator_adversarial=training["adversarial"],
                discriminator_loss=training["discriminator"],
                eval_adversarial=evaluation["adversarial"],
                perceptual_distance=evaluation["perceptual"],
                edge_distance=evaluation["edge"],
                replacement_fidelity=evaluation["replacement_fidelity"],
            )
            history.append(metrics)
            print(json.dumps(asdict(metrics)), flush=True)
            is_best = metrics.eval_loss < best_loss
            if is_best:
                best_loss = metrics.eval_loss
                save_model(model, str(checkpoint_path))
                save_model(discriminator, str(discriminator_checkpoint_path))
                self._save_samples(model, eval_loader, samples_path, device)
            self._write_metrics(config, history, metrics_path)
            self._write_cost_chart(history, chart_path)
            if (
                is_best
                or epoch % config.checkpoint_every == 0
                or epoch == config.epochs
            ):
                self._save_training_state(
                    training_state_path,
                    config,
                    epoch,
                    best_loss,
                    history,
                    model,
                    discriminator,
                    generator_optimizer,
                    discriminator_optimizer,
                    loader_generator,
                    grad_scaler,
                )
        return EditTaskTrainingResult(
            device=device,
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            metrics_path=metrics_path,
            history=tuple(history),
            cost_chart_path=chart_path,
            discriminator_checkpoint_path=discriminator_checkpoint_path,
            training_state_path=training_state_path,
        )

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    @classmethod
    def _save_training_state(
        cls,
        target: Path,
        config: EditTaskTrainingConfig,
        epoch: int,
        best_loss: float,
        history: list[EditTaskEpochMetrics],
        model: TaskConditionedSegformerGenerator,
        discriminator: TaskConditionedPatchDiscriminator,
        generator_optimizer: AdamW,
        discriminator_optimizer: Adam,
        loader_generator: torch.Generator,
        grad_scaler: torch.cuda.amp.GradScaler | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "schema_version": 2,
            "epoch": epoch,
            "best_loss": best_loss,
            "signature": cls._training_signature(config),
            "history": [asdict(item) for item in history],
            "generator": model.state_dict(),
            "discriminator": discriminator.state_dict(),
            "generator_optimizer": generator_optimizer.state_dict(),
            "discriminator_optimizer": discriminator_optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "loader_generator_state": loader_generator.get_state(),
            "grad_scaler": grad_scaler.state_dict() if grad_scaler is not None else None,
        }
        temporary = target.with_name(f".{target.name}.tmp")
        torch.save(payload, temporary)
        temporary.replace(target)

    @classmethod
    def _restore_training_state(
        cls,
        source: Path,
        config: EditTaskTrainingConfig,
        model: TaskConditionedSegformerGenerator,
        discriminator: TaskConditionedPatchDiscriminator,
        generator_optimizer: AdamW,
        discriminator_optimizer: Adam,
        loader_generator: torch.Generator,
        device: str,
        grad_scaler: torch.cuda.amp.GradScaler | None = None,
    ) -> tuple[int, float, list[EditTaskEpochMetrics]]:
        payload = cast(
            dict[str, Any],
            torch.load(source, map_location=device, weights_only=True),
        )
        if payload.get("schema_version") != 2:
            raise ValueError(
                "El checkpoint pertenece al pipeline editor-v1 y no puede "
                "reanudar editor-v2. Consérvalo como baseline e inicia otro output."
            )
        signature = cast(dict[str, int | float], payload.get("signature", {}))
        if signature != cls._training_signature(config):
            raise ValueError(
                "El estado no coincide con la configuración completa de entrenamiento."
            )
        model.load_state_dict(payload["generator"])
        discriminator.load_state_dict(payload["discriminator"])
        generator_optimizer.load_state_dict(payload["generator_optimizer"])
        discriminator_optimizer.load_state_dict(payload["discriminator_optimizer"])
        torch.set_rng_state(cast(Tensor, payload["torch_rng_state"]).cpu())
        cuda_states = cast(list[Tensor], payload.get("cuda_rng_states", []))
        if torch.cuda.is_available() and cuda_states:
            for device_index, state in enumerate(
                cuda_states[: torch.cuda.device_count()]
            ):
                torch.cuda.set_rng_state(state.cpu(), device=device_index)
        loader_generator.set_state(cast(Tensor, payload["loader_generator_state"]).cpu())
        scaler_state = cast(dict[str, Any] | None, payload.get("grad_scaler"))
        if grad_scaler is not None and scaler_state:
            grad_scaler.load_state_dict(scaler_state)
        epoch = int(payload["epoch"])
        if epoch >= config.epochs:
            raise ValueError(
                f"El estado ya alcanzó la época {epoch}; configura --epochs por encima de ella."
            )
        history_payload = cast(list[dict[str, Any]], payload["history"])
        history = [EditTaskEpochMetrics(**item) for item in history_payload]
        if not history or history[-1].epoch != epoch:
            raise ValueError("El historial del checkpoint no coincide con su época.")
        return epoch + 1, float(payload["best_loss"]), history

    @staticmethod
    def _training_signature(config: EditTaskTrainingConfig) -> dict[str, int | float]:
        return {
            "pipeline_version": config.pipeline_version,
            "image_size": config.image_size,
            "batch_size": config.batch_size,
            "train_samples": config.train_samples,
            "eval_samples": config.eval_samples,
            "learning_rate": config.learning_rate,
            "ssim_weight": config.ssim_weight,
            "outside_weight": config.outside_weight,
            "style_weight": config.style_weight,
            "perceptual_weight": config.perceptual_weight,
            "edge_weight": config.edge_weight,
            "replacement_weight": config.replacement_weight,
            "adversarial_weight": config.adversarial_weight,
            "discriminator_learning_rate": config.discriminator_learning_rate,
            "discriminator_base_channels": config.discriminator_base_channels,
            "balanced_sampling": int(config.balanced_sampling),
            "mixed_precision": int(config.mixed_precision),
            "seed": config.seed,
        }

    @staticmethod
    def _loaders(
        config: EditTaskTrainingConfig,
        device: str = "cpu",
    ) -> tuple[DataLoader[EditBatch], DataLoader[EditBatch], torch.Generator]:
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
        sampler = (
            WeightedRandomSampler(
                balanced_sampling_weights(train.sampling_groups),
                num_samples=len(train),
                replacement=True,
                generator=generator,
            )
            if config.balanced_sampling
            else None
        )
        train_loader = DataLoader(
            train,
            batch_size=config.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=config.num_workers,
            pin_memory=device.startswith("cuda"),
            persistent_workers=config.num_workers > 0,
            generator=generator,
        )
        eval_loader = DataLoader(
            evaluation,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=device.startswith("cuda"),
            persistent_workers=config.num_workers > 0,
        )
        return train_loader, eval_loader, generator

    @staticmethod
    def _move(batch: EditBatch, device: str) -> EditBatch:
        return {
            name: tensor.to(device, non_blocking=device.startswith("cuda"))
            for name, tensor in batch.items()
        }

    def _train_epoch(
        self,
        model: TaskConditionedSegformerGenerator,
        discriminator: TaskConditionedPatchDiscriminator,
        loader: DataLoader[EditBatch],
        objective: EditTaskObjective,
        perceptual_objective: SegformerMultiScalePerceptualLoss,
        generator_optimizer: AdamW,
        discriminator_optimizer: Adam,
        perceptual_weight: float,
        adversarial_weight: float,
        device: str,
        grad_scaler: torch.cuda.amp.GradScaler,
        use_amp: bool,
    ) -> dict[str, float]:
        model.train()
        discriminator.train()
        generator_total = 0.0
        adversarial_total = 0.0
        discriminator_total = 0.0
        samples = 0
        for raw_batch in loader:
            batch = self._move(raw_batch, device)
            self._set_requires_grad(discriminator, False)
            generator_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                output = model(
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                    batch["condition_image"],
                    batch["style_image"],
                )
                reconstruction_loss, _, _, _, _, _, _ = objective(
                    output.image,
                    batch["target_image"],
                    batch["edit_mask"],
                    batch["style_image"],
                    batch["task_id"],
                )
                perceptual_distance = perceptual_objective(
                    output.image,
                    batch["target_image"],
                    batch["edit_mask"],
                )
                fake_logits = discriminator(
                    output.image,
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                )
                adversarial_loss = masked_patch_lsgan_loss(
                    fake_logits, batch["edit_mask"], real=True
                )
                generator_loss = (
                    reconstruction_loss
                    + perceptual_weight * perceptual_distance
                    + adversarial_weight * adversarial_loss
                )
            grad_scaler.scale(generator_loss).backward()
            grad_scaler.unscale_(generator_optimizer)
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                max_norm=1.0,
            )
            grad_scaler.step(generator_optimizer)

            self._set_requires_grad(discriminator, True)
            discriminator_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                real_logits = discriminator(
                    batch["target_image"],
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                )
                detached_fake_logits = discriminator(
                    output.image.detach(),
                    batch["source_image"],
                    batch["edit_mask"],
                    batch["task_id"],
                )
                real_discriminator_loss = masked_patch_lsgan_loss(
                    real_logits, batch["edit_mask"], real=True
                )
                fake_discriminator_loss = masked_patch_lsgan_loss(
                    detached_fake_logits, batch["edit_mask"], real=False
                )
                discriminator_loss: Tensor = torch.add(
                    real_discriminator_loss, fake_discriminator_loss
                ).mul(0.5)
            cast(Any, grad_scaler.scale(discriminator_loss)).backward()
            grad_scaler.unscale_(discriminator_optimizer)
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
            grad_scaler.step(discriminator_optimizer)
            grad_scaler.update()

            batch_size = batch["source_image"].shape[0]
            generator_total += float(generator_loss.detach()) * batch_size
            adversarial_total += float(adversarial_loss.detach()) * batch_size
            discriminator_total += float(discriminator_loss.detach()) * batch_size
            samples += batch_size
        return {
            "generator": generator_total / samples,
            "adversarial": adversarial_total / samples,
            "discriminator": discriminator_total / samples,
        }

    def _evaluate(
        self,
        model: TaskConditionedSegformerGenerator,
        discriminator: TaskConditionedPatchDiscriminator,
        loader: DataLoader[EditBatch],
        objective: EditTaskObjective,
        perceptual_objective: SegformerMultiScalePerceptualLoss,
        perceptual_weight: float,
        device: str,
        use_amp: bool,
    ) -> dict[str, float]:
        model.eval()
        discriminator.eval()
        totals = {
            "loss": 0.0,
            "masked_mae": 0.0,
            "outside_mae": 0.0,
            "ssim": 0.0,
            "style_distance": 0.0,
            "adversarial": 0.0,
            "perceptual": 0.0,
            "edge": 0.0,
            "replacement_fidelity": 0.0,
        }
        task_totals = {task: 0.0 for task in EditTask}
        task_counts = {task: 0 for task in EditTask}
        samples = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = self._move(raw_batch, device)
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=use_amp
                ):
                    output = model(
                        batch["source_image"],
                        batch["edit_mask"],
                        batch["task_id"],
                        batch["condition_image"],
                        batch["style_image"],
                    )
                    (
                        loss,
                        mae,
                        outside,
                        ssim,
                        style_distance,
                        edge_distance,
                        replacement_fidelity,
                    ) = objective(
                        output.image,
                        batch["target_image"],
                        batch["edit_mask"],
                        batch["style_image"],
                        batch["task_id"],
                    )
                    perceptual_distance = perceptual_objective(
                        output.image,
                        batch["target_image"],
                        batch["edit_mask"],
                    )
                    loss = loss + perceptual_weight * perceptual_distance
                    adversarial = masked_patch_lsgan_loss(
                        discriminator(
                            output.image,
                            batch["source_image"],
                            batch["edit_mask"],
                            batch["task_id"],
                        ),
                        batch["edit_mask"],
                        real=True,
                    )
                batch_size = batch["source_image"].shape[0]
                for name, value in (
                    ("loss", loss),
                    ("masked_mae", mae),
                    ("outside_mae", outside),
                    ("ssim", ssim),
                    ("style_distance", style_distance),
                    ("adversarial", adversarial),
                    ("perceptual", perceptual_distance),
                    ("edge", edge_distance),
                    ("replacement_fidelity", replacement_fidelity),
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
    def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)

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
        if serializable["resume_from"] is not None:
            serializable["resume_from"] = str(serializable["resume_from"])
        target.write_text(
            json.dumps(
                {"config": serializable, "history": [asdict(item) for item in history]},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def _write_cost_chart(
        cls,
        history: list[EditTaskEpochMetrics],
        target: Path,
    ) -> None:
        width, height = 1200, 480
        panels = (
            (
                "Reconstrucción",
                (
                    ("G total train", "train_loss", "#2563eb"),
                    ("Eval supervisada", "eval_loss", "#059669"),
                    ("Perceptual", "perceptual_distance", "#d97706"),
                    ("Bordes", "edge_distance", "#db2777"),
                ),
            ),
            (
                "Adversarial local",
                (
                    ("G adversarial", "generator_adversarial", "#7c3aed"),
                    ("D", "discriminator_loss", "#dc2626"),
                    ("G adversarial eval", "eval_adversarial", "#d97706"),
                ),
            ),
            (
                "MAE por tarea",
                (
                    ("Inpainting", "inpaint_mae", "#0891b2"),
                    ("Eliminar", "remove_mae", "#be123c"),
                    ("Reemplazar", "replace_mae", "#4f46e5"),
                    ("Fidelidad reemplazo", "replacement_fidelity", "#65a30d"),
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
            values = [
                float(getattr(metrics, key))
                for metrics in history
                for _, key, _ in series
            ]
            maximum = max(values, default=1.0)
            minimum = min(0.0, min(values, default=0.0))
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
                parts.append(
                    f'<polyline points="{" ".join(points)}" fill="none" '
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
