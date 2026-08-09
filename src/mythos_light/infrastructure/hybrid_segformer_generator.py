from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as functional
from transformers import SegformerModel


class ConvNormActivation(nn.Sequential):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.InstanceNorm2d(output_channels, affine=True),
            nn.GELU(),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvNormActivation(channels, channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: Tensor) -> Tensor:
        output: Tensor = self.activation(inputs + self.block(inputs))
        return output


class HybridUNetDecoder(nn.Module):
    """Combina detalle convolucional local y contexto semántico de SegFormer."""

    def __init__(
        self,
        semantic_hidden_sizes: list[int],
        local_channels: int = 32,
        semantic_channels: int = 32,
        residual_blocks: int = 3,
        input_channels: int = 3,
    ) -> None:
        super().__init__()
        if len(semantic_hidden_sizes) != 4:
            raise ValueError("SegFormer debe proporcionar cuatro escalas semánticas.")
        if local_channels < 16 or semantic_channels < 16:
            raise ValueError("Los canales locales y semánticos deben ser >= 16.")
        if residual_blocks <= 0:
            raise ValueError("Debe existir al menos un bloque residual.")

        self.local_stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            ConvNormActivation(
                input_channels,
                local_channels,
                kernel_size=7,
                padding=0,
            ),
        )
        self.local_half = ConvNormActivation(
            local_channels,
            local_channels * 2,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.local_quarter = ConvNormActivation(
            local_channels * 2,
            local_channels * 4,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.semantic_projections = nn.ModuleList(
            nn.Conv2d(channels, semantic_channels, kernel_size=1)
            for channels in semantic_hidden_sizes
        )
        semantic_total = semantic_channels * len(semantic_hidden_sizes)
        self.semantic_fusion = ConvNormActivation(
            semantic_total,
            local_channels * 4,
        )
        self.bottleneck = nn.Sequential(
            ConvNormActivation(local_channels * 8, local_channels * 4),
            *(ResidualBlock(local_channels * 4) for _ in range(residual_blocks)),
        )
        self.decode_half = ConvNormActivation(local_channels * 6, local_channels * 2)
        self.decode_full = ConvNormActivation(local_channels * 3, local_channels)
        self.to_rgb = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(local_channels, 3, kernel_size=7, padding=0),
        )
        final = self.to_rgb[-1]
        if not isinstance(final, nn.Conv2d):
            raise TypeError("La salida RGB debe terminar en Conv2d.")
        nn.init.zeros_(final.weight)
        if final.bias is not None:
            nn.init.zeros_(final.bias)

    def forward(self, image: Tensor, semantic_features: tuple[Tensor, ...]) -> Tensor:
        full = self.local_stem(image)
        half = self.local_half(full)
        quarter = self.local_quarter(half)
        target_size = quarter.shape[-2:]
        semantic = [
            functional.interpolate(
                projection(feature),
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            for projection, feature in zip(
                self.semantic_projections,
                semantic_features,
                strict=True,
            )
        ]
        semantic_context = self.semantic_fusion(torch.cat(semantic, dim=1))
        decoded = self.bottleneck(torch.cat((quarter, semantic_context), dim=1))
        decoded = functional.interpolate(
            decoded,
            size=half.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.decode_half(torch.cat((decoded, half), dim=1))
        decoded = functional.interpolate(
            decoded,
            size=full.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.decode_full(torch.cat((decoded, full), dim=1))
        delta: Tensor = self.to_rgb(decoded)
        return delta


class HybridSegformerGenerator(nn.Module):
    """U-Net/ResNet local condicionado por las cuatro escalas MiT de SegFormer."""

    image_mean: Tensor
    image_std: Tensor

    def __init__(
        self,
        encoder: SegformerModel,
        freeze_encoder: bool = True,
        local_channels: int = 32,
        semantic_channels: int = 32,
        residual_blocks: int = 3,
        max_delta: float = 1.0,
    ) -> None:
        super().__init__()
        if max_delta <= 0:
            raise ValueError("max_delta debe ser positivo.")
        self.encoder = encoder
        self.decoder = HybridUNetDecoder(
            list(encoder.config.hidden_sizes),
            local_channels=local_channels,
            semantic_channels=semantic_channels,
            residual_blocks=residual_blocks,
        )
        self.max_delta = max_delta
        self.register_buffer(
            "image_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
            persistent=False,
        )
        self._encoder_trainable = True
        self.set_encoder_trainable(not freeze_encoder)

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path,
        freeze_encoder: bool = True,
        local_channels: int = 32,
        semantic_channels: int = 32,
        residual_blocks: int = 3,
        max_delta: float = 1.0,
    ) -> HybridSegformerGenerator:
        encoder = SegformerModel.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
        )
        return cls(
            encoder,
            freeze_encoder,
            local_channels,
            semantic_channels,
            residual_blocks,
            max_delta,
        )

    @property
    def encoder_trainable(self) -> bool:
        return self._encoder_trainable

    def set_encoder_trainable(self, trainable: bool) -> None:
        self._encoder_trainable = trainable
        self.encoder.requires_grad_(trainable)
        if not trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]

    def train(self, mode: bool = True) -> HybridSegformerGenerator:
        super().train(mode)
        if not self._encoder_trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]
        return self

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image debe tener forma (batch, 3, alto, ancho).")
        normalized = (image - self.image_mean) / self.image_std
        if self._encoder_trainable:
            encoded = self.encoder(
                normalized,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            with torch.no_grad():
                encoded = self.encoder(
                    normalized,
                    output_hidden_states=True,
                    return_dict=True,
                )
        features = tuple(encoded.hidden_states)
        delta = torch.tanh(self.decoder(image, features)) * self.max_delta
        return torch.clamp(image + delta, min=0.0, max=1.0)


@dataclass(frozen=True)
class MaskedEditOutput:
    image: Tensor
    generated_region: Tensor
    delta: Tensor


class TaskConditionedSegformerGenerator(nn.Module):
    """Generador compartido para inpainting, eliminación y reemplazo."""

    image_mean: Tensor
    image_std: Tensor

    def __init__(
        self,
        encoder: SegformerModel,
        freeze_encoder: bool = True,
        local_channels: int = 32,
        semantic_channels: int = 32,
        residual_blocks: int = 3,
        task_channels: int = 8,
        condition_channels: int = 8,
        style_channels: int = 8,
        max_delta: float = 1.0,
    ) -> None:
        super().__init__()
        if min(task_channels, condition_channels, style_channels) <= 0:
            raise ValueError("Los canales de condición deben ser positivos.")
        if max_delta <= 0:
            raise ValueError("max_delta debe ser positivo.")
        self.encoder = encoder
        self.task_embedding = nn.Embedding(3, task_channels)
        self.condition_encoder = ConvNormActivation(3, condition_channels)
        self.style_encoder = ConvNormActivation(3, style_channels)
        decoder_inputs = 3 + 1 + task_channels + condition_channels + style_channels
        self.decoder = HybridUNetDecoder(
            list(encoder.config.hidden_sizes),
            local_channels=local_channels,
            semantic_channels=semantic_channels,
            residual_blocks=residual_blocks,
            input_channels=decoder_inputs,
        )
        self.max_delta = max_delta
        self.register_buffer(
            "image_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
            persistent=False,
        )
        self._encoder_trainable = True
        self.set_encoder_trainable(not freeze_encoder)

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path,
        freeze_encoder: bool = True,
        local_channels: int = 32,
        semantic_channels: int = 32,
        residual_blocks: int = 3,
    ) -> TaskConditionedSegformerGenerator:
        encoder = SegformerModel.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
        )
        return cls(
            encoder,
            freeze_encoder=freeze_encoder,
            local_channels=local_channels,
            semantic_channels=semantic_channels,
            residual_blocks=residual_blocks,
        )

    @property
    def encoder_trainable(self) -> bool:
        return self._encoder_trainable

    def set_encoder_trainable(self, trainable: bool) -> None:
        self._encoder_trainable = trainable
        self.encoder.requires_grad_(trainable)
        if not trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]

    def train(self, mode: bool = True) -> TaskConditionedSegformerGenerator:
        super().train(mode)
        if not self._encoder_trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]
        return self

    def forward(
        self,
        source_image: Tensor,
        edit_mask: Tensor,
        task_id: Tensor,
        condition_image: Tensor | None = None,
        style_image: Tensor | None = None,
    ) -> MaskedEditOutput:
        self._validate_inputs(source_image, edit_mask, task_id)
        mask = edit_mask.to(dtype=source_image.dtype).clamp(0.0, 1.0)
        context = source_image * (1.0 - mask)
        condition = (
            torch.zeros_like(source_image) if condition_image is None else condition_image
        )
        style = torch.zeros_like(source_image) if style_image is None else style_image
        if condition.shape != source_image.shape or style.shape != source_image.shape:
            raise ValueError("condition_image y style_image deben coincidir con source_image.")
        task_features = self.task_embedding(task_id).view(task_id.shape[0], -1, 1, 1)
        task_features = task_features.expand(-1, -1, *source_image.shape[-2:])
        local_input = torch.cat(
            (
                context,
                mask,
                task_features,
                self.condition_encoder(condition),
                self.style_encoder(style),
            ),
            dim=1,
        )
        normalized = (context - self.image_mean) / self.image_std
        if self._encoder_trainable:
            encoded = self.encoder(
                normalized,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            with torch.no_grad():
                encoded = self.encoder(
                    normalized,
                    output_hidden_states=True,
                    return_dict=True,
                )
        features = tuple(encoded.hidden_states)
        delta = torch.tanh(self.decoder(local_input, features)) * self.max_delta
        generated = torch.clamp(context + delta, min=0.0, max=1.0)
        image = source_image * (1.0 - mask) + generated * mask
        return MaskedEditOutput(image=image, generated_region=generated, delta=delta)

    @staticmethod
    def _validate_inputs(source_image: Tensor, edit_mask: Tensor, task_id: Tensor) -> None:
        if source_image.ndim != 4 or source_image.shape[1] != 3:
            raise ValueError("source_image debe tener forma (batch, 3, alto, ancho).")
        expected_mask = (source_image.shape[0], 1, *source_image.shape[-2:])
        if tuple(edit_mask.shape) != expected_mask:
            raise ValueError(f"edit_mask debe tener forma {expected_mask}.")
        if task_id.ndim != 1 or task_id.shape[0] != source_image.shape[0]:
            raise ValueError("task_id debe tener forma (batch,).")
        if task_id.dtype != torch.long:
            raise ValueError("task_id debe usar dtype torch.long.")
        if bool(torch.any((task_id < 0) | (task_id > 2))):
            raise ValueError("task_id sólo admite 0, 1 o 2.")
