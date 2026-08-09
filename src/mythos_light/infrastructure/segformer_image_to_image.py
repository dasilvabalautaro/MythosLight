from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as functional
from transformers import SegformerModel


@dataclass(frozen=True)
class ImageToImageOutput:
    """Imagen editada y delta RGB predicho antes de componer la máscara."""

    image: Tensor
    delta: Tensor


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=output_channels),
            nn.GELU(),
        )


class MultiScaleRGBDecoder(nn.Module):
    """Decoder tipo FPN que fusiona las cuatro escalas del encoder MiT."""

    def __init__(self, hidden_sizes: list[int], decoder_channels: int = 128) -> None:
        super().__init__()
        if len(hidden_sizes) != 4:
            raise ValueError("SegFormer debe proporcionar exactamente cuatro escalas.")
        if decoder_channels % 32 != 0:
            raise ValueError("decoder_channels debe ser >= 32 y divisible entre 32.")

        self.projections = nn.ModuleList(
            nn.Conv2d(channels, decoder_channels, kernel_size=1)
            for channels in hidden_sizes
        )
        # Un canal adicional introduce explícitamente la máscara como condición.
        self.fusion = ConvBlock(decoder_channels * 4 + 1, decoder_channels)
        self.refine_half = ConvBlock(decoder_channels, decoder_channels // 2)
        self.refine_full = ConvBlock(decoder_channels // 2, decoder_channels // 4)
        self.to_rgb = nn.Conv2d(decoder_channels // 4, 3, kernel_size=3, padding=1)

        # La arquitectura comienza como identidad y aprende únicamente el cambio RGB.
        nn.init.zeros_(self.to_rgb.weight)
        if self.to_rgb.bias is not None:
            nn.init.zeros_(self.to_rgb.bias)

    def forward(
        self,
        features: tuple[Tensor, ...],
        output_size: tuple[int, int],
        edit_mask: Tensor | None = None,
    ) -> Tensor:
        first_scale = features[0].shape[-2:]
        projected = [
            functional.interpolate(
                projection(feature),
                size=first_scale,
                mode="bilinear",
                align_corners=False,
            )
            for projection, feature in zip(self.projections, features, strict=True)
        ]
        if edit_mask is None:
            condition = torch.zeros(
                (features[0].shape[0], 1, *first_scale),
                dtype=features[0].dtype,
                device=features[0].device,
            )
        else:
            condition = functional.interpolate(
                edit_mask.to(dtype=features[0].dtype),
                size=first_scale,
                mode="nearest",
            ).clamp(0.0, 1.0)
        decoded = self.fusion(torch.cat([*projected, condition], dim=1))
        half_size = (max(output_size[0] // 2, 1), max(output_size[1] // 2, 1))
        decoded = functional.interpolate(
            decoded,
            size=half_size,
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.refine_half(decoded)
        decoded = functional.interpolate(
            decoded,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        output: Tensor = self.to_rgb(self.refine_full(decoded))
        return output


class SegformerImageToImage(nn.Module):
    """SegFormer MiT + decoder RGB residual con composición por máscara."""

    def __init__(
        self,
        encoder: SegformerModel,
        decoder_channels: int = 128,
        freeze_encoder: bool = True,
        max_delta: float = 1.0,
    ) -> None:
        super().__init__()
        if max_delta <= 0:
            raise ValueError("max_delta debe ser mayor que cero.")
        self.encoder = encoder
        self.decoder = MultiScaleRGBDecoder(
            hidden_sizes=list(encoder.config.hidden_sizes),
            decoder_channels=decoder_channels,
        )
        self.max_delta = max_delta
        self._encoder_trainable = True
        self.set_encoder_trainable(not freeze_encoder)

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path,
        decoder_channels: int = 128,
        freeze_encoder: bool = True,
        max_delta: float = 1.0,
    ) -> SegformerImageToImage:
        """Factory method que reutiliza únicamente el encoder MiT del checkpoint."""
        encoder = SegformerModel.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
        )
        return cls(encoder, decoder_channels, freeze_encoder, max_delta)

    @property
    def encoder_trainable(self) -> bool:
        return self._encoder_trainable

    def set_encoder_trainable(self, trainable: bool) -> None:
        self._encoder_trainable = trainable
        self.encoder.requires_grad_(trainable)
        if not trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]

    def train(self, mode: bool = True) -> SegformerImageToImage:
        super().train(mode)
        if not self._encoder_trainable:
            self.encoder.eval()  # type: ignore[no-untyped-call]
        return self

    def forward(
        self,
        pixel_values: Tensor,
        source_image: Tensor,
        edit_mask: Tensor | None = None,
    ) -> ImageToImageOutput:
        self._validate_inputs(pixel_values, source_image, edit_mask)
        if self._encoder_trainable:
            encoded = self.encoder(
                pixel_values,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            with torch.no_grad():
                encoded = self.encoder(
                    pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                )

        features = tuple(encoded.hidden_states)
        raw_delta = self.decoder(features, source_image.shape[-2:], edit_mask)
        delta = torch.tanh(raw_delta) * self.max_delta
        candidate = torch.clamp(source_image + delta, min=0.0, max=1.0)

        if edit_mask is None:
            image = candidate
        else:
            mask = functional.interpolate(
                edit_mask.to(dtype=source_image.dtype),
                size=source_image.shape[-2:],
                mode="nearest",
            ).clamp(0.0, 1.0)
            image = source_image * (1.0 - mask) + candidate * mask
        return ImageToImageOutput(image=image, delta=delta)

    @staticmethod
    def _validate_inputs(
        pixel_values: Tensor,
        source_image: Tensor,
        edit_mask: Tensor | None,
    ) -> None:
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError("pixel_values debe tener forma (batch, 3, alto, ancho).")
        if source_image.ndim != 4 or source_image.shape[1] != 3:
            raise ValueError("source_image debe tener forma (batch, 3, alto, ancho).")
        if pixel_values.shape[0] != source_image.shape[0]:
            raise ValueError("pixel_values y source_image deben tener el mismo batch.")
        if edit_mask is not None:
            if edit_mask.ndim != 4 or edit_mask.shape[1] != 1:
                raise ValueError("edit_mask debe tener forma (batch, 1, alto, ancho).")
            if edit_mask.shape[0] != source_image.shape[0]:
                raise ValueError("edit_mask y source_image deben tener el mismo batch.")
