from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from mythos_light.infrastructure.hybrid_segformer_generator import (
    HybridSegformerGenerator,
)
from mythos_light.infrastructure.segformer_image_to_image import SegformerImageToImage

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class SemanticGenerator(nn.Module):
    """Generador residual que utiliza el encoder MiT de SegFormer."""

    def __init__(self, core: SegformerImageToImage) -> None:
        super().__init__()
        self.core = core

    def forward(self, image: Tensor) -> Tensor:
        mean = IMAGENET_MEAN.to(device=image.device, dtype=image.dtype)
        std = IMAGENET_STD.to(device=image.device, dtype=image.dtype)
        normalized = (image - mean) / std
        generated: Tensor = self.core(normalized, image).image
        return generated


class PatchDiscriminator(nn.Module):
    """PatchGAN compacto para distinguir texturas locales de cada dominio."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()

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

        self.network = nn.Sequential(
            *block(3, base_channels, stride=2, normalize=False),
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

    def forward(self, image: Tensor) -> Tensor:
        output: Tensor = self.network(image)
        return output


@dataclass(frozen=True)
class CycleGanOutput:
    fake_b: Tensor
    fake_a: Tensor
    reconstructed_a: Tensor
    reconstructed_b: Tensor


class SemanticCycleGan(nn.Module):
    """Dos generadores SegFormer y dos discriminadores PatchGAN."""

    def __init__(
        self,
        generator_a_to_b: nn.Module,
        generator_b_to_a: nn.Module,
        discriminator_a: PatchDiscriminator | None = None,
        discriminator_b: PatchDiscriminator | None = None,
    ) -> None:
        super().__init__()
        self.generator_a_to_b = generator_a_to_b
        self.generator_b_to_a = generator_b_to_a
        self.discriminator_a = discriminator_a or PatchDiscriminator()
        self.discriminator_b = discriminator_b or PatchDiscriminator()

    @classmethod
    def from_pretrained(
        cls,
        model_path: Path,
        decoder_channels: int = 128,
        architecture: str = "fpn",
    ) -> SemanticCycleGan:
        if architecture == "fpn":
            generator_a_to_b: nn.Module = SemanticGenerator(
                SegformerImageToImage.from_pretrained(
                    model_path,
                    decoder_channels=decoder_channels,
                    freeze_encoder=True,
                )
            )
            generator_b_to_a: nn.Module = SemanticGenerator(
                SegformerImageToImage.from_pretrained(
                    model_path,
                    decoder_channels=decoder_channels,
                    freeze_encoder=True,
                )
            )
        elif architecture == "hybrid":
            generator_a_to_b = HybridSegformerGenerator.from_pretrained(model_path)
            generator_b_to_a = HybridSegformerGenerator.from_pretrained(model_path)
        else:
            raise ValueError(f"Arquitectura de generador desconocida: {architecture}")
        return cls(generator_a_to_b, generator_b_to_a)

    def translate_cycle(self, real_a: Tensor, real_b: Tensor) -> CycleGanOutput:
        fake_b = self.generator_a_to_b(real_a)
        fake_a = self.generator_b_to_a(real_b)
        reconstructed_a = self.generator_b_to_a(fake_b)
        reconstructed_b = self.generator_a_to_b(fake_a)
        return CycleGanOutput(fake_b, fake_a, reconstructed_a, reconstructed_b)
