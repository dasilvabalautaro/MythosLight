from __future__ import annotations

import warnings
from pathlib import Path
from time import perf_counter

from mythos_light.domain.models import ImageToImageCheckResult
from mythos_light.domain.runtime import ImageToImageRuntime
from mythos_light.infrastructure.segformer_runtime import (
    AutomaticTorchDeviceSelector,
    DeviceSelector,
)


class TorchImageToImageRuntime(ImageToImageRuntime):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def check(self, model_path: Path, image_size: int) -> ImageToImageCheckResult:
        try:
            import numpy as np
            import torch
            from PIL import Image
            from transformers import AutoImageProcessor

            from mythos_light.infrastructure.segformer_image_to_image import (
                SegformerImageToImage,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Faltan dependencias de inferencia; instala el extra 'inference'."
            ) from exc

        device = self._device_selector.select()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*named arguments are not valid for.*SegformerImageProcessor.*",
            )
            processor = AutoImageProcessor.from_pretrained(  # type: ignore[no-untyped-call]
                model_path,
                local_files_only=True,
                use_fast=False,
            )
        model = SegformerImageToImage.from_pretrained(
            model_path,
            freeze_encoder=True,
        ).eval().to(device)

        image = Image.new("RGB", (image_size, image_size), color=(127, 127, 127))
        pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
        source_array = np.asarray(image, dtype=np.float32).copy()
        source_image = (
            torch.from_numpy(source_array)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .div(255.0)
            .to(device)
        )
        edit_mask = torch.zeros((1, 1, image_size, image_size), device=device)
        start = image_size // 4
        end = image_size - start
        edit_mask[:, :, start:end, start:end] = 1.0

        inference_started = perf_counter()
        with torch.inference_mode():
            output = model(pixel_values, source_image, edit_mask)
        inference_seconds = perf_counter() - inference_started

        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        return ImageToImageCheckResult(
            device=device,
            total_parameters=total_parameters,
            trainable_parameters=trainable_parameters,
            encoder_frozen=not model.encoder_trainable,
            input_shape=tuple(source_image.shape),
            output_shape=tuple(output.image.shape),
            inference_seconds=inference_seconds,
        )
