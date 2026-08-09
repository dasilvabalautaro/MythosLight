from __future__ import annotations

import warnings
from pathlib import Path
from time import perf_counter
from typing import Protocol

from mythos_light.domain.models import RuntimeCheckResult
from mythos_light.domain.runtime import ModelRuntime


class DeviceSelector(Protocol):
    def select(self) -> str: ...


class AutomaticTorchDeviceSelector:
    """Estrategia que prefiere aceleradores comprobados y conserva CPU como respaldo."""

    def select(self) -> str:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"


class TorchSegformerRuntime(ModelRuntime):
    def __init__(self, device_selector: DeviceSelector | None = None) -> None:
        self._device_selector = device_selector or AutomaticTorchDeviceSelector()

    def check(self, model_path: Path, image_size: int) -> RuntimeCheckResult:
        try:
            import torch
            from PIL import Image
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        except ImportError as exc:
            raise RuntimeError(
                "Faltan dependencias de inferencia; instala el extra 'inference'."
            ) from exc

        device = self._device_selector.select()
        load_started = perf_counter()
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
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
        ).eval()
        model.to(device)
        load_seconds = perf_counter() - load_started

        image = Image.new("RGB", (image_size, image_size), color=(127, 127, 127))
        inputs = {
            name: value.to(device)
            for name, value in processor(images=image, return_tensors="pt").items()
        }
        inference_started = perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs)
        inference_seconds = perf_counter() - inference_started
        segmentation = processor.post_process_semantic_segmentation(
            outputs,
            target_sizes=[(image_size, image_size)],
        )[0]

        return RuntimeCheckResult(
            device=device,
            parameters=sum(parameter.numel() for parameter in model.parameters()),
            input_shape=tuple(inputs["pixel_values"].shape),
            logits_shape=tuple(outputs.logits.shape),
            mask_shape=tuple(segmentation.shape),
            load_seconds=load_seconds,
            inference_seconds=inference_seconds,
        )
