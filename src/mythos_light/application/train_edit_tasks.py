from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    EditTaskTrainingConfig,
    EditTaskTrainingResult,
)
from mythos_light.domain.runtime import TaskEditTrainingEngine


class TrainEditTasks:
    def __init__(self, engine: TaskEditTrainingEngine) -> None:
        self._engine = engine

    def execute(self, config: EditTaskTrainingConfig) -> EditTaskTrainingResult:
        if not config.model_path.expanduser().is_dir():
            raise ValueError(f"No existe el modelo SegFormer: {config.model_path}")
        if not config.manifest_path.expanduser().is_file():
            raise ValueError(f"No existe el manifiesto: {config.manifest_path}")
        if config.image_size < 64 or config.image_size % 32 != 0:
            raise ValueError("image_size debe ser >= 64 y divisible entre 32.")
        if min(config.epochs, config.batch_size, config.train_samples, config.eval_samples) <= 0:
            raise ValueError("Épocas, batch y muestras deben ser positivos.")
        if (
            config.learning_rate <= 0
            or config.discriminator_learning_rate <= 0
            or config.outside_weight < 0
            or config.style_weight < 0
            or config.perceptual_weight < 0
            or config.edge_weight < 0
            or config.replacement_weight < 0
            or config.adversarial_weight < 0
        ):
            raise ValueError("Los pesos y learning_rate no pueden ser negativos.")
        if config.discriminator_base_channels < 8:
            raise ValueError("discriminator_base_channels debe ser al menos 8.")
        if config.checkpoint_every <= 0:
            raise ValueError("checkpoint_every debe ser positivo.")
        if config.num_workers < 0:
            raise ValueError("num_workers no puede ser negativo.")
        if config.pipeline_version != 2:
            raise ValueError("Esta versión del código sólo entrena pipeline_version=2.")
        if config.mixed_precision and not config.require_cuda:
            raise ValueError("mixed_precision requiere require_cuda para evitar CPU accidental.")
        if config.resume_from is not None and not config.resume_from.expanduser().is_file():
            raise ValueError(f"No existe el estado para reanudar: {config.resume_from}")
        if not 0 <= config.ssim_weight <= 1:
            raise ValueError("ssim_weight debe estar entre 0 y 1.")
        output_directory = config.output_directory.expanduser().resolve()
        resume_from = (
            config.resume_from.expanduser().resolve()
            if config.resume_from is not None
            else None
        )
        if resume_from is not None and resume_from.parent != output_directory:
            raise ValueError("resume_from debe estar dentro de output_directory.")
        normalized = replace(
            config,
            model_path=config.model_path.expanduser().resolve(),
            manifest_path=config.manifest_path.expanduser().resolve(),
            output_directory=output_directory,
            resume_from=resume_from,
        )
        return self._engine.train(normalized)
