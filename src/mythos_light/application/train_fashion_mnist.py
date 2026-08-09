from __future__ import annotations

from mythos_light.domain.models import FashionTrainingConfig, TrainingResult
from mythos_light.domain.runtime import ImageToImageTrainingEngine


class TrainFashionMnist:
    """Orquesta el experimento de inpainting sobre Fashion-MNIST."""

    def __init__(self, engine: ImageToImageTrainingEngine) -> None:
        self._engine = engine

    def execute(self, config: FashionTrainingConfig) -> TrainingResult:
        if not config.model_path.expanduser().is_dir():
            raise ValueError(f"No existe el modelo base: {config.model_path}")
        if config.image_size < 32 or config.image_size % 32 != 0:
            raise ValueError("image_size debe ser >= 32 y divisible entre 32.")
        if config.epochs <= 0 or config.batch_size <= 0:
            raise ValueError("epochs y batch_size deben ser positivos.")
        if config.train_samples <= 0 or config.eval_samples <= 0:
            raise ValueError("La cantidad de muestras debe ser positiva.")
        if config.learning_rate <= 0:
            raise ValueError("learning_rate debe ser positivo.")
        if not 0 <= config.ssim_weight <= 1:
            raise ValueError("ssim_weight debe estar entre 0 y 1.")
        normalized = FashionTrainingConfig(
            model_path=config.model_path.expanduser().resolve(),
            data_directory=config.data_directory.expanduser().resolve(),
            output_directory=config.output_directory.expanduser().resolve(),
            image_size=config.image_size,
            epochs=config.epochs,
            batch_size=config.batch_size,
            train_samples=config.train_samples,
            eval_samples=config.eval_samples,
            learning_rate=config.learning_rate,
            ssim_weight=config.ssim_weight,
            seed=config.seed,
        )
        return self._engine.train(normalized)

