from __future__ import annotations

from mythos_light.domain.models import CycleGanTrainingConfig, CycleGanTrainingResult
from mythos_light.domain.runtime import CycleGanTrainingEngine


class TrainSemanticCycleGan:
    """Caso de uso de CycleGAN condicionado por características de SegFormer."""

    def __init__(self, engine: CycleGanTrainingEngine) -> None:
        self._engine = engine

    def execute(self, config: CycleGanTrainingConfig) -> CycleGanTrainingResult:
        if not config.model_path.expanduser().is_dir():
            raise ValueError(f"No existe el modelo SegFormer: {config.model_path}")
        if config.image_size < 64 or config.image_size % 32 != 0:
            raise ValueError("image_size debe ser >= 64 y divisible entre 32.")
        if config.epochs <= 0 or config.batch_size <= 0:
            raise ValueError("epochs y batch_size deben ser positivos.")
        if config.train_samples <= 0 or config.eval_samples <= 0:
            raise ValueError("La cantidad de muestras debe ser positiva.")
        if config.learning_rate <= 0 or config.discriminator_learning_rate <= 0:
            raise ValueError("Los learning rates deben ser positivos.")
        if config.lambda_cycle < 0 or config.lambda_identity < 0:
            raise ValueError("Los pesos de las pérdidas no pueden ser negativos.")
        if config.generator_architecture not in {"fpn", "hybrid"}:
            raise ValueError("generator_architecture debe ser 'fpn' o 'hybrid'.")
        normalized = CycleGanTrainingConfig(
            model_path=config.model_path.expanduser().resolve(),
            data_directory=config.data_directory.expanduser().resolve(),
            output_directory=config.output_directory.expanduser().resolve(),
            dataset_name=config.dataset_name,
            generator_architecture=config.generator_architecture,
            image_size=config.image_size,
            epochs=config.epochs,
            batch_size=config.batch_size,
            train_samples=config.train_samples,
            eval_samples=config.eval_samples,
            learning_rate=config.learning_rate,
            discriminator_learning_rate=config.discriminator_learning_rate,
            lambda_cycle=config.lambda_cycle,
            lambda_identity=config.lambda_identity,
            seed=config.seed,
        )
        return self._engine.train(normalized)
