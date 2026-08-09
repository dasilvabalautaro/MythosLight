from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    VisualRegressionEvaluationConfig,
    VisualRegressionEvaluationResult,
)
from mythos_light.domain.runtime import VisualRegressionEvaluationEngine


class EvaluateVisualRegression:
    def __init__(self, engine: VisualRegressionEvaluationEngine) -> None:
        self._engine = engine

    def execute(
        self, config: VisualRegressionEvaluationConfig
    ) -> VisualRegressionEvaluationResult:
        for name, path, directory in (
            ("model_path", config.model_path, True),
            ("checkpoint_path", config.checkpoint_path, False),
            ("suite_manifest_path", config.suite_manifest_path, False),
        ):
            expanded = path.expanduser()
            exists = expanded.is_dir() if directory else expanded.is_file()
            if not exists:
                raise ValueError(f"No existe {name}: {path}")
        if config.image_size < 64 or config.image_size % 32 != 0:
            raise ValueError("image_size debe ser >= 64 y divisible entre 32.")
        if config.batch_size <= 0 or config.bootstrap_resamples <= 0:
            raise ValueError("batch_size y bootstrap_resamples deben ser positivos.")
        if config.maximum_baseline_mae is not None and not (
            0 <= config.maximum_baseline_mae <= 1
        ):
            raise ValueError("maximum_baseline_mae debe estar entre 0 y 1.")
        if config.initialize_baseline and config.baseline_directory is None:
            raise ValueError("--initialize-baseline requiere baseline_directory.")
        baseline = (
            config.baseline_directory.expanduser().resolve()
            if config.baseline_directory is not None
            else None
        )
        output = config.output_directory.expanduser().resolve()
        if baseline is not None and baseline == output:
            raise ValueError("baseline_directory y output_directory deben ser distintos.")
        return self._engine.evaluate(
            replace(
                config,
                model_path=config.model_path.expanduser().resolve(),
                checkpoint_path=config.checkpoint_path.expanduser().resolve(),
                suite_manifest_path=config.suite_manifest_path.expanduser().resolve(),
                output_directory=output,
                baseline_directory=baseline,
            )
        )
