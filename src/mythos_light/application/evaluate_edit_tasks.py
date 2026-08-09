from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    EditTaskEvaluationConfig,
    EditTaskEvaluationResult,
)
from mythos_light.domain.runtime import TaskEditEvaluationEngine


class EvaluateEditTasks:
    def __init__(self, engine: TaskEditEvaluationEngine) -> None:
        self._engine = engine

    def execute(self, config: EditTaskEvaluationConfig) -> EditTaskEvaluationResult:
        for name, path in (
            ("model_path", config.model_path),
            ("checkpoint_path", config.checkpoint_path),
            ("manifest_path", config.manifest_path),
        ):
            expanded = path.expanduser()
            exists = expanded.is_dir() if name == "model_path" else expanded.is_file()
            if not exists:
                raise ValueError(f"No existe {name}: {path}")
        if config.image_size < 64 or config.image_size % 32 != 0:
            raise ValueError("image_size debe ser >= 64 y divisible entre 32.")
        if min(config.batch_size, config.samples, config.kid_subset_size) <= 0:
            raise ValueError("batch, samples y kid_subset_size deben ser positivos.")
        if config.standard_metrics and config.samples < config.kid_subset_size:
            raise ValueError("samples debe ser >= kid_subset_size para calcular KID.")
        if config.standard_metrics and config.kid_subset_size < 2:
            raise ValueError("kid_subset_size debe ser al menos 2.")
        if not 0 < config.pose_score_threshold <= 1:
            raise ValueError("pose_score_threshold debe estar entre 0 y 1.")
        return self._engine.evaluate(
            replace(
                config,
                model_path=config.model_path.expanduser().resolve(),
                checkpoint_path=config.checkpoint_path.expanduser().resolve(),
                manifest_path=config.manifest_path.expanduser().resolve(),
                output_directory=config.output_directory.expanduser().resolve(),
            )
        )
