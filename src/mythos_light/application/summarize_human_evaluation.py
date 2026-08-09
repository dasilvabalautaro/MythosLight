from __future__ import annotations

from dataclasses import replace

from mythos_light.domain.models import (
    HumanEvaluationSummaryConfig,
    HumanEvaluationSummaryResult,
)
from mythos_light.domain.runtime import HumanEvaluationSummaryEngine


class SummarizeHumanEvaluation:
    def __init__(self, engine: HumanEvaluationSummaryEngine) -> None:
        self._engine = engine

    def execute(
        self, config: HumanEvaluationSummaryConfig
    ) -> HumanEvaluationSummaryResult:
        if not config.scores_paths:
            raise ValueError("Se requiere al menos un archivo de puntuaciones.")
        scores = tuple(path.expanduser().resolve() for path in config.scores_paths)
        mapping = config.review_mapping_path.expanduser().resolve()
        regression = config.regression_results_path.expanduser().resolve()
        for name, path in (
            *(("scores", path) for path in scores),
            ("review_mapping_path", mapping),
            ("regression_results_path", regression),
        ):
            if not path.is_file():
                raise ValueError(f"No existe {name}: {path}")
        if config.bootstrap_resamples < 100:
            raise ValueError("bootstrap_resamples debe ser al menos 100.")
        if len(set(scores)) != len(scores):
            raise ValueError("No se puede resumir dos veces el mismo archivo de scores.")
        return self._engine.summarize(
            replace(
                config,
                scores_paths=scores,
                review_mapping_path=mapping,
                regression_results_path=regression,
                output_directory=config.output_directory.expanduser().resolve(),
            )
        )
