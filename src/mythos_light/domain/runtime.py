from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from mythos_light.domain.models import (
    CycleGanTrainingConfig,
    CycleGanTrainingResult,
    EditTaskEvaluationConfig,
    EditTaskEvaluationResult,
    EditTaskTrainingConfig,
    EditTaskTrainingResult,
    FashionTrainingConfig,
    HumanEvaluationSummaryConfig,
    HumanEvaluationSummaryResult,
    ImageToImageCheckResult,
    RuntimeCheckResult,
    TrainingResult,
    VisualRegressionEvaluationConfig,
    VisualRegressionEvaluationResult,
)


class ModelRuntime(ABC):
    """Puerto para ejecutar un modelo sin acoplar la aplicación a PyTorch."""

    @abstractmethod
    def check(self, model_path: Path, image_size: int) -> RuntimeCheckResult:
        """Carga el modelo y completa una inferencia sintética."""


class ImageToImageRuntime(ABC):
    """Puerto para comprobar la arquitectura generativa adaptada."""

    @abstractmethod
    def check(self, model_path: Path, image_size: int) -> ImageToImageCheckResult:
        """Construye el modelo adaptado y ejecuta un pase image-to-image."""


class ImageToImageTrainingEngine(ABC):
    """Puerto para entrenar y evaluar sin acoplar el caso de uso a PyTorch."""

    @abstractmethod
    def train(self, config: FashionTrainingConfig) -> TrainingResult:
        """Entrena, evalúa y persiste el mejor artefacto."""


class CycleGanTrainingEngine(ABC):
    """Puerto para entrenar la traducción no pareada entre dos dominios."""

    @abstractmethod
    def train(self, config: CycleGanTrainingConfig) -> CycleGanTrainingResult:
        """Prepara los dominios, entrena CycleGAN y evalúa consistencia."""


class TaskEditTrainingEngine(ABC):
    """Puerto para entrenar el generador compartido de edición enmascarada."""

    @abstractmethod
    def train(self, config: EditTaskTrainingConfig) -> EditTaskTrainingResult:
        """Entrena y evalúa las tres tareas sobre targets conocidos."""


class TaskEditEvaluationEngine(ABC):
    """Puerto para evaluar calidad perceptual, semántica y pose."""

    @abstractmethod
    def evaluate(self, config: EditTaskEvaluationConfig) -> EditTaskEvaluationResult:
        """Evalúa un checkpoint sobre el split de test sin modificarlo."""


class VisualRegressionEvaluationEngine(ABC):
    """Puerto para materializar predicciones y compararlas con una línea base."""

    @abstractmethod
    def evaluate(
        self, config: VisualRegressionEvaluationConfig
    ) -> VisualRegressionEvaluationResult:
        """Evalúa un checkpoint sin modificar el conjunto congelado."""


class HumanEvaluationSummaryEngine(ABC):
    """Puerto para validar y agregar puntuaciones humanas ya completadas."""

    @abstractmethod
    def summarize(
        self, config: HumanEvaluationSummaryConfig
    ) -> HumanEvaluationSummaryResult:
        """Rompe el cegado y produce estadísticas auditables por grupo."""
