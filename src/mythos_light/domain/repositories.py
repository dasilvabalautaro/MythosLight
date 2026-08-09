from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from mythos_light.domain.models import (
    CycleGanDatasetArtifact,
    EditorDatasetArtifact,
    EditorDatasetConfig,
    EditTaskDatasetArtifact,
    EditTaskDatasetConfig,
    ModelArtifact,
    ModelSpec,
    OpenImagesCutoutArtifact,
    OpenImagesCutoutConfig,
    StyleDatasetArtifact,
    VisualRegressionSuiteArtifact,
    VisualRegressionSuiteConfig,
)


class ModelRepository(ABC):
    """Puerto para obtener artefactos; no conoce ningún proveedor concreto."""

    @abstractmethod
    def download(self, spec: ModelSpec, destination: Path) -> ModelArtifact:
        """Descarga una revisión y devuelve el artefacto local verificable."""


class CycleGanDatasetRepository(ABC):
    """Puerto para preparar y auditar dominios no pareados."""

    @abstractmethod
    def prepare(self, data_directory: Path, dataset_name: str) -> CycleGanDatasetArtifact:
        """Materializa el dataset y devuelve estadísticas verificables."""


class EditorDatasetRepository(ABC):
    """Puerto para construir el dataset compuesto del editor fotográfico."""

    @abstractmethod
    def prepare(self, config: EditorDatasetConfig) -> EditorDatasetArtifact:
        """Indexa las fuentes, crea los dominios y registra su procedencia."""


class EditTaskDatasetRepository(ABC):
    """Puerto para derivar muestras supervisadas de edición desde fuentes crudas."""

    @abstractmethod
    def prepare(self, config: EditTaskDatasetConfig) -> EditTaskDatasetArtifact:
        """Construye un manifiesto reproducible para las tres tareas."""


class StyleDatasetRepository(ABC):
    """Puerto para resolver una fuente artística coherente y auditable."""

    @abstractmethod
    def prepare(self, data_directory: Path, preset: str) -> StyleDatasetArtifact:
        """Materializa o valida el preset y devuelve sus splits artísticos."""


class OpenImagesCutoutRepository(ABC):
    """Puerto para convertir segmentaciones de Open Images en objetos RGBA."""

    @abstractmethod
    def prepare(self, config: OpenImagesCutoutConfig) -> OpenImagesCutoutArtifact:
        """Extrae recortes y conserva la procedencia por instancia."""


class VisualRegressionSuiteRepository(ABC):
    """Puerto para congelar un subconjunto visual reproducible."""

    @abstractmethod
    def prepare(
        self, config: VisualRegressionSuiteConfig
    ) -> VisualRegressionSuiteArtifact:
        """Selecciona casos balanceados y registra hashes de sus insumos."""
