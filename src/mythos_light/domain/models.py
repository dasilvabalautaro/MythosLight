from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path


class InvalidModelSpecError(ValueError):
    """La especificación de un modelo no cumple los invariantes del dominio."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Identidad reproducible de un modelo remoto y los archivos que necesitamos."""

    model_id: str
    revision: str = "main"
    required_files: tuple[str, ...] = (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
    )
    optional_files: tuple[str, ...] = ("README.md",)

    def __post_init__(self) -> None:
        if not self.model_id.strip() or "/" not in self.model_id:
            raise InvalidModelSpecError(
                "model_id debe tener el formato 'organizacion/modelo'."
            )
        if not self.revision.strip():
            raise InvalidModelSpecError("revision no puede estar vacía.")
        if not self.required_files:
            raise InvalidModelSpecError("Debe existir al menos un archivo requerido.")

    @property
    def download_patterns(self) -> tuple[str, ...]:
        return self.required_files + self.optional_files


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Resultado local e inmutable de una descarga resuelta a un commit."""

    model_id: str
    requested_revision: str
    commit_sha: str
    path: Path
    files: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RuntimeCheckResult:
    """Evidencia de que el modelo realizó inferencia en el hardware local."""

    device: str
    parameters: int
    input_shape: tuple[int, ...]
    logits_shape: tuple[int, ...]
    mask_shape: tuple[int, ...]
    load_seconds: float
    inference_seconds: float


@dataclass(frozen=True, slots=True)
class ImageToImageCheckResult:
    """Resultado de validar la arquitectura adaptada sobre el runtime local."""

    device: str
    total_parameters: int
    trainable_parameters: int
    encoder_frozen: bool
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    inference_seconds: float


@dataclass(frozen=True, slots=True)
class FashionTrainingConfig:
    model_path: Path
    data_directory: Path
    output_directory: Path
    image_size: int = 64
    epochs: int = 3
    batch_size: int = 32
    train_samples: int = 5_000
    eval_samples: int = 1_000
    learning_rate: float = 1e-3
    ssim_weight: float = 0.2
    seed: int = 42


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    eval_loss: float
    mae: float
    psnr: float
    ssim: float
    seconds: float


@dataclass(frozen=True, slots=True)
class TrainingResult:
    device: str
    best_epoch: int
    checkpoint_path: Path
    samples_path: Path
    history: tuple[EpochMetrics, ...]


@dataclass(frozen=True, slots=True)
class CycleGanTrainingConfig:
    model_path: Path
    data_directory: Path
    output_directory: Path
    dataset_name: str = "photographic_editor_v1"
    generator_architecture: str = "hybrid"
    image_size: int = 64
    epochs: int = 5
    batch_size: int = 4
    train_samples: int = 128
    eval_samples: int = 32
    learning_rate: float = 2e-4
    discriminator_learning_rate: float = 1e-4
    lambda_cycle: float = 10.0
    lambda_identity: float = 5.0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class CycleGanEpochMetrics:
    epoch: int
    generator_total: float
    generator_adversarial: float
    cycle: float
    identity: float
    discriminator_a: float
    discriminator_b: float
    eval_cycle_mae: float
    seconds: float


@dataclass(frozen=True, slots=True)
class CycleGanTrainingResult:
    device: str
    checkpoint_path: Path
    samples_path: Path
    cost_chart_path: Path
    metrics_path: Path
    history: tuple[CycleGanEpochMetrics, ...]


@dataclass(frozen=True, slots=True)
class DatasetSplitStats:
    name: str
    domain: str
    images: int
    total_bytes: int
    min_width: int
    min_height: int
    max_width: int
    max_height: int
    corrupt_files: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CycleGanDatasetArtifact:
    name: str
    path: Path
    manifest_path: Path
    source_url: str
    domain_a: str
    domain_b: str
    splits: tuple[DatasetSplitStats, ...]


@dataclass(frozen=True, slots=True)
class EditorDatasetConfig:
    """Fuentes necesarias para materializar los dos dominios de CycleGAN."""

    data_directory: Path
    dataset_name: str
    coco_train_images: Path
    coco_train_keypoints: Path
    coco_val_images: Path
    coco_val_keypoints: Path
    style_train_directory: Path
    style_test_directory: Path
    object_source: str = "open-images"
    object_train_directory: Path | None = None
    object_test_directory: Path | None = None
    fashion_mnist_directory: Path | None = None
    download_fashion_mnist: bool = False
    train_people: int = 10_000
    eval_people: int = 1_000
    train_objects: int = 10_000
    eval_objects: int = 1_000
    train_styles: int = 20_000
    eval_styles: int = 1_000
    min_visible_keypoints: int = 5
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.dataset_name.strip():
            raise ValueError("dataset_name no puede estar vacío.")
        if self.object_source not in {"fashion-mnist", "open-images"}:
            raise ValueError("object_source debe ser 'fashion-mnist' u 'open-images'.")
        counts = (
            self.train_people,
            self.eval_people,
            self.train_objects,
            self.eval_objects,
            self.train_styles,
            self.eval_styles,
        )
        if any(count <= 0 for count in counts):
            raise ValueError("Todos los límites de muestras deben ser positivos.")
        if self.min_visible_keypoints < 1:
            raise ValueError("min_visible_keypoints debe ser positivo.")
        if self.object_source == "open-images" and (
            self.object_train_directory is None or self.object_test_directory is None
        ):
            raise ValueError(
                "Open Images requiere object_train_directory y object_test_directory."
            )
        if self.object_source == "fashion-mnist" and self.fashion_mnist_directory is None:
            raise ValueError("Fashion-MNIST requiere fashion_mnist_directory.")


@dataclass(frozen=True, slots=True)
class DatasetSourceStats:
    source: str
    split: str
    images: int


@dataclass(frozen=True, slots=True)
class EditorDatasetArtifact:
    dataset: CycleGanDatasetArtifact
    source_manifest_path: Path
    sources: tuple[DatasetSourceStats, ...]


class EditTask(IntEnum):
    INPAINT = 0
    REMOVE = 1
    REPLACE = 2


@dataclass(frozen=True, slots=True)
class EditTaskDatasetConfig:
    source_dataset_path: Path
    cutout_train_directory: Path
    cutout_test_directory: Path
    output_directory: Path
    dataset_name: str = "editor_tasks_v2"
    train_samples_per_task: int = 1_000
    eval_samples_per_task: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.dataset_name.strip():
            raise ValueError("dataset_name no puede estar vacío.")
        if self.train_samples_per_task <= 0 or self.eval_samples_per_task <= 0:
            raise ValueError("Las muestras por tarea deben ser positivas.")


@dataclass(frozen=True, slots=True)
class EditTaskSplitStats:
    split: str
    inpaint: int
    remove: int
    replace: int
    content_images: int
    style_images: int
    cutout_images: int


@dataclass(frozen=True, slots=True)
class EditTaskDatasetArtifact:
    name: str
    path: Path
    manifest_path: Path
    splits: tuple[EditTaskSplitStats, ...]


@dataclass(frozen=True, slots=True)
class EditTaskTrainingConfig:
    model_path: Path
    manifest_path: Path
    output_directory: Path
    image_size: int = 128
    epochs: int = 1
    batch_size: int = 2
    train_samples: int = 300
    eval_samples: int = 60
    learning_rate: float = 1e-3
    ssim_weight: float = 0.1
    outside_weight: float = 10.0
    style_weight: float = 0.0
    perceptual_weight: float = 0.05
    edge_weight: float = 0.1
    replacement_weight: float = 0.25
    adversarial_weight: float = 0.02
    discriminator_learning_rate: float = 5e-5
    discriminator_base_channels: int = 16
    resume_from: Path | None = None
    checkpoint_every: int = 1
    balanced_sampling: bool = True
    require_cuda: bool = False
    mixed_precision: bool = False
    num_workers: int = 0
    seed: int = 42
    pipeline_version: int = 2


@dataclass(frozen=True, slots=True)
class EditTaskEpochMetrics:
    epoch: int
    train_loss: float
    eval_loss: float
    masked_mae: float
    outside_mae: float
    ssim: float
    style_distance: float
    inpaint_mae: float
    remove_mae: float
    replace_mae: float
    seconds: float
    generator_adversarial: float = 0.0
    discriminator_loss: float = 0.0
    eval_adversarial: float = 0.0
    perceptual_distance: float = 0.0
    edge_distance: float = 0.0
    replacement_fidelity: float = 0.0


@dataclass(frozen=True, slots=True)
class EditTaskTrainingResult:
    device: str
    checkpoint_path: Path
    samples_path: Path
    metrics_path: Path
    history: tuple[EditTaskEpochMetrics, ...]
    cost_chart_path: Path | None = None
    discriminator_checkpoint_path: Path | None = None
    training_state_path: Path | None = None


@dataclass(frozen=True, slots=True)
class StyleDatasetArtifact:
    name: str
    movement: str
    train_directory: Path
    test_directory: Path
    manifest_path: Path
    train_images: int
    test_images: int
    source_dataset: str


@dataclass(frozen=True, slots=True)
class OpenImagesCutoutConfig:
    """Conversión auditable de máscaras Open Images a objetos RGBA."""

    images_directory: Path
    masks_directory: Path
    annotations_csv: Path
    output_directory: Path
    split: str
    image_metadata_csv: Path | None = None
    class_descriptions_csv: Path | None = None
    labels: tuple[str, ...] = ()
    max_cutouts: int = 10_000
    minimum_mask_pixels: int = 256

    def __post_init__(self) -> None:
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("split debe ser 'train', 'validation' o 'test'.")
        if self.max_cutouts <= 0:
            raise ValueError("max_cutouts debe ser positivo.")
        if self.minimum_mask_pixels <= 0:
            raise ValueError("minimum_mask_pixels debe ser positivo.")
        if any(not label.strip() for label in self.labels):
            raise ValueError("Los labels de Open Images no pueden estar vacíos.")


@dataclass(frozen=True, slots=True)
class OpenImagesCutoutArtifact:
    split: str
    path: Path
    manifest_path: Path
    cutouts: int
    missing_images: int
    missing_masks: int
    rejected_masks: int


@dataclass(frozen=True, slots=True)
class EditTaskEvaluationConfig:
    model_path: Path
    checkpoint_path: Path
    manifest_path: Path
    output_directory: Path
    image_size: int = 256
    batch_size: int = 4
    samples: int = 1_000
    standard_metrics: bool = False
    pose_metrics: bool = False
    kid_subset_size: int = 50
    pose_score_threshold: float = 0.7


@dataclass(frozen=True, slots=True)
class EditTaskEvaluationMetrics:
    samples: int
    masked_semantic_miou: float
    lpips: float | None
    fid: float | None
    kid_mean: float | None
    kid_std: float | None
    pose_pck_01: float | None
    pose_detection_rate: float | None
    per_task: dict[str, dict[str, float | int | None]]


@dataclass(frozen=True, slots=True)
class EditTaskEvaluationResult:
    device: str
    metrics_path: Path
    metrics: EditTaskEvaluationMetrics


@dataclass(frozen=True, slots=True)
class VisualRegressionSuiteConfig:
    """Selección inmutable y auditable del split de prueba."""

    manifest_path: Path
    output_directory: Path
    suite_name: str = "editor-regression-v1"
    samples_per_task: int = 20
    seed: int = 42


@dataclass(frozen=True, slots=True)
class VisualRegressionSuiteArtifact:
    name: str
    path: Path
    manifest_path: Path
    fingerprint: str
    samples: int


@dataclass(frozen=True, slots=True)
class VisualRegressionEvaluationConfig:
    model_path: Path
    checkpoint_path: Path
    suite_manifest_path: Path
    output_directory: Path
    image_size: int = 256
    batch_size: int = 4
    baseline_directory: Path | None = None
    initialize_baseline: bool = False
    maximum_baseline_mae: float | None = None
    review_seed: int = 42
    bootstrap_resamples: int = 1_000


@dataclass(frozen=True, slots=True)
class VisualRegressionEvaluationResult:
    device: str
    results_path: Path
    predictions_directory: Path
    comparisons_directory: Path
    review_directory: Path
    review_csv_path: Path
    review_mapping_path: Path
    samples: int
    suite_fingerprint: str
    baseline_mean_mae: float | None
    baseline_max_mae: float | None
    passed: bool | None


@dataclass(frozen=True, slots=True)
class HumanEvaluationSummaryConfig:
    scores_paths: tuple[Path, ...]
    review_mapping_path: Path
    regression_results_path: Path
    output_directory: Path
    bootstrap_resamples: int = 2_000
    seed: int = 42


@dataclass(frozen=True, slots=True)
class HumanEvaluationSummaryResult:
    summary_path: Path
    items: int
    reviewers: int
    ratings: int
    overall_score: float
