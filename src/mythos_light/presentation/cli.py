from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from mythos_light.application.check_image_to_image import (
    CheckImageToImage,
    CheckImageToImageCommand,
)
from mythos_light.application.check_model import CheckModel, CheckModelCommand
from mythos_light.application.download_model import DownloadModel, DownloadModelCommand
from mythos_light.application.evaluate_edit_tasks import EvaluateEditTasks
from mythos_light.application.evaluate_visual_regression import EvaluateVisualRegression
from mythos_light.application.prepare_cycle_gan_dataset import (
    PrepareCycleGanDataset,
    PrepareCycleGanDatasetCommand,
)
from mythos_light.application.prepare_edit_task_dataset import PrepareEditTaskDataset
from mythos_light.application.prepare_editor_dataset import PrepareEditorDataset
from mythos_light.application.prepare_open_images_cutouts import PrepareOpenImagesCutouts
from mythos_light.application.prepare_style_dataset import PrepareStyleDataset
from mythos_light.application.prepare_visual_regression_suite import (
    PrepareVisualRegressionSuite,
)
from mythos_light.application.summarize_human_evaluation import (
    SummarizeHumanEvaluation,
)
from mythos_light.application.train_cycle_gan import TrainSemanticCycleGan
from mythos_light.application.train_edit_tasks import TrainEditTasks
from mythos_light.application.train_fashion_mnist import TrainFashionMnist
from mythos_light.config.settings import Settings
from mythos_light.domain.models import (
    CycleGanTrainingConfig,
    EditorDatasetConfig,
    EditTaskDatasetConfig,
    EditTaskEvaluationConfig,
    EditTaskTrainingConfig,
    FashionTrainingConfig,
    HumanEvaluationSummaryConfig,
    ModelSpec,
    OpenImagesCutoutConfig,
    VisualRegressionEvaluationConfig,
    VisualRegressionSuiteConfig,
)
from mythos_light.infrastructure.huggingface_repository import (
    HuggingFaceModelRepository,
    ModelDownloadError,
)
from mythos_light.infrastructure.image_to_image_runtime import TorchImageToImageRuntime
from mythos_light.infrastructure.segformer_runtime import TorchSegformerRuntime


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mythos-light",
        description="Herramientas para preparar el editor de imágenes Mythos Light.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    download = subparsers.add_parser("download-model", help="Descarga el modelo SegFormer.")
    download.add_argument("--model-id", default=settings.model_id)
    download.add_argument("--revision", default=settings.model_revision)
    download.add_argument(
        "--destination",
        type=Path,
        default=settings.model_directory,
    )
    check = subparsers.add_parser(
        "check-model",
        help="Carga SegFormer y ejecuta una inferencia sintética local.",
    )
    check.add_argument(
        "--model-path",
        type=Path,
        default=settings.model_directory,
    )
    check.add_argument("--image-size", type=int, default=512)
    check_i2i = subparsers.add_parser(
        "check-image-to-image",
        help="Comprueba el encoder SegFormer con el decoder RGB adaptado.",
    )
    check_i2i.add_argument(
        "--model-path",
        type=Path,
        default=settings.model_directory,
    )
    check_i2i.add_argument("--image-size", type=int, default=512)
    train = subparsers.add_parser(
        "train-fashion-mnist",
        help="Entrena el decoder RGB para reconstrucción enmascarada.",
    )
    train.add_argument("--model-path", type=Path, default=settings.model_directory)
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/fashion-mnist"),
    )
    train.add_argument("--image-size", type=int, default=64)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--train-samples", type=int, default=5000)
    train.add_argument("--eval-samples", type=int, default=1000)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--ssim-weight", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    cycle = subparsers.add_parser(
        "train-cyclegan",
        help="Entrena CycleGAN + SegFormer sobre dos dominios no pareados.",
    )
    cycle.add_argument("--model-path", type=Path, default=settings.model_directory)
    cycle.add_argument("--data-dir", type=Path, default=Path("data"))
    cycle.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/cyclegan-editor"),
    )
    cycle.add_argument("--dataset-name", default="photographic_editor_v1")
    cycle.add_argument("--image-size", type=int, default=64)
    cycle.add_argument(
        "--generator-architecture",
        choices=("hybrid", "fpn"),
        default="hybrid",
    )
    cycle.add_argument("--epochs", type=int, default=5)
    cycle.add_argument("--batch-size", type=int, default=4)
    cycle.add_argument("--train-samples", type=int, default=128)
    cycle.add_argument("--eval-samples", type=int, default=32)
    cycle.add_argument("--learning-rate", type=float, default=2e-4)
    cycle.add_argument("--discriminator-learning-rate", type=float, default=1e-4)
    cycle.add_argument("--lambda-cycle", type=float, default=10.0)
    cycle.add_argument("--lambda-identity", type=float, default=5.0)
    cycle.add_argument("--seed", type=int, default=42)
    prepare_dataset = subparsers.add_parser(
        "prepare-cyclegan-dataset",
        help="Descarga, audita y registra un dataset no pareado.",
    )
    prepare_dataset.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare_dataset.add_argument("--dataset-name", default="monet2photo")
    editor_dataset = subparsers.add_parser(
        "prepare-editor-dataset",
        help="Compone personas, estilo artístico y objetos como dataset CycleGAN.",
    )
    editor_dataset.add_argument("--data-dir", type=Path, default=Path("data"))
    editor_dataset.add_argument("--dataset-name", default="photographic_editor_v1")
    editor_dataset.add_argument("--coco-train-images", type=Path, required=True)
    editor_dataset.add_argument("--coco-train-keypoints", type=Path, required=True)
    editor_dataset.add_argument("--coco-val-images", type=Path, required=True)
    editor_dataset.add_argument("--coco-val-keypoints", type=Path, required=True)
    editor_dataset.add_argument(
        "--style-preset",
        choices=("impressionist-monet", "custom"),
        default="impressionist-monet",
    )
    editor_dataset.add_argument("--style-train-dir", type=Path)
    editor_dataset.add_argument("--style-test-dir", type=Path)
    editor_dataset.add_argument(
        "--object-source",
        choices=("open-images", "fashion-mnist"),
        default="open-images",
    )
    editor_dataset.add_argument("--object-train-dir", type=Path)
    editor_dataset.add_argument("--object-test-dir", type=Path)
    editor_dataset.add_argument(
        "--fashion-mnist-dir",
        type=Path,
        default=Path("data/fashion-mnist"),
    )
    editor_dataset.add_argument("--download-fashion-mnist", action="store_true")
    editor_dataset.add_argument("--train-people", type=int, default=10_000)
    editor_dataset.add_argument("--eval-people", type=int, default=1_000)
    editor_dataset.add_argument("--train-objects", type=int, default=10_000)
    editor_dataset.add_argument("--eval-objects", type=int, default=1_000)
    editor_dataset.add_argument("--train-styles", type=int, default=20_000)
    editor_dataset.add_argument("--eval-styles", type=int, default=1_000)
    editor_dataset.add_argument("--min-visible-keypoints", type=int, default=5)
    editor_dataset.add_argument("--seed", type=int, default=42)
    open_images = subparsers.add_parser(
        "prepare-open-images-cutouts",
        help="Convierte segmentaciones Open Images en recortes PNG RGBA.",
    )
    open_images.add_argument("--images-dir", type=Path, required=True)
    open_images.add_argument("--masks-dir", type=Path, required=True)
    open_images.add_argument("--annotations-csv", type=Path, required=True)
    open_images.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/sources/open-images-cutouts"),
    )
    open_images.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        required=True,
    )
    open_images.add_argument("--image-metadata-csv", type=Path)
    open_images.add_argument("--class-descriptions-csv", type=Path)
    open_images.add_argument(
        "--label",
        action="append",
        default=[],
        help="MID de clase permitido; puede repetirse. Vacío conserva todas.",
    )
    open_images.add_argument("--max-cutouts", type=int, default=10_000)
    open_images.add_argument("--minimum-mask-pixels", type=int, default=256)
    edit_tasks = subparsers.add_parser(
        "prepare-edit-tasks",
        help="Deriva muestras de inpainting, eliminación y reemplazo.",
    )
    edit_tasks.add_argument(
        "--source-dataset",
        type=Path,
        default=Path("data/cyclegan/photographic_editor_v1"),
    )
    edit_tasks.add_argument("--cutout-train-dir", type=Path, required=True)
    edit_tasks.add_argument("--cutout-test-dir", type=Path, required=True)
    edit_tasks.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/edit_tasks"),
    )
    edit_tasks.add_argument("--dataset-name", default="editor_tasks_v2")
    edit_tasks.add_argument("--train-samples-per-task", type=int, default=1000)
    edit_tasks.add_argument("--eval-samples-per-task", type=int, default=100)
    edit_tasks.add_argument("--seed", type=int, default=42)
    train_tasks = subparsers.add_parser(
        "train-edit-tasks",
        help="Entrena el generador enmascarado compartido para las tres tareas.",
    )
    train_tasks.add_argument("--model-path", type=Path, default=settings.model_directory)
    train_tasks.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/edit_tasks/editor_tasks_v2/task-manifest.json"),
    )
    train_tasks.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/edit-tasks"),
    )
    train_tasks.add_argument("--image-size", type=int, default=128)
    train_tasks.add_argument("--epochs", type=int, default=1)
    train_tasks.add_argument("--batch-size", type=int, default=2)
    train_tasks.add_argument("--train-samples", type=int, default=300)
    train_tasks.add_argument("--eval-samples", type=int, default=60)
    train_tasks.add_argument("--learning-rate", type=float, default=1e-3)
    train_tasks.add_argument("--ssim-weight", type=float, default=0.1)
    train_tasks.add_argument("--outside-weight", type=float, default=10.0)
    train_tasks.add_argument("--style-weight", type=float, default=0.0)
    train_tasks.add_argument("--perceptual-weight", type=float, default=0.05)
    train_tasks.add_argument("--edge-weight", type=float, default=0.1)
    train_tasks.add_argument("--replacement-weight", type=float, default=0.25)
    train_tasks.add_argument("--adversarial-weight", type=float, default=0.02)
    train_tasks.add_argument(
        "--discriminator-learning-rate", type=float, default=5e-5
    )
    train_tasks.add_argument("--discriminator-base-channels", type=int, default=16)
    train_tasks.add_argument("--resume-from", type=Path)
    train_tasks.add_argument("--checkpoint-every", type=int, default=1)
    train_tasks.add_argument(
        "--balanced-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    train_tasks.add_argument("--require-cuda", action="store_true")
    train_tasks.add_argument("--mixed-precision", action="store_true")
    train_tasks.add_argument("--num-workers", type=int, default=0)
    train_tasks.add_argument("--seed", type=int, default=42)
    train_tasks.add_argument("--pipeline-version", type=int, default=2)
    evaluate_tasks = subparsers.add_parser(
        "evaluate-edit-tasks",
        help="Evalúa semántica y, opcionalmente, LPIPS/FID/KID y pose.",
    )
    evaluate_tasks.add_argument("--model-path", type=Path, default=settings.model_directory)
    evaluate_tasks.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/edit-tasks/task-editor.safetensors"),
    )
    evaluate_tasks.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/edit_tasks/editor_tasks_v2/task-manifest.json"),
    )
    evaluate_tasks.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/edit-tasks/evaluation"),
    )
    evaluate_tasks.add_argument("--image-size", type=int, default=256)
    evaluate_tasks.add_argument("--batch-size", type=int, default=4)
    evaluate_tasks.add_argument("--samples", type=int, default=1000)
    evaluate_tasks.add_argument("--standard-metrics", action="store_true")
    evaluate_tasks.add_argument("--pose-metrics", action="store_true")
    evaluate_tasks.add_argument("--kid-subset-size", type=int, default=50)
    evaluate_tasks.add_argument("--pose-score-threshold", type=float, default=0.7)
    regression_suite = subparsers.add_parser(
        "prepare-regression-suite",
        help="Congela casos visuales balanceados y hashes de sus insumos.",
    )
    regression_suite.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/edit_tasks/editor_tasks_v2/task-manifest.json"),
    )
    regression_suite.add_argument(
        "--output-dir", type=Path, default=Path("data/regression")
    )
    regression_suite.add_argument("--suite-name", default="editor-regression-v1")
    regression_suite.add_argument("--samples-per-task", type=int, default=20)
    regression_suite.add_argument("--seed", type=int, default=42)
    regression_evaluation = subparsers.add_parser(
        "evaluate-regression-suite",
        help="Genera predicciones, compara baseline y prepara revisión humana ciega.",
    )
    regression_evaluation.add_argument(
        "--model-path", type=Path, default=settings.model_directory
    )
    regression_evaluation.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/edit-tasks/task-editor.safetensors"),
    )
    regression_evaluation.add_argument(
        "--suite-manifest",
        type=Path,
        default=Path("data/regression/editor-regression-v1/regression-manifest.json"),
    )
    regression_evaluation.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/regression/current")
    )
    regression_evaluation.add_argument("--baseline-dir", type=Path)
    regression_evaluation.add_argument("--initialize-baseline", action="store_true")
    regression_evaluation.add_argument("--maximum-baseline-mae", type=float)
    regression_evaluation.add_argument("--image-size", type=int, default=256)
    regression_evaluation.add_argument("--batch-size", type=int, default=4)
    regression_evaluation.add_argument("--review-seed", type=int, default=42)
    regression_evaluation.add_argument("--bootstrap-resamples", type=int, default=1000)
    human_summary = subparsers.add_parser(
        "summarize-human-evaluation",
        help="Valida planillas ciegas y resume calidad, acuerdo y fallos.",
    )
    human_summary.add_argument(
        "--scores",
        action="append",
        type=Path,
        required=True,
        help="CSV completo de un evaluador; repetir para combinar evaluadores.",
    )
    human_summary.add_argument(
        "--review-mapping",
        type=Path,
        default=Path("artifacts/regression/current/review-mapping.json"),
    )
    human_summary.add_argument(
        "--regression-results",
        type=Path,
        default=Path("artifacts/regression/current/regression-results.json"),
    )
    human_summary.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/regression/current/human-summary"),
    )
    human_summary.add_argument("--bootstrap-resamples", type=int, default=2000)
    human_summary.add_argument("--seed", type=int, default=42)
    style_dataset = subparsers.add_parser(
        "prepare-style-dataset",
        help="Prepara y audita un preset artístico específico.",
    )
    style_dataset.add_argument("--data-dir", type=Path, default=Path("data"))
    style_dataset.add_argument(
        "--preset",
        choices=("impressionist-monet",),
        default="impressionist-monet",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    settings = Settings.from_environment()
    arguments = build_parser(settings).parse_args(argv)

    if arguments.command == "download-model":
        download_use_case = DownloadModel(HuggingFaceModelRepository())
        try:
            artifact = download_use_case.execute(
                DownloadModelCommand(
                    spec=ModelSpec(
                        model_id=arguments.model_id,
                        revision=arguments.revision,
                    ),
                    destination=arguments.destination,
                )
            )
        except (ModelDownloadError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "status": "downloaded",
                    "model_id": artifact.model_id,
                    "commit_sha": artifact.commit_sha,
                    "path": str(artifact.path),
                    "files": list(artifact.files),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if arguments.command == "check-model":
        check_use_case = CheckModel(TorchSegformerRuntime())
        try:
            result = check_use_case.execute(
                CheckModelCommand(
                    model_path=arguments.model_path,
                    image_size=arguments.image_size,
                )
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "status": "ok",
                    "device": result.device,
                    "parameters": result.parameters,
                    "input_shape": result.input_shape,
                    "logits_shape": result.logits_shape,
                    "mask_shape": result.mask_shape,
                    "load_seconds": round(result.load_seconds, 3),
                    "inference_seconds": round(result.inference_seconds, 3),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "check-image-to-image":
        image_to_image_use_case = CheckImageToImage(TorchImageToImageRuntime())
        try:
            image_to_image_result = image_to_image_use_case.execute(
                CheckImageToImageCommand(
                    model_path=arguments.model_path,
                    image_size=arguments.image_size,
                )
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "status": "ok",
                    "architecture": "SegFormer MiT + multi-scale RGB decoder",
                    "device": image_to_image_result.device,
                    "total_parameters": image_to_image_result.total_parameters,
                    "trainable_parameters": image_to_image_result.trainable_parameters,
                    "encoder_frozen": image_to_image_result.encoder_frozen,
                    "input_shape": image_to_image_result.input_shape,
                    "output_shape": image_to_image_result.output_shape,
                    "inference_seconds": round(
                        image_to_image_result.inference_seconds,
                        3,
                    ),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "train-fashion-mnist":
        from mythos_light.infrastructure.fashion_mnist_training import (
            FashionMnistTrainingEngine,
        )

        training_use_case = TrainFashionMnist(FashionMnistTrainingEngine())
        try:
            training_result = training_use_case.execute(
                FashionTrainingConfig(
                    model_path=arguments.model_path,
                    data_directory=arguments.data_dir,
                    output_directory=arguments.output_dir,
                    image_size=arguments.image_size,
                    epochs=arguments.epochs,
                    batch_size=arguments.batch_size,
                    train_samples=arguments.train_samples,
                    eval_samples=arguments.eval_samples,
                    learning_rate=arguments.learning_rate,
                    ssim_weight=arguments.ssim_weight,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "status": "trained",
                    "device": training_result.device,
                    "best_epoch": training_result.best_epoch,
                    "checkpoint": str(training_result.checkpoint_path),
                    "samples": str(training_result.samples_path),
                    "final_metrics": asdict(training_result.history[-1]),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "train-cyclegan":
        from mythos_light.infrastructure.cycle_gan_training import (
            SemanticCycleGanTrainingEngine,
        )

        cycle_use_case = TrainSemanticCycleGan(SemanticCycleGanTrainingEngine())
        try:
            cycle_result = cycle_use_case.execute(
                CycleGanTrainingConfig(
                    model_path=arguments.model_path,
                    data_directory=arguments.data_dir,
                    output_directory=arguments.output_dir,
                    dataset_name=arguments.dataset_name,
                    generator_architecture=arguments.generator_architecture,
                    image_size=arguments.image_size,
                    epochs=arguments.epochs,
                    batch_size=arguments.batch_size,
                    train_samples=arguments.train_samples,
                    eval_samples=arguments.eval_samples,
                    learning_rate=arguments.learning_rate,
                    discriminator_learning_rate=arguments.discriminator_learning_rate,
                    lambda_cycle=arguments.lambda_cycle,
                    lambda_identity=arguments.lambda_identity,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(
            json.dumps(
                {
                    "status": "trained",
                    "device": cycle_result.device,
                    "checkpoint": str(cycle_result.checkpoint_path),
                    "samples": str(cycle_result.samples_path),
                    "cost_chart": str(cycle_result.cost_chart_path),
                    "metrics": str(cycle_result.metrics_path),
                    "final_metrics": asdict(cycle_result.history[-1]),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-cyclegan-dataset":
        from mythos_light.infrastructure.cycle_gan_dataset import (
            CycleGanDatasetDownloader,
        )

        prepare_use_case = PrepareCycleGanDataset(CycleGanDatasetDownloader())
        try:
            dataset = prepare_use_case.execute(
                PrepareCycleGanDatasetCommand(
                    data_directory=arguments.data_dir,
                    dataset_name=arguments.dataset_name,
                )
            )
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ready",
                    "dataset": dataset.name,
                    "path": str(dataset.path),
                    "manifest": str(dataset.manifest_path),
                    "domains": {"A": dataset.domain_a, "B": dataset.domain_b},
                    "splits": [asdict(split) for split in dataset.splits],
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-editor-dataset":
        from mythos_light.infrastructure.editor_dataset import (
            CompositeEditorDatasetRepository,
        )

        prepare_editor = PrepareEditorDataset(CompositeEditorDatasetRepository())
        try:
            if arguments.style_preset == "custom":
                if arguments.style_train_dir is None or arguments.style_test_dir is None:
                    raise ValueError(
                        "El preset custom requiere --style-train-dir y --style-test-dir."
                    )
                style_train_directory = arguments.style_train_dir
                style_test_directory = arguments.style_test_dir
            else:
                from mythos_light.infrastructure.style_dataset import (
                    LocalStyleDatasetRepository,
                )

                style = PrepareStyleDataset(LocalStyleDatasetRepository()).execute(
                    arguments.data_dir,
                    arguments.style_preset,
                )
                style_train_directory = style.train_directory
                style_test_directory = style.test_directory
            editor = prepare_editor.execute(
                EditorDatasetConfig(
                    data_directory=arguments.data_dir,
                    dataset_name=arguments.dataset_name,
                    coco_train_images=arguments.coco_train_images,
                    coco_train_keypoints=arguments.coco_train_keypoints,
                    coco_val_images=arguments.coco_val_images,
                    coco_val_keypoints=arguments.coco_val_keypoints,
                    style_train_directory=style_train_directory,
                    style_test_directory=style_test_directory,
                    object_source=arguments.object_source,
                    object_train_directory=arguments.object_train_dir,
                    object_test_directory=arguments.object_test_dir,
                    fashion_mnist_directory=arguments.fashion_mnist_dir,
                    download_fashion_mnist=arguments.download_fashion_mnist,
                    train_people=arguments.train_people,
                    eval_people=arguments.eval_people,
                    train_objects=arguments.train_objects,
                    eval_objects=arguments.eval_objects,
                    train_styles=arguments.train_styles,
                    eval_styles=arguments.eval_styles,
                    min_visible_keypoints=arguments.min_visible_keypoints,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ready",
                    "dataset": editor.dataset.name,
                    "path": str(editor.dataset.path),
                    "dataset_manifest": str(editor.dataset.manifest_path),
                    "source_manifest": str(editor.source_manifest_path),
                    "domains": {
                        "A": editor.dataset.domain_a,
                        "B": editor.dataset.domain_b,
                    },
                    "sources": [asdict(source) for source in editor.sources],
                    "splits": [asdict(split) for split in editor.dataset.splits],
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-edit-tasks":
        from mythos_light.infrastructure.edit_task_dataset import (
            EditTaskManifestRepository,
        )

        prepare_tasks = PrepareEditTaskDataset(EditTaskManifestRepository())
        try:
            task_dataset = prepare_tasks.execute(
                EditTaskDatasetConfig(
                    source_dataset_path=arguments.source_dataset,
                    cutout_train_directory=arguments.cutout_train_dir,
                    cutout_test_directory=arguments.cutout_test_dir,
                    output_directory=arguments.output_dir,
                    dataset_name=arguments.dataset_name,
                    train_samples_per_task=arguments.train_samples_per_task,
                    eval_samples_per_task=arguments.eval_samples_per_task,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ready",
                    "dataset": task_dataset.name,
                    "path": str(task_dataset.path),
                    "manifest": str(task_dataset.manifest_path),
                    "splits": [asdict(split) for split in task_dataset.splits],
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-open-images-cutouts":
        from mythos_light.infrastructure.open_images_cutouts import (
            OpenImagesSegmentationCutoutRepository,
        )

        prepare_cutouts = PrepareOpenImagesCutouts(
            OpenImagesSegmentationCutoutRepository()
        )
        try:
            cutouts = prepare_cutouts.execute(
                OpenImagesCutoutConfig(
                    images_directory=arguments.images_dir,
                    masks_directory=arguments.masks_dir,
                    annotations_csv=arguments.annotations_csv,
                    output_directory=arguments.output_dir,
                    split=arguments.split,
                    image_metadata_csv=arguments.image_metadata_csv,
                    class_descriptions_csv=arguments.class_descriptions_csv,
                    labels=tuple(arguments.label),
                    max_cutouts=arguments.max_cutouts,
                    minimum_mask_pixels=arguments.minimum_mask_pixels,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ready",
                    "split": cutouts.split,
                    "path": str(cutouts.path),
                    "manifest": str(cutouts.manifest_path),
                    "cutouts": cutouts.cutouts,
                    "missing_images": cutouts.missing_images,
                    "missing_masks": cutouts.missing_masks,
                    "rejected_masks": cutouts.rejected_masks,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "train-edit-tasks":
        from mythos_light.infrastructure.edit_task_training import (
            SegformerEditTaskTrainingEngine,
        )

        train_edit_tasks = TrainEditTasks(SegformerEditTaskTrainingEngine())
        try:
            edit_result = train_edit_tasks.execute(
                EditTaskTrainingConfig(
                    model_path=arguments.model_path,
                    manifest_path=arguments.manifest,
                    output_directory=arguments.output_dir,
                    image_size=arguments.image_size,
                    epochs=arguments.epochs,
                    batch_size=arguments.batch_size,
                    train_samples=arguments.train_samples,
                    eval_samples=arguments.eval_samples,
                    learning_rate=arguments.learning_rate,
                    ssim_weight=arguments.ssim_weight,
                    outside_weight=arguments.outside_weight,
                    style_weight=arguments.style_weight,
                    perceptual_weight=arguments.perceptual_weight,
                    edge_weight=arguments.edge_weight,
                    replacement_weight=arguments.replacement_weight,
                    adversarial_weight=arguments.adversarial_weight,
                    discriminator_learning_rate=arguments.discriminator_learning_rate,
                    discriminator_base_channels=arguments.discriminator_base_channels,
                    resume_from=arguments.resume_from,
                    checkpoint_every=arguments.checkpoint_every,
                    balanced_sampling=arguments.balanced_sampling,
                    require_cuda=arguments.require_cuda,
                    mixed_precision=arguments.mixed_precision,
                    num_workers=arguments.num_workers,
                    seed=arguments.seed,
                    pipeline_version=arguments.pipeline_version,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "trained",
                    "device": edit_result.device,
                    "checkpoint": str(edit_result.checkpoint_path),
                    "samples": str(edit_result.samples_path),
                    "metrics": str(edit_result.metrics_path),
                    "cost_chart": (
                        str(edit_result.cost_chart_path)
                        if edit_result.cost_chart_path is not None
                        else None
                    ),
                    "discriminator_checkpoint": (
                        str(edit_result.discriminator_checkpoint_path)
                        if edit_result.discriminator_checkpoint_path is not None
                        else None
                    ),
                    "training_state": (
                        str(edit_result.training_state_path)
                        if edit_result.training_state_path is not None
                        else None
                    ),
                    "final_metrics": asdict(edit_result.history[-1]),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "evaluate-edit-tasks":
        from mythos_light.infrastructure.edit_task_evaluation import (
            AdvancedEditTaskEvaluationEngine,
        )

        evaluator = EvaluateEditTasks(AdvancedEditTaskEvaluationEngine())
        try:
            evaluation = evaluator.execute(
                EditTaskEvaluationConfig(
                    model_path=arguments.model_path,
                    checkpoint_path=arguments.checkpoint,
                    manifest_path=arguments.manifest,
                    output_directory=arguments.output_dir,
                    image_size=arguments.image_size,
                    batch_size=arguments.batch_size,
                    samples=arguments.samples,
                    standard_metrics=arguments.standard_metrics,
                    pose_metrics=arguments.pose_metrics,
                    kid_subset_size=arguments.kid_subset_size,
                    pose_score_threshold=arguments.pose_score_threshold,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "evaluated",
                    "device": evaluation.device,
                    "metrics": str(evaluation.metrics_path),
                    "results": asdict(evaluation.metrics),
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-regression-suite":
        from mythos_light.infrastructure.visual_regression_suite import (
            HashedVisualRegressionSuiteRepository,
        )

        prepare_regression = PrepareVisualRegressionSuite(
            HashedVisualRegressionSuiteRepository()
        )
        try:
            suite = prepare_regression.execute(
                VisualRegressionSuiteConfig(
                    manifest_path=arguments.manifest,
                    output_directory=arguments.output_dir,
                    suite_name=arguments.suite_name,
                    samples_per_task=arguments.samples_per_task,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "frozen",
                    "suite": suite.name,
                    "manifest": str(suite.manifest_path),
                    "fingerprint": suite.fingerprint,
                    "samples": suite.samples,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "evaluate-regression-suite":
        from mythos_light.infrastructure.visual_regression_evaluation import (
            SegformerVisualRegressionEvaluationEngine,
        )

        evaluate_regression = EvaluateVisualRegression(
            SegformerVisualRegressionEvaluationEngine()
        )
        try:
            regression = evaluate_regression.execute(
                VisualRegressionEvaluationConfig(
                    model_path=arguments.model_path,
                    checkpoint_path=arguments.checkpoint,
                    suite_manifest_path=arguments.suite_manifest,
                    output_directory=arguments.output_dir,
                    image_size=arguments.image_size,
                    batch_size=arguments.batch_size,
                    baseline_directory=arguments.baseline_dir,
                    initialize_baseline=arguments.initialize_baseline,
                    maximum_baseline_mae=arguments.maximum_baseline_mae,
                    review_seed=arguments.review_seed,
                    bootstrap_resamples=arguments.bootstrap_resamples,
                )
            )
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "evaluated",
                    "device": regression.device,
                    "samples": regression.samples,
                    "suite_fingerprint": regression.suite_fingerprint,
                    "results": str(regression.results_path),
                    "comparisons": str(regression.comparisons_directory),
                    "human_review": str(regression.review_directory),
                    "review_mapping": str(regression.review_mapping_path),
                    "baseline_mean_mae": regression.baseline_mean_mae,
                    "baseline_max_mae": regression.baseline_max_mae,
                    "passed": regression.passed,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "summarize-human-evaluation":
        from mythos_light.infrastructure.human_evaluation_summary import (
            CsvHumanEvaluationSummaryEngine,
        )

        summarize_human = SummarizeHumanEvaluation(
            CsvHumanEvaluationSummaryEngine()
        )
        try:
            human = summarize_human.execute(
                HumanEvaluationSummaryConfig(
                    scores_paths=tuple(arguments.scores),
                    review_mapping_path=arguments.review_mapping,
                    regression_results_path=arguments.regression_results,
                    output_directory=arguments.output_dir,
                    bootstrap_resamples=arguments.bootstrap_resamples,
                    seed=arguments.seed,
                )
            )
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "summarized",
                    "summary": str(human.summary_path),
                    "items": human.items,
                    "reviewers": human.reviewers,
                    "ratings": human.ratings,
                    "overall_score": human.overall_score,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "prepare-style-dataset":
        from mythos_light.infrastructure.style_dataset import (
            LocalStyleDatasetRepository,
        )

        prepare_style = PrepareStyleDataset(LocalStyleDatasetRepository())
        try:
            style = prepare_style.execute(arguments.data_dir, arguments.preset)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ready",
                    "preset": style.name,
                    "movement": style.movement,
                    "source_dataset": style.source_dataset,
                    "train_directory": str(style.train_directory),
                    "test_directory": str(style.test_directory),
                    "train_images": style.train_images,
                    "test_images": style.test_images,
                    "manifest": str(style.manifest_path),
                },
                indent=2,
            )
        )
        return 0

    return 2
