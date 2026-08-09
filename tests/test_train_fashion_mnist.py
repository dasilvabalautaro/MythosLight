from pathlib import Path

import pytest

from mythos_light.application.train_fashion_mnist import TrainFashionMnist
from mythos_light.domain.models import (
    EpochMetrics,
    FashionTrainingConfig,
    TrainingResult,
)
from mythos_light.domain.runtime import ImageToImageTrainingEngine


class FakeTrainingEngine(ImageToImageTrainingEngine):
    def __init__(self) -> None:
        self.config: FashionTrainingConfig | None = None

    def train(self, config: FashionTrainingConfig) -> TrainingResult:
        self.config = config
        metrics = EpochMetrics(1, 0.2, 0.1, 0.05, 20.0, 0.8, 1.0)
        return TrainingResult("cpu", 1, Path("model"), Path("samples"), (metrics,))


def make_config(tmp_path: Path, **changes: int) -> FashionTrainingConfig:
    values = {
        "model_path": tmp_path,
        "data_directory": tmp_path / "data",
        "output_directory": tmp_path / "output",
        **changes,
    }
    return FashionTrainingConfig(**values)


def test_training_use_case_normalizes_paths_and_delegates(tmp_path: Path) -> None:
    engine = FakeTrainingEngine()

    result = TrainFashionMnist(engine).execute(make_config(tmp_path))

    assert result.best_epoch == 1
    assert engine.config is not None
    assert engine.config.model_path == tmp_path.resolve()


def test_training_use_case_rejects_invalid_image_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="divisible entre 32"):
        TrainFashionMnist(FakeTrainingEngine()).execute(
            make_config(tmp_path, image_size=48)
        )
