from pathlib import Path

import pytest

from mythos_light.application.check_model import CheckModel, CheckModelCommand
from mythos_light.domain.models import RuntimeCheckResult
from mythos_light.domain.runtime import ModelRuntime


class FakeRuntime(ModelRuntime):
    def __init__(self) -> None:
        self.received: tuple[Path, int] | None = None

    def check(self, model_path: Path, image_size: int) -> RuntimeCheckResult:
        self.received = (model_path, image_size)
        return RuntimeCheckResult(
            device="cpu",
            parameters=1,
            input_shape=(1, 3, image_size, image_size),
            logits_shape=(1, 150, image_size // 4, image_size // 4),
            mask_shape=(image_size, image_size),
            load_seconds=0.1,
            inference_seconds=0.2,
        )


def test_check_model_executes_runtime(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    use_case = CheckModel(runtime)

    result = use_case.execute(CheckModelCommand(tmp_path, 512))

    assert runtime.received == (tmp_path.resolve(), 512)
    assert result.device == "cpu"


def test_check_model_rejects_size_not_divisible_by_32(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="divisible entre 32"):
        CheckModel(FakeRuntime()).execute(CheckModelCommand(tmp_path, 500))

