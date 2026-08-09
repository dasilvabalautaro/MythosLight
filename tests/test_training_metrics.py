import pytest

torch = pytest.importorskip("torch")

from mythos_light.infrastructure.fashion_mnist_training import (  # noqa: E402
    ReconstructionObjective,
)


def test_reconstruction_objective_is_zero_for_identical_images() -> None:
    image = torch.rand(2, 3, 32, 32)
    mask = torch.ones(2, 1, 32, 32)

    loss, mae, ssim = ReconstructionObjective(0.2)(image, image, mask)

    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert float(mae) == pytest.approx(0.0, abs=1e-6)
    assert float(ssim) == pytest.approx(1.0, abs=1e-6)
