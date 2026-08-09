from pathlib import Path

from mythos_light.application.prepare_cycle_gan_dataset import (
    PrepareCycleGanDataset,
    PrepareCycleGanDatasetCommand,
)
from mythos_light.domain.models import CycleGanDatasetArtifact
from mythos_light.domain.repositories import CycleGanDatasetRepository


class FakeDatasetRepository(CycleGanDatasetRepository):
    def __init__(self) -> None:
        self.received: tuple[Path, str] | None = None

    def prepare(self, data_directory: Path, dataset_name: str) -> CycleGanDatasetArtifact:
        self.received = (data_directory, dataset_name)
        return CycleGanDatasetArtifact(
            dataset_name,
            data_directory / dataset_name,
            data_directory / dataset_name / "manifest.json",
            "local",
            "A",
            "B",
            (),
        )


def test_prepare_dataset_normalizes_path_and_delegates(tmp_path: Path) -> None:
    repository = FakeDatasetRepository()

    artifact = PrepareCycleGanDataset(repository).execute(
        PrepareCycleGanDatasetCommand(tmp_path, "style")
    )

    assert repository.received == (tmp_path.resolve(), "style")
    assert artifact.name == "style"
