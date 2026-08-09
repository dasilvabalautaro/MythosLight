from pathlib import Path

import pytest

from mythos_light.application.download_model import DownloadModel, DownloadModelCommand
from mythos_light.domain.models import ModelArtifact, ModelSpec
from mythos_light.domain.repositories import ModelRepository


class RecordingRepository(ModelRepository):
    def __init__(self) -> None:
        self.received: tuple[ModelSpec, Path] | None = None

    def download(self, spec: ModelSpec, destination: Path) -> ModelArtifact:
        self.received = (spec, destination)
        return ModelArtifact(spec.model_id, spec.revision, "abc123", destination, ())


def test_download_model_delegates_to_repository_with_absolute_path(tmp_path: Path) -> None:
    repository = RecordingRepository()
    use_case = DownloadModel(repository)
    spec = ModelSpec("nvidia/segformer-test")

    artifact = use_case.execute(DownloadModelCommand(spec, tmp_path / "model"))

    assert repository.received == (spec, (tmp_path / "model").resolve())
    assert artifact.commit_sha == "abc123"


def test_model_spec_rejects_an_invalid_identifier() -> None:
    with pytest.raises(ValueError, match="organizacion/modelo"):
        ModelSpec("segformer")

