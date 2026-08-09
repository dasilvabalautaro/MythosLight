import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from mythos_light.domain.models import ModelSpec
from mythos_light.infrastructure.huggingface_repository import (
    HuggingFaceModelRepository,
    ModelDownloadError,
)


class FakeHubGateway:
    def __init__(self, omit: str | None = None) -> None:
        self.omit = omit
        self.revision_used: str | None = None

    def resolve_revision(self, model_id: str, revision: str) -> str:
        assert model_id == "nvidia/segformer-test"
        assert revision == "main"
        return "resolved-commit"

    def download_snapshot(
        self,
        model_id: str,
        revision: str,
        destination: Path,
        allow_patterns: Sequence[str],
    ) -> Path:
        self.revision_used = revision
        for name in allow_patterns:
            if name != self.omit:
                (destination / name).write_text(name, encoding="utf-8")
        return destination


def test_repository_pins_revision_validates_files_and_writes_manifest(tmp_path: Path) -> None:
    gateway = FakeHubGateway()
    repository = HuggingFaceModelRepository(gateway)

    artifact = repository.download(ModelSpec("nvidia/segformer-test"), tmp_path)

    assert gateway.revision_used == "resolved-commit"
    assert artifact.commit_sha == "resolved-commit"
    manifest = json.loads((tmp_path / "model-manifest.json").read_text(encoding="utf-8"))
    assert manifest["commit_sha"] == "resolved-commit"
    assert "model.safetensors" in manifest["files"]


def test_repository_rejects_an_incomplete_snapshot(tmp_path: Path) -> None:
    repository = HuggingFaceModelRepository(FakeHubGateway(omit="model.safetensors"))

    with pytest.raises(ModelDownloadError, match="model.safetensors"):
        repository.download(ModelSpec("nvidia/segformer-test"), tmp_path)
