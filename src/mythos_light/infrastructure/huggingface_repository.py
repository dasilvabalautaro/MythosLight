from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from mythos_light.domain.models import ModelArtifact, ModelSpec
from mythos_light.domain.repositories import ModelRepository


class ModelDownloadError(RuntimeError):
    """No fue posible obtener o verificar el artefacto remoto."""


class HubGateway(Protocol):
    def resolve_revision(self, model_id: str, revision: str) -> str: ...

    def download_snapshot(
        self,
        model_id: str,
        revision: str,
        destination: Path,
        allow_patterns: Sequence[str],
    ) -> Path: ...


class HuggingFaceHubGateway:
    """Adaptador mínimo alrededor del SDK; mantiene el SDK fuera del dominio."""

    def resolve_revision(self, model_id: str, revision: str) -> str:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id=model_id, revision=revision)
        if not info.sha:
            raise ModelDownloadError(f"Hugging Face no devolvió un commit para {model_id}.")
        return info.sha

    def download_snapshot(
        self,
        model_id: str,
        revision: str,
        destination: Path,
        allow_patterns: Sequence[str],
    ) -> Path:
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(
            repo_id=model_id,
            repo_type="model",
            revision=revision,
            local_dir=destination,
            allow_patterns=list(allow_patterns),
        )
        return Path(downloaded)


class HuggingFaceModelRepository(ModelRepository):
    """Repository que descarga una instantánea fijada a un commit del Hub."""

    def __init__(self, gateway: HubGateway | None = None) -> None:
        self._gateway = gateway or HuggingFaceHubGateway()

    def download(self, spec: ModelSpec, destination: Path) -> ModelArtifact:
        destination.mkdir(parents=True, exist_ok=True)
        try:
            commit_sha = self._gateway.resolve_revision(spec.model_id, spec.revision)
            local_path = self._gateway.download_snapshot(
                model_id=spec.model_id,
                revision=commit_sha,
                destination=destination,
                allow_patterns=spec.download_patterns,
            )
        except ModelDownloadError:
            raise
        except Exception as exc:
            raise ModelDownloadError(
                f"No se pudo descargar {spec.model_id}@{spec.revision}: {exc}"
            ) from exc

        missing = tuple(name for name in spec.required_files if not (local_path / name).is_file())
        if missing:
            raise ModelDownloadError(
                "La descarga está incompleta; faltan: " + ", ".join(missing)
            )

        files = tuple(
            sorted(
                str(path.relative_to(local_path))
                for path in local_path.rglob("*")
                if path.is_file()
                and path.name != "model-manifest.json"
                and path.relative_to(local_path).parts[0] != ".cache"
            )
        )
        self._write_manifest(local_path, spec, commit_sha, files)
        return ModelArtifact(
            model_id=spec.model_id,
            requested_revision=spec.revision,
            commit_sha=commit_sha,
            path=local_path.resolve(),
            files=files,
        )

    @staticmethod
    def _write_manifest(
        local_path: Path,
        spec: ModelSpec,
        commit_sha: str,
        files: tuple[str, ...],
    ) -> None:
        manifest = {
            "model_id": spec.model_id,
            "requested_revision": spec.revision,
            "commit_sha": commit_sha,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "files": list(files),
        }
        temporary = local_path / "model-manifest.json.tmp"
        target = local_path / "model-manifest.json"
        temporary.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
