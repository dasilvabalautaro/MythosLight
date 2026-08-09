from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
DEFAULT_MODEL_REVISION = "main"
DEFAULT_MODEL_DIRECTORY = Path("models/segformer-b0-ade-512")


@dataclass(frozen=True, slots=True)
class Settings:
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    model_directory: Path = DEFAULT_MODEL_DIRECTORY

    @classmethod
    def from_environment(cls) -> Settings:
        return cls(
            model_id=os.getenv("MYTHOS_MODEL_ID", DEFAULT_MODEL_ID),
            model_revision=os.getenv("MYTHOS_MODEL_REVISION", DEFAULT_MODEL_REVISION),
            model_directory=Path(
                os.getenv("MYTHOS_MODEL_DIR", str(DEFAULT_MODEL_DIRECTORY))
            ),
        )
