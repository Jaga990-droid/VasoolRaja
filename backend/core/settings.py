"""Environment-backed settings. Secrets are never serialised to API responses."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    gemini_model: str | None
    max_upload_bytes: int
    local_upload_root: Path

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_model)


def _read_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    configured_upload_root = Path(
        os.getenv("LOCAL_UPLOAD_ROOT", str(PROJECT_ROOT / "backend" / "var" / "uploads"))
    )
    upload_root = (
        configured_upload_root
        if configured_upload_root.is_absolute()
        else PROJECT_ROOT / configured_upload_root
    )
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL") or None,
        max_upload_bytes=_read_positive_int("MAX_UPLOAD_BYTES", 10_000_000),
        local_upload_root=upload_root.resolve(),
    )
