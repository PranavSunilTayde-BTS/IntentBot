"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: Optional[str] = None
    smallest_api_key: Optional[str] = None
    smallest_tts_model: str = "lightning-v3.1"
    smallest_tts_voice: str = "meher"
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_key: Optional[str] = None
    azure_openai_deployment: Optional[str] = None
    azure_openai_api_version: str = "2024-09-01-preview"
    allowed_origins: Tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not self.azure_openai_api_key and self.openai_api_key:
            object.__setattr__(self, "azure_openai_api_key", self.openai_api_key)

    @classmethod
    def from_environment(cls) -> "Settings":
        # Local .env values fill gaps, but never override deployment environment.
        load_dotenv(override=False)
        origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")

        def optional_env(name: str) -> Optional[str]:
            value = os.getenv(name, "").strip()
            return value or None

        azure_api_key = optional_env("AZURE_OPENAI_API_KEY") or optional_env("OPENAI_API_KEY")

        return cls(
            openai_api_key=optional_env("OPENAI_API_KEY"),
            smallest_api_key=optional_env("SMALLEST_API_KEY"),
            smallest_tts_model=os.getenv("SMALLEST_TTS_MODEL", "lightning-v3.1"),
            smallest_tts_voice=os.getenv("SMALLEST_TTS_VOICE", "meher"),
            azure_openai_endpoint=optional_env("AZURE_OPENAI_ENDPOINT"),
            azure_openai_api_key=azure_api_key,
            azure_openai_deployment=optional_env("AZURE_OPENAI_DEPLOYMENT"),
            azure_openai_api_version=os.getenv(
                "AZURE_OPENAI_API_VERSION", "2024-09-01-preview"
            ),
            allowed_origins=tuple(value.strip() for value in origins.split(",") if value.strip()),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )

    def validate(self) -> None:
        missing = []
        if not self.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY or OPENAI_API_KEY")
        if not self.azure_openai_deployment:
            missing.append("AZURE_OPENAI_DEPLOYMENT")
        if not self.smallest_api_key:
            missing.append("SMALLEST_API_KEY")
        if missing:
            raise RuntimeError("Missing required environment variables: " + ", ".join(missing))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_environment()