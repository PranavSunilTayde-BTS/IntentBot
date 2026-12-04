"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from dotenv import load_dotenv

UNSUPPORTED_AZURE_SPEECH_REGIONS = {"southindia", "spaincentral"}


@dataclass(frozen=True)
class Settings:
    openai_api_key: Optional[str] = None
    azure_speech_key: Optional[str] = None
    azure_speech_region: Optional[str] = None
    azure_speech_voice: str = "hi-IN-SwaraNeural"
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
            azure_speech_key=optional_env("AZURE_SPEECH_KEY"),
            azure_speech_region=optional_env("AZURE_SPEECH_REGION"),
            azure_speech_voice=os.getenv("AZURE_SPEECH_VOICE", "hi-IN-SwaraNeural"),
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
        if not self.azure_speech_key:
            missing.append("AZURE_SPEECH_KEY")
        if not self.azure_speech_region:
            missing.append("AZURE_SPEECH_REGION")
        if missing:
            raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
        if self.azure_speech_region and self.azure_speech_region.casefold() in UNSUPPORTED_AZURE_SPEECH_REGIONS:
            raise RuntimeError(
                f"Azure Speech does not support standalone Speech processing in region "
                f"'{self.azure_speech_region}'. Create a standalone Azure Speech resource "
                "in a supported region, then set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION "
                "to that resource's matching credentials."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_environment()