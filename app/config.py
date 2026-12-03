"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    smallest_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4.1-mini"
    allowed_origins: Tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    stun_servers: Tuple[str, ...] = ("stun:stun.l.google.com:19302",)
    log_level: str = "INFO"

    @classmethod
    def from_environment(cls) -> "Settings":
        # Local .env values fill gaps, but never override deployment environment.
        load_dotenv(override=False)
        origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        stun_servers = os.getenv("WEBRTC_STUN_URLS", "stun:stun.l.google.com:19302")
        return cls(
            smallest_api_key=os.getenv("SMALLEST_API_KEY"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            allowed_origins=tuple(value.strip() for value in origins.split(",") if value.strip()),
            stun_servers=tuple(value.strip() for value in stun_servers.split(",") if value.strip()),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )

    def validate(self) -> None:
        missing = []
        if not self.smallest_api_key:
            missing.append("SMALLEST_API_KEY")
        if not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        if missing:
            raise RuntimeError("Missing required environment variables: " + ", ".join(missing))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_environment()