from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip())
    groq_fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.getenv(
                "GROQ_FALLBACK_MODELS",
                "llama-3.3-70b-versatile,openai/gpt-oss-20b",
            ).split(",")
            if m.strip()
        ]
    )
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    )
    openalex_mailto: str = field(default_factory=lambda: os.getenv("OPENALEX_MAILTO", "").strip())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    request_timeout: float = field(default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT", "12")))
    max_sources: int = field(default_factory=lambda: int(os.getenv("MAX_SOURCES", "14")))
    demo_mode: bool = field(default_factory=lambda: _env_bool("LARPMAX_DEMO"))

    @property
    def models(self) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for model in [self.groq_model, *self.groq_fallback_models]:
            if model and model not in seen:
                seen.add(model)
                ordered.append(model)
        return ordered


settings = Settings()
