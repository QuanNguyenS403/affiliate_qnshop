"""Centralized configuration loader for environment variables and YAML configs."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.getenv(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    return value


def load_yaml_config(filename: str) -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / filename
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _expand_env_vars(raw)


class Settings(BaseModel):
    # Shopee Affiliate Open API
    shopee_endpoint: str = Field(
        default_factory=lambda: os.getenv(
            "SHOPEE_ENDPOINT", "https://open-api.affiliate.shopee.vn/graphql"
        )
    )
    shopee_app_id: str = Field(default_factory=lambda: os.getenv("SHOPEE_APP_ID", "demo_app_id"))
    shopee_secret_key: str = Field(
        default_factory=lambda: os.getenv("SHOPEE_SECRET_KEY", "demo_secret_key")
    )
    shopee_affiliate_id: str = Field(
        default_factory=lambda: os.getenv("SHOPEE_AFFILIATE_ID", "")
    )
    shopee_country: str = Field(default_factory=lambda: os.getenv("SHOPEE_COUNTRY", "vn"))
    product_source_mode: str = Field(
        default_factory=lambda: os.getenv("PRODUCT_SOURCE_MODE", "auto").lower()
    )
    shopee_report_csv_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("SHOPEE_REPORT_CSV_DIR", "data/shopee_reports")
    )
    product_inbox_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("PRODUCT_INBOX_DIR", "data/product_inbox")
    )
    shortener_provider: str = Field(
        default_factory=lambda: os.getenv("SHORTENER_PROVIDER", "none").lower()
    )
    bitly_access_token: str = Field(
        default_factory=lambda: os.getenv("BITLY_ACCESS_TOKEN", "")
    )

    # Meta Graph API (Facebook Page, Instagram Business & Threads)
    meta_graph_version: str = Field(
        default_factory=lambda: os.getenv("META_GRAPH_VERSION", "v25.0")
    )
    meta_page_id: str = Field(default_factory=lambda: os.getenv("META_PAGE_ID", "demo_page_id"))
    meta_page_access_token: str = Field(
        default_factory=lambda: os.getenv("META_PAGE_ACCESS_TOKEN", "demo_page_token")
    )
    ig_user_id: str = Field(default_factory=lambda: os.getenv("IG_USER_ID", "demo_ig_user_id"))
    ig_access_token: str = Field(
        default_factory=lambda: os.getenv("IG_ACCESS_TOKEN", "")
    )
    threads_user_id: str = Field(
        default_factory=lambda: os.getenv("THREADS_USER_ID", "demo_threads_user_id")
    )
    threads_access_token: str = Field(
        default_factory=lambda: os.getenv("THREADS_ACCESS_TOKEN", "")
    )
    public_media_base_url: str = Field(
        default_factory=lambda: os.getenv("PUBLIC_MEDIA_BASE_URL", "")
    )

    # LLM & Embedding
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini"))
    llm_api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-2.5-pro"))

    # Database & Queue
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'artifacts' / 'affiliate.db').as_posix()}"
        )
    )
    redis_url: str = Field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))

    # Operation Mode: shadow | hitl | semi_autonomous | autonomous
    operation_mode: str = Field(default_factory=lambda: os.getenv("OPERATION_MODE", "hitl").lower())

    # Alerting
    telegram_bot_token: str = Field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = Field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))

    # Media, Brain & Timezone
    media_output_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("MEDIA_OUTPUT_DIR", "artifacts/media")
    )
    brain_dir: Path | None = Field(
        default_factory=lambda: Path(os.getenv("BRAIN_DIR")) if os.getenv("BRAIN_DIR") else None
    )
    timezone: str = Field(default_factory=lambda: os.getenv("TIMEZONE", "Asia/Ho_Chi_Minh"))

    # Loaded YAML configurations
    niches_config: dict[str, Any] = Field(default_factory=lambda: load_yaml_config("niches.yaml"))
    pages_config: dict[str, Any] = Field(default_factory=lambda: load_yaml_config("pages.yaml"))
    guardrails_config: dict[str, Any] = Field(
        default_factory=lambda: load_yaml_config("guardrails.yaml")
    )


def get_settings() -> Settings:
    settings = Settings()
    settings.media_output_dir.mkdir(parents=True, exist_ok=True)
    settings.shopee_report_csv_dir.mkdir(parents=True, exist_ok=True)
    settings.product_inbox_dir.mkdir(parents=True, exist_ok=True)
    return settings
