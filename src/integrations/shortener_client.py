"""URL Shortener client for cleaning up long Shopee an_redir affiliate links."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class ShortenerClient:
    """Shortens an_redir affiliate URLs via Bitly, TinyURL, or passthrough (none)."""

    def __init__(
        self,
        provider: str = "none",
        bitly_token: str = "",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.provider = (provider or "none").strip().lower()
        self.bitly_token = bitly_token.strip()
        self.timeout = timeout
        self.transport = transport

    def shorten(self, long_url: str) -> str:
        """Returns a shortened URL if configured, otherwise returns the original URL."""
        if self.provider == "none" or not long_url:
            return long_url
        try:
            if self.provider == "bitly" and self.bitly_token:
                with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                    resp = client.post(
                        "https://api-ssl.bitly.com/v4/shorten",
                        headers={
                            "Authorization": f"Bearer {self.bitly_token}",
                            "Content-Type": "application/json",
                        },
                        json={"long_url": long_url},
                    )
                    resp.raise_for_status()
                    data: dict[str, Any] = resp.json()
                    return str(data.get("link") or long_url)

            if self.provider == "tinyurl":
                with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                    resp = client.get(
                        "https://tinyurl.com/api-create.php",
                        params={"url": long_url},
                    )
                    resp.raise_for_status()
                    short = resp.text.strip()
                    if short.startswith(("http://", "https://")):
                        return short
        except Exception as exc:
            logger.warning("URL shortener (%s) failed, using full an_redir URL: %s", self.provider, exc)
        return long_url
