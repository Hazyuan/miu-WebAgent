from __future__ import annotations

from typing import Any, Optional

from ..core import Observation


class HttpFetcher:
    """
    Lightweight driver that uses HTTP GET requests to navigate between pages.
    Useful for fast graph building when full BrowserGym is unavailable.
    """

    def __init__(self, timeout: float = 10.0, storage_state: Optional[str] = None):
        import httpx  # lazy import

        self.client = httpx.Client(follow_redirects=True, timeout=timeout)
        if storage_state:
            self._load_storage_state(storage_state)
        self.current_url: Optional[str] = None

    def reset(self, start_url: str) -> Observation:
        return self._fetch(start_url)

    def restore(self, url: str, storage_state: Optional[Any] = None) -> Observation:
        return self._fetch(url)

    def act(self, interaction, text_value: Optional[str] = None) -> Observation:
        target = getattr(interaction, "target_url", None) or self.current_url
        if not target:
            raise ValueError("Interaction missing target_url for HTTP navigation")
        return self._fetch(target)

    def close(self):
        self.client.close()

    def _fetch(self, url: str) -> Observation:
        resp = self.client.get(url)
        self.current_url = str(resp.url)
        return Observation.build(url=str(resp.url), html=resp.text)

    def _load_storage_state(self, path: str) -> None:
        """
        Load Playwright storage_state cookies into the HTTP client.
        """
        import json

        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        cookies = state.get("cookies", [])
        for cookie in cookies:
            domain = cookie.get("domain", "").lstrip(".")
            self.client.cookies.set(
                cookie.get("name", ""),
                cookie.get("value", ""),
                domain=domain or None,
                path=cookie.get("path", "/"),
            )
