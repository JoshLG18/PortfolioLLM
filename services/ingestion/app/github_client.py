# ------------------------------------------------------------------------------------------------------
# Script Name: github_client.py
# Description: GitHubClient wraps the GitHub REST calls the ingestion service needs.
# Metadata lookups return the git blob sha without downloading content, so change detection is cheap.
# ------------------------------------------------------------------------------------------------------

import httpx

from .config import Settings


class GitHubClient:
    API = "https://api.github.com"

    def __init__(self, settings: Settings):
        self.settings = settings

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.github.v3+json"}
        if self.settings.github_token:
            headers["Authorization"] = f"token {self.settings.github_token}"
        return headers

    def _get_json(self, url: str):
        response = httpx.get(url, headers=self._headers(), timeout=30.0)
        response.raise_for_status()
        return response.json()

    def list_attachments(self) -> list[dict]:
        s = self.settings
        items = self._get_json(
            f"{self.API}/repos/{s.website_repo}/contents/{s.attachments_path}?ref={s.website_branch}"
        )
        return [
            {k: item.get(k) for k in ("name", "path", "sha", "size", "download_url")}
            for item in items
            if item["type"] == "file"
        ]

    def readme_meta(self, repo: str) -> dict:
        """The readme endpoint resolves README.md/rst/txt automatically."""
        data = self._get_json(f"{self.API}/repos/{repo}/readme")
        return {
            "repo": repo,
            "name": data["name"],
            "sha": data["sha"],
            "download_url": data["download_url"],
        }

    def file_meta(self, repo: str, path: str, ref: str) -> dict:
        data = self._get_json(f"{self.API}/repos/{repo}/contents/{path}?ref={ref}")
        return {"path": data["path"], "sha": data["sha"], "download_url": data["download_url"]}

    def download_bytes(self, download_url: str) -> bytes:
        response = httpx.get(download_url, headers=self._headers(), timeout=60.0)
        response.raise_for_status()
        return response.content

    def download_text(self, download_url: str) -> str:
        response = httpx.get(download_url, headers=self._headers(), timeout=60.0)
        response.raise_for_status()
        return response.text
