"""Polite, resumable HTTP downloads.

ncert.nic.in drops TLS connections after roughly 1 MB, so a single GET rarely completes; we resume with
Range requests until Content-Length is reached. Its chain also ends at Let's Encrypt "Root YE" (2025),
which current certifi/macOS bundles do not carry yet, so we append that public root to certifi's bundle.
"""

from __future__ import annotations

import hashlib
import logging
import ssl
import time
from pathlib import Path

import certifi
import httpx

from app.core.errors import DownloadError

log = logging.getLogger(__name__)

USER_AGENT = "jee-lens-corpus-fetcher/0.1 (+https://github.com/reddy-25/jee-lens)"


def build_ssl_context(extra_roots: list[Path]) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=certifi.where())
    for root in extra_roots:
        ctx.load_verify_locations(cafile=str(root))
    return ctx


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Downloader:
    def __init__(
        self,
        client: httpx.Client,
        max_attempts: int = 8,
        backoff_s: float = 1.5,
        max_backoff_s: float = 30.0,
        pause_s: float = 1.0,
    ) -> None:
        self._client = client
        self._max_attempts = max_attempts
        self._backoff_s = backoff_s
        self._max_backoff_s = max_backoff_s
        self._pause_s = pause_s

    def _remote_size(self, url: str) -> int | None:
        try:
            r = self._client.head(url, follow_redirects=True)
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        cl = r.headers.get("content-length")
        return int(cl) if cl and cl.isdigit() else None

    def fetch(self, url: str, dest: Path) -> Path:
        """Download url to dest, resuming a partial file. Skips if dest already has the full size."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        total = self._remote_size(url)
        if dest.exists() and (total is None or dest.stat().st_size == total):
            return dest
        attempt = 0
        # Progress is measured against the largest size reached so far: a server that ignores Range
        # restarts the file from zero, which must not count as progress or the loop never ends.
        high_water = part.stat().st_size if part.exists() else 0
        while True:
            have = part.stat().st_size if part.exists() else 0
            if total is not None and have >= total:
                break
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                with self._client.stream("GET", url, headers=headers, follow_redirects=True) as r:
                    if r.status_code == 416:
                        break
                    if r.status_code not in (200, 206):
                        raise DownloadError(f"{url}: HTTP {r.status_code}")
                    if have and r.status_code == 200:
                        have = 0  # server ignored Range; restart
                    with part.open("ab" if have else "wb") as f:
                        for chunk in r.iter_bytes():  # unbuffered, so a drop loses nothing
                            f.write(chunk)
                if total is None:
                    break
            except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
                size_now = part.stat().st_size if part.exists() else 0
                attempt = 0 if size_now > high_water else attempt + 1
                high_water = max(high_water, size_now)
                if attempt >= self._max_attempts:
                    raise DownloadError(f"{url}: gave up after {attempt} attempts: {exc}") from exc
                delay = min(self._max_backoff_s, self._backoff_s * (2 ** min(attempt, 5)))
                log.info("download resume", extra={"url": url, "have": have, "attempt": attempt})
                time.sleep(delay if attempt else self._backoff_s)
        size = part.stat().st_size
        if total is not None and size != total:
            raise DownloadError(f"{url}: size {size} != content-length {total}")
        part.replace(dest)
        time.sleep(self._pause_s)
        return dest


class CachedOnly:
    """Downloader stand-in that serves only files already in the cache (for offline re-runs)."""

    def fetch(self, url: str, dest: Path) -> Path:
        if not dest.exists():
            raise DownloadError(f"{url}: not in cache and --offline was given")
        return dest


def make_client(extra_roots: list[Path], timeout_s: float = 15.0) -> httpx.Client:
    return httpx.Client(
        verify=build_ssl_context(extra_roots),
        timeout=httpx.Timeout(timeout_s, connect=20.0),
        headers={"User-Agent": USER_AGENT},
    )
