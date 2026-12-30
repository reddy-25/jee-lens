import httpx
import pytest

from app.core.errors import DownloadError
from app.corpus.download import Downloader

BODY = bytes(range(100))


class _Dropping(httpx.SyncByteStream):
    """Sends a few bytes and then drops the connection, like ncert.nic.in does."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self):
        yield self._data[:40]
        raise httpx.ReadError("connection dropped")


def _client(honour_range: bool) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(BODY))})
        start = 0
        if honour_range and "range" in request.headers:
            start = int(request.headers["range"].split("=")[1].rstrip("-"))
        rest = BODY[start:]
        if len(rest) <= 40:
            return httpx.Response(206 if start else 200, content=rest)
        return httpx.Response(206 if start else 200, stream=_Dropping(rest))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_resumes_dropped_downloads_with_range(tmp_path):
    dest = Downloader(_client(True), backoff_s=0, pause_s=0).fetch("https://x/f.zip", tmp_path / "f.zip")
    assert dest.read_bytes() == BODY


def test_gives_up_when_server_ignores_range(tmp_path):
    downloader = Downloader(_client(False), max_attempts=3, backoff_s=0, max_backoff_s=0, pause_s=0)
    with pytest.raises(DownloadError):
        downloader.fetch("https://x/f.zip", tmp_path / "f.zip")
