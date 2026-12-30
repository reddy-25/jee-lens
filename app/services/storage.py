from __future__ import annotations

import io
from pathlib import Path
from typing import Protocol

from minio import Minio
from minio.error import S3Error

from app.core.config import Settings
from app.core.errors import DependencyError, NotFoundError


class ObjectStore(Protocol):
    def ensure_bucket(self) -> None: ...
    def sha256_of(self, key: str) -> str | None: ...
    def put_file(self, key: str, path: Path, sha256: str, content_type: str) -> None: ...
    def put_bytes(self, key: str, data: bytes, content_type: str) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def ping(self) -> bool: ...


class MinioStore:
    """S3-compatible store. The source sha256 is kept as object metadata so re-uploads can be skipped."""

    def __init__(self, client: Minio, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_settings(cls, settings: Settings) -> MinioStore:
        client = Minio(
            settings.s3_endpoint,
            access_key=settings.s3_access_key,
            secret_key=settings.s3_secret_key.get_secret_value(),
            secure=settings.s3_secure,
        )
        return cls(client, settings.s3_bucket)

    def ensure_bucket(self) -> None:
        try:
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
        except S3Error as exc:
            raise DependencyError(f"s3 bucket {self._bucket}: {exc}") from exc

    def sha256_of(self, key: str) -> str | None:
        try:
            stat = self._client.stat_object(self._bucket, key)
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchObject"):
                return None
            raise DependencyError(str(exc)) from exc
        meta = {k.lower(): v for k, v in (stat.metadata or {}).items()}
        return meta.get("x-amz-meta-sha256")

    def put_file(self, key: str, path: Path, sha256: str, content_type: str) -> None:
        self._client.fput_object(
            self._bucket, key, str(path), content_type=content_type, metadata={"sha256": sha256}
        )

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(self._bucket, key, io.BytesIO(data), len(data), content_type=content_type)

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self._client.get_object(self._bucket, key)
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchObject"):
                raise NotFoundError(f"object {key} not found") from exc
            raise DependencyError(str(exc)) from exc
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()

    def ping(self) -> bool:
        try:
            return self._client.bucket_exists(self._bucket)
        except Exception:
            return False
