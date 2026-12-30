from __future__ import annotations


class JeeLensError(Exception):
    """Base class for domain errors; controllers map subclasses to HTTP codes."""


class NotFoundError(JeeLensError):
    pass


class ValidationError(JeeLensError):
    pass


class DependencyError(JeeLensError):
    """An external dependency (DB, S3, Ollama, Redis) failed or is unreachable."""


class ExtractionError(JeeLensError):
    pass


class DownloadError(JeeLensError):
    pass
