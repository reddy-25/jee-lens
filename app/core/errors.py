from __future__ import annotations


class JeeLensError(Exception):
    """Base class for domain errors; controllers map subclasses to HTTP codes."""


class NotFoundError(JeeLensError):
    pass


class ValidationError(JeeLensError):
    pass


class DependencyError(JeeLensError):
    """An external dependency (DB, S3, Ollama, Redis) failed or is unreachable."""


class ProviderUnavailableError(DependencyError):
    """The model provider is out of quota or down (429 after retries, 5xx, unreachable): not the
    question's fault, so evals stop and resume later instead of scoring the item 0."""


class ExtractionError(JeeLensError):
    pass


class DownloadError(JeeLensError):
    pass
