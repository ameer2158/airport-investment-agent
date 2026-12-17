"""User-facing and refresh errors. Messages are safe to show in the chat."""


class AnalystError(Exception):
    """The question cannot be answered from the snapshot without a misleading number."""


class RefreshError(Exception):
    """A data refresh failed before the published snapshot was replaced."""


class ModelError(Exception):
    """The configured model timed out or returned something we will not execute."""
