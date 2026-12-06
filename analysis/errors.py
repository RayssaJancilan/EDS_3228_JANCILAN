"""Targeted exceptions so the web layer can show readable feedback."""


class PipelineError(Exception):
    """Base class for expected, user-presentable pipeline failures."""


class DatasetNotFoundError(PipelineError):
    """A required data file is missing or unreadable."""


class MissingColumnsError(PipelineError):
    """The dataset does not contain every required column."""


class EmptySubsetError(PipelineError):
    """A filter or cleaning step removed every row."""


class InsufficientDataError(PipelineError):
    """Too few valid observations for a meaningful calculation."""
