"""Caller-visible error hierarchy for FaceScope."""


class FaceScopeError(Exception):
    """Base error raised for all FaceScope library failures."""


class CancelledError(FaceScopeError):
    """Raised when a caller requests cooperative cancellation."""


class PlanValidationError(FaceScopeError):
    """Raised when a crop plan fails structural, rational, or geometric validation."""


class PlanVersionError(PlanValidationError):
    """Raised when a crop plan carries a missing, malformed, or unsupported schema version."""


class SourceMismatchError(PlanValidationError):
    """Raised when a crop plan does not match the target source bytes or video stream."""


class SolverError(FaceScopeError):
    """The motion backend could not complete its bounded search."""


class InvalidCandidateError(PlanValidationError):
    """An optimizer returned an invalid applied path for otherwise valid inputs."""


class InspectionError(FaceScopeError):
    """Raised when source media inspection fails or violates the accepted profile."""


class RemuxError(InspectionError):
    """Raised when input cannot be normalized into MKV without changing media."""


class AnalysisError(FaceScopeError):
    """Raised when shot cut detection, model loading, or face detection fails."""


class RenderError(FaceScopeError):
    """Raised when replay preflight, plan binding, or single-pass encoding fails."""


class VerificationError(FaceScopeError):
    """Raised when independent verification of a rendered candidate fails."""
