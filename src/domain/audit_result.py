from dataclasses import dataclass

from src.domain.errors import InvalidUploadError


@dataclass(frozen=True, slots=True)
class AuditResult:
    variance_score: float
    gap_score: float
    reason: str = ""
    reason_items: tuple[str, ...] = ()
    missing_evidenced: tuple[str, ...] = ()
    missing_not_evidenced: tuple[str, ...] = ()
    unsupported_claims: tuple[str, ...] = ()
    unbridgeable_gaps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, score in (
            ("variance", self.variance_score),
            ("gap", self.gap_score),
        ):
            if not 0.0 <= score <= 1.0:
                raise InvalidUploadError(
                    f"The {name} score from the auditor must be between 0 and 1."
                )

    @property
    def signature(self) -> str:
        scores = f"v={self.variance_score:.2f}|g={self.gap_score:.2f}"
        items = self.reason_items or (self.reason,)
        feedback = (
            *items,
            *self.missing_evidenced,
            *self.missing_not_evidenced,
            *self.unsupported_claims,
            *self.unbridgeable_gaps,
        )
        return "|".join(
            (scores, *(item.strip().lower() for item in feedback if item.strip()))
        )
