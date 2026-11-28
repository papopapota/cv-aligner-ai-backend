import pytest

from src.domain.audit_result import AuditResult
from src.domain.errors import InvalidUploadError


def test_keeps_the_structured_feedback() -> None:
    result = AuditResult(
        variance_score=0.02,
        gap_score=0.7,
        reason="Faltan pruebas unitarias",
        reason_items=("Añade pruebas unitarias",),
        missing_evidenced=("python",),
        missing_not_evidenced=("Node.js",),
    )

    assert result.variance_score == 0.02
    assert result.gap_score == 0.7
    assert result.missing_evidenced == ("python",)
    assert result.missing_not_evidenced == ("Node.js",)
    assert result.signature == (
        "v=0.02|g=0.70|añade pruebas unitarias|python|node.js"
    )


def test_the_signature_includes_unsupported_claims_and_unbridgeable_gaps() -> None:
    result = AuditResult(
        variance_score=0.1,
        gap_score=0.2,
        unsupported_claims=("AWS certificada",),
        unbridgeable_gaps=("10 años como piloto",),
    )

    assert result.signature == (
        "v=0.10|g=0.20|aws certificada|10 años como piloto"
    )


def test_the_signature_joins_all_reason_items() -> None:
    result = AuditResult(
        variance_score=0.1,
        gap_score=0.2,
        reason="",
        reason_items=("  Python  ", "AWS"),
    )

    assert result.signature == "v=0.10|g=0.20|python|aws"


def test_the_signature_is_not_empty_without_textual_feedback() -> None:
    result = AuditResult(variance_score=0.9, gap_score=0.7)

    assert result.signature == "v=0.90|g=0.70"


@pytest.mark.parametrize(
    ("variance_score", "gap_score"),
    [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)],
)
def test_rejects_scores_outside_the_unit_range(
    variance_score: float,
    gap_score: float,
) -> None:
    with pytest.raises(InvalidUploadError):
        AuditResult(variance_score=variance_score, gap_score=gap_score)
