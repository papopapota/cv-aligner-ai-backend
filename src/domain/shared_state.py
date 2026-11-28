from dataclasses import dataclass, field

from src.domain.compatibility_score import CompatibilityScore
from src.domain.cv_sections import CVSections
from src.domain.semantic_profile import SemanticProfile


@dataclass(slots=True)
class SharedState:
    candidate_cv_text: str
    job_description_text: str
    cv_id: str = ""
    job_id: str = ""
    extracted_profile: str = ""
    candidate_profile: SemanticProfile | None = None
    job_profile: SemanticProfile | None = None
    baseline_match: CompatibilityScore | None = None
    optimized_match: CompatibilityScore | None = None
    gap_analysis: str = ""
    rag_context: str = ""
    optimized_text: str = ""
    optimized_sections: CVSections = field(default_factory=CVSections)
    original_variance_score: float = 1.0
    optimized_variance_score: float = 1.0
    original_gap_score: float = 1.0
    optimized_gap_score: float = 1.0
    audit_reason: str = ""
    audit_signature: str = ""
    audit_signatures: tuple[str, ...] = ()
    audit_reason_items: tuple[str, ...] = ()
    missing_evidenced: tuple[str, ...] = ()
    missing_not_evidenced: tuple[str, ...] = ()
    unsupported_claims: tuple[str, ...] = ()
    unbridgeable_gaps: tuple[str, ...] = ()
    writer_attempts: int = 0
    best_text: str = ""
    best_sections: CVSections = field(default_factory=CVSections)
    best_ic: float = 0.0
    best_variance: float = 1.0
    best_gap_score: float = 1.0
    best_ncos: float = 0.0
    best_ntfidf: float = 0.0
    best_neuc: float = 0.0
    best_per_dimension: dict[str, float] = field(default_factory=dict)
    last_ic_gain: float | None = None
