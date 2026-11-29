import json

from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort

_EXTRACTOR_RESPONSE = (
    '{"summary": "EXTRACTED PROFILE: backend engineer with python and fastapi '
    'experience.", "technical_skills": "python, fastapi", "experience": '
    '"backend engineering", "projects": "", "education": "", '
    '"certifications": "", "languages": ""}'
)
_ANALYZER_RESPONSE = "GAP ANALYSIS: missing kubernetes and postgres depth."
_WRITER_RESPONSE = (
    '{"summary": "OPTIMIZED CV: python backend engineer with fastapi and '
    'postgres.", "technical_skills": "python, fastapi, postgres", '
    '"experience": "backend engineering", "projects": "", "education": "", '
    '"certifications": "", "languages": ""}'
)
_INTERVIEW_RESPONSE = json.dumps(
    {
        "technical_questions": [
            {
                "question": f"Pregunta técnica {index}",
                "suggested_answer": "Respuesta técnica basada en el CV.",
            }
            for index in range(1, 6)
        ],
        "behavioral_questions": [
            {
                "question": f"Pregunta de comportamiento {index}",
                "suggested_answer": "Respuesta de comportamiento basada en el CV.",
            }
            for index in range(1, 6)
        ],
    },
    ensure_ascii=False,
)


def _auditor_response(
    variance_score: float,
    gap_score: float,
    reason: str,
) -> str:
    return json.dumps(
        {
            "factual_drift_score": variance_score,
            "gap_score": gap_score,
            "reason": reason,
            "reason_items": [reason],
            "unsupported_claims": [],
            "unbridgeable_gaps": [],
        },
        ensure_ascii=False,
    )


class StubLLMAgentAdapter(LLMAgentPort):
    def __init__(
        self,
        variance_score: float = 0.1,
        variance_score_on_first_attempt: float | None = None,
        writer_outputs: list[str] | None = None,
        original_variance_score: float = 0.8,
        gap_score: float = 0.7,
        original_gap_score: float = 0.7,
        audit_reasons: list[str] | None = None,
    ) -> None:
        self._variance_score = variance_score
        self._variance_score_on_first_attempt = variance_score_on_first_attempt
        self._writer_outputs = list(writer_outputs) if writer_outputs else None
        self._original_variance_score = original_variance_score
        self._gap_score = gap_score
        self._original_gap_score = original_gap_score
        self._audit_reasons = list(audit_reasons) if audit_reasons else None

    async def complete(self, role: AgentRole, prompt: str) -> str:
        if role is AgentRole.EXTRACTOR:
            return _EXTRACTOR_RESPONSE
        if role is AgentRole.ANALYZER:
            return _ANALYZER_RESPONSE
        if role is AgentRole.WRITER:
            if self._writer_outputs:
                return self._writer_outputs.pop(0)
            return _WRITER_RESPONSE
        if role is AgentRole.INTERVIEW_GENERATOR:
            return _INTERVIEW_RESPONSE
        is_original_audit = (
            "Original CV:" in prompt and "Optimized CV:" not in prompt
        )
        if is_original_audit:
            return _auditor_response(
                variance_score=self._original_variance_score,
                gap_score=self._original_gap_score,
                reason=f"VARIANCE SCORE: {self._original_variance_score}",
            )
        if self._variance_score_on_first_attempt is not None:
            score = self._variance_score_on_first_attempt
            self._variance_score_on_first_attempt = None
        else:
            score = self._variance_score
        reason = (
            self._audit_reasons.pop(0)
            if self._audit_reasons
            else f"VARIANCE SCORE: {score}"
        )
        return _auditor_response(
            variance_score=score,
            gap_score=self._gap_score,
            reason=reason,
        )
