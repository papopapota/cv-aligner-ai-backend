from __future__ import annotations

import logging
from uuid import UUID

from src.application.ports.inbound.generate_interview_questions_use_case import (
    GenerateInterviewQuestionsUseCase,
)
from src.application.ports.out.cv_repository_port import CVRepositoryPort
from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort
from src.domain.errors import (
    CVFailedError,
    CVNotFoundError,
    CVNotReadyError,
    InterviewGenerationError,
    InvalidUploadError,
)
from src.domain.interview_questions import InterviewQuestionSet
from src.domain.semantic_profile import SemanticProfile

logger = logging.getLogger(__name__)

_INTERVIEW_PROMPT = (
    "Genera preguntas de entrevista personalizadas para el candidato y el puesto. "
    "Incluye exactamente 5 preguntas técnicas sobre las habilidades y la "
    "experiencia del CV que sean relevantes para la oferta, y exactamente 5 "
    "preguntas de comportamiento orientadas a situaciones laborales del puesto. "
    "Cada respuesta sugerida debe estar redactada en español, ser concreta y "
    "apoyarse únicamente en el CV; no inventes logros, años de experiencia ni "
    "herramientas. En las respuestas de comportamiento usa una estructura de "
    "situación, tarea, acción y resultado. No incluyas atributos demográficos. "
    "Devuelve únicamente un JSON con la forma "
    '{"technical_questions": [{"question": "<texto>", '
    '"suggested_answer": "<texto>"}], '
    '"behavioral_questions": [{"question": "<texto>", '
    '"suggested_answer": "<texto>"}]}.'
)


class GenerateInterviewQuestionsService(GenerateInterviewQuestionsUseCase):
    def __init__(
        self,
        repository: CVRepositoryPort,
        llm_agent: LLMAgentPort,
    ) -> None:
        self._repository = repository
        self._llm_agent = llm_agent

    async def execute(
        self,
        cv_id: UUID,
        user_id: int,
        job_description_text: str,
    ) -> InterviewQuestionSet:
        if not job_description_text.strip():
            raise InvalidUploadError("La descripción del trabajo no puede estar vacía.")
        cv = await self._repository.get_by_id(cv_id, user_id)
        if cv is None:
            raise CVNotFoundError(f"The CV '{cv_id}' does not exist.")
        if cv.is_failed():
            raise CVFailedError(
                cv.error_code or "PROCESSING_FAILED",
                cv.error_message or "The CV could not be processed.",
            )
        if not cv.is_ready_for_optimization() or cv.structured_cv is None:
            raise CVNotReadyError(f"The CV '{cv_id}' is not ready for interview questions.")
        technical_data = cv.structured_cv.technical_data
        if technical_data.is_empty():
            raise CVNotReadyError(f"The CV '{cv_id}' does not contain technical data.")

        prompt = _build_prompt(technical_data, job_description_text)
        try:
            response = await self._llm_agent.complete(
                AgentRole.INTERVIEW_GENERATOR,
                prompt,
            )
            return InterviewQuestionSet.from_json_text(response)
        except Exception as exc:
            logger.exception("Interview question generation failed for %s.", cv_id)
            raise InterviewGenerationError(
                "No se pudieron generar las preguntas de entrevista."
            ) from exc


def _build_prompt(technical_data: SemanticProfile, job_description_text: str) -> str:
    return (
        "Perfil técnico del candidato:\n"
        f"{technical_data.to_text()}\n\n"
        "Descripción del trabajo:\n"
        f"{job_description_text}"
    )
