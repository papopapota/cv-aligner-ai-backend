import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.application.ports.out.cv_repository_port import CVRepositoryPort
from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort
from src.application.services.generate_interview_questions_service import (
    GenerateInterviewQuestionsService,
)
from src.domain.cv_status import CVStatus
from src.domain.entities.cv import CV
from src.domain.errors import (
    CVFailedError,
    CVNotFoundError,
    CVNotReadyError,
    InterviewGenerationError,
    InvalidUploadError,
)
from src.domain.semantic_profile import SemanticProfile
from src.domain.structured_cv import StructuredCV

_USER_ID = 7
_JOB_DESCRIPTION = "Buscamos Python developer con FastAPI y PostgreSQL."


def _llm_response() -> str:
    def questions(category: str) -> list[dict[str, str]]:
        return [
            {
                "question": f"{category} {index}",
                "suggested_answer": "Respuesta basada en el CV.",
            }
            for index in range(5)
        ]

    return json.dumps(
        {
            "technical_questions": questions("técnica"),
            "behavioral_questions": questions("comportamiento"),
        },
        ensure_ascii=False,
    )


def _cv(**overrides: object) -> CV:
    values: dict[str, object] = {
        "id": uuid4(),
        "user_id": _USER_ID,
        "s3_key": "users/7/cvs/cv.pdf",
        "filename": "cv.pdf",
        "content_type": "application/pdf",
        "size_bytes": 1024,
        "sha256": "a" * 64,
        "status": CVStatus.PARSED,
        "structured_cv": StructuredCV(
            technical_data=SemanticProfile(
                summary="Backend engineer",
                technical_skills="python, fastapi",
                experience="5 years",
            )
        ),
    }
    values.update(overrides)
    return CV(**values)  # type: ignore[arg-type]


@pytest.fixture
def repository() -> AsyncMock:
    return AsyncMock(spec=CVRepositoryPort)


@pytest.fixture
def llm_agent() -> AsyncMock:
    agent = AsyncMock(spec=LLMAgentPort)
    agent.complete.return_value = _llm_response()
    return agent


@pytest.fixture
def service(repository: AsyncMock, llm_agent: AsyncMock) -> GenerateInterviewQuestionsService:
    return GenerateInterviewQuestionsService(repository, llm_agent)


async def test_generates_ten_questions_from_the_cv_and_the_job_description(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
    llm_agent: AsyncMock,
) -> None:
    cv = _cv()
    repository.get_by_id.return_value = cv

    questions = await service.execute(cv.id, _USER_ID, _JOB_DESCRIPTION)

    assert len(questions.technical_questions) == 5
    assert len(questions.behavioral_questions) == 5
    repository.get_by_id.assert_awaited_once_with(cv.id, _USER_ID)
    role, prompt = llm_agent.complete.await_args.args
    assert role is AgentRole.INTERVIEW_GENERATOR
    assert "Summary: Backend engineer" in prompt
    assert "Technical skills: python, fastapi" in prompt
    assert _JOB_DESCRIPTION in prompt


async def test_rejects_an_empty_job_description_without_calling_the_llm(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
    llm_agent: AsyncMock,
) -> None:
    with pytest.raises(InvalidUploadError):
        await service.execute(uuid4(), _USER_ID, "   ")

    llm_agent.complete.assert_not_awaited()
    repository.get_by_id.assert_not_awaited()


async def test_rejects_a_cv_that_does_not_belong_to_the_user(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
) -> None:
    repository.get_by_id.return_value = None

    with pytest.raises(CVNotFoundError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)


async def test_rejects_a_cv_that_is_not_ready(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
    llm_agent: AsyncMock,
) -> None:
    repository.get_by_id.return_value = _cv(status=CVStatus.UPLOADED)

    with pytest.raises(CVNotReadyError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)

    llm_agent.complete.assert_not_awaited()


async def test_rejects_a_failed_cv(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
) -> None:
    repository.get_by_id.return_value = _cv(
        status=CVStatus.ERROR,
        error_code="INVALID_STRUCTURE",
        error_message="El CV no se pudo procesar.",
    )

    with pytest.raises(CVFailedError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)


async def test_rejects_a_cv_without_technical_data(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
) -> None:
    repository.get_by_id.return_value = _cv(
        structured_cv=StructuredCV(technical_data=SemanticProfile())
    )

    with pytest.raises(CVNotReadyError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)


async def test_maps_an_llm_failure_to_interview_generation_error(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
    llm_agent: AsyncMock,
) -> None:
    repository.get_by_id.return_value = _cv()
    llm_agent.complete.side_effect = RuntimeError("LLM down")

    with pytest.raises(InterviewGenerationError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)


async def test_maps_an_invalid_llm_response_to_interview_generation_error(
    service: GenerateInterviewQuestionsService,
    repository: AsyncMock,
    llm_agent: AsyncMock,
) -> None:
    repository.get_by_id.return_value = _cv()
    llm_agent.complete.return_value = "No puedo generar preguntas"

    with pytest.raises(InterviewGenerationError):
        await service.execute(uuid4(), _USER_ID, _JOB_DESCRIPTION)
