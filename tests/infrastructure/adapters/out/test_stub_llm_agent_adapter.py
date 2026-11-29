from src.application.ports.out.llm_agent_port import AgentRole
from src.domain.interview_questions import InterviewQuestionSet
from src.infrastructure.adapters.out.stub_llm_agent_adapter import (
    StubLLMAgentAdapter,
)


async def test_returns_a_response_for_every_role() -> None:
    adapter = StubLLMAgentAdapter()

    for role in AgentRole:
        response = await adapter.complete(role, "prompt")

        assert response


async def test_extractor_includes_the_projects_section() -> None:
    adapter = StubLLMAgentAdapter()

    response = await adapter.complete(AgentRole.EXTRACTOR, "prompt")

    assert '"projects": ""' in response


async def test_returns_the_configured_variance_on_the_auditor() -> None:
    adapter = StubLLMAgentAdapter(variance_score=0.42)

    response = await adapter.complete(AgentRole.AUDITOR, "prompt")

    assert "0.42" in response


async def test_returns_the_configured_original_variance_for_the_original_cv() -> None:
    adapter = StubLLMAgentAdapter(original_variance_score=0.65)

    response = await adapter.complete(
        AgentRole.AUDITOR,
        "Job description:\npython\nOriginal CV:\npython",
    )

    assert "0.65" in response


async def test_the_original_audit_does_not_consume_the_first_attempt_variance() -> None:
    adapter = StubLLMAgentAdapter(
        variance_score=0.1,
        variance_score_on_first_attempt=0.9,
        original_variance_score=0.7,
    )

    original = await adapter.complete(
        AgentRole.AUDITOR,
        "Job description:\npython\nOriginal CV:\npython",
    )
    optimized = await adapter.complete(
        AgentRole.AUDITOR,
        "Job description:\npython\nOptimized CV:\npython",
    )

    assert "0.7" in original
    assert "0.9" in optimized


async def test_uses_the_first_attempt_variance_once_then_falls_back() -> None:
    adapter = StubLLMAgentAdapter(
        variance_score=0.1,
        variance_score_on_first_attempt=0.9,
    )

    first = await adapter.complete(AgentRole.AUDITOR, "prompt")
    second = await adapter.complete(AgentRole.AUDITOR, "prompt")
    third = await adapter.complete(AgentRole.AUDITOR, "prompt")

    assert "0.9" in first
    assert "0.1" in second
    assert "0.1" in third


async def test_returns_distinct_audit_reasons_in_order() -> None:
    adapter = StubLLMAgentAdapter(audit_reasons=["primera", "segunda"])

    first = await adapter.complete(AgentRole.AUDITOR, "prompt")
    second = await adapter.complete(AgentRole.AUDITOR, "prompt")

    assert "primera" in first
    assert "segunda" in second


async def test_returns_the_configured_gap_score() -> None:
    adapter = StubLLMAgentAdapter(gap_score=0.7)

    response = await adapter.complete(AgentRole.AUDITOR, "prompt")

    assert '"gap_score": 0.7' in response


async def test_interview_generator_returns_a_parseable_question_set() -> None:
    adapter = StubLLMAgentAdapter()

    response = await adapter.complete(AgentRole.INTERVIEW_GENERATOR, "prompt")

    questions = InterviewQuestionSet.from_json_text(response)
    assert len(questions.technical_questions) == 5
    assert len(questions.behavioral_questions) == 5


async def test_is_deterministic_for_the_creative_roles() -> None:
    adapter = StubLLMAgentAdapter()

    first = await adapter.complete(AgentRole.WRITER, "prompt")
    second = await adapter.complete(AgentRole.WRITER, "prompt")

    assert first == second
