import asyncio
import json
import logging
from collections.abc import Mapping, Sequence

import pytest

from src.application.ports.out.llm_agent_port import AgentRole
from src.application.ports.out.match_scorer_port import MatchScorerPort
from src.application.ports.out.vector_store_port import VectorStorePort
from src.domain.audit_rules import MAX_VARIANCE_THRESHOLD, MAX_WRITER_ATTEMPTS
from src.domain.candidate_cv import CandidateCV
from src.domain.compatibility_score import CompatibilityScore
from src.domain.cv_sections import CVSections
from src.domain.errors import InvalidUploadError
from src.domain.job_description import JobDescription
from src.domain.semantic_profile import SemanticProfile
from src.domain.shared_state import SharedState
from src.domain.text_cleaning import sanitize_report_text
from src.domain.uploaded_file_metadata import UploadedFileMetadata
from src.domain.vector_document import VectorDocument, VectorFilters
from src.infrastructure.adapters.out.langgraph_orchestrator_adapter import (
    LangGraphOrchestratorAdapter,
    _is_better_version,
    parse_audit_reason,
    parse_audit_result,
    parse_cv_sections,
    parse_gap_score,
    parse_semantic_profile,
    parse_variance_score,
)
from src.infrastructure.adapters.out.stub_llm_agent_adapter import (
    StubLLMAgentAdapter,
)

_CV_TEXT = "Python backend engineer with fastapi."
_JOB_TEXT = "Looking for a FastAPI developer."
_GAP_TEXT = "GAP ANALYSIS: missing kubernetes and postgres depth."
_WRITER_TEXT = "OPTIMIZED CV: python backend engineer with fastapi and postgres."


def _writer_json(summary: str, **overrides: str) -> str:
    payload = {
        "summary": summary,
        "technical_skills": "",
        "experience": "",
        "projects": "",
        "education": "",
        "certifications": "",
        "languages": "",
    }
    payload.update(overrides)
    return json.dumps(payload)


def _candidate() -> CandidateCV:
    return CandidateCV(
        metadata=UploadedFileMetadata.from_bytes(
            "cv.pdf",
            "application/pdf",
            b"%PDF-1.7 fake",
        ),
        raw_text=_CV_TEXT,
    )


def _job_description() -> JobDescription:
    return JobDescription(
        metadata=UploadedFileMetadata.from_job_description_bytes(
            "job.txt",
            "text/plain",
            b"fake spec",
        ),
        raw_text=_JOB_TEXT,
    )


def _rag_doc(
    text: str,
    *,
    doc_type: str = "cv",
    section: str = "experience",
    category: str = "",
) -> VectorDocument:
    return VectorDocument(
        text=text,
        doc_type=doc_type,  # type: ignore[arg-type]
        owner_id="",
        section=section,
        category=category,
    )


def _orchestrator(
    variance_score: float = 0.1,
    variance_score_on_first_attempt: float | None = None,
    original_variance_score: float = 0.8,
    variance_threshold: float = MAX_VARIANCE_THRESHOLD,
) -> LangGraphOrchestratorAdapter:
    return LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(
            variance_score=variance_score,
            variance_score_on_first_attempt=variance_score_on_first_attempt,
            original_variance_score=original_variance_score,
        ),
        variance_threshold=variance_threshold,
    )


def _score(
    ic: float,
    per_dimension: dict[str, float] | None = None,
) -> CompatibilityScore:
    return CompatibilityScore(
        ncos=min(ic / 100.0, 1.0),
        ntfidf=0.0,
        neuc=0.0,
        ic=ic,
        per_dimension=per_dimension or {},
    )


class _FakeVectorStore(VectorStorePort):
    def __init__(
        self,
        documents: Sequence[VectorDocument] | None = None,
        *,
        fails: bool = False,
    ) -> None:
        self.documents = list(documents or [])
        self.fails = fails
        self.indexed: list[list[VectorDocument]] = []
        self.queries: list[tuple[str, int, VectorFilters | None]] = []

    async def upsert(self, documents: Sequence[VectorDocument]) -> None:
        if self.fails:
            raise RuntimeError("chroma unavailable")
        self.indexed.append(list(documents))

    async def retrieve(
        self,
        query: str,
        limit: int,
        filters: VectorFilters | None = None,
    ) -> list[VectorDocument]:
        if self.fails:
            raise RuntimeError("chroma unavailable")
        self.queries.append((query, limit, filters))
        matches = [
            document
            for document in self.documents
            if filters is None
            or (
                (
                    filters.doc_type is None
                    or document.doc_type == filters.doc_type
                )
                and (
                    not filters.owner_id
                    or not document.owner_id
                    or document.owner_id == filters.owner_id
                )
            )
        ]
        return matches[:limit]


class _FakeMatchScorer(MatchScorerPort):
    def __init__(self, scores: list[CompatibilityScore]) -> None:
        self._scores = list(scores)
        self.calls: list[tuple[str, str, Mapping[str, str], Mapping[str, str]]] = []

    async def match(
        self,
        candidate_text: str,
        job_text: str,
        candidate_dimensions: Mapping[str, str],
        job_dimensions: Mapping[str, str],
    ) -> CompatibilityScore:
        self.calls.append(
            (candidate_text, job_text, candidate_dimensions, job_dimensions)
        )
        if len(self._scores) > 1:
            return self._scores.pop(0)
        return self._scores[0]


async def test_runs_the_whole_graph_and_approves_a_low_variance() -> None:
    optimized = await _orchestrator(variance_score=0.1).optimize(
        _candidate(),
        _job_description(),
    )

    assert optimized.original_variance_score == 0.8
    assert optimized.optimized_variance_score == 0.1
    assert optimized.original_gap_score == 0.7
    assert optimized.optimized_gap_score == 0.7
    assert optimized.writer_attempts == 1
    assert optimized.is_within_threshold()
    assert optimized.content
    assert optimized.optimized_sections == CVSections(
        summary=_WRITER_TEXT,
        technical_skills="python, fastapi, postgres",
        experience="backend engineering",
    )
    assert optimized.content == optimized.optimized_sections.to_text()
    assert optimized.original_ic is None
    assert optimized.optimized_ic is None
    assert optimized.original_per_dimension == {}
    assert optimized.optimized_per_dimension == {}
    assert optimized.gap_report == _GAP_TEXT


async def test_retries_the_writer_once_when_the_variance_is_high() -> None:
    optimized = await _orchestrator(
        variance_score=0.1,
        variance_score_on_first_attempt=0.9,
    ).optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 2
    assert optimized.optimized_variance_score == 0.1


async def test_stops_retrying_at_the_attempt_cap() -> None:
    optimized = await LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(
            variance_score=0.9,
            audit_reasons=["first reason", "second reason", "third reason"],
        )
    ).optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == MAX_WRITER_ATTEMPTS
    assert optimized.original_variance_score == 0.8
    assert optimized.optimized_variance_score == 0.9
    assert not optimized.is_within_threshold()


async def test_stops_retrying_when_the_auditor_feedback_does_not_change() -> None:
    scorer = _FakeMatchScorer(
        [_score(90.0), _score(40.0), _score(40.0), _score(40.0)]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 2
    assert optimized.optimized_variance_score == 0.1


async def test_approves_with_a_more_permissive_threshold() -> None:
    optimized = await _orchestrator(
        variance_score=0.9,
        variance_threshold=0.95,
    ).optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    assert optimized.is_within_threshold()


async def test_the_writer_retry_receives_the_previous_cv_and_audit_reason() -> None:
    calls: list[tuple[AgentRole, str]] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            calls.append((role, prompt))
            return await super().complete(role, prompt)

    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1, variance_score_on_first_attempt=0.9)
    )

    await orchestrator.optimize(_candidate(), _job_description())

    writer_prompts = [prompt for role, prompt in calls if role is AgentRole.WRITER]
    assert len(writer_prompts) == 2
    assert _WRITER_TEXT in writer_prompts[1]
    assert "VARIANCE SCORE: 0.9" in writer_prompts[1]


async def test_indexes_cv_and_job_and_injects_rag_context_into_the_writer() -> None:
    prompts: list[tuple[AgentRole, str]] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append((role, prompt))
            return await super().complete(role, prompt)

    vector_store = _FakeVectorStore(
        [_rag_doc("contexto relevante para el writer")]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        vector_store=vector_store,
        rag_top_k=1,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    assert len(vector_store.indexed) == 1
    indexed = vector_store.indexed[0]
    assert [document.doc_type for document in indexed] == [
        "cv",
        "job_description",
    ]
    assert [document.section or document.category for document in indexed] == [
        "summary",
        "summary",
    ]
    assert all(document.owner_id for document in indexed)
    assert len(vector_store.queries) == 4
    assert [(query, limit) for query, limit, _ in vector_store.queries[:2]] == [
        (_GAP_TEXT, 1),
        (_JOB_TEXT, 1),
    ]
    assert vector_store.queries[2][1] == 1
    assert vector_store.queries[3][1] == 1
    assert vector_store.queries[0][2] == VectorFilters(
        doc_type="cv", owner_id=vector_store.indexed[0][0].owner_id
    )
    writer_prompts = [prompt for role, prompt in prompts if role is AgentRole.WRITER]
    assert writer_prompts
    assert all(
        "RAG context:\n[cv:experience] contexto relevante para el writer"
        in prompt
        for prompt in writer_prompts
    )


async def test_rag_failures_do_not_break_the_optimization() -> None:
    vector_store = _FakeVectorStore(fails=True)

    optimized = await LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        vector_store=vector_store,
    ).optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    assert optimized.content


async def test_runs_the_nodes_with_the_expected_dependencies() -> None:
    calls: list[tuple[AgentRole, str]] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            calls.append((role, prompt))
            return await super().complete(role, prompt)

    orchestrator = LangGraphOrchestratorAdapter(_Recorder(variance_score=0.1))

    await orchestrator.optimize(_candidate(), _job_description())

    extractor = next(
        (role, prompt)
        for role, prompt in calls
        if role is AgentRole.EXTRACTOR
    )
    analyzer = next(
        (role, prompt) for role, prompt in calls if role is AgentRole.ANALYZER
    )
    original_auditor = next(
        (role, prompt)
        for role, prompt in calls
        if (
            role is AgentRole.AUDITOR
            and "Original CV:" in prompt
            and "Optimized CV:" not in prompt
        )
    )
    writer = next(
        (role, prompt) for role, prompt in calls if role is AgentRole.WRITER
    )
    optimized_auditor = next(
        (role, prompt)
        for role, prompt in calls
        if role is AgentRole.AUDITOR and "Optimized CV:" in prompt
    )

    assert calls.index(extractor) < calls.index(analyzer)
    assert calls.index(extractor) < calls.index(writer)
    assert calls.index(analyzer) < calls.index(writer)
    assert calls.index(analyzer) < calls.index(original_auditor)
    assert calls.index(writer) < calls.index(optimized_auditor)

    assert _CV_TEXT in extractor[1]
    assert _JOB_TEXT in analyzer[1]
    assert _JOB_TEXT in original_auditor[1]
    assert _CV_TEXT in original_auditor[1]
    assert _JOB_TEXT in writer[1]
    assert _GAP_TEXT in writer[1]
    assert _JOB_TEXT in optimized_auditor[1]
    assert _GAP_TEXT in optimized_auditor[1]


async def test_extracts_candidate_and_job_concurrently() -> None:
    barrier = asyncio.Barrier(2)
    calls: list[tuple[AgentRole, str]] = []

    class _Concurrent(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            calls.append((role, prompt))
            is_candidate_extraction = (
                role is AgentRole.EXTRACTOR
                and prompt.startswith("Candidate CV:")
            )
            is_job_extraction = (
                role is AgentRole.EXTRACTOR
                and prompt.startswith("Job description:")
            )
            if is_candidate_extraction or is_job_extraction:
                await asyncio.wait_for(barrier.wait(), timeout=2)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer([_score(90.0), _score(90.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        _Concurrent(variance_score=0.1),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    job_extractions = [
        prompt
        for role, prompt in calls
        if role is AgentRole.EXTRACTOR
        and prompt.startswith("Job description:")
    ]
    assert len(job_extractions) == 1


async def test_the_original_audit_does_not_block_the_writer() -> None:
    barrier = asyncio.Barrier(2)

    class _Concurrent(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            is_original_audit = (
                role is AgentRole.AUDITOR
                and "Original CV:" in prompt
                and "Optimized CV:" not in prompt
            )
            if is_original_audit or role is AgentRole.WRITER:
                await asyncio.wait_for(barrier.wait(), timeout=2)
            return await super().complete(role, prompt)

    orchestrator = LangGraphOrchestratorAdapter(
        _Concurrent(variance_score=0.1)
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    assert optimized.original_variance_score == 0.8


async def test_audits_and_extracts_the_optimized_cv_concurrently() -> None:
    barrier = asyncio.Barrier(2)

    class _Concurrent(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            is_optimized_audit = (
                role is AgentRole.AUDITOR and "Optimized CV:" in prompt
            )
            is_optimized_extraction = (
                role is AgentRole.EXTRACTOR and "Optimized CV:" in prompt
            )
            if is_optimized_audit or is_optimized_extraction:
                await asyncio.wait_for(barrier.wait(), timeout=2)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer([_score(90.0), _score(90.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        _Concurrent(variance_score=0.1),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    assert optimized.optimized_variance_score == 0.1


async def test_the_original_cv_is_audited_once_before_writing() -> None:
    calls: list[tuple[AgentRole, str]] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            calls.append((role, prompt))
            return await super().complete(role, prompt)

    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(
            variance_score=0.1,
            variance_score_on_first_attempt=0.9,
            original_variance_score=0.7,
        )
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    original_audits = [
        prompt
        for role, prompt in calls
        if (
            role is AgentRole.AUDITOR
            and "Original CV:" in prompt
            and "Optimized CV:" not in prompt
        )
    ]
    optimized_audits = [
        prompt
        for role, prompt in calls
        if role is AgentRole.AUDITOR and "Optimized CV:" in prompt
    ]
    assert len(original_audits) == 1
    assert len(optimized_audits) == 2
    assert optimized.original_variance_score == 0.7


async def test_rejects_an_audit_without_a_numeric_score() -> None:
    class _NoScore(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            if role is AgentRole.AUDITOR:
                return "I cannot tell"
            return await super().complete(role, prompt)

    orchestrator = LangGraphOrchestratorAdapter(_NoScore(variance_score=0.1))

    with pytest.raises(InvalidUploadError):
        await orchestrator.optimize(_candidate(), _job_description())


def test_parses_a_pure_json_audit() -> None:
    assert parse_variance_score('{"variance_score": 0.4, "reason": "ok"}') == 0.4


def test_parses_a_json_audit_wrapped_in_markdown_fences() -> None:
    audit = '```json\n{"variance_score": 0.2, "reason": "close enough"}\n```'

    assert parse_variance_score(audit) == 0.2


def test_falls_back_to_a_free_float_when_there_is_no_json() -> None:
    assert parse_variance_score("Variance below 0.20") == 0.2


def test_parses_a_integer_score_in_json() -> None:
    assert parse_variance_score('{"variance_score": 1}') == 1.0


def test_rejects_an_audit_without_any_numeric_score() -> None:
    with pytest.raises(InvalidUploadError):
        parse_variance_score("I cannot tell")


def test_does_not_use_the_gap_as_factual_drift() -> None:
    audit = '{"gap_score": 0.05, "reason": "sin carencias"}'

    assert parse_gap_score(audit) == 0.05
    assert parse_variance_score(audit) == 1.0


def test_ignores_boolean_scores() -> None:
    audit = '{"factual_drift_score": true, "gap_score": 0.4}'

    assert parse_variance_score(audit) == 1.0
    assert parse_gap_score(audit) == 0.4


def test_parses_the_reason_from_a_json_audit() -> None:
    audit = '{"variance_score": 0.4, "reason": "missing kubernetes"}'

    assert parse_audit_reason(audit) == "missing kubernetes"


def test_parses_the_structured_audit_signals() -> None:
    audit = (
        '{"factual_drift_score": 0.02, "gap_score": 0.7, '
        '"reason": "Faltan pruebas unitarias", '
        '"reason_items": ["Añade pruebas unitarias"], '
        '"missing_evidenced": ["python"], '
        '"missing_not_evidenced": ["Node.js"]}'
    )

    result = parse_audit_result(audit)

    assert result.variance_score == 0.02
    assert result.gap_score == 0.7
    assert result.reason_items == ("Añade pruebas unitarias",)
    assert result.missing_evidenced == ("python",)
    assert result.missing_not_evidenced == ("Node.js",)
    assert result.signature == (
        "v=0.02|g=0.70|añade pruebas unitarias|python|node.js"
    )
    assert parse_variance_score(audit) == 0.02
    assert parse_gap_score(audit) == 0.7


def test_parses_unsupported_claims_and_unbridgeable_gaps() -> None:
    audit = json.dumps(
        {
            "factual_drift_score": 0.2,
            "gap_score": 0.6,
            "reason": "revisar evidencia",
            "unsupported_claims": ["AWS certificada"],
            "unbridgeable_gaps": ["10 años como piloto"],
        }
    )

    result = parse_audit_result(audit)

    assert result.unsupported_claims == ("AWS certificada",)
    assert result.unbridgeable_gaps == ("10 años como piloto",)
    assert result.missing_not_evidenced == ("10 años como piloto",)
    assert result.reason_items[0].startswith("Eliminar afirmación no soportada")


def test_uses_the_same_score_for_both_signals_in_a_legacy_audit() -> None:
    assert parse_gap_score("VARIANCE SCORE: 0.35") == 0.35


def test_falls_back_to_the_raw_audit_as_reason() -> None:
    assert parse_audit_reason("Variance below 0.20") == "Variance below 0.20"


def test_writer_prompt_forbids_unsupported_lexical_inventions() -> None:
    orchestrator = _orchestrator()

    prompt = orchestrator._writer_prompt(  # noqa: SLF001
        SharedState(
            candidate_cv_text=_CV_TEXT,
            job_description_text=_JOB_TEXT,
        ),
        "",
    )

    assert "[Verbo] + [Keyword exacta del JD]" in prompt
    assert "logros cuantificables" in prompt.lower()
    assert "experience y projects" in prompt.lower()
    assert "impacto medible" in prompt.lower()
    assert "no inventes" in prompt.lower()
    assert "cifras" in prompt.lower()
    assert "porcentajes" in prompt.lower()
    assert "métricas" in prompt.lower()
    assert "sin fabricar números" in prompt.lower()


def test_prefers_higher_ic_among_variance_valid_attempts() -> None:
    assert _is_better_version(
        _score(51.21),
        candidate_variance=0.2,
        candidate_gap=0.5,
        best_ic=47.02,
        best_variance=0.1,
        best_gap=0.1,
        ic_target=65.0,
        variance_threshold=0.35,
    )
    assert not _is_better_version(
        _score(47.02),
        candidate_variance=0.1,
        candidate_gap=0.1,
        best_ic=51.21,
        best_variance=0.2,
        best_gap=0.5,
        ic_target=65.0,
        variance_threshold=0.35,
    )


def test_prefers_a_valid_attempt_over_an_invalid_one() -> None:
    assert _is_better_version(
        _score(40.0),
        candidate_variance=0.35,
        candidate_gap=0.5,
        best_ic=80.0,
        best_variance=0.36,
        best_gap=0.1,
        ic_target=65.0,
        variance_threshold=0.35,
    )


def test_falls_back_to_lower_variance_when_all_attempts_are_invalid() -> None:
    assert _is_better_version(
        _score(40.0),
        candidate_variance=0.5,
        candidate_gap=0.5,
        best_ic=80.0,
        best_variance=0.7,
        best_gap=0.1,
        ic_target=65.0,
        variance_threshold=0.35,
    )
    assert _is_better_version(
        _score(45.0),
        candidate_variance=0.6,
        candidate_gap=0.5,
        best_ic=40.0,
        best_variance=0.6,
        best_gap=0.1,
        ic_target=65.0,
        variance_threshold=0.35,
    )


def test_parses_a_full_semantic_profile() -> None:
    extractor_output = (
        '{"summary": "Backend engineer", "technical_skills": "python", '
        '"experience": "3 years", "education": "CS degree", '
        '"certifications": "AWS", "languages": "english"}'
    )

    profile = parse_semantic_profile(extractor_output)

    assert profile == SemanticProfile(
        summary="Backend engineer",
        technical_skills="python",
        experience="3 years",
        education="CS degree",
        certifications="AWS",
        languages="english",
    )
    assert profile.as_dimensions() == {
        "technical_skills": "python",
        "experience": "3 years",
        "education": "CS degree",
        "certifications": "AWS",
        "languages": "english",
    }


def test_parses_a_profile_wrapped_in_markdown_fences() -> None:
    extractor_output = (
        '```json\n{"summary": "Engineer", "technical_skills": "fastapi", '
        '"experience": "1 year"}\n```'
    )

    profile = parse_semantic_profile(extractor_output)

    assert profile.summary == "Engineer"
    assert profile.as_dimensions() == {
        "technical_skills": "fastapi",
        "experience": "1 year",
    }


def test_defaults_missing_dimensions_to_empty_strings() -> None:
    profile = parse_semantic_profile('{"summary": "Engineer"}')

    assert profile.summary == "Engineer"
    assert profile.as_dimensions() == {}


def test_normalizes_a_non_string_dimension_to_text() -> None:
    extractor_output = '{"summary": "Engineer", "technical_skills": ["python", "go"]}'

    profile = parse_semantic_profile(extractor_output)

    assert profile.technical_skills == "python; go"


def test_ignores_unknown_keys() -> None:
    extractor_output = (
        '{"summary": "Engineer", "technical_skills": "python", '
        '"favorite_color": "blue"}'
    )

    profile = parse_semantic_profile(extractor_output)

    assert profile.technical_skills == "python"


def test_parses_the_writer_sections() -> None:
    sections = parse_cv_sections(
        _writer_json(
            "Backend engineer",
            technical_skills="python",
            projects="cv-aligner",
        )
    )

    assert sections == CVSections(
        summary="Backend engineer",
        technical_skills="python",
        projects="cv-aligner",
    )


def test_parses_sections_wrapped_in_markdown_fences() -> None:
    sections = parse_cv_sections(
        f"```json\n{_writer_json('Engineer', languages='english')}\n```"
    )

    assert sections.summary == "Engineer"
    assert sections.languages == "english"


def test_rejects_writer_text_without_usable_sections() -> None:
    with pytest.raises(InvalidUploadError):
        parse_cv_sections("I cannot extract sections")


def test_rejects_text_without_any_usable_profile() -> None:
    with pytest.raises(InvalidUploadError):
        parse_semantic_profile("I cannot extract a profile")


async def test_approves_when_variance_and_ic_meet_the_targets() -> None:
    scorer = _FakeMatchScorer([_score(90.0), _score(90.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1
    assert optimized.optimized_variance_score == 0.1
    assert optimized.is_within_threshold()
    assert len(scorer.calls) == 2
    assert scorer.calls[0][0] == _CV_TEXT
    assert scorer.calls[1][0] == optimized.content
    assert scorer.calls[0][2] == {
        "technical_skills": "python, fastapi",
        "experience": "backend engineering",
    }


async def test_stops_retrying_when_the_ic_gain_is_below_half_a_point() -> None:
    scorer = _FakeMatchScorer([_score(90.0), _score(50.0), _score(50.0), _score(50.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(
            variance_score=0.1,
            audit_reasons=["ic gap 1", "ic gap 2", "ic gap 3"],
        ),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 2
    assert len(scorer.calls) == 3


async def test_keeps_retrying_when_the_ic_gain_is_meaningful() -> None:
    scorer = _FakeMatchScorer(
        [_score(90.0), _score(50.0), _score(60.0), _score(70.0)]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(
            variance_score=0.9,
            audit_reasons=["gap 1", "gap 2", "gap 3"],
        ),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == MAX_WRITER_ATTEMPTS
    assert optimized.optimized_ic == 70.0


async def test_respects_a_custom_ic_target() -> None:
    scorer = _FakeMatchScorer([_score(90.0), _score(84.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        match_scorer=scorer,
        ic_target=80.0,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == 1


async def test_retries_when_the_variance_is_high_with_scoring_enabled() -> None:
    scorer = _FakeMatchScorer(
        [_score(90.0), _score(90.0), _score(90.0), _score(90.0)]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(
            variance_score=0.9,
            audit_reasons=["gap 1", "gap 2", "gap 3"],
        ),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.writer_attempts == MAX_WRITER_ATTEMPTS
    assert not optimized.is_within_threshold()


async def test_feeds_the_analyzer_with_the_baseline_scorecard() -> None:
    prompts: list[str] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer(
        [_score(90.0, per_dimension={"technical_skills": 0.42}), _score(90.0)]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        match_scorer=scorer,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    analysis_prompts = [
        prompt for prompt in prompts if "Baseline match (IC=" in prompt
    ]
    assert len(analysis_prompts) == 1
    analysis_prompt = analysis_prompts[0]
    assert "technical_skills: 0.420" in analysis_prompt
    assert "Prioriza cerrar las brechas" in analysis_prompt


async def test_scorecard_includes_requested_education_and_certifications() -> None:
    prompts: list[str] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer(
        [
            _score(
                90.0,
                per_dimension={
                    "education": 0.6,
                    "certifications": 0.0,
                },
            ),
            _score(90.0),
        ]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        match_scorer=scorer,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    analysis_prompt = next(
        prompt for prompt in prompts if "Baseline match (IC=" in prompt
    )
    assert "education: 0.600" in analysis_prompt
    assert "certifications: 0.000" in analysis_prompt


async def test_extracts_the_job_profile_with_an_extra_explorer_call() -> None:
    prompts: list[str] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer([_score(90.0), _score(90.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        match_scorer=scorer,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    assert len(prompts) == 7
    assert any(prompt == f"Job description:\n{_JOB_TEXT}" for prompt in prompts)
    assert any(prompt.startswith("Optimized CV:\n") for prompt in prompts)
    assert scorer.calls[0][3] == {
        "technical_skills": "python, fastapi",
        "experience": "backend engineering",
    }


async def test_tracks_the_best_version_while_retrying() -> None:
    scorer = _FakeMatchScorer([_score(90.0), _score(70.0), _score(90.0), _score(60.0)])
    stub = StubLLMAgentAdapter(
        variance_score=0.9,
        audit_reasons=["gap 1", "gap 2", "gap 3"],
        writer_outputs=[
            _writer_json("first version"),
            _writer_json("second version"),
            _writer_json("third version"),
        ],
    )
    orchestrator = LangGraphOrchestratorAdapter(stub, match_scorer=scorer)

    state = await orchestrator._graph.ainvoke(  # noqa: SLF001
        SharedState(
            candidate_cv_text=_CV_TEXT,
            job_description_text=_JOB_TEXT,
        )
    )

    assert state["writer_attempts"] == MAX_WRITER_ATTEMPTS
    assert state["best_ic"] == 90.0
    assert state["best_text"] == "Summary: second version"
    assert state["best_sections"] == CVSections(summary="second version")
    assert state["best_variance"] == 0.9
    assert state["best_ncos"] == 0.9
    assert state["best_ntfidf"] == 0.0
    assert state["best_neuc"] == 0.0


async def test_logs_labelled_baseline_and_optimized_metrics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    scorer = _FakeMatchScorer([_score(60.0), _score(90.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        match_scorer=scorer,
    )

    with caplog.at_level(logging.INFO):
        await orchestrator.optimize(_candidate(), _job_description())

    assert any(
        "Baseline metrics (original CV): ncos=0.6000" in message
        for message in caplog.messages
    )
    assert any(
        "Optimized metrics attempt 1: ncos=0.9000" in message
        for message in caplog.messages
    )
    assert any(
        "CV optimization finished" in message
        and "best(ncos=0.9" in message
        and "ic=90.0" in message
        for message in caplog.messages
    )


async def test_returns_the_best_effort_version_with_its_breakdown() -> None:
    scorer = _FakeMatchScorer(
        [
            _score(90.0),
            _score(70.0),
            _score(90.0, per_dimension={"technical_skills": 0.9}),
            _score(60.0),
        ]
    )
    stub = StubLLMAgentAdapter(
        variance_score=0.9,
        audit_reasons=["gap 1", "gap 2", "gap 3"],
        writer_outputs=[
            _writer_json("first version"),
            _writer_json("second version"),
            _writer_json("third version"),
        ],
    )
    orchestrator = LangGraphOrchestratorAdapter(stub, match_scorer=scorer)

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.content == "Summary: second version"
    assert optimized.optimized_sections == CVSections(summary="second version")
    assert optimized.optimized_variance_score == 0.9
    assert optimized.writer_attempts == MAX_WRITER_ATTEMPTS
    assert optimized.original_ic == 90.0
    assert optimized.optimized_ic == 90.0
    assert optimized.original_per_dimension == {}
    assert optimized.optimized_per_dimension == {"technical_skills": 0.9}
    assert optimized.gap_report == _GAP_TEXT


async def test_returns_the_ic_before_and_after_optimizing() -> None:
    scorer = _FakeMatchScorer(
        [
            _score(61.0, per_dimension={"technical_skills": 0.3}),
            _score(84.0, per_dimension={"technical_skills": 0.9}),
        ]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        StubLLMAgentAdapter(variance_score=0.1),
        match_scorer=scorer,
    )

    optimized = await orchestrator.optimize(_candidate(), _job_description())

    assert optimized.original_ic == 61.0
    assert optimized.optimized_ic == 84.0
    assert optimized.original_per_dimension == {"technical_skills": 0.3}
    assert optimized.optimized_per_dimension == {"technical_skills": 0.9}


async def test_discards_rag_documents_that_duplicate_the_cv_or_the_job() -> None:
    prompts: list[str] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    vector_store = _FakeVectorStore(
        [
            _rag_doc(_CV_TEXT, section="summary"),
            _rag_doc(
                _JOB_TEXT,
                doc_type="job_description",
                section="",
                category="summary",
            ),
            _rag_doc("contexto nuevo y relevante"),
        ]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        vector_store=vector_store,
        rag_top_k=3,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    writer_prompt = next(
        prompt for prompt in prompts if "RAG context:" in prompt
    )
    assert (
        "RAG context:\n[cv:experience] contexto nuevo y relevante\n"
        in writer_prompt
    )
    assert f"RAG context:\n{_CV_TEXT}" not in writer_prompt
    assert f"RAG context:\n{_JOB_TEXT}" not in writer_prompt


async def test_discards_sanitized_rag_documents_with_pii() -> None:
    prompts: list[str] = []
    cv_text = "Ana ana@example.com Python"
    job_text = "Contacto jobs@example.com Python"

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    vector_store = _FakeVectorStore(
        [
            _rag_doc(sanitize_report_text(cv_text), section="summary"),
            _rag_doc(
                sanitize_report_text(job_text),
                doc_type="job_description",
                section="",
                category="summary",
            ),
            _rag_doc("contexto nuevo y relevante"),
        ]
    )
    candidate = CandidateCV(
        metadata=UploadedFileMetadata.from_bytes(
            "cv.pdf",
            "application/pdf",
            b"%PDF-1.7 fake",
        ),
        raw_text=cv_text,
    )
    job_description = JobDescription(
        metadata=UploadedFileMetadata.from_job_description_bytes(
            "job.txt",
            "text/plain",
            b"fake spec",
        ),
        raw_text=job_text,
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        vector_store=vector_store,
        rag_top_k=3,
    )

    await orchestrator.optimize(candidate, job_description)

    writer_prompt = next(
        prompt for prompt in prompts if "RAG context:" in prompt
    )
    rag_section = writer_prompt.split("RAG context:\n", 1)[1].split(
        "\nGaps:\n", 1
    )[0]
    assert rag_section == "[cv:experience] contexto nuevo y relevante"


async def test_orders_the_scorecard_by_lowest_score_first() -> None:
    prompts: list[str] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append(prompt)
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer(
        [
            _score(
                90.0,
                per_dimension={
                    "technical_skills": 0.8,
                    "experience": 0.2,
                    "certifications": 0.5,
                },
            ),
            _score(90.0),
        ]
    )
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(variance_score=0.1),
        match_scorer=scorer,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    analysis_prompt = next(
        prompt for prompt in prompts if "Baseline match (IC=" in prompt
    )
    assert analysis_prompt.index("experience: 0.200") < analysis_prompt.index(
        "certifications: 0.500"
    )
    assert analysis_prompt.index(
        "certifications: 0.500"
    ) < analysis_prompt.index("technical_skills: 0.800")
    assert "IC objetivo: 65.00" in analysis_prompt


async def test_feeds_the_ic_breakdown_to_a_retrying_writer() -> None:
    prompts: list[tuple[AgentRole, str]] = []

    class _Recorder(StubLLMAgentAdapter):
        async def complete(self, role: AgentRole, prompt: str) -> str:
            prompts.append((role, prompt))
            return await super().complete(role, prompt)

    scorer = _FakeMatchScorer([_score(50.0), _score(60.0)])
    orchestrator = LangGraphOrchestratorAdapter(
        _Recorder(
            variance_score=0.9,
            audit_reasons=["primera carencia", "segunda carencia"],
        ),
        match_scorer=scorer,
    )

    await orchestrator.optimize(_candidate(), _job_description())

    writer_prompts = [prompt for role, prompt in prompts if role is AgentRole.WRITER]
    assert len(writer_prompts) >= 2
    assert "IC actual: 60.00 / objetivo 65.00" in writer_prompts[1]
    assert "Componentes: ncos=0.6000" in writer_prompts[1]
    assert "primera carencia" in writer_prompts[1]


async def test_logs_the_real_reason_for_a_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        await _orchestrator(variance_score=0.9).optimize(
            _candidate(),
            _job_description(),
        )

    assert any(
        "Retrying writer after attempt 1" in message
        and "variance=0.9 threshold=0.45 gap=0.7" in message
        for message in caplog.messages
    )
