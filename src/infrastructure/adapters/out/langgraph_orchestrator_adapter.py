import asyncio
import json
import logging
import re
import time

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort
from src.application.ports.out.match_scorer_port import MatchScorerPort
from src.application.ports.out.vector_store_port import VectorStorePort
from src.application.ports.out.workflow_orchestrator_port import (
    WorkflowOrchestratorPort,
)
from src.domain.audit_rules import (
    DEFAULT_IC_TARGET,
    MAX_VARIANCE_THRESHOLD,
    MAX_WRITER_ATTEMPTS,
    AuditDecision,
    evaluate_variance,
)
from src.domain.candidate_cv import CandidateCV
from src.domain.compatibility_score import CompatibilityScore
from src.domain.cv_sections import CVSections
from src.domain.errors import InvalidStructureError, InvalidUploadError
from src.domain.job_description import JobDescription
from src.domain.optimized_cv import OptimizedCV
from src.domain.semantic_profile import SemanticProfile
from src.domain.shared_state import SharedState

logger = logging.getLogger(__name__)

_RETRY = "retry"
_APPROVE = "approve"
_JSON_OBJECT_PATTERN = re.compile(r"\{[^{}]*\}")


def parse_variance_score(audit: str) -> float:
    structured = _extract_variance_score_from_json(audit)
    if structured is not None:
        return structured
    for token in audit.replace(",", ".").split():
        try:
            return float(token)
        except ValueError:
            continue
    raise InvalidUploadError("The auditor did not return a numeric variance score.")


def parse_audit_reason(audit: str) -> str:
    payload = _extract_json_payload(audit)
    if payload is not None:
        reason = payload.get("reason")
        if isinstance(reason, str):
            return reason
    return audit.strip()


def _extract_variance_score_from_json(audit: str) -> float | None:
    payload = _extract_json_payload(audit)
    if payload is None:
        return None
    value = payload.get("variance_score")
    if not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _extract_json_payload(audit: str) -> dict[str, object] | None:
    match = _JSON_OBJECT_PATTERN.search(audit)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def parse_cv_sections(text: str) -> CVSections:
    try:
        return CVSections.from_json_text(text)
    except InvalidStructureError as exc:
        raise InvalidUploadError(str(exc)) from exc


def parse_semantic_profile(text: str) -> SemanticProfile:
    profile = _extract_semantic_profile_from_json(text)
    if profile is None:
        raise InvalidUploadError(
            "The extractor did not return a valid JSON semantic profile."
        )
    return profile


def _extract_semantic_profile_from_json(text: str) -> SemanticProfile | None:
    match = _JSON_OBJECT_PATTERN.search(text)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    profile = SemanticProfile(
        summary=_as_text(payload.get("summary")),
        technical_skills=_as_text(payload.get("technical_skills")),
        experience=_as_text(payload.get("experience")),
        education=_as_text(payload.get("education")),
        certifications=_as_text(payload.get("certifications")),
        languages=_as_text(payload.get("languages")),
    )
    if not (profile.summary.strip() or profile.as_dimensions()):
        return None
    return profile


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def _build_analyzer_prompt(
    state: SharedState,
    baseline_match: CompatibilityScore,
) -> str:
    scorecard = "\n".join(
        f"- {dimension}: {score:.3f}"
        for dimension, score in sorted(baseline_match.per_dimension.items())
    )
    return (
        f"Job description:\n{state.job_description_text}\n"
        f"Profile:\n{state.extracted_profile}\n"
        f"Baseline match (IC={baseline_match.ic:.3f}):\n"
        f"{scorecard}\n"
        "Prioriza cerrar las brechas en las dimensiones con menor similitud."
    )


class LangGraphOrchestratorAdapter(WorkflowOrchestratorPort):
    def __init__(
        self,
        llm_agent: LLMAgentPort,
        variance_threshold: float = MAX_VARIANCE_THRESHOLD,
        match_scorer: MatchScorerPort | None = None,
        ic_target: float = DEFAULT_IC_TARGET,
        vector_store: VectorStorePort | None = None,
        rag_top_k: int = 3,
    ) -> None:
        self._llm_agent = llm_agent
        self._match_scorer = match_scorer
        self._ic_target = ic_target
        self._variance_threshold = variance_threshold
        self._vector_store = vector_store
        self._rag_top_k = rag_top_k
        self._graph: CompiledStateGraph[SharedState] = self._build_graph()

    async def optimize(
        self,
        candidate: CandidateCV,
        job_description: JobDescription,
    ) -> OptimizedCV:
        started_at = time.perf_counter()
        final_state = await self._graph.ainvoke(
            SharedState(
                candidate_cv_text=candidate.raw_text,
                job_description_text=job_description.raw_text,
            )
        )

        baseline_match = final_state["baseline_match"]
        original_ic = baseline_match.ic if baseline_match is not None else None
        original_per_dimension = (
            baseline_match.per_dimension
            if baseline_match is not None
            else {}
        )
        if final_state["best_text"]:
            optimized = OptimizedCV(
                content=final_state["best_text"],
                original_variance_score=final_state["original_variance_score"],
                optimized_variance_score=final_state["best_variance"],
                writer_attempts=final_state["writer_attempts"],
                variance_threshold=self._variance_threshold,
                original_ic=original_ic,
                optimized_ic=final_state["best_ic"],
                original_per_dimension=original_per_dimension,
                optimized_per_dimension=final_state["best_per_dimension"],
                gap_report=final_state["gap_analysis"],
                optimized_sections=final_state["best_sections"],
            )
        else:
            optimized = OptimizedCV(
                content=final_state["optimized_text"],
                original_variance_score=final_state["original_variance_score"],
                optimized_variance_score=final_state["optimized_variance_score"],
                writer_attempts=final_state["writer_attempts"],
                variance_threshold=self._variance_threshold,
                original_ic=original_ic,
                original_per_dimension=original_per_dimension,
                gap_report=final_state["gap_analysis"],
                optimized_sections=final_state["optimized_sections"],
            )
        if baseline_match is not None:
            original_ncos: float | None = baseline_match.ncos
            original_ntfidf: float | None = baseline_match.ntfidf
            original_neuc: float | None = baseline_match.neuc
            best_ncos: float | None = final_state["best_ncos"]
            best_ntfidf: float | None = final_state["best_ntfidf"]
            best_neuc: float | None = final_state["best_neuc"]
        else:
            original_ncos = original_ntfidf = original_neuc = None
            best_ncos = best_ntfidf = best_neuc = None
        logger.info(
            "CV optimization finished: original_variance=%s "
            "optimized_variance=%s attempts=%s within_threshold=%s "
            "original(ncos=%s ntfidf=%s neuc=%s ic=%s) "
            "best(ncos=%s ntfidf=%s neuc=%s ic=%s) duration=%.3fs",
            optimized.original_variance_score,
            optimized.optimized_variance_score,
            optimized.writer_attempts,
            optimized.is_within_threshold(),
            original_ncos,
            original_ntfidf,
            original_neuc,
            optimized.original_ic,
            best_ncos,
            best_ntfidf,
            best_neuc,
            optimized.optimized_ic,
            time.perf_counter() - started_at,
        )
        return optimized

    def _build_graph(self) -> CompiledStateGraph[SharedState]:
        graph: StateGraph[SharedState] = StateGraph(SharedState)
        graph.add_node("indexer", self._indexer)
        graph.add_node("extractor", self._extractor)
        graph.add_node("job_extractor", self._job_extractor)
        graph.add_node("analyzer", self._analyzer)
        graph.add_node("original_auditor", self._original_auditor)
        graph.add_node("writer", self._writer)
        graph.add_node("auditor", self._auditor)
        graph.add_node("finalizer", self._finalizer)

        graph.add_edge(START, "indexer")
        graph.add_edge(START, "extractor")
        graph.add_edge(START, "job_extractor")
        graph.add_edge(["extractor", "job_extractor"], "analyzer")
        graph.add_edge("analyzer", "writer")
        graph.add_edge("analyzer", "original_auditor")
        graph.add_edge("writer", "auditor")
        graph.add_edge("original_auditor", "finalizer")
        graph.add_conditional_edges(
            "auditor",
            self._route_after_audit,
            {_RETRY: "writer", _APPROVE: "finalizer"},
        )
        graph.add_edge("finalizer", END)

        return graph.compile()

    async def _indexer(self, state: SharedState) -> dict[str, object]:
        if self._vector_store is None:
            return {}
        try:
            await self._vector_store.upsert(
                [state.candidate_cv_text, state.job_description_text]
            )
        except Exception as exc:
            logger.warning("RAG indexing failed: %s", exc)
        return {}

    async def _extractor(self, state: SharedState) -> dict[str, object]:
        profile = await self._llm_agent.complete(
            AgentRole.EXTRACTOR,
            f"Candidate CV:\n{state.candidate_cv_text}",
        )
        if self._match_scorer is None:
            return {"extracted_profile": profile}
        return {
            "extracted_profile": profile,
            "candidate_profile": parse_semantic_profile(profile),
        }

    async def _job_extractor(self, state: SharedState) -> dict[str, object]:
        if self._match_scorer is None:
            return {}
        started_at = time.perf_counter()
        profile = parse_semantic_profile(
            await self._llm_agent.complete(
                AgentRole.EXTRACTOR,
                f"Job description:\n{state.job_description_text}",
            )
        )
        logger.info(
            "Job profile extraction finished in %.3fs",
            time.perf_counter() - started_at,
        )
        return {"job_profile": profile}

    async def _analyzer(self, state: SharedState) -> dict[str, object]:
        if self._match_scorer is None:
            analysis = await self._llm_agent.complete(
                AgentRole.ANALYZER,
                f"Job description:\n{state.job_description_text}\n"
                f"Profile:\n{state.extracted_profile}",
            )
            return {"gap_analysis": analysis}

        started_at = time.perf_counter()
        baseline_match = await self._match_scorer.match(
            candidate_text=state.candidate_cv_text,
            job_text=state.job_description_text,
            candidate_dimensions=state.candidate_profile.as_dimensions()
            if state.candidate_profile is not None
            else {},
            job_dimensions=state.job_profile.as_dimensions()
            if state.job_profile is not None
            else {},
        )
        logger.info(
            "Baseline metrics (original CV): ncos=%.4f ntfidf=%.4f "
            "neuc=%.4f ic=%.2f",
            baseline_match.ncos,
            baseline_match.ntfidf,
            baseline_match.neuc,
            baseline_match.ic,
        )
        analysis = await self._llm_agent.complete(
            AgentRole.ANALYZER,
            _build_analyzer_prompt(state, baseline_match),
        )
        logger.info(
            "Baseline matching and analysis finished in %.3fs",
            time.perf_counter() - started_at,
        )
        return {
            "gap_analysis": analysis,
            "baseline_match": baseline_match,
        }

    async def _original_auditor(self, state: SharedState) -> dict[str, object]:
        audit = await self._llm_agent.complete(
            AgentRole.AUDITOR,
            f"Job description:\n{state.job_description_text}\n"
            f"Original CV:\n{state.candidate_cv_text}",
        )
        original_variance_score = parse_variance_score(audit)
        logger.info(
            "Original CV audit: variance=%s reason=%s",
            original_variance_score,
            parse_audit_reason(audit),
        )
        return {"original_variance_score": original_variance_score}

    async def _finalizer(self, state: SharedState) -> dict[str, object]:
        return {}

    async def _writer(self, state: SharedState) -> dict[str, object]:
        started_at = time.perf_counter()
        rag_context = ""
        if self._vector_store is not None:
            try:
                documents = await self._vector_store.retrieve(
                    state.job_description_text,
                    self._rag_top_k,
                )
            except Exception as exc:
                logger.warning("RAG retrieval failed: %s", exc)
                documents = []
            rag_context = "\n".join(documents)
        prompt = self._writer_prompt(state, rag_context)
        output = await self._llm_agent.complete(
            AgentRole.WRITER,
            prompt,
        )
        optimized_sections = parse_cv_sections(output)
        attempt = state.writer_attempts + 1
        logger.info(
            "Writer attempt %s finished in %.3fs",
            attempt,
            time.perf_counter() - started_at,
        )
        return {
            "optimized_text": optimized_sections.to_text(),
            "optimized_sections": optimized_sections,
            "writer_attempts": attempt,
            "rag_context": rag_context,
        }

    @staticmethod
    def _rag_prompt_section(rag_context: str) -> str:
        if not rag_context:
            return ""
        return f"RAG context:\n{rag_context}\n"

    def _writer_prompt(self, state: SharedState, rag_context: str = "") -> str:
        schema = (
            "Responde únicamente con un JSON que contenga las llaves "
            "summary, technical_skills, experience, projects, education, "
            "certifications y languages. Cada valor debe ser texto.\n"
        )
        rag_section = self._rag_prompt_section(rag_context)
        if not state.optimized_text:
            return (
                f"{schema}"
                f"Job description:\n{state.job_description_text}\n"
                f"{rag_section}"
                f"Gaps:\n{state.gap_analysis}\n"
                f"CV:\n{state.candidate_cv_text}"
            )
        previous_sections = json.dumps(
            state.optimized_sections.to_dict(),
            ensure_ascii=False,
        )
        return (
            f"{schema}"
            f"Job description:\n{state.job_description_text}\n"
            f"{rag_section}"
            f"Gaps:\n{state.gap_analysis}\n"
            f"Previous optimized CV:\n{state.optimized_text}\n"
            f"Previous optimized sections (JSON):\n{previous_sections}\n"
            f"Auditor feedback (variance {state.optimized_variance_score}):\n"
            f"{state.audit_reason}\n"
            "Corrige específicamente las carencias señaladas por el auditor "
            "en el CV optimizado anterior, sin inventar experiencia ni "
            "habilidades.\n"
            f"Original CV:\n{state.candidate_cv_text}"
        )

    async def _auditor(self, state: SharedState) -> dict[str, object]:
        started_at = time.perf_counter()
        audit_prompt = (
            f"Job description:\n{state.job_description_text}\n"
            f"Gaps:\n{state.gap_analysis}\n"
            f"Optimized CV:\n{state.optimized_text}"
        )
        if self._match_scorer is None:
            audit = await self._llm_agent.complete(
                AgentRole.AUDITOR,
                audit_prompt,
            )
            optimized_profile_text = None
        else:
            audit, optimized_profile_text = await asyncio.gather(
                self._llm_agent.complete(AgentRole.AUDITOR, audit_prompt),
                self._llm_agent.complete(
                    AgentRole.EXTRACTOR,
                    f"Optimized CV:\n{state.optimized_text}",
                ),
            )
        optimized_variance_score = parse_variance_score(audit)
        audit_reason = parse_audit_reason(audit)
        logger.info(
            "Auditor attempt %s: variance=%s reason=%s duration=%.3fs",
            state.writer_attempts,
            optimized_variance_score,
            audit_reason,
            time.perf_counter() - started_at,
        )
        updates: dict[str, object] = {
            "optimized_variance_score": optimized_variance_score,
            "audit_reason": audit_reason,
        }
        if self._match_scorer is None or optimized_profile_text is None:
            return updates

        candidate_profile = parse_semantic_profile(optimized_profile_text)
        optimized_match = await self._match_scorer.match(
            candidate_text=state.optimized_text,
            job_text=state.job_description_text,
            candidate_dimensions=candidate_profile.as_dimensions(),
            job_dimensions=state.job_profile.as_dimensions()
            if state.job_profile is not None
            else {},
        )
        updates["optimized_match"] = optimized_match
        logger.info(
            "Optimized metrics attempt %s: ncos=%.4f ntfidf=%.4f "
            "neuc=%.4f ic=%.2f",
            state.writer_attempts,
            optimized_match.ncos,
            optimized_match.ntfidf,
            optimized_match.neuc,
            optimized_match.ic,
        )
        if state.best_text == "" or optimized_match.ic > state.best_ic:
            updates["best_text"] = state.optimized_text
            updates["best_sections"] = state.optimized_sections
            updates["best_ic"] = optimized_match.ic
            updates["best_variance"] = optimized_variance_score
            updates["best_ncos"] = optimized_match.ncos
            updates["best_ntfidf"] = optimized_match.ntfidf
            updates["best_neuc"] = optimized_match.neuc
            updates["best_per_dimension"] = optimized_match.per_dimension
        return updates

    def _route_after_audit(self, state: SharedState) -> str:
        decision = evaluate_variance(
            state.optimized_variance_score,
            self._variance_threshold,
        )
        match_approved = (
            self._match_scorer is None
            or (
                state.optimized_match is not None
                and state.optimized_match.ic >= self._ic_target
            )
        )
        if (
            (decision is AuditDecision.RETRY or not match_approved)
            and state.writer_attempts < MAX_WRITER_ATTEMPTS
        ):
            logger.warning(
                "Variance %s above threshold %s after attempt %s: retrying "
                "the writer.",
                state.optimized_variance_score,
                self._variance_threshold,
                state.writer_attempts,
            )
            return _RETRY
        return _APPROVE
