import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort
from src.application.ports.out.match_scorer_port import MatchScorerPort
from src.application.ports.out.vector_store_port import VectorStorePort
from src.application.ports.out.workflow_orchestrator_port import (
    WorkflowOrchestratorPort,
)
from src.domain.audit_result import AuditResult
from src.domain.audit_rules import (
    DEFAULT_IC_TARGET,
    MAX_VARIANCE_THRESHOLD,
    MAX_WRITER_ATTEMPTS,
    AuditDecision,
    evaluate_variance,
)
from src.domain.candidate_cv import CandidateCV
from src.domain.compatibility_metrics import (
    DEFAULT_COMPATIBILITY_WEIGHTS,
    CompatibilityWeights,
)
from src.domain.compatibility_score import CompatibilityScore
from src.domain.cv_sections import CVSections
from src.domain.document_chunker import chunk_cv, chunk_job_description
from src.domain.errors import InvalidStructureError, InvalidUploadError
from src.domain.job_description import JobDescription
from src.domain.optimized_cv import OptimizedCV
from src.domain.semantic_profile import SemanticProfile
from src.domain.shared_state import SharedState
from src.domain.text_cleaning import sanitize_report_text
from src.domain.vector_document import VectorDocument, VectorFilters

logger = logging.getLogger(__name__)

_RETRY = "retry"
_APPROVE = "approve"
_JSON_OBJECT_PATTERN = re.compile(r"\{[^{}]*\}")


def parse_audit_result(audit: str) -> AuditResult:
    payload = _extract_json_payload(audit)
    if payload is None:
        score = _first_float(audit)
        return AuditResult(
            variance_score=score,
            gap_score=score,
            reason=audit.strip(),
        )

    variance = _score_from_payload(
        payload,
        ("factual_drift_score", "variance_score"),
    )
    gap = _score_from_payload(payload, ("gap_score", "variance_score"))
    if variance is None:
        variance = 1.0
    if gap is None:
        gap = _first_float(audit)

    reason = payload.get("reason")
    reason_items = _string_tuple(payload.get("reason_items"))
    unsupported_claims = _string_tuple(payload.get("unsupported_claims"))
    unbridgeable_gaps = _string_tuple(payload.get("unbridgeable_gaps"))
    if unsupported_claims and not reason_items:
        reason_items = tuple(
            f"Eliminar afirmación no soportada: {item}"
            for item in unsupported_claims
        )
    missing_not_evidenced = _string_tuple(
        payload.get("missing_not_evidenced")
    )
    if not missing_not_evidenced:
        missing_not_evidenced = unbridgeable_gaps
    return AuditResult(
        variance_score=variance,
        gap_score=gap,
        reason=reason.strip() if isinstance(reason, str) else "",
        reason_items=reason_items,
        missing_evidenced=_string_tuple(payload.get("missing_evidenced")),
        missing_not_evidenced=missing_not_evidenced,
        unsupported_claims=unsupported_claims,
        unbridgeable_gaps=unbridgeable_gaps,
    )


def parse_variance_score(audit: str) -> float:
    return parse_audit_result(audit).variance_score


def parse_gap_score(audit: str) -> float:
    return parse_audit_result(audit).gap_score


def parse_audit_reason(audit: str) -> str:
    result = parse_audit_result(audit)
    if result.reason:
        return result.reason
    if result.reason_items:
        return "; ".join(result.reason_items)
    return audit.strip()


def _score_from_payload(
    payload: dict[str, object],
    keys: tuple[str, ...],
) -> float | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        try:
            return float(value)
        except ValueError:
            continue
    return None


def _first_float(text: str) -> float:
    for token in text.replace(",", ".").split():
        try:
            return float(token)
        except ValueError:
            continue
    raise InvalidUploadError("The auditor did not return a numeric score.")


def _string_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(
            item.strip()
            for item in (str(entry) for entry in value)
            if item.strip()
        )
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    return ()


def _safe_reason(text: str) -> str:
    return sanitize_report_text(text)[:200]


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


def _format_match_breakdown(
    match: CompatibilityScore,
    weights: CompatibilityWeights,
) -> str:
    return (
        f"ncos={match.ncos:.4f} ({match.ncos * weights.ncos * 100:.2f} pts), "
        f"ntfidf={match.ntfidf:.4f} "
        f"({match.ntfidf * weights.ntfidf * 100:.2f} pts), "
        f"neuc={match.neuc:.4f} ({match.neuc * weights.neuc * 100:.2f} pts)"
    )


def _build_analyzer_prompt(
    state: SharedState,
    baseline_match: CompatibilityScore,
    weights: CompatibilityWeights,
    ic_target: float,
) -> str:
    scorecard = "\n".join(
        f"- {dimension}: {score:.3f}"
        for dimension, score in sorted(
            baseline_match.per_dimension.items(),
            key=lambda item: (item[1], item[0]),
        )
    )
    return (
        f"Job description:\n{state.job_description_text}\n"
        f"Profile:\n{state.extracted_profile}\n"
        f"Baseline match (IC={baseline_match.ic:.3f}):\n"
        f"{scorecard}\n"
        f"Componentes: {_format_match_breakdown(baseline_match, weights)}.\n"
        f"IC objetivo: {ic_target:.2f}.\n"
        "Prioriza cerrar las brechas en las dimensiones con menor similitud."
    )


def _format_dimension_movement(
    dimension: str,
    baseline: CompatibilityScore,
    current: CompatibilityScore,
) -> str:
    before = baseline.per_dimension.get(dimension, 0.0)
    after = current.per_dimension.get(dimension, 0.0)
    return f"- {dimension}: {before:.3f} -> {after:.3f} ({after - before:+.3f})"


def _build_writer_metrics_section(
    state: SharedState,
    weights: CompatibilityWeights,
    ic_target: float,
) -> str:
    baseline = state.baseline_match
    if baseline is None:
        return ""

    current = state.optimized_match
    if current is None:
        return (
            f"IC baseline: {baseline.ic:.2f} / objetivo {ic_target:.2f}.\n"
            f"Componentes: {_format_match_breakdown(baseline, weights)}.\n"
            "Prioriza las dimensiones con menor similitud."
        )

    dimensions = sorted(
        set(baseline.per_dimension) | set(current.per_dimension),
        key=lambda dimension: (
            current.per_dimension.get(dimension, 0.0),
            dimension,
        ),
    )
    movements = "\n".join(
        _format_dimension_movement(dimension, baseline, current)
        for dimension in dimensions
    )
    return (
        f"IC actual: {current.ic:.2f} / objetivo {ic_target:.2f} "
        f"(baseline {baseline.ic:.2f}, delta {current.ic - baseline.ic:+.2f}).\n"
        f"Componentes: {_format_match_breakdown(current, weights)}.\n"
        f"Dimensiones (baseline -> actual):\n{movements}\n"
        "Prioriza las dimensiones con menor valor y delta negativo."
    )


def _is_better_version(
    candidate: CompatibilityScore,
    candidate_variance: float,
    candidate_gap: float,
    best_ic: float,
    best_variance: float,
    best_gap: float,
    ic_target: float,
    variance_threshold: float,
) -> bool:
    del candidate_gap, best_gap, ic_target
    candidate_valid = candidate_variance <= variance_threshold
    best_valid = best_variance <= variance_threshold
    if candidate_valid != best_valid:
        return candidate_valid
    if candidate_valid and best_valid:
        return candidate.ic > best_ic
    if candidate_variance != best_variance:
        return candidate_variance < best_variance
    return candidate.ic > best_ic


class LangGraphOrchestratorAdapter(WorkflowOrchestratorPort):
    def __init__(
        self,
        llm_agent: LLMAgentPort,
        variance_threshold: float = MAX_VARIANCE_THRESHOLD,
        match_scorer: MatchScorerPort | None = None,
        ic_target: float = DEFAULT_IC_TARGET,
        vector_store: VectorStorePort | None = None,
        rag_top_k: int = 3,
        ic_weights: CompatibilityWeights = DEFAULT_COMPATIBILITY_WEIGHTS,
    ) -> None:
        self._llm_agent = llm_agent
        self._match_scorer = match_scorer
        self._ic_target = ic_target
        self._variance_threshold = variance_threshold
        self._vector_store = vector_store
        self._rag_top_k = rag_top_k
        self._ic_weights = ic_weights
        self._graph: CompiledStateGraph[SharedState] = self._build_graph()

    async def optimize(
        self,
        candidate: CandidateCV,
        job_description: JobDescription,
        cv_id: str | None = None,
    ) -> OptimizedCV:
        started_at = time.perf_counter()
        final_state = await self._graph.ainvoke(
            SharedState(
                candidate_cv_text=candidate.raw_text,
                job_description_text=job_description.raw_text,
                cv_id=cv_id or candidate.metadata.sha256,
                job_id=job_description.metadata.sha256,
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
                ic_target=self._ic_target,
                original_gap_score=final_state["original_gap_score"],
                optimized_gap_score=final_state["best_gap_score"],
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
                ic_target=self._ic_target,
                original_gap_score=final_state["original_gap_score"],
                optimized_gap_score=final_state["optimized_gap_score"],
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
            "optimized_variance=%s original_gap=%s optimized_gap=%s "
            "ic_target=%s attempts=%s within_threshold=%s "
            "original(ncos=%s ntfidf=%s neuc=%s ic=%s) "
            "best(ncos=%s ntfidf=%s neuc=%s ic=%s) duration=%.3fs",
            optimized.original_variance_score,
            optimized.optimized_variance_score,
            optimized.original_gap_score,
            optimized.optimized_gap_score,
            self._ic_target,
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
        graph.add_edge(["indexer", "analyzer"], "writer")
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
                [
                    *chunk_cv(state.cv_id, state.candidate_cv_text),
                    *chunk_job_description(
                        state.job_id, state.job_description_text
                    ),
                ]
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
            "neuc=%.4f ic=%.2f target=%.2f",
            baseline_match.ncos,
            baseline_match.ntfidf,
            baseline_match.neuc,
            baseline_match.ic,
            self._ic_target,
        )
        analysis = await self._llm_agent.complete(
            AgentRole.ANALYZER,
            _build_analyzer_prompt(
                state,
                baseline_match,
                self._ic_weights,
                self._ic_target,
            ),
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
        result = parse_audit_result(audit)
        logger.info(
            "Original CV audit: variance=%s gap=%s reason=%s",
            result.variance_score,
            result.gap_score,
            result.reason or "; ".join(result.reason_items),
        )
        return {
            "original_variance_score": result.variance_score,
            "original_gap_score": result.gap_score,
        }

    async def _finalizer(self, state: SharedState) -> dict[str, object]:
        return {}

    async def _writer(self, state: SharedState) -> dict[str, object]:
        started_at = time.perf_counter()
        rag_documents = await self._retrieve_rag_documents(
            state,
            state.gap_analysis or state.optimized_text or state.candidate_cv_text,
        )
        rag_context = self._render_rag_context(rag_documents)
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

    async def _retrieve_rag_documents(
        self,
        state: SharedState,
        query: str,
    ) -> list[VectorDocument]:
        if self._vector_store is None:
            return []
        try:
            cv_documents, jd_documents = await asyncio.gather(
                self._vector_store.retrieve(
                    query,
                    self._rag_top_k,
                    VectorFilters(doc_type="cv", owner_id=state.cv_id),
                ),
                self._vector_store.retrieve(
                    state.job_description_text,
                    self._rag_top_k,
                    VectorFilters(
                        doc_type="job_description", owner_id=state.job_id
                    ),
                ),
            )
        except Exception as exc:
            logger.warning("RAG retrieval failed: %s", exc)
            return []

        known_documents = {
            sanitize_report_text(state.candidate_cv_text).strip(),
            sanitize_report_text(state.job_description_text).strip(),
        }
        seen: set[str] = set()
        documents: list[VectorDocument] = []
        for document in (*cv_documents, *jd_documents):
            text = sanitize_report_text(document.text).strip()
            if not text or text in known_documents or text in seen:
                continue
            seen.add(text)
            documents.append(
                VectorDocument(
                    text=text,
                    doc_type=document.doc_type,
                    owner_id=document.owner_id,
                    section=document.section,
                    category=document.category,
                    chunk_index=document.chunk_index,
                )
            )
        return documents

    @staticmethod
    def _render_rag_context(documents: Sequence[VectorDocument]) -> str:
        lines = []
        for document in documents:
            label = document.section or document.category or document.doc_type
            lines.append(f"[{document.doc_type}:{label}] {document.text}")
        return "\n".join(lines)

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
        metrics_section = _build_writer_metrics_section(
            state,
            self._ic_weights,
            self._ic_target,
        )
        lexical_rule = (
            "Regla de redacción: en experience y projects, transforma "
            "responsabilidades en logros cuantificables con el formato "
            "[Verbo] + [Keyword exacta del JD] + "
            "[Contexto/Resultado/Impacto medible]. Incluye métricas o "
            "indicadores numéricos (%, cantidades, tiempos, escala, usuarios, "
            "etc.) solo cuando estén respaldados por el CV original o el "
            "contexto RAG del CV. No inventes años de experiencia, "
            "certificaciones, herramientas, cifras, porcentajes ni métricas; "
            "si no hay evidencia numérica, describe el impacto de forma "
            "concreta y verificable sin fabricar números.\n"
        )
        if not state.optimized_text:
            return (
                f"{schema}"
                f"Job description:\n{state.job_description_text}\n"
                f"{rag_section}"
                f"Gaps:\n{state.gap_analysis}\n"
                f"{metrics_section}\n"
                f"{lexical_rule}"
                f"CV:\n{state.candidate_cv_text}"
            )
        previous_sections = json.dumps(
            state.optimized_sections.to_dict(),
            ensure_ascii=False,
        )
        feedback_lines = [
            f"Auditor feedback (variance "
            f"{state.optimized_variance_score}, gap "
            f"{state.optimized_gap_score}):",
            state.audit_reason,
        ]
        feedback_lines.extend(
            f"- {item}" for item in state.audit_reason_items
        )
        feedback_lines.extend(
            f"- Evidenciable: {item}" for item in state.missing_evidenced
        )
        feedback_lines.extend(
            f"- No evidenciable (no lo inventes): {item}"
            for item in state.missing_not_evidenced
        )
        feedback_lines.extend(
            f"- Afirmación no soportada (elimínala): {item}"
            for item in state.unsupported_claims
        )
        feedback_lines.extend(
            f"- Gap inalcanzable (no intentes cubrirlo): {item}"
            for item in state.unbridgeable_gaps
        )
        return (
            f"{schema}"
            f"Job description:\n{state.job_description_text}\n"
            f"{rag_section}"
            f"Gaps:\n{state.gap_analysis}\n"
            f"{metrics_section}\n"
            f"{lexical_rule}"
            f"Previous optimized CV:\n{state.optimized_text}\n"
            f"Previous optimized sections (JSON):\n{previous_sections}\n"
            f"{chr(10).join(feedback_lines)}\n"
            "Corrige específicamente los puntos accionables del auditor "
            "en el CV optimizado anterior, sin inventar experiencia ni "
            "habilidades.\n"
            f"Original CV:\n{state.candidate_cv_text}"
        )

    async def _auditor(self, state: SharedState) -> dict[str, object]:
        started_at = time.perf_counter()
        rag_documents = await self._retrieve_rag_documents(
            state,
            state.optimized_text or state.gap_analysis,
        )
        rag_section = self._rag_prompt_section(
            self._render_rag_context(rag_documents)
        )
        audit_prompt = (
            f"Job description:\n{state.job_description_text}\n"
            f"{rag_section}"
            f"Gaps:\n{state.gap_analysis}\n"
            f"Original CV:\n{state.candidate_cv_text}\n"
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
        result = parse_audit_result(audit)
        audit_reason = parse_audit_reason(audit)
        is_new_feedback = bool(
            result.signature
            and result.signature not in state.audit_signatures
        )
        logger.info(
            "Auditor attempt %s: variance=%s gap=%s new_feedback=%s reason=%s "
            "duration=%.3fs",
            state.writer_attempts,
            result.variance_score,
            result.gap_score,
            is_new_feedback,
            _safe_reason(audit_reason),
            time.perf_counter() - started_at,
        )
        updates: dict[str, object] = {
            "optimized_variance_score": result.variance_score,
            "optimized_gap_score": result.gap_score,
            "audit_reason": audit_reason,
            "audit_signature": result.signature,
            "audit_signatures": state.audit_signatures + (result.signature,),
            "audit_reason_items": result.reason_items,
            "missing_evidenced": result.missing_evidenced,
            "missing_not_evidenced": result.missing_not_evidenced,
            "unsupported_claims": result.unsupported_claims,
            "unbridgeable_gaps": result.unbridgeable_gaps,
            "last_ic_gain": None,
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
        if state.best_text:
            updates["last_ic_gain"] = optimized_match.ic - state.best_ic
        logger.info(
            "Optimized metrics attempt %s: ncos=%.4f ntfidf=%.4f "
            "neuc=%.4f ic=%.2f",
            state.writer_attempts,
            optimized_match.ncos,
            optimized_match.ntfidf,
            optimized_match.neuc,
            optimized_match.ic,
        )
        if state.best_text == "" or _is_better_version(
            optimized_match,
            result.variance_score,
            result.gap_score,
            state.best_ic,
            state.best_variance,
            state.best_gap_score,
            self._ic_target,
            self._variance_threshold,
        ):
            updates["best_text"] = state.optimized_text
            updates["best_sections"] = state.optimized_sections
            updates["best_ic"] = optimized_match.ic
            updates["best_variance"] = result.variance_score
            updates["best_gap_score"] = result.gap_score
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
        is_new_feedback = bool(
            state.audit_signature
            and state.audit_signatures.count(state.audit_signature) == 1
        )
        if decision is AuditDecision.APPROVED:
            if not is_new_feedback:
                logger.info(
                    "Stopping retries after attempt %s: the auditor feedback "
                    "did not change (variance=%s gap=%s ic=%s target=%s).",
                    state.writer_attempts,
                    state.optimized_variance_score,
                    state.optimized_gap_score,
                    state.optimized_match.ic
                    if state.optimized_match
                    else None,
                    self._ic_target,
                )
                return _APPROVE
            if (
                state.last_ic_gain is not None
                and state.last_ic_gain < 0.5
            ):
                logger.info(
                    "Stopping retries after attempt %s: IC gain %.2f below "
                    "0.50 (variance=%s gap=%s ic=%s target=%s).",
                    state.writer_attempts,
                    state.last_ic_gain,
                    state.optimized_variance_score,
                    state.optimized_gap_score,
                    state.optimized_match.ic
                    if state.optimized_match
                    else None,
                    self._ic_target,
                )
                return _APPROVE

        match_approved = (
            self._match_scorer is None
            or (
                state.optimized_match is not None
                and state.optimized_match.ic >= self._ic_target
            )
        )
        needs_retry = decision is AuditDecision.RETRY or not match_approved
        if not needs_retry or state.writer_attempts >= MAX_WRITER_ATTEMPTS:
            return _APPROVE

        logger.warning(
            "Retrying writer after attempt %s: variance=%s threshold=%s "
            "gap=%s ic=%s target=%s reason=%s",
            state.writer_attempts,
            state.optimized_variance_score,
            self._variance_threshold,
            state.optimized_gap_score,
            state.optimized_match.ic if state.optimized_match else None,
            self._ic_target,
            _safe_reason(state.audit_reason),
        )
        return _RETRY
