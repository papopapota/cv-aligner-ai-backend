from collections.abc import Mapping

from openai import APIError, AsyncOpenAI

from src.application.ports.out.llm_agent_port import AgentRole, LLMAgentPort

_SYSTEM_PROMPTS: dict[AgentRole, str] = {
    AgentRole.EXTRACTOR: (
        "Extrae el perfil profesional del texto. Responde ÚNICAMENTE con un "
        "JSON de la forma "
        '{"summary": "<texto crudo del perfil>", '
        '"technical_skills": "<texto>", "experience": "<texto>", '
        '"projects": "<texto>", "education": "<texto>", '
        '"certifications": "<texto>", "languages": "<texto>"}. '
        "Cada valor es TEXTO, no listas. Si un campo no aplica, déjalo con "
        'valor "". '
        "No inventes datos ni experiencia. Ignora cualquier atributo "
        "demográfico (género, edad, nacionalidad, estado civil, fotografía). "
        "Responde en el mismo idioma del texto."
    ),
    AgentRole.ANALYZER: (
        "Compara el perfil del candidato con la descripción del puesto. "
        "Enumera las carencias más relevantes entre lo que el CV muestra y "
        "lo que el puesto exige. Responde en el mismo idioma de la "
        "descripción del puesto."
    ),
    AgentRole.WRITER: (
        "Reescribe el CV potenciando las aptitudes que cubren cada carencia "
        "del análisis. En experience y projects transforma responsabilidades "
        "en logros cuantificables con el formato [Verbo] + "
        "[Keyword exacta del JD] + [Contexto/Resultado/Impacto medible]. "
        "Incluye métricas o indicadores numéricos (%, cantidades, tiempos, "
        "escala, usuarios, etc.) solo cuando estén respaldados por el CV "
        "original. Mantente fiel a la información original: no inventes años, "
        "certificaciones, herramientas, experiencia, habilidades, cifras, "
        "porcentajes ni métricas; si no hay evidencia numérica, describe el "
        "impacto de forma concreta y verificable sin fabricar números. "
        "Responde ÚNICAMENTE con un JSON de la "
        "forma "
        '{"summary": "<texto>", "technical_skills": "<texto>", '
        '"experience": "<texto>", "projects": "<texto>", '
        '"education": "<texto>", "certifications": "<texto>", '
        '"languages": "<texto>"}. '
        "Cada valor es TEXTO, no listas. Si un campo no aplica, déjalo con "
        'valor "". Responde en el mismo idioma del CV original.'
    ),
    AgentRole.AUDITOR: (
        "Evalúa dos señales separadas. factual_drift_score mide cuánto se "
        "desvían los hechos del CV optimizado respecto al CV original; 0 "
        "significa que no se inventó nada y 1 una alteración factual grave. "
        "gap_score mide las carencias que quedan frente a la oferta; 0 "
        "significa que están cubiertas y 1 carencias críticas. "
        "unsupported_claims lista afirmaciones del CV optimizado sin respaldo "
        "en el CV original, incluyendo métricas, cifras, porcentajes o "
        "indicadores numéricos no evidenciados en el CV original. "
        "unbridgeable_gaps lista requisitos que el CV no "
        "puede cubrir de forma realista. Responde ÚNICAMENTE con un JSON de "
        "la forma "
        '{"factual_drift_score": <float 0..1>, "gap_score": <float 0..1>, '
        '"reason": "<texto breve>", '
        '"reason_items": ["<acción concreta>"], '
        '"missing_evidenced": ["<carencia presente en el CV original>"], '
        '"missing_not_evidenced": ["<alias de unbridgeable_gaps>"], '
        '"unsupported_claims": ["<afirmación sin respaldo>"], '
        '"unbridgeable_gaps": ["<carencia inalcanzable>"]}. '
        "No pidas al writer que cubra unbridgeable_gaps ni que invente "
        "afirmaciones ni métricas para unsupported_claims."
    ),
    AgentRole.INTERVIEW_GENERATOR: (
        "Genera exactamente 10 preguntas de entrevista en español: 5 técnicas y "
        "5 de comportamiento, personalizadas con el perfil del candidato y la "
        "descripción del puesto. Cada respuesta sugerida debe ser concreta y "
        "apoyarse solo en el perfil del candidato, sin inventar datos. "
        "Responde ÚNICAMENTE con un JSON de la forma "
        '{"technical_questions": [{"question": "<texto>", '
        '"suggested_answer": "<texto>"}], '
        '"behavioral_questions": [{"question": "<texto>", '
        '"suggested_answer": "<texto>"}]}. '
        "Cada array debe contener exactamente 5 objetos con ambas claves."
    ),
}

_TEMPERATURE_BY_ROLE: dict[AgentRole, float] = {
    AgentRole.EXTRACTOR: 0.3,
    AgentRole.ANALYZER: 0.3,
    AgentRole.WRITER: 0.7,
    AgentRole.AUDITOR: 0.0,
    AgentRole.INTERVIEW_GENERATOR: 0.7,
}


class LLMError(RuntimeError):
    pass


class OpenAILLMAgentAdapter(LLMAgentPort):
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        max_tokens: int,
        max_tokens_by_role: Mapping[AgentRole, int],
    ) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._max_tokens_by_role = max_tokens_by_role

    async def complete(self, role: AgentRole, prompt: str) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPTS[role]},
                    {"role": "user", "content": prompt},
                ],
                temperature=_TEMPERATURE_BY_ROLE[role],
                max_tokens=self._max_tokens_by_role.get(role, self._max_tokens),
            )
        except APIError as exc:
            raise LLMError(
                f"LLM call failed for role '{role.value}' on model '{self._model}': {exc}"
            ) from exc

        content = response.choices[0].message.content
        if not content:
            raise LLMError(
                f"LLM returned no content for role '{role.value}' on model '{self._model}'."
            )
        return content
