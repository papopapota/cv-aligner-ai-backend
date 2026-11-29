from collections.abc import Mapping
from dataclasses import dataclass

from src.domain.errors import InterviewGenerationError
from src.domain.json_extraction import extract_json_object

TECHNICAL_QUESTION_COUNT = 5
BEHAVIORAL_QUESTION_COUNT = 5
MAX_JOB_DESCRIPTION_CHARS = 20_000


@dataclass(frozen=True, slots=True)
class InterviewQuestion:
    question: str
    suggested_answer: str

    @classmethod
    def from_mapping(cls, data: object, category: str) -> "InterviewQuestion":
        mapping = data if isinstance(data, Mapping) else {}
        question = _as_text(mapping.get("question"))
        suggested_answer = _as_text(mapping.get("suggested_answer"))
        if not question or not suggested_answer:
            raise InterviewGenerationError(
                f"The interview generator returned an incomplete {category} question."
            )
        return cls(question=question, suggested_answer=suggested_answer)


@dataclass(frozen=True, slots=True)
class InterviewQuestionSet:
    technical_questions: tuple[InterviewQuestion, ...]
    behavioral_questions: tuple[InterviewQuestion, ...]

    @classmethod
    def from_json_text(cls, text: str) -> "InterviewQuestionSet":
        payload = extract_json_object(text)
        if payload is None:
            raise InterviewGenerationError(
                "The interview generator did not return a valid JSON object."
            )
        return cls(
            technical_questions=_parse_questions(
                payload.get("technical_questions"),
                TECHNICAL_QUESTION_COUNT,
                "technical",
            ),
            behavioral_questions=_parse_questions(
                payload.get("behavioral_questions"),
                BEHAVIORAL_QUESTION_COUNT,
                "behavioral",
            ),
        )


def _parse_questions(
    value: object,
    expected: int,
    category: str,
) -> tuple[InterviewQuestion, ...]:
    if not isinstance(value, list) or len(value) != expected:
        raise InterviewGenerationError(
            f"The interview generator must return exactly {expected} {category} questions."
        )
    return tuple(InterviewQuestion.from_mapping(item, category) for item in value)


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""
