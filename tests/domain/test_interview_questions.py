import json

import pytest

from src.domain.errors import InterviewGenerationError
from src.domain.interview_questions import InterviewQuestionSet


def _response(
    technical_count: int = 5,
    behavioral_count: int = 5,
    include_answer: bool = True,
) -> str:
    def questions(category: str, count: int) -> list[dict[str, str]]:
        items = [
            {"question": f"{category} {index}", "suggested_answer": "Respuesta"}
            for index in range(count)
        ]
        if not include_answer:
            for item in items:
                del item["suggested_answer"]
        return items

    return json.dumps(
        {
            "technical_questions": questions("técnica", technical_count),
            "behavioral_questions": questions("comportamiento", behavioral_count),
        },
        ensure_ascii=False,
    )


def test_from_json_text_parses_five_technical_and_five_behavioral_questions() -> None:
    questions = InterviewQuestionSet.from_json_text(_response())

    assert len(questions.technical_questions) == 5
    assert len(questions.behavioral_questions) == 5
    assert questions.technical_questions[0].question == "técnica 0"
    assert questions.behavioral_questions[0].suggested_answer == "Respuesta"


def test_from_json_text_accepts_a_fenced_json_object() -> None:
    questions = InterviewQuestionSet.from_json_text(
        f"```json\n{_response()}\n```"
    )

    assert len(questions.technical_questions) == 5


@pytest.mark.parametrize(
    "response",
    [
        _response(technical_count=4),
        _response(behavioral_count=6),
        _response(include_answer=False),
        "No puedo generar preguntas",
    ],
)
def test_from_json_text_rejects_invalid_responses(response: str) -> None:
    with pytest.raises(InterviewGenerationError):
        InterviewQuestionSet.from_json_text(response)
