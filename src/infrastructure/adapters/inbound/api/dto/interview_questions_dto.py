from __future__ import annotations

from pydantic import BaseModel, Field

from src.domain.interview_questions import (
    MAX_JOB_DESCRIPTION_CHARS,
    InterviewQuestion,
    InterviewQuestionSet,
)


class InterviewQuestionsRequest(BaseModel):
    job_description: str = Field(
        ...,
        min_length=1,
        max_length=MAX_JOB_DESCRIPTION_CHARS,
        description="Texto de la oferta laboral.",
    )


class InterviewQuestionItem(BaseModel):
    question: str
    suggested_answer: str

    @classmethod
    def from_domain(cls, question: InterviewQuestion) -> "InterviewQuestionItem":
        return cls(
            question=question.question,
            suggested_answer=question.suggested_answer,
        )


class InterviewQuestionsResponse(BaseModel):
    technical_questions: list[InterviewQuestionItem]
    behavioral_questions: list[InterviewQuestionItem]

    @classmethod
    def from_domain(cls, questions: InterviewQuestionSet) -> "InterviewQuestionsResponse":
        return cls(
            technical_questions=[
                InterviewQuestionItem.from_domain(item)
                for item in questions.technical_questions
            ],
            behavioral_questions=[
                InterviewQuestionItem.from_domain(item)
                for item in questions.behavioral_questions
            ],
        )
