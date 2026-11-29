from abc import ABC, abstractmethod
from uuid import UUID

from src.domain.interview_questions import InterviewQuestionSet


class GenerateInterviewQuestionsUseCase(ABC):
    @abstractmethod
    async def execute(
        self,
        cv_id: UUID,
        user_id: int,
        job_description_text: str,
    ) -> InterviewQuestionSet:
        pass
