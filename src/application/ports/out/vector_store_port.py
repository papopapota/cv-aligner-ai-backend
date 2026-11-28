from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.domain.vector_document import VectorDocument, VectorFilters


class VectorStorePort(ABC):
    @abstractmethod
    async def upsert(self, documents: Sequence[VectorDocument]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        limit: int,
        filters: VectorFilters | None = None,
    ) -> list[VectorDocument]:
        raise NotImplementedError
