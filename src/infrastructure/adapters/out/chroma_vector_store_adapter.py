import hashlib
import logging
from collections.abc import Sequence
from typing import cast

from chromadb import AsyncHttpClient
from chromadb.api.async_api import AsyncClientAPI
from chromadb.api.models.AsyncCollection import AsyncCollection

from src.application.ports.out.vector_store_port import VectorStorePort
from src.domain.text_cleaning import sanitize_report_text
from src.infrastructure.adapters.out.openai_embedding_client import EmbeddingClient
from src.infrastructure.config import VectorStoreSettings

logger = logging.getLogger(__name__)


class ChromaVectorStoreAdapter(VectorStorePort):
    def __init__(
        self,
        embedding_client: EmbeddingClient,
        settings: VectorStoreSettings,
        client: AsyncClientAPI | None = None,
    ) -> None:
        self._embedding_client = embedding_client
        self._settings = settings
        self._client = client
        self._collection: AsyncCollection | None = None

    async def _get_client(self) -> AsyncClientAPI:
        if self._client is None:
            self._client = await AsyncHttpClient(
                host=self._settings.host,
                port=self._settings.port,
                ssl=self._settings.ssl,
            )
        return self._client

    async def _get_collection(self) -> AsyncCollection:
        if self._collection is None:
            client = await self._get_client()
            self._collection = await client.get_or_create_collection(
                name=self._settings.collection,
                embedding_function=None,
            )
        return self._collection

    @staticmethod
    def _document_id(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def upsert(self, documents: list[str]) -> None:
        sanitized = [
            text for text in (sanitize_report_text(doc) for doc in documents) if text.strip()
        ]
        if not sanitized:
            return
        try:
            embeddings = await self._embedding_client.embed(sanitized)
            collection = await self._get_collection()
            await collection.upsert(
                ids=[self._document_id(text) for text in sanitized],
                embeddings=cast(list[Sequence[float] | Sequence[int]], embeddings),
                documents=sanitized,
            )
            logger.info(
                "Indexed %d documents in Chroma collection '%s'.",
                len(sanitized),
                self._settings.collection,
            )
        except Exception as exc:
            logger.warning("Could not index documents in Chroma: %s", exc)

    async def retrieve(self, query: str, limit: int) -> list[str]:
        sanitized_query = sanitize_report_text(query)
        if not sanitized_query.strip() or limit <= 0:
            return []
        try:
            embeddings = await self._embedding_client.embed([sanitized_query])
            collection = await self._get_collection()
            result = await collection.query(
                query_embeddings=cast(
                    list[Sequence[float] | Sequence[int]], embeddings
                ),
                n_results=limit,
                include=["documents"],
            )
        except Exception as exc:
            logger.warning("Could not retrieve documents from Chroma: %s", exc)
            return []
        groups = result.get("documents") or []
        return [document for group in groups for document in group if document]
