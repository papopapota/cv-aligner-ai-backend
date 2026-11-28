import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

from chromadb import AsyncHttpClient
from chromadb.api.async_api import AsyncClientAPI
from chromadb.api.models.AsyncCollection import AsyncCollection
from chromadb.api.types import Where

from src.application.ports.out.vector_store_port import VectorStorePort
from src.domain.text_cleaning import sanitize_report_text
from src.domain.vector_document import DocType, VectorDocument, VectorFilters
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
    def _document_id(document: VectorDocument) -> str:
        key = (
            f"{document.doc_type}:{document.owner_id}:"
            f"{document.section}:{document.category}:{document.chunk_index}"
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @staticmethod
    def _where(filters: VectorFilters | None) -> Where | None:
        if filters is None:
            return None
        conditions: dict[str, str] = {}
        for key, value in (
            ("doc_type", filters.doc_type),
            ("owner_id", filters.owner_id),
            ("section", filters.section),
            ("category", filters.category),
        ):
            if value:
                conditions[key] = value
        return cast(Where, conditions) if conditions else None

    async def upsert(self, documents: Sequence[VectorDocument]) -> None:
        grouped: dict[tuple[DocType, str], list[VectorDocument]] = {}
        for document in documents:
            sanitized = sanitize_report_text(document.text).strip()
            if not sanitized:
                continue
            sanitized_document = replace(document, text=sanitized)
            key = (sanitized_document.doc_type, sanitized_document.owner_id)
            grouped.setdefault(key, []).append(sanitized_document)
        if not grouped:
            return

        try:
            collection = await self._get_collection()
            indexed = 0
            for (doc_type, owner_id), group in grouped.items():
                await collection.delete(
                    where={"doc_type": doc_type, "owner_id": owner_id}
                )
                embeddings = await self._embedding_client.embed(
                    [document.text for document in group]
                )
                await collection.upsert(
                    ids=[self._document_id(document) for document in group],
                    embeddings=cast(
                        list[Sequence[float] | Sequence[int]], embeddings
                    ),
                    documents=[document.text for document in group],
                    metadatas=[document.as_metadata() for document in group],
                )
                indexed += len(group)
            logger.info(
                "Indexed %d structured documents in Chroma collection '%s'.",
                indexed,
                self._settings.collection,
            )
        except Exception as exc:
            logger.warning("Could not index documents in Chroma: %s", exc)

    async def retrieve(
        self,
        query: str,
        limit: int,
        filters: VectorFilters | None = None,
    ) -> list[VectorDocument]:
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
                include=["documents", "metadatas"],
                where=self._where(filters),
            )
        except Exception as exc:
            logger.warning("Could not retrieve documents from Chroma: %s", exc)
            return []

        document_groups = result.get("documents") or []
        metadata_groups = result.get("metadatas") or []
        retrieved: list[VectorDocument] = []
        for group_index, group in enumerate(document_groups):
            raw_metadata_group = (
                metadata_groups[group_index]
                if group_index < len(metadata_groups)
                else []
            )
            for document_index, text in enumerate(group):
                raw_metadata = (
                    raw_metadata_group[document_index]
                    if document_index < len(raw_metadata_group)
                    else {}
                )
                metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
                retrieved.append(self._document_from_result(text, metadata))
        return retrieved

    @staticmethod
    def _document_from_result(
        text: str,
        metadata: Mapping[str, object],
    ) -> VectorDocument:
        raw_doc_type = str(metadata.get("doc_type") or "cv")
        doc_type: DocType = (
            cast(DocType, raw_doc_type)
            if raw_doc_type in ("cv", "job_description")
            else "cv"
        )
        owner_id = str(
            metadata.get("owner_id")
            or metadata.get("cv_id")
            or metadata.get("job_id")
            or ""
        )
        raw_chunk_index = metadata.get("chunk_index")
        try:
            chunk_index = (
                int(raw_chunk_index)
                if isinstance(raw_chunk_index, (int, str))
                else 0
            )
        except ValueError:
            chunk_index = 0
        return VectorDocument(
            text=text,
            doc_type=doc_type,
            owner_id=owner_id,
            section=str(metadata.get("section") or ""),
            category=str(metadata.get("category") or ""),
            chunk_index=chunk_index,
        )
