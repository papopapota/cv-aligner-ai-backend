from collections.abc import Sequence
from unittest.mock import AsyncMock

import pytest

from src.domain.vector_document import VectorDocument, VectorFilters
from src.infrastructure.adapters.out.chroma_vector_store_adapter import (
    ChromaVectorStoreAdapter,
)
from src.infrastructure.config import VectorStoreSettings

_VECTOR = [0.1, 0.2, 0.3]


class _FakeEmbeddingClient:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fails:
            raise RuntimeError("embedding service unavailable")
        return [list(_VECTOR) for _ in texts]


class _FakeCollection:
    def __init__(self) -> None:
        self.upserts: list[dict[str, object]] = []
        self.queries: list[dict[str, object]] = []
        self.deletes: list[dict[str, object]] = []
        self.documents: list[str] = []
        self.metadatas: list[dict[str, object]] = []
        self.fails = False

    async def upsert(self, **kwargs: object) -> None:
        if self.fails:
            raise RuntimeError("chroma unavailable")
        self.upserts.append(kwargs)

    async def query(self, **kwargs: object) -> dict[str, object]:
        if self.fails:
            raise RuntimeError("chroma unavailable")
        self.queries.append(kwargs)
        return {
            "documents": [list(self.documents)],
            "metadatas": [list(self.metadatas)],
        }

    async def delete(self, **kwargs: object) -> None:
        if self.fails:
            raise RuntimeError("chroma unavailable")
        self.deletes.append(kwargs)


class _FakeChromaClient:
    def __init__(self, collection: _FakeCollection) -> None:
        self.collection = collection
        self.created: list[tuple[str, object]] = []

    async def get_or_create_collection(
        self,
        name: str,
        embedding_function: object = None,
    ) -> _FakeCollection:
        self.created.append((name, embedding_function))
        return self.collection


def _document(
    text: str,
    *,
    doc_type: str = "cv",
    owner_id: str = "cv-1",
    section: str = "summary",
    category: str = "",
    chunk_index: int = 0,
) -> VectorDocument:
    return VectorDocument(
        text=text,
        doc_type=doc_type,  # type: ignore[arg-type]
        owner_id=owner_id,
        section=section,
        category=category,
        chunk_index=chunk_index,
    )


def _adapter(
    *,
    embedding_fails: bool = False,
) -> tuple[
    ChromaVectorStoreAdapter,
    _FakeEmbeddingClient,
    _FakeCollection,
    _FakeChromaClient,
]:
    settings = VectorStoreSettings(_env_file=None)  # type: ignore[call-arg]
    embedding_client = _FakeEmbeddingClient(fails=embedding_fails)
    collection = _FakeCollection()
    client = _FakeChromaClient(collection)
    adapter = ChromaVectorStoreAdapter(
        embedding_client=embedding_client,
        settings=settings,
        client=client,  # type: ignore[arg-type]
    )
    return adapter, embedding_client, collection, client


async def test_upsert_sanitizes_documents_before_indexing() -> None:
    adapter, embedding_client, collection, client = _adapter()

    await adapter.upsert(
        [
            _document("Ana 30 años ana@example.com"),
            _document("   ", section="experience"),
        ]
    )

    assert embedding_client.calls == [["Ana [ocultado] [ocultado]"]]
    assert collection.deletes == [
        {"where": {"doc_type": "cv", "owner_id": "cv-1"}}
    ]
    assert len(collection.upserts) == 1
    payload = collection.upserts[0]
    assert payload["documents"] == ["Ana [ocultado] [ocultado]"]
    assert payload["embeddings"] == [_VECTOR]
    document = _document("Ana [ocultado] [ocultado]")
    assert payload["ids"] == [ChromaVectorStoreAdapter._document_id(document)]
    assert payload["metadatas"] == [
        {
            "doc_type": "cv",
            "owner_id": "cv-1",
            "section": "summary",
            "category": "",
            "chunk_index": 0,
            "cv_id": "cv-1",
        }
    ]
    assert client.created == [("cv-aligner-rag", None)]


async def test_upsert_ignores_blank_documents() -> None:
    adapter, embedding_client, collection, _ = _adapter()

    await adapter.upsert(
        [
            _document("", section="summary"),
            _document("   ", section="experience"),
        ]
    )

    assert embedding_client.calls == []
    assert collection.upserts == []
    assert collection.deletes == []


async def test_upsert_is_idempotent_for_the_same_owner() -> None:
    adapter, _, collection, _ = _adapter()
    document = _document("Experiencia relevante", section="experience")

    await adapter.upsert([document])
    await adapter.upsert([document])

    assert collection.upserts[0]["ids"] == collection.upserts[1]["ids"]
    assert len(collection.deletes) == 2


async def test_retrieve_embeds_the_sanitized_query_and_returns_documents() -> None:
    adapter, embedding_client, collection, _ = _adapter()
    collection.documents = ["contexto uno", "contexto dos"]
    collection.metadatas = [
        {
            "doc_type": "cv",
            "owner_id": "cv-1",
            "section": "experience",
            "chunk_index": 1,
        },
        {
            "doc_type": "job_description",
            "owner_id": "job-1",
            "category": "requirements",
        },
    ]
    filters = VectorFilters(doc_type="cv", owner_id="cv-1")

    result = await adapter.retrieve(
        "job with email juan@example.com",
        2,
        filters,
    )

    assert [document.text for document in result] == [
        "contexto uno",
        "contexto dos",
    ]
    assert result[0].section == "experience"
    assert result[0].chunk_index == 1
    assert result[1].doc_type == "job_description"
    assert result[1].category == "requirements"
    assert embedding_client.calls == [["job with email [ocultado]"]]
    query = collection.queries[0]
    assert query["query_embeddings"] == [_VECTOR]
    assert query["n_results"] == 2
    assert query["include"] == ["documents", "metadatas"]
    assert query["where"] == {"doc_type": "cv", "owner_id": "cv-1"}


async def test_retrieve_returns_empty_for_blank_query_or_nonpositive_limit() -> None:
    adapter, embedding_client, collection, _ = _adapter()

    assert await adapter.retrieve("   ", 3) == []
    assert await adapter.retrieve("job", 0) == []
    assert embedding_client.calls == []
    assert collection.queries == []


async def test_retrieve_degrades_gracefully_when_chroma_fails() -> None:
    adapter, _, collection, _ = _adapter()
    collection.fails = True

    assert await adapter.retrieve("job", 3) == []


async def test_upsert_degrades_gracefully_when_embeddings_fail() -> None:
    adapter, _, collection, _ = _adapter(embedding_fails=True)

    await adapter.upsert([_document("job description")])

    assert collection.upserts == []


async def test_creates_the_chroma_client_lazily_on_first_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = VectorStoreSettings(_env_file=None)  # type: ignore[call-arg]
    adapter = ChromaVectorStoreAdapter(
        embedding_client=_FakeEmbeddingClient(),
        settings=settings,
    )
    collection = _FakeCollection()
    client = _FakeChromaClient(collection)
    factory = AsyncMock(return_value=client)
    monkeypatch.setattr(
        "src.infrastructure.adapters.out.chroma_vector_store_adapter.AsyncHttpClient",
        factory,
    )

    assert await adapter.retrieve("job", 3) == []

    factory.assert_awaited_once_with(host="localhost", port=8000, ssl=False)
    assert client.created == [("cv-aligner-rag", None)]


def test_document_ids_are_deterministic_and_include_the_section() -> None:
    first = _document("cv", section="summary")
    same = _document("cv", section="summary")
    other = _document("cv", section="experience")
    other_chunk = _document("cv", section="summary", chunk_index=1)

    assert ChromaVectorStoreAdapter._document_id(first) == (
        ChromaVectorStoreAdapter._document_id(same)
    )
    assert ChromaVectorStoreAdapter._document_id(first) != (
        ChromaVectorStoreAdapter._document_id(other)
    )
    assert ChromaVectorStoreAdapter._document_id(first) != (
        ChromaVectorStoreAdapter._document_id(other_chunk)
    )
