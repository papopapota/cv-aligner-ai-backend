from src.domain.document_chunker import chunk_cv, chunk_job_description


def test_chunks_cv_with_section_metadata() -> None:
    text = (
        "RESUMEN\nBackend engineer con Python\n"
        "EXPERIENCIA\n- Implementó APIs con FastAPI\n- Postgres"
    )

    documents = chunk_cv("cv-123", text, max_chars=80, overlap=0)

    assert [(document.section, document.doc_type) for document in documents] == [
        ("summary", "cv"),
        ("experience", "cv"),
    ]
    assert all(document.owner_id == "cv-123" for document in documents)
    assert all(document.category == "" for document in documents)
    assert "FastAPI" in documents[1].text


def test_chunks_job_description_with_category_metadata() -> None:
    text = (
        "REQUISITOS:\nPython y FastAPI\n"
        "RESPONSABILIDADES:\nImplementar servicios backend"
    )

    documents = chunk_job_description("job-123", text)

    assert [document.category for document in documents] == [
        "requirements",
        "responsibilities",
    ]
    assert all(document.doc_type == "job_description" for document in documents)
    assert all(document.owner_id == "job-123" for document in documents)
    assert all(document.section == "" for document in documents)


def test_chunks_sanitize_pii_before_indexing() -> None:
    documents = chunk_cv("cv-123", "Ana ana@example.com Python")

    assert documents[0].text == "Ana [ocultado] Python"
    assert documents[0].owner_id == "cv-123"


def test_chunks_are_stable_for_the_same_owner_and_content() -> None:
    text = "EXPERIENCIA\n" + ("python " * 80)

    first = chunk_cv("cv-123", text, max_chars=100, overlap=10)
    second = chunk_cv("cv-123", text, max_chars=100, overlap=10)

    assert len(first) > 1
    assert [(document.text, document.chunk_index) for document in first] == [
        (document.text, document.chunk_index) for document in second
    ]
