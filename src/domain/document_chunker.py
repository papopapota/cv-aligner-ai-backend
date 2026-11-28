import hashlib
import re

from src.domain.text_cleaning import sanitize_report_text
from src.domain.vector_document import VectorDocument

_CV_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "summary",
        re.compile(r"^(resumen|perfil|summary|about|sobre\s+m[ií])\b", re.I),
    ),
    (
        "technical_skills",
        re.compile(
            r"^(habilidades(?:\s+t[ée]cnicas)?|competencias|"
            r"technical\s+skills|skills|tecnolog[ií]as)\b",
            re.I,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(experiencia|experiencia\s+laboral|experience|"
            r"work\s+experience|empleos?)\b",
            re.I,
        ),
    ),
    (
        "projects",
        re.compile(r"^(proyectos?|projects?)\b", re.I),
    ),
    (
        "education",
        re.compile(r"^(educaci[oó]n|formaci[oó]n|education|academic)\b", re.I),
    ),
    (
        "certifications",
        re.compile(
            r"^(certificaciones?|certificates?|certifications?)\b", re.I
        ),
    ),
    (
        "languages",
        re.compile(r"^(idiomas?|languages?)\b", re.I),
    ),
)

_JD_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "requirements",
        re.compile(
            r"\b(requisitos?|requirements?|qualifications?|must\s+have|"
            r"experiencia\s+requerida)\b",
            re.I,
        ),
    ),
    (
        "responsibilities",
        re.compile(
            r"\b(responsabilidades?|responsibilities?|funciones?|"
            r"tareas?| duties)\b",
            re.I,
        ),
    ),
    (
        "stack",
        re.compile(
            r"\b(stack|tecnolog[ií]as|technologies|herramientas|tools)\b",
            re.I,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(ubicaci[oó]n|location|remoto|remote|h[íi]brido|hybrid)\b",
            re.I,
        ),
    ),
)

_DEFAULT_MAX_CHARS = 700
_DEFAULT_OVERLAP = 80


def chunk_cv(
    cv_id: str,
    text: str,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
    overlap: int = _DEFAULT_OVERLAP,
) -> list[VectorDocument]:
    clean_text = sanitize_report_text(text).strip()
    if not clean_text:
        return []
    owner_id = cv_id or hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    documents: list[VectorDocument] = []
    for section, section_text in _split_cv_sections(clean_text):
        for chunk_index, chunk in enumerate(
            _split_chunks(section_text, max_chars, overlap)
        ):
            documents.append(
                VectorDocument(
                    text=chunk,
                    doc_type="cv",
                    owner_id=owner_id,
                    section=section,
                    chunk_index=chunk_index,
                )
            )
    return documents


def chunk_job_description(
    job_id: str,
    text: str,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
    overlap: int = _DEFAULT_OVERLAP,
) -> list[VectorDocument]:
    clean_text = sanitize_report_text(text).strip()
    if not clean_text:
        return []
    owner_id = job_id or hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    documents: list[VectorDocument] = []
    for category, category_text in _split_jd_categories(clean_text):
        for chunk_index, chunk in enumerate(
            _split_chunks(category_text, max_chars, overlap)
        ):
            documents.append(
                VectorDocument(
                    text=chunk,
                    doc_type="job_description",
                    owner_id=owner_id,
                    category=category,
                    chunk_index=chunk_index,
                )
            )
    return documents


def _split_cv_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = []
    current_section = "summary"
    current_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched = _match_cv_section(stripped) if _looks_like_header(stripped) else None
        if matched is not None:
            if current_lines:
                sections.append((current_section, current_lines))
            current_section = matched
            current_lines = []
            continue
        current_lines.append(stripped)
    if current_lines:
        sections.append((current_section, current_lines))
    if not sections:
        sections = [("summary", [text])]
    return [
        (section, "\n".join(lines)) for section, lines in sections if lines
    ]


def _split_jd_categories(text: str) -> list[tuple[str, str]]:
    categories: list[tuple[str, list[str]]] = []
    current_category = "summary"
    current_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched = _match_jd_category(stripped) if _looks_like_header(stripped) else None
        if matched is not None:
            if current_lines:
                categories.append((current_category, current_lines))
            current_category = matched
            current_lines = []
            continue
        current_lines.append(stripped)
    if current_lines:
        categories.append((current_category, current_lines))
    if not categories:
        categories = [("summary", [text])]
    return [
        (category, "\n".join(lines)) for category, lines in categories if lines
    ]


def _looks_like_header(line: str) -> bool:
    candidate = line.strip().rstrip(":")
    if not candidate or len(candidate) > 60:
        return False
    if not any(character.isalpha() for character in candidate):
        return False
    if any(character in ".!?" for character in candidate):
        return False
    return candidate == candidate.upper() or candidate.count(" ") <= 3


def _match_cv_section(line: str) -> str | None:
    candidate = line.strip().rstrip(":")
    for section, pattern in _CV_SECTION_PATTERNS:
        if pattern.match(candidate):
            return section
    return None


def _match_jd_category(line: str) -> str | None:
    candidate = line.strip().rstrip(":")
    for category, pattern in _JD_CATEGORY_PATTERNS:
        if pattern.search(candidate):
            return category
    return None


def _split_chunks(
    text: str,
    max_chars: int,
    overlap: int,
) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n|\n(?=[-*•])", text)
        if paragraph.strip()
    ]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(paragraph, max_chars, overlap))
            continue
        candidate = f"{current}\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = paragraph
    if current:
        chunks.append(current)
    return chunks or [text.strip()]


def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        part: list[str] = []
        end = start
        while end < len(words):
            candidate = " ".join((*part, words[end]))
            if part and len(candidate) > max_chars:
                break
            part.append(words[end])
            end += 1
        chunks.append(" ".join(part))
        if end >= len(words):
            break
        back = 0
        back_chars = 0
        while back < len(part) and back_chars < overlap:
            back_chars += len(part[-back - 1]) + 1
            back += 1
        start = end - back
    return chunks
