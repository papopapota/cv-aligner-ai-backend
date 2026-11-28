import re
import unicodedata
from collections import Counter
from math import log

_TOKEN_PATTERN = re.compile(r"[a-z0-9áéíóúüñ+#.]+", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a",
        "al",
        "an",
        "and",
        "as",
        "at",
        "by",
        "con",
        "de",
        "del",
        "el",
        "en",
        "es",
        "esta",
        "este",
        "esto",
        "for",
        "from",
        "in",
        "is",
        "la",
        "las",
        "los",
        "mas",
        "más",
        "no",
        "o",
        "of",
        "on",
        "or",
        "our",
        "para",
        "por",
        "que",
        "se",
        "son",
        "su",
        "sus",
        "the",
        "to",
        "u",
        "un",
        "una",
        "we",
        "with",
        "y",
        "you",
        "your",
    }
)

_SYNONYMS = {
    "js": "javascript",
    "javascript": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "postgres": "postgresql",
    "postgre": "postgresql",
    "postgresql": "postgresql",
    "k8s": "kubernetes",
    "py": "python",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue",
    "vue.js": "vue",
}

_REQUIREMENT_MARKERS = (
    "requisitos",
    "requerimientos",
    "habilidades",
    "experiencia",
    "responsabilidades",
    "funciones",
    "requirements",
    "skills",
    "responsibilities",
)
_NOISE_MARKERS = (
    "beneficios",
    "ofrecemos",
    "ventajas",
    "salario",
    "sueldo",
    "we offer",
    "benefits",
    "salary",
)


def _fold(token: str) -> str:
    normalized = unicodedata.normalize("NFKD", token)
    return normalized.encode("ascii", "ignore").decode("ascii")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw_token in _TOKEN_PATTERN.findall(text.lower()):
        token = _fold(raw_token.rstrip("."))
        if not token or token in _STOPWORDS:
            continue
        if not any(character.isalnum() for character in token):
            continue
        tokens.append(_SYNONYMS.get(token, token))
    return tokens


def _strip_requirement_label(line: str) -> str:
    match = re.match(r"^\s*[^:]{0,60}:\s*(.*)$", line)
    if match is None:
        return line
    label = match.group(0)[: match.start(1)].lower()
    if any(marker in label for marker in _REQUIREMENT_MARKERS):
        return match.group(1)
    return line


def _select_requirement_text(job_text: str) -> str:
    lines = job_text.splitlines()
    lowered = [line.lower() for line in lines]
    if not any(
        marker in line
        for line in lowered
        for marker in (*_REQUIREMENT_MARKERS, *_NOISE_MARKERS)
    ):
        return job_text

    selected: list[str] = []
    in_requirements = False
    for line, lowered_line in zip(lines, lowered, strict=True):
        if any(marker in lowered_line for marker in _NOISE_MARKERS):
            in_requirements = False
            continue
        if any(marker in lowered_line for marker in _REQUIREMENT_MARKERS):
            in_requirements = True
        if in_requirements and line.strip():
            selected.append(_strip_requirement_label(line))
    return "\n".join(selected) or job_text


def normalized_tfidf_relevance(
    candidate_text: str,
    job_text: str,
) -> float:
    candidate_terms = set(tokenize(candidate_text))
    job_tokens = tokenize(_select_requirement_text(job_text))
    if not job_tokens:
        return 0.0

    job_terms = set(job_tokens)
    corpus = (candidate_terms, job_terms)
    document_frequency: Counter[str] = Counter()
    for document_terms in corpus:
        document_frequency.update(document_terms)

    document_count = len(corpus)
    token_count = len(job_tokens)
    term_frequency = Counter(job_tokens)

    weights: dict[str, float] = {}
    for term in job_terms:
        inverse_document_frequency = (
            log((1 + document_count) / (1 + document_frequency[term])) + 1
        )
        weights[term] = (
            term_frequency[term] / token_count
        ) * inverse_document_frequency

    total_weight = sum(weights.values())
    if total_weight == 0.0:
        return 0.0

    shared_weight = sum(
        weight
        for term, weight in weights.items()
        if term in candidate_terms
    )
    return min(max(shared_weight / total_weight, 0.0), 1.0)
