import re
import unicodedata

_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_WHITESPACE = re.compile(r"[ \t\f\v]+")

_SANITIZERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[\w.+-]+@[\w.-]+\.\w{2,}\b"), "[ocultado]"),
    (
        re.compile(
            r"\b\d{1,2}\s*(?:a[ñn]os(?:\s+de\s+edad)?(?!\s+de\s+experiencia)|years?\s+old)\b",
            re.IGNORECASE,
        ),
        "[ocultado]",
    ),
    (re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b"), "[ocultado]"),
    (
        re.compile(
            r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,3}\)[\s.-]?)?"
            r"\d{3}[\s.-]?\d{3}[\s.-]?\d{2,4}\b"
        ),
        "[ocultado]",
    ),
)

_BIAS_TOKENS: dict[str, str] = {
    "género": "[ocultado]",
    "genero": "[ocultado]",
    "sexo": "[ocultado]",
    "nacionalidad": "[ocultado]",
    "estado civil": "[ocultado]",
    "marital status": "[ocultado]",
    "fotografía": "[ocultado]",
    "fotografia": "[ocultado]",
    "photo": "[ocultado]",
    "foto": "[ocultado]",
}


def sanitize_report_text(text: str) -> str:
    for pattern, replacement in _SANITIZERS:
        text = pattern.sub(replacement, text)
    for token, replacement in _BIAS_TOKENS.items():
        text = re.sub(
            rf"\b{re.escape(token)}\b",
            replacement,
            text,
            flags=re.IGNORECASE,
        )
    return text


def clean_extracted_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARACTERS.sub("", normalized)

    lines = [
        _HORIZONTAL_WHITESPACE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]

    cleaned_lines: list[str] = []
    previous_was_blank = False
    for line in lines:
        if line:
            cleaned_lines.append(line)
            previous_was_blank = False
            continue
        if not previous_was_blank:
            cleaned_lines.append("")
            previous_was_blank = True

    return "\n".join(cleaned_lines).strip()
