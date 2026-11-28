from src.domain.text_cleaning import clean_extracted_text, sanitize_report_text


def test_collapses_horizontal_whitespace_and_trims_lines() -> None:
    assert clean_extracted_text("  Hola\t\tmundo  \n   segunda   linea  ") == (
        "Hola mundo\nsegunda linea"
    )


def test_normalizes_windows_and_old_mac_line_endings() -> None:
    assert clean_extracted_text("uno\r\ndos\rtres") == "uno\ndos\ntres"


def test_removes_control_characters() -> None:
    assert clean_extracted_text("uno\x00dos\x07tres\x7f") == "unodostres"


def test_applies_unicode_nfkc_normalization() -> None:
    assert clean_extracted_text("ＡＢＣ ﬁ") == "ABC fi"


def test_converts_non_breaking_spaces_to_regular_spaces() -> None:
    assert clean_extracted_text("Hola\u00a0mundo") == "Hola mundo"


def test_collapses_multiple_blank_lines_into_one() -> None:
    assert clean_extracted_text("uno\n\n\n\ndos") == "uno\n\ndos"


def test_keeps_accents_and_language_characters() -> None:
    assert clean_extracted_text("Ingeniería de software en Perú") == (
        "Ingeniería de software en Perú"
    )


def test_empty_text_stays_empty() -> None:
    assert clean_extracted_text("") == ""
    assert clean_extracted_text("  \n\t \n ") == ""


def test_sanitize_report_text_hides_personal_and_demographic_data() -> None:
    text = (
        "John 30 years old. mail me at john@example.com or +34 600 111 222, "
        "born 05/06/1993. nacionalidad: es. foto adjunta."
    )

    result = sanitize_report_text(text)

    assert "[ocultado]" in result
    assert "30 years" not in result
    assert "john@example.com" not in result
    assert "+34 600 111 222" not in result
    assert "05/06/1993" not in result
    assert "nacionalidad" not in result
    assert "foto" not in result


def test_sanitize_report_text_preserves_years_of_experience() -> None:
    text = "Backend con 5 años de experiencia y 3 years of experience."

    result = sanitize_report_text(text)

    assert result == "Backend con 5 años de experiencia y 3 years of experience."


def test_sanitize_report_text_still_hides_explicit_age() -> None:
    result = sanitize_report_text("Ana tiene 30 años de edad y 30 years old.")

    assert "30 años de edad" not in result
    assert "30 years old" not in result
    assert result.count("[ocultado]") == 2


def test_sanitize_report_text_hides_a_standalone_age() -> None:
    result = sanitize_report_text("Ana tiene 30 años y 5 años de experiencia.")

    assert "30 años" not in result
    assert "5 años de experiencia" in result
