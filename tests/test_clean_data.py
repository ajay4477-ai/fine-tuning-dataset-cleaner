from src.day3.clean_data import clean_text

def test_remove_leading_whitespace():

    result = clean_text("  Hello")

    assert result == "Hello"

def test_remove_trailing_whitespace():

    result = clean_text("Hello  ")

    assert result == "Hello"

def test_remove_extra_whitespace():

    result = clean_text("Hello     World")

    assert result == "Hello World"

def test_preserve_non_string_values():

    result = clean_text(123)

    assert result == 123

def test_empty_string():

    result = clean_text("   ")

    assert result == ""