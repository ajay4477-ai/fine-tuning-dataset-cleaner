import pandas as pd
import pytest

from src.day4.detect_duplicates import detect_exact_duplicates

@pytest.fixture
def sample_dataset():

    return pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "instruction": [
            "What is Python?",
            "What is Python?",
            "What is SQL?"
        ],
        "context": ["", "", ""],
        "response": [
            "Python is a programming language.",
            "Python is a programming language.",
            "SQL is a query language."
        ],
        "category": ["programming", "programming", "database"]
    })

def test_detect_exact_duplicates(sample_dataset):

    unique, duplicates, skipped = detect_exact_duplicates(
        sample_dataset
    )

    assert len(unique) == 2
    assert len(duplicates) == 1
    assert len(skipped) == 0


def test_keep_first_occurrence(sample_dataset):

    unique, duplicates, skipped = detect_exact_duplicates(
        sample_dataset
    )

    assert "rec_001" in unique["record_id"].values
    assert "rec_002" in duplicates["record_id"].values


def test_record_id_is_excluded_from_comparison(sample_dataset):

    unique, duplicates, skipped = detect_exact_duplicates(
        sample_dataset
    )

    assert len(duplicates) == 1


def test_handle_non_scalar_values():

    df = pd.DataFrame({
        "record_id": ["rec_001", "rec_002"],
        "instruction": ["What is Python?", "What is SQL?"],
        "context": ["", ""],
        "response": ["Python language", "SQL language"],
        "category": ["programming", ["database"]]
    })

    unique, duplicates, skipped = detect_exact_duplicates(df)

    assert len(skipped) == 1
    assert len(duplicates) == 0


def test_missing_comparison_column():

    df = pd.DataFrame({
        "record_id": ["rec_001"],
        "instruction": ["What is Python?"],
        "response": ["Python is a language."]
    })

    with pytest.raises(ValueError):
        detect_exact_duplicates(df)