import pandas as pd

from src.day8.dataset_quality_report import (
    calculate_basic_statistics,
    calculate_validation_metrics
)

from src.day8.dataset_quality_report import (
    calculate_exact_duplicate_metrics
)

from src.day8.dataset_quality_report import (
    calculate_near_duplicate_metrics
)

from src.day8.dataset_quality_report import (
    calculate_conflict_metrics
)

from src.day8.dataset_quality_report import (
    generate_quality_report
)

def test_calculate_basic_statistics():

    df = pd.DataFrame({
        "instruction": ["What is Python?", ""],
        "context": ["", None],
        "response": ["Python is a language.", "Another response"],
        "category": ["programming", "programming"],
        "record_id": ["rec_001", "rec_002"]
    })

    result = calculate_basic_statistics(df)

    assert result["total_records"] == 2
    assert result["total_columns"] == 5
    assert result["missing_values"] == 1
    assert result["empty_values"] == 2

def test_calculate_validation_metrics():

    validation_results = pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "is_valid": [True, True, False],
        "errors": [[], [], ["Instruction cannot be empty"]]
    })

    result = calculate_validation_metrics(validation_results)

    assert result["total_records"] == 3
    assert result["valid_records"] == 2
    assert result["invalid_records"] == 1
    assert result["validation_pass_rate"] == 66.67

def test_calculate_exact_duplicate_metrics():

    df = pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "instruction": [
            "What is Python?",
            "What is Python?",
            "What is SQL?"
        ],
        "context": ["", "", ""],
        "response": [
            "Python is a language.",
            "Python is a language.",
            "SQL is a query language."
        ],
        "category": ["programming", "programming", "database"]
    })

    result = calculate_exact_duplicate_metrics(df)

    assert result["unique_records"] == 2
    assert result["duplicate_records"] == 1
    assert result["skipped_records"] == 0

def test_calculate_near_duplicate_metrics():

    df = pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "instruction": [
            "What is Python?",
            "What is Python?",
            "Explain SQL databases"
        ],
        "context": ["", "", ""],
        "response": [
            "Python is a programming language.",
            "Python is a programming language.",
            "SQL manages relational databases."
        ],
        "category": ["programming", "programming", "database"]
    })

    result = calculate_near_duplicate_metrics(df)

    assert "total_flagged_pairs" in result
    assert "match_type_counts" in result
    assert result["total_flagged_pairs"] >= 0

def test_calculate_conflict_metrics():

    df = pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "instruction": [
            "What is Python?",
            "What is Python?",
            "What is SQL?"
        ],
        "context": ["", "", ""],
        "response": [
            "Python is a programming language.",
            "Python is used for data analysis.",
            "SQL is a query language."
        ],
        "category": ["programming", "programming", "database"]
    })

    result = calculate_conflict_metrics(df)

    assert result["flagged_records"] == 2
    assert result["conflict_groups"] == 1

def test_generate_quality_report():

    df = pd.DataFrame({
        "record_id": ["rec_001", "rec_002", "rec_003"],
        "instruction": [
            "What is Python?",
            "What is Python?",
            "What is SQL?"
        ],
        "context": ["", "", ""],
        "response": [
            "Python is a programming language.",
            "Python is used for data analysis.",
            "SQL is a query language."
        ],
        "category": ["programming", "programming", "database"]
    })

    report = generate_quality_report(df)

    assert "basic_statistics" in report
    assert "validation" in report
    assert "exact_duplicates" in report
    assert "near_duplicates" in report
    assert "conflicting_responses" in report

    assert report["basic_statistics"]["total_records"] == 3
    assert report["validation"]["total_records"] == 3