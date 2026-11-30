
import pandas as pd
from pathlib import Path
import json

from src.day1.inspect_data import load_dataset
from src.day3.clean_data import clean_dataset
from src.day4.detect_duplicates import detect_exact_duplicates
from src.day5.detect_near_duplicates import detect_near_duplicates
from src.day6.detect_conflicting_responses import detect_conflicting_responses
from src.day7.validate_with_pydantic import validate_dataset


def calculate_basic_statistics(df):
    """
    Calculate basic dataset quality statistics.
    """

    total_records = len(df)
    total_columns = len(df.columns)

    # Count all missing cells.
    missing_values = int(df.isnull().sum().sum())

    # Count empty strings and whitespace-only strings.
    empty_values = 0

    for column in df.columns:

        empty_values += int(
            df[column].map(
                lambda value: isinstance(value, str)
                and not value.strip()
            ).sum()
        )

    print("\nEmpty values by column:")

    empty_values_by_column = {}

    for column in df.columns:

        empty_count = df[column].map(
            lambda value: isinstance(value, str)
            and not value.strip()
        ).sum()

        empty_values_by_column[column] = int(empty_count)

    empty_values = sum(empty_values_by_column.values())

    statistics = {
        "total_records": total_records,
        "total_columns": total_columns,
        "missing_values": missing_values,
        "empty_values": empty_values,
        "empty_values_by_column": empty_values_by_column
    }
    return statistics

def calculate_validation_metrics(validation_results):

    total_records = len(validation_results)

    valid_records = int(
        validation_results["is_valid"].sum()
    )

    invalid_records = total_records - valid_records

    pass_rate = (
        (valid_records / total_records) * 100
        if total_records > 0
        else 0
    )

    return {
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "validation_pass_rate": round(pass_rate, 2)
    }

def calculate_exact_duplicate_metrics(df):

    unique_records, duplicate_records, skipped_records = (
        detect_exact_duplicates(df)
    )

    return {
        "unique_records": len(unique_records),
        "duplicate_records": len(duplicate_records),
        "skipped_records": len(skipped_records)
    }

def calculate_near_duplicate_metrics(df):

    near_duplicate_results = detect_near_duplicates(
        df,
        threshold=0.70
    )

    total_pairs = len(near_duplicate_results)

    match_type_counts = (
        near_duplicate_results["match_type"]
        .value_counts()
        .to_dict()
    )

    return {
        "total_flagged_pairs": total_pairs,
        "match_type_counts": match_type_counts
    }

def calculate_conflict_metrics(df):

    conflict_results = detect_conflicting_responses(df)

    total_flagged_records = len(conflict_results)

    total_conflict_groups = (
        conflict_results["instruction"].nunique()
        if not conflict_results.empty
        else 0
    )

    return {
        "flagged_records": total_flagged_records,
        "conflict_groups": total_conflict_groups
    }

def generate_quality_report(df, validation_results=None):

    basic_statistics = calculate_basic_statistics(df)

    if validation_results is None:
        validation_results = validate_dataset(df)

    validation_metrics = calculate_validation_metrics(
        validation_results
    )

    exact_duplicate_metrics = calculate_exact_duplicate_metrics(df)

    near_duplicate_metrics = calculate_near_duplicate_metrics(df)

    conflict_metrics = calculate_conflict_metrics(df)

    quality_report = {
        "basic_statistics": basic_statistics,
        "validation": validation_metrics,
        "exact_duplicates": exact_duplicate_metrics,
        "near_duplicates": near_duplicate_metrics,
        "conflicting_responses": conflict_metrics
    }

    return quality_report

def export_quality_report(report):

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_file = reports_dir / "dataset_quality_report.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nQuality report exported successfully!")
    print("File location:", output_file)

if __name__ == "__main__":

    file_path = "data/raw/synthetic_dirty.jsonl"

    dataset = load_dataset(file_path)

    cleaned_dataset = clean_dataset(dataset)

    quality_report = generate_quality_report(
        cleaned_dataset
    )

    print("\n========== FINAL DATASET QUALITY REPORT ==========")

    print(
        json.dumps(
            quality_report,
            indent=4
        )
    )

    export_quality_report(quality_report)