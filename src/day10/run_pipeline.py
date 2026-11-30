from pathlib import Path

from src.day1.inspect_data import load_dataset
from src.day3.clean_data import clean_dataset

from src.day7.validate_with_pydantic import validate_dataset

from src.day3.prepare_dataset import (
    separate_records,
    export_datasets
)

from src.day8.dataset_quality_report import (
    generate_quality_report,
    export_quality_report
)

def run_pipeline(file_path):

    print("\n========== DATASET PROCESSING PIPELINE ==========")

    # Step 1: Load dataset
    print("\nStep 1: Loading dataset...")

    dataset = load_dataset(file_path)

    print("Total records:", len(dataset))

    # Step 2: Clean dataset
    print("\nStep 2: Cleaning dataset...")

    cleaned_dataset = clean_dataset(dataset)

    print("Dataset cleaning completed.")

    # Step 3: Validate using Pydantic
    print("\nStep 3: Validating dataset...")

    validation_results = validate_dataset(cleaned_dataset)

    # Step 4: Separate valid and rejected records
    print("\nStep 4: Separating records...")

    valid_records, rejected_records = separate_records(
        cleaned_dataset,
        validation_results
    )

    print("Valid records:", len(valid_records))
    print("Rejected records:", len(rejected_records))

    # Step 5: Export datasets
    print("\nStep 5: Exporting datasets...")

    export_datasets(
        valid_records,
        rejected_records,
        validation_results
    )

    # Step 6: Generate quality report
    print("\nStep 6: Generating quality report...")

    quality_report = generate_quality_report(
        cleaned_dataset,
        validation_results
    )

    export_quality_report(quality_report)

    print("\n========== PIPELINE SUMMARY ==========")

    print("Total records:", len(dataset))
    print("Valid records:", len(valid_records))
    print("Rejected records:", len(rejected_records))

    print("\nPipeline completed successfully!")

    return quality_report

if __name__ == "__main__":

    file_path = "data/raw/synthetic_dirty.jsonl"

    run_pipeline(file_path)