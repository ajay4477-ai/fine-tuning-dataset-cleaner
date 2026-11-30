import pandas as pd

from src.day7.validate_with_pydantic import (
    validate_record,
    validate_dataset
)

def get_valid_record():

    return {
        "instruction": "What is Python?",
        "context": "",
        "response": "Python is a programming language.",
        "category": "programming",
        "record_id": "rec_001"
    }

def test_valid_record():

    record = get_valid_record()

    is_valid, validated_data, errors = validate_record(record)

    assert is_valid is True
    assert validated_data is not None
    assert errors == []


def test_empty_instruction():

    record = get_valid_record()
    record["instruction"] = ""

    is_valid, validated_data, errors = validate_record(record)

    assert is_valid is False
    assert validated_data is None
    assert len(errors) > 0

def test_invalid_response_type():

    record = get_valid_record()
    record["response"] = 12345

    is_valid, validated_data, errors = validate_record(record)

    assert is_valid is False
    assert validated_data is None
    assert len(errors) > 0

def test_missing_required_field():

    record = get_valid_record()
    del record["instruction"]

    is_valid, validated_data, errors = validate_record(record)

    assert is_valid is False
    assert validated_data is None
    assert len(errors) > 0

def test_optional_context():

    record = get_valid_record()
    record["context"] = None

    is_valid, validated_data, errors = validate_record(record)

    assert is_valid is True
    assert validated_data["context"] is None
    assert errors == []