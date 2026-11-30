
import pandas as pd
import polars as pl
import time
from pathlib import Path
import matplotlib.pyplot as plt


def generate_large_dataset(number_of_records=100_000):
    """Generate a synthetic dataset for benchmarking."""

    data = {
        "instruction": [
            f"Explain Python concept number {i}   "
            for i in range(number_of_records)
        ],
        "context": [
            f"   This is sample context for record {i}   "
            for i in range(number_of_records)
        ],
        "response": [
            f"This is a sample response for record {i}."
            for i in range(number_of_records)
        ],
        "category": [
            "  programming  " if i % 2 == 0 else "  data science  "
            for i in range(number_of_records)
        ]
    }

    df = pd.DataFrame(data)

    output_path = Path("data/raw/benchmark_dataset.csv")
    df.to_csv(output_path, index=False)

    print("Benchmark dataset generated successfully!")
    print("Total records:", len(df))
    print("File location:", output_path)

    return df


def benchmark_pandas(file_path):
    """Measure Pandas loading and cleaning performance."""

    start_time = time.perf_counter()

    df = pd.read_csv(file_path)

    load_time = time.perf_counter() - start_time

    start_time = time.perf_counter()

    text_columns = ["instruction", "context", "response", "category"]

    for column in text_columns:
        df[column] = (
            df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    cleaning_time = time.perf_counter() - start_time

    print("\n========== PANDAS BENCHMARK ==========")
    print("Records:", len(df))
    print(f"Loading time: {load_time:.6f} seconds")
    print(f"Cleaning time: {cleaning_time:.6f} seconds")

    return {
        "library": "Pandas",
        "loading_time": load_time,
        "cleaning_time": cleaning_time
    }

def benchmark_polars(file_path):
    """Measure Polars loading and cleaning performance."""

    start_time = time.perf_counter()

    df = pl.read_csv(file_path)

    load_time = time.perf_counter() - start_time

    start_time = time.perf_counter()

    text_columns = ["instruction", "context", "response", "category"]

    df = df.with_columns([
        pl.col(column)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .alias(column)
        for column in text_columns
    ])

    cleaning_time = time.perf_counter() - start_time

    print("\n========== POLARS BENCHMARK ==========")
    print("Records:", df.height)
    print(f"Loading time: {load_time:.6f} seconds")
    print(f"Cleaning time: {cleaning_time:.6f} seconds")

    return {
        "library": "Polars",
        "loading_time": load_time,
        "cleaning_time": cleaning_time
    }


def compare_results(pandas_results, polars_results):
    print("\n========== PERFORMANCE COMPARISON ==========")

    loading_speedup = (
        pandas_results["loading_time"] /
        polars_results["loading_time"]
    )

    cleaning_speedup = (
        pandas_results["cleaning_time"] /
        polars_results["cleaning_time"]
    )

    print(f"Loading speedup: {loading_speedup:.2f}x")
    print(f"Cleaning speedup: {cleaning_speedup:.2f}x")


def run_multiple_benchmarks(file_path, iterations=5):
    pandas_runs = []
    polars_runs = []

    for i in range(iterations):
        print(f"\n========== ITERATION {i + 1} ==========")

        pandas_result = benchmark_pandas(file_path)
        polars_result = benchmark_polars(file_path)

        pandas_runs.append(pandas_result)
        polars_runs.append(polars_result)

    avg_pandas_loading = sum(
        result["loading_time"] for result in pandas_runs
    ) / iterations

    avg_polars_loading = sum(
        result["loading_time"] for result in polars_runs
    ) / iterations

    avg_pandas_cleaning = sum(
        result["cleaning_time"] for result in pandas_runs
    ) / iterations

    avg_polars_cleaning = sum(
        result["cleaning_time"] for result in polars_runs
    ) / iterations

    print("\n========== AVERAGE RESULTS ==========")
    print(f"Pandas loading: {avg_pandas_loading:.6f} seconds")
    print(f"Polars loading: {avg_polars_loading:.6f} seconds")
    print(f"Pandas cleaning: {avg_pandas_cleaning:.6f} seconds")
    print(f"Polars cleaning: {avg_polars_cleaning:.6f} seconds")

    print("\n========== AVERAGE SPEEDUP ==========")
    print(f"Loading: {avg_pandas_loading / avg_polars_loading:.2f}x")
    print(f"Cleaning: {avg_pandas_cleaning / avg_polars_cleaning:.2f}x")

    return {
    "pandas_loading": avg_pandas_loading,
    "polars_loading": avg_polars_loading,
    "pandas_cleaning": avg_pandas_cleaning,
    "polars_cleaning": avg_polars_cleaning
    }



def verify_cleaned_data(file_path):
    pandas_df = pd.read_csv(file_path)
    polars_df = pl.read_csv(file_path)

    text_columns = ["instruction", "context", "response", "category"]

    for column in text_columns:
        pandas_df[column] = (
            pandas_df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    polars_df = polars_df.with_columns([
        pl.col(column)
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .alias(column)
        for column in text_columns
    ])

    pandas_records = pandas_df.to_dict(orient="records")
    polars_records = polars_df.to_dicts()

    print("\n========== DATA VALIDATION ==========")

    print("Pandas shape:", pandas_df.shape)
    print("Polars shape:", polars_df.shape)

    print(
        "Both datasets have same shape:",
        pandas_df.shape == polars_df.shape
    )

    print(
        "Both datasets have identical values:",
        pandas_records == polars_records
    )


def visualize_benchmark_results(
    pandas_loading,
    polars_loading,
    pandas_cleaning,
    polars_cleaning
):
    """Visualize Pandas vs Polars execution times."""

    operations = ["CSV Loading", "Text Cleaning"]

    pandas_times = [pandas_loading, pandas_cleaning]
    polars_times = [polars_loading, polars_cleaning]

    x = range(len(operations))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        [i - width / 2 for i in x],
        pandas_times,
        width,
        label="Pandas"
    )

    plt.bar(
        [i + width / 2 for i in x],
        polars_times,
        width,
        label="Polars"
    )

    plt.xlabel("Operations")
    plt.ylabel("Execution Time (seconds)")
    plt.title("Pandas vs Polars Performance Comparison")

    plt.xticks(list(x), operations)
    plt.legend()

    plt.tight_layout()

    output_path = Path("reports/day11_benchmark_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.show()

    print("\nBenchmark chart saved:", output_path)


def benchmark_memory_usage(file_path):
    """Compare DataFrame memory usage in Pandas and Polars."""

    # Load dataset using Pandas
    pandas_df = pd.read_csv(file_path)

    # Calculate Pandas DataFrame memory in MB
    pandas_memory = (
        pandas_df.memory_usage(deep=True).sum() / (1024 * 1024)
    )

    # Load dataset using Polars
    polars_df = pl.read_csv(file_path)

    # Calculate Polars DataFrame memory in MB
    polars_memory = (
        polars_df.estimated_size("b") / (1024 * 1024)
    )

    print("\n========== MEMORY USAGE COMPARISON ==========")

    print(f"Pandas memory usage: {pandas_memory:.2f} MB")
    print(f"Polars memory usage: {polars_memory:.2f} MB")

    if polars_memory > 0:
        memory_ratio = pandas_memory / polars_memory
        print(f"Pandas / Polars memory ratio: {memory_ratio:.2f}x")


if __name__ == "__main__":
    file_path = "data/raw/benchmark_dataset.csv"

    generate_large_dataset()

    verify_cleaned_data(file_path)

    benchmark_memory_usage(file_path)

    results = run_multiple_benchmarks(
        file_path,
        iterations=5
    )

    visualize_benchmark_results(
        results["pandas_loading"],
        results["polars_loading"],
        results["pandas_cleaning"],
        results["polars_cleaning"]
    )