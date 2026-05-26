"""
Example script demonstrating the usage of the Frechet Radiomic Distance (FRD) metric.

The Frechet Radiomic Distance is a similarity metric designed for evaluating the quality of
synthetically generated medical images by comparing their radiomic feature distributions.
It extends the Frechet distance concept to radiomic feature spaces.
"""

import numpy as np
import pandas as pd
from synthval.metrics import FrechetRadiomicDistance


def example_basic_usage():
    """
    Basic example showing how to compute FRD between real and synthetic radiomic features.
    """
    print("=" * 80)
    print("Example 1: Basic FRD Computation")
    print("=" * 80)

    # Generate synthetic radiomic features
    np.random.seed(42)

    # Real radiomic features (e.g., extracted from real CT images)
    real_features = np.random.normal(loc=100, scale=15, size=(100, 15))
    real_df = pd.DataFrame(
        real_features,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )

    # Synthetic radiomic features (e.g., extracted from synthetic CT images)
    synth_features = np.random.normal(loc=102, scale=16, size=(100, 15))
    synth_df = pd.DataFrame(
        synth_features,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )

    # Initialize FRD metric with normalization enabled
    frd_metric = FrechetRadiomicDistance(eps=1e-6, normalize=True)

    # Compute the metric
    frd_value = frd_metric.calculate(real_df, synth_df)

    print(f"\nDataset sizes:")
    print(f"  Real features: {real_df.shape}")
    print(f"  Synthetic features: {synth_df.shape}")
    print(f"\nFRD value (with normalization): {float(frd_value):.6f}")
    print(f"  Lower FRD values indicate better similarity between distributions")


def example_with_without_normalization():
    """
    Example comparing FRD computation with and without feature normalization.
    """
    print("\n" + "=" * 80)
    print("Example 2: Effect of Normalization")
    print("=" * 80)

    np.random.seed(42)

    real_features = np.random.normal(loc=100, scale=15, size=(50, 10))
    real_df = pd.DataFrame(
        real_features,
        columns=[f"feature_{i}" for i in range(10)]
    )

    synth_features = np.random.normal(loc=102, scale=16, size=(50, 10))
    synth_df = pd.DataFrame(
        synth_features,
        columns=[f"feature_{i}" for i in range(10)]
    )

    # With normalization
    frd_norm = FrechetRadiomicDistance(normalize=True)
    value_norm = float(frd_norm.calculate(real_df, synth_df))

    # Without normalization
    frd_no_norm = FrechetRadiomicDistance(normalize=False)
    value_no_norm = float(frd_no_norm.calculate(real_df, synth_df))

    print(f"\nFRD with normalization (z-score): {value_norm:.6f}")
    print(f"FRD without normalization: {value_no_norm:.6f}")
    print(f"\nNotes:")
    print(f"  - Normalization applies z-score normalization to features")
    print(f"  - Useful when features have different scales/ranges")
    print(f"  - Recommended for radiomic features with heterogeneous units")


def example_multiple_comparisons():
    """
    Example comparing FRD values for different levels of synthetic image quality.
    """
    print("\n" + "=" * 80)
    print("Example 3: Quality Assessment with Multiple Comparisons")
    print("=" * 80)

    np.random.seed(42)

    # Real features (reference)
    real_features = np.random.normal(loc=100, scale=15, size=(100, 15))
    real_df = pd.DataFrame(
        real_features,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )

    frd_metric = FrechetRadiomicDistance(eps=1e-6, normalize=True)

    # Compare with synthetic data of varying quality
    frd_values = {}

    # High quality synthetic data (small deviation from real)
    synth_high = np.random.normal(loc=100.5, scale=15.2, size=(100, 15))
    synth_high_df = pd.DataFrame(
        synth_high,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )
    frd_values["High Quality"] = float(frd_metric.calculate(real_df, synth_high_df))

    # Medium quality synthetic data
    synth_medium = np.random.normal(loc=102, scale=16, size=(100, 15))
    synth_medium_df = pd.DataFrame(
        synth_medium,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )
    frd_values["Medium Quality"] = float(frd_metric.calculate(real_df, synth_medium_df))

    # Low quality synthetic data (large deviation from real)
    synth_low = np.random.normal(loc=110, scale=25, size=(100, 15))
    synth_low_df = pd.DataFrame(
        synth_low,
        columns=[f"radiomic_feature_{i}" for i in range(15)]
    )
    frd_values["Low Quality"] = float(frd_metric.calculate(real_df, synth_low_df))

    print("\nFRD values for different synthetic data qualities:")
    for quality_level, frd_value in sorted(frd_values.items(), key=lambda x: x[1]):
        print(f"  {quality_level}: {frd_value:.6f}")
    print("\n  (Lower values indicate better quality)")


if __name__ == "__main__":
    example_basic_usage()
    example_with_without_normalization()
    example_multiple_comparisons()
    print("\n" + "=" * 80)
    print("All examples completed successfully!")
    print("=" * 80)
