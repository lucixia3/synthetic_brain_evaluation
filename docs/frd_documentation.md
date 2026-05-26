# Frechet Radiomic Distance (FRD)

## Overview

The **Frechet Radiomic Distance (FRD)** is a similarity metric specifically designed for evaluating the quality of synthetically generated medical images by comparing their radiomic feature distributions. It extends the Frechet distance concept to radiomic feature spaces, providing a comprehensive measure of the distance between real and synthetic radiomic feature distributions.

## Mathematical Definition

The FRD is computed as follows:

$$\text{FRD} = \|\mu_{\text{real}} - \mu_{\text{synth}}\|^2 + \text{Tr}(\Sigma_{\text{real}}) + \text{Tr}(\Sigma_{\text{synth}}) - 2 \cdot \text{Tr}(\sqrt{\Sigma_{\text{real}} \Sigma_{\text{synth}}})$$

Where:
- $\mu_{\text{real}}, \mu_{\text{synth}}$ are the mean vectors of the real and synthetic feature distributions
- $\Sigma_{\text{real}}, \Sigma_{\text{synth}}$ are the covariance matrices of the distributions
- $\text{Tr}(\cdot)$ denotes the matrix trace operation
- $\sqrt{\cdot}$ denotes the matrix square root

## Key Features

### 1. **Feature Normalization**
- Applies z-score normalization by default to handle features with different scales
- Useful when radiomic features have heterogeneous units (e.g., intensity, shape, texture)
- Can be disabled if features are already normalized

### 2. **Numerical Stability**
- Implements regularization by adding a small offset to covariance matrices
- Includes fallback eigenvalue decomposition for ill-conditioned matrices
- Handles edge cases like 1D feature spaces

### 3. **Interpretability**
- Lower FRD values indicate better similarity between distributions
- Provides a single scalar metric for easy comparison
- Scale-invariant when normalization is enabled

## Usage

### Basic Usage

```python
import pandas as pd
from synthval.metrics import FrechetRadiomicDistance

# Load your radiomic features
real_features_df = pd.read_csv("real_radiomic_features.csv")
synth_features_df = pd.read_csv("synth_radiomic_features.csv")

# Initialize the metric
frd = FrechetRadiomicDistance(eps=1e-6, normalize=True)

# Compute the distance
frd_value = frd.calculate(real_features_df, synth_features_df)
print(f"FRD: {float(frd_value):.6f}")
```

### Advanced Usage

```python
# Disable normalization (if features are already normalized)
frd_no_norm = FrechetRadiomicDistance(eps=1e-6, normalize=False)

# Use custom epsilon for numerical stability
frd_custom = FrechetRadiomicDistance(eps=1e-5, normalize=True)

# Compute distances
value_no_norm = frd_no_norm.calculate(real_df, synth_df)
value_custom = frd_custom.calculate(real_df, synth_df)
```

## Parameters

### `__init__` Parameters

- **`eps`** (float, default=1e-6): Small offset added to covariance matrices to ensure numerical stability and positive definiteness
- **`normalize`** (bool, default=True): Whether to apply z-score normalization to features before computing the metric

### `calculate` Method Parameters

- **`real_dist_df`** (pandas.DataFrame): Radiomic features extracted from real images
- **`synth_dist_df`** (pandas.DataFrame): Radiomic features extracted from synthetic images

## When to Use FRD

### Recommended For:
- Evaluating synthetic medical image quality based on radiomic properties
- Comparing different image synthesis methods
- Quality assurance in synthetic data generation pipelines
- Assessing whether synthetic images preserve radiomic feature distributions

### Not Recommended For:
- Pixel-level image comparisons (use SSIM, LPIPS instead)
- Single-image quality assessment (requires distributions)
- Real-time applications (requires full feature distribution computation)

## Advantages

1. **Comprehensive Distribution Comparison**: Considers both mean and covariance differences
2. **Handling Heterogeneous Features**: Feature normalization handles radiomic features with different scales
3. **Scale Invariant**: When normalization is enabled, the metric is invariant to feature scaling
4. **Established Theory**: Based on well-established Frechet distance theory
5. **Numerical Stability**: Includes robust handling of numerical edge cases

## Limitations

1. **Requires Large Samples**: Accurate covariance estimation requires sufficient samples
2. **Assumes Gaussian Distributions**: More reliable when features approximately follow Gaussian distributions
3. **Sensitive to Outliers**: Covariance computation can be affected by outliers
4. **Computational Cost**: Computing matrix square roots can be computationally expensive

## Comparison with Other Metrics

| Metric | Input Type | Aspect Evaluated |
|--------|-----------|------------------|
| FRD | Feature vectors | Distribution shape & scale |
| Frechet Distance | Feature vectors | Distribution shape & scale (without normalization) |
| Wasserstein Distance | Feature vectors | Distribution transport cost |
| SSIM | Image pairs | Structural similarity |
| LPIPS | Image pairs | Perceptual similarity |

## References

1. Vallières, M., Zwanenburg, A., Buda, A., et al. (2015). "The Importance of Standardization for Radiomic Studies." Radiotherapy and Oncology.

2. Heusel, M., Ramsauer, H., Unterthiner, T., et al. (2016). "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium." Neural Information Processing Systems.

3. van Griethuysen, J. J., Fedorov, A., Parmar, C., et al. (2017). "Computational Radiomics System to Decode the Radiographic Phenotype." Cancer Research.

## Example Output

```
FRD value (with normalization): 1.071751
  - Lower values: synthetic features are more similar to real features
  - Higher values: synthetic features differ more from real features
```

## See Also

- [FrechetDistance](../synthval/metrics.py) - Standard Frechet distance without feature normalization
- [Wasserstein Distance](../synthval/metrics.py) - Alternative distribution distance metric
- [Energy Distance](../synthval/metrics.py) - Another distribution comparison metric
