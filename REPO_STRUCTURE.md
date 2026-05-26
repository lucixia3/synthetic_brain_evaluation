# SynthVal — Repository Structure

Code-only snapshot prepared for GitHub. No datasets, model checkpoints, generated figures, or results are included — only source code, configuration, and documentation.

## Layout

```
SynthVal-github/
├── .github/workflows/         # CI: PyPI publish, Sphinx docs
├── docs/                      # Sphinx documentation sources
│   ├── source/                # conf.py, index.rst
│   ├── frd_documentation.md
│   ├── Makefile / make.bat
│   └── requirements.txt
├── synthval/                  # Main Python package
│   ├── __init__.py
│   ├── configs.py
│   ├── features_extraction.py
│   ├── metrics.py
│   └── utilities.py
├── frd_score/                 # FRD score implementations
│   ├── README.md
│   ├── noxfile.py / pytest.ini / .gitignore
│   ├── frd_v0/                # Original FRD
│   │   ├── src/frd_score/     # Package source
│   │   ├── tests/             # Unit tests
│   │   ├── setup.py / setup.cfg / pyproject.toml
│   │   └── requirements.{in,txt}
│   └── frd_v1/                # Refactored FRD
│       ├── src/               # dataset, radiomics_utils, utils
│       │   └── configs/2D_extraction.yaml
│       ├── tests/
│       ├── compute_frd.py
│       └── ood_detection.py
├── evaluation_new/            # Modular evaluation entry points
│   ├── cli/                   # Thin CLI wrappers
│   └── recipes/               # Full evaluation pipelines
├── examples/                  # Minimal usage examples (no bundled data)
│   ├── features_extraction_example.py
│   ├── frd_example.py
│   └── metrics_computation_example.py
├── scripts/                   # Standalone scripts
│   ├── evaluate*.py           # Evaluation entry points
│   ├── ROI_FRD.py             # Region-of-interest FRD
│   ├── count_lesion.py
│   ├── diagnose_images.py
│   ├── find_missing_number.py
│   ├── normalize_images.py
│   └── evaluation_new.py
├── tests/                     # Top-level tests (no test_data)
├── .gitignore
├── LICENSE
├── README.rst                 # Project README
├── QUICK_START.md
├── CHANGELOG_FRD.md
├── ADAPTATION_SUMMARY.md
├── FRD_IMPLEMENTATION_SUMMARY.md
├── requirements.txt
├── setup.cfg
└── setup.py
```

## What was excluded

- `__pycache__/`, `*.egg-info/`, `synthval_env/` — build / virtualenv artefacts
- `comparison_results/`, `evaluation_results/`, `outputs/`, `region_comparison_result_infarcts/`, `visualized_masks/` — generated results
- `frd_v1/figs/`, `frd_v1/outputs/`, `evaluation_new/outputs/` — generated outputs
- `examples/data/`, `tests/test_data/` — bundled images, feature CSVs, model checkpoints
- Root-level CSVs (`real_features.csv`, `synth_features.csv`, `validation_results*.csv`), PNGs, and `images_used.json` — datasets / results
- `.DS_Store`, `*.save`, `frd_score/.git/`, `frd_score/.idea/`

## Reproducing data

Re-run the scripts in `scripts/` or the recipes in `evaluation_new/recipes/` on your own dataset to regenerate features and results.
