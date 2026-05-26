# Evaluation New

This folder contains an organized copy of the evaluation scripts.
The original files in the project root are untouched.

Structure
- evaluation_new/cli: command line entry points (wrappers)
- evaluation_new/recipes: full evaluation scripts (copies)
- evaluation_new/outputs: optional output location

Scripts
- evaluation_new/cli/evaluate.py: real vs synthetic metrics (features)
- evaluation_new/cli/evaluate_paired.py: SegDiff vs SPADE (paired, resize real)
- evaluation_new/cli/evaluate_final_images.py: SegDiff vs SPADE (distribution)
- evaluation_new/cli/evaluate_infarct.py: region specific comparison (mask)

Notes
- Default output directories match the original scripts.
- You can pass --output_dir to keep results inside evaluation_new/outputs.
