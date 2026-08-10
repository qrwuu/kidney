# Kidney WSI Retrieval

Python code for patch-level retrieval and patient-level classification in kidney transplant rejection whole-slide image analysis.

## Contents

- feature extraction with UNI2-h embeddings;
- structural retrieval and patch-level cross-domain benchmarks;
- patient-level retrieval and MIL baselines;
- ablation, sensitivity, and library-growth analyses.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Data, embeddings, model weights, and generated results are not included. Provide local input paths when running an analysis.

```bash
python src/level/patient_level_retrieval.py \
  --data-dir /path/to/patch_predictions \
  --label-csv /path/to/labels.csv \
  --output-dir results/main
```

For a cross-domain comparison, use the split file produced by the main analysis:

```bash
python src/level/patient_level_retrieval_cross_stain.py \
  --data-dir /path/to/cross_domain_patch_predictions \
  --label-csv /path/to/labels.csv \
  --fold-splits-json results/main/fold_splits.json \
  --output-dir results/cross_domain
```

## License

[MIT License](LICENSE)
