# Zero-Shot MedGemma for Lumbar Spinal Stenosis Detection

Zero-shot pipeline for detecting lumbar spinal stenosis from MRI using Google's MedGemma-4B-IT with three novel techniques: 4-bit quantization, Chain-of-Thought clinical reasoning, and Self-Consistency decoding.

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 79.3% (222/280) |
| Macro F1 | 79.3% |
| High-confidence accuracy | 91.1% |
| Inference time | 155 ms |

## Data

Download the dataset from Kaggle and extract to the `data/` folder:

```bash
curl -L -o ./lumbar-coordinate-pretraining-dataset.zip \
  https://www.kaggle.com/api/v1/datasets/download/brendanartley/lumbar-coordinate-pretraining-dataset
unzip lumbar-coordinate-pretraining-dataset.zip -d ./data
rm lumbar-coordinate-pretraining-dataset.zip
```

## Installation

```bash
uv venv
uv pip install -r requirements.txt
```

## Usage

**Run inference:**
```bash
python src/medgemma_pipeline.py --data_dir ./data --output ./results/evaluation_results.ndjson
```

**Enable all techniques:**
```bash
python src/medgemma_pipeline.py --use_cot --self_consistency --self_consistency_k 5
```

**Evaluate results:**
```bash
python src/evaluate_results.py --results ./results/evaluation_results.ndjson --output_dir ./visualizations
```

## Project Structure

```
├── src/
│   ├── medgemma_pipeline.py    # Inference pipeline
│   └── evaluate_results.py     # Evaluation and plots
├── data/                       # MRI datasets (not included)
├── results/                    # Inference outputs
├── visualizations/             # Generated figures
└── docs/                       # Paper (LaTeX)
```