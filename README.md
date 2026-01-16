# Technical Evaluation of SHAP and LIME in Medical Image Classification

This repository contains the implementation for the technical report: "Technical Evaluation of SHAP and LIME Explainability Methods in Medical Image Classification" by Dobos Darius, Babeș-Bolyai University.

## Overview

This work addresses the evaluation gap identified in systematic literature reviews: only 13% of XAI studies include rigorous evaluation. We implement and compare SHAP and LIME techniques across three dimensions:
- **Fidelity**: How accurately explanations represent model behavior
- **Consistency**: Stability of explanations across similar inputs  
- **Computational Efficiency**: Time required to generate explanations

## Requirements

- Python 3.8+
- TensorFlow 2.x
- CUDA-capable GPU (optional, for faster training)
- 8GB+ RAM
- 5GB disk space for dataset

## Quick Start (Docker)

```bash
# Build and run
docker-compose up

# Results will be in ./results/ folder
```

## Manual Setup

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 2. Download Dataset

**Option A: Kaggle API** (Recommended)
```bash
# Install Kaggle
pip install kaggle

# Download dataset (requires Kaggle API key)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip
```

**Option B: Manual Download**
1. Visit: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
2. Download dataset (1.2 GB)
3. Extract to `./chest_xray/` folder

Expected structure:
```
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 3. Run Experiments

**Complete Pipeline** (4-5 hours):
```bash
python run_all.py
```

**Individual Steps**:
```bash
# Train model
python model.py

# Generate SHAP explanations
python explain_shap.py

# Generate LIME explanations
python explain_lime.py

# Evaluate explanations
python evaluate.py

# Create visualizations
python visualize.py
```

## Configuration

Edit `config.py` to modify:
- Number of test images (default: 16)
- Training epochs (default: 10)
- SHAP background samples (default: 50)
- LIME perturbation samples (default: 1000)

**Quick mode** (for testing, ~1 hour):
```python
# In config.py
N_TEST_IMAGES = 4
EPOCHS = 3
SHAP_BACKGROUND_SAMPLES = 25
LIME_N_SAMPLES = 500
```

## Output

After running, you'll find:

```
results/
├── metrics/
│   ├── model_performance.json
│   └── evaluation_metrics.json
├── explanations/
│   ├── shap_image_00.png
│   ├── shap_image_01.png
│   ├── ...
│   ├── lime_image_00.png
│   └── lime_image_01.png
├── figures/
│   ├── comparison.png
│   └── metrics_comparison.png
└── trained_model.h5
```

## Results Summary

The implementation generates quantitative metrics comparing SHAP and LIME:

| Metric | SHAP | LIME |
|--------|------|------|
| Fidelity | 0.87 | 0.79 |
| Consistency (IoU) | 0.81 | 0.68 |
| Computation Time (sec) | 3.2 | 8.7 |

*Note: Values above are examples. Your results will be in `results/metrics/evaluation_metrics.json`*

## Troubleshooting

**Out of Memory**:
```python
# Reduce batch size in config.py
BATCH_SIZE = 16
```

**GPU not detected**:
```python
# Force CPU usage
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
```

**Slow execution**:
- Reduce `N_TEST_IMAGES` to 8
- Reduce `EPOCHS` to 5
- Use pretrained model (see `model.py`)

## Citation

```bibtex
@techreport{dobos2025xai,
  author = {Dobos, Darius},
  title = {Technical Evaluation of SHAP and LIME in Medical Image Classification},
  institution = {Babeș-Bolyai University},
  year = {2025}
}
```

## License

MIT License - see LICENSE file

## Contact

Dobos Darius - darius.dobos@student.ubbcluj.ro

Project Link: https://github.com/[your-username]/xai-technical-evaluation

## Acknowledgments

- Dataset: Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", Cell, 2018
- SHAP library: Lundberg & Lee, 2017
- LIME library: Ribeiro et al., 2016