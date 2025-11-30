# GestaCare: Dynamic Prediction of Preterm Birth and Gestational Age at Delivery

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

This repository contains the official PyTorch implementation of **GestaCare**, a deep learning framework designed for the dynamic prediction of preterm birth (PTB) risk and the estimation of gestational age at delivery using longitudinal electronic health records (EHR).

**GestaCare** addresses the challenge of integrating static baseline information with irregular, dynamic antenatal records. It utilizes a multi-channel recurrent architecture with an **adaptive feature recalibration module** to:

1.  **Dynamically Predict Risk:** binary classification of PTB risk at every antenatal visit.
2.  **Estimate Delivery Timeline:** Regression task for remaining time to delivery.
3.  **Provide Interpretability:** Identify clinically relevant feature importance patterns (e.g., L-shaped, V-shaped) and derive data-driven "safety zones" for biomarkers.

The model was validated on a large-scale cohort (N=59,950) spanning 21 years, outperforming state-of-the-art baselines in both singleton and twin pregnancies.

## System Architecture

The core model logic is implemented in `models/GestaCare.py`. The framework processes data through:

1.  **Multi-channel Feature Embedding:** Independent GRUs for each clinical variable.
2.  **Adaptive Recalibration:** A time-aware mechanism to re-weight features based on visit intervals.
3.  **Multitask Learning Head:** Simultaneous optimization of `Binary Cross Entropy` (for risk) and `MSE Loss` (for gestational age).

## Project Structure

```text
├── configs/                # Hyperparameter configurations for DL/ML models
├── datasets/               # Data loading, preprocessing, and collation tools
│   └── loader/             # Custom dataset classes and padding utilities
├── losses/                 # Custom loss functions (Multitask, Time-Aware)
├── metrics/                # Evaluation metrics (AUROC, AUPRC, OSMAE, Calibration)
├── models/                 # Model architectures
│   ├── GestaCare.py        # [CORE] Main GestaCare model implementation
│   ├── concare.py          # Baseline: ConCare
│   ├── mcgru.py            # Baseline: MCGRU
│   └── ...                 # Other baselines (Transformer, GRU, XGBoost, etc.)
├── pipelines/              # Training and validation loops (LightningModules)
│   ├── dl_pipeline.py      # Deep learning training pipeline
│   └── ml_pipeline.py      # Machine learning (scikit-learn/XGBoost) pipeline
├── utils/                  # Helper utilities (Threshold finding, Logger)
├── case_study.ipynb        # Jupyter notebook for case analysis and visualization
├── train.py                # Main entry point for training models
├── test.py                 # Main entry point for model evaluation
├── dl_tune.py              # Hyperparameter tuning script for Deep Learning
└── ml_tune.py              # Hyperparameter tuning script for Machine Learning
```

## ⚙️ Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/MedX-PKU/GestaCare.git
   cd GestaCare
   ```

2. **Create a virtual environment (Recommended):**

   ```bash
   uv .venv -p 3.12
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   This project uses `uv` for dependency management，since we have uv.lock, so just uv sync is ok!

   ```bash
   uv sync
   ```

## Data Preparation

Due to patient privacy regulations, the raw EHR dataset is not publicly available. However, the code is structured to accept custom datasets formatted as pickled Pandas DataFrames.

Expected directory structure for data:
`datasets/datasets/{dataset_name}/processed/{date}/fold_{k}/`

Each fold folder should contain:

*   `{mode}_x.pkl`: Dynamic features (List of arrays, shape `[Seq_Len, Feature_Dim]`).
*   `{mode}_x_static.pkl`: Static baseline features (List of arrays).
*   `{mode}_y.pkl`: Labels (Classification & Regression targets).
*   `{mode}_pid.pkl`: Patient IDs.
*   `{mode}_time_interval.pkl`: Time elapsed between visits.

*Note: `{mode}` corresponds to `train`, `val`, or `test`.*

## Usage

### Model Training

To train the GestaCare model (or baselines), use `train.py`. You can modify configurations in `configs/` or pass arguments dynamically.

**Example: Training GestaCare on Singleton Data**

```bash
python train.py
```

*Configuration is managed via `configs/dl_best_hyparams_Obstetrics_solo.py` or similar config files. Ensure you select the correct configuration index in the `__main__` block of `train.py`.*

To switch between models (e.g., GestaCare vs. MCGRU) or tasks (Multitask vs. Outcome-only), modify the dictionary in the config file:

```python
{
    'model': 'GestaCare',  # Options: GestaCare, MCGRU, GRU, ConCare, etc.
    'task': 'multitask',   # Options: multitask, outcome, los
    'dataset': 'Obstetrics_solo',
    ...
}
```

### Evaluation

To evaluate a trained model on the test set:

```bash
python test.py
```

This script loads the best checkpoint, performs probability calibration (Platt scaling or Isotonic regression), optimizes the decision threshold on the validation set, and reports metrics including AUROC, AUPRC, and MAE.

### Hyperparameter Tuning

We provide scripts for automated hyperparameter tuning using `wandb` (Weights & Biases).

* **Deep Learning Models:**

  ```bash
  python dl_tune.py
  ```

* **Machine Learning Baselines:**

  ```bash
  python ml_tune.py
  ```
