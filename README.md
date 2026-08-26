# GestaCare

[![Paper](https://img.shields.io/badge/npj%20Digital%20Medicine-2026-5b2c83.svg)](https://www.nature.com/articles/s41746-026-03071-w)
[![Live demo](https://img.shields.io/badge/Live%20demo-gestacare.pages.dev-0f766e.svg)](https://gestacare.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab.svg)](https://www.python.org/downloads/)

GestaCare is a longitudinal EHR model for dynamic preterm-birth (PTB) risk prediction and time-to-delivery estimation. At each antenatal visit it combines routine laboratory measurements, baseline characteristics, and the time since prior visits to update both outputs—without requiring specialised assays.

The framework and validation study are described in [npj Digital Medicine](https://www.nature.com/articles/s41746-026-03071-w) (DOI: [10.1038/s41746-026-03071-w](https://doi.org/10.1038/s41746-026-03071-w)). Try the companion [web demo](https://gestacare.pages.dev/) to explore the model's risk trajectories and explanations using bundled demonstration cases.

<p align="center">
  <img src="assets/research_overview.png" alt="GestaCare research overview: longitudinal EHR inputs, model architecture, medical knowledge extraction, and interactive AI-doctor outputs" width="900" />
</p>

<p align="center"><em>Research overview (Figure 1). Reproduced from the open-access article under CC BY 4.0.</em></p>

## Why GestaCare?

- **Dynamic:** predictions are refreshed as new antenatal records arrive.
- **Joint objectives:** PTB classification and remaining-weeks regression are learned together.
- **Clinically inspectable:** feature-level attention and longitudinal trajectories make the model's signals easier to examine.
- **Routine data:** the workflow is designed around commonly collected EHR variables rather than specialised assays.

## Method at a glance

1. Longitudinal laboratory and visit features are encoded with independent recurrent channels, while static baseline features are retained.
2. A time-aware adaptive recalibration module adjusts feature contributions according to the clinical context and visit interval.
3. Multitask heads produce a PTB probability and an estimate of remaining weeks to delivery.
4. Attention and feature-behaviour analyses expose the signals behind individual trajectories and cohort-level patterns.

## Results in brief

The published study covers 14 calendar years (2011–2024) from a large single-centre cohort, followed by prospective same-centre temporal and external validation.

| Evaluation | Singleton pregnancies | Twin pregnancies |
| --- | ---: | ---: |
| Retrospective cohort | 56,373 | 3,577 |
| Prospective same-centre AUROC / AUPRC | 0.841 / 0.478 | 0.785 / 0.856 |
| Prospective external AUROC / AUPRC | 0.810 / 0.328 | 0.644 / 0.686 |

These figures are reproduced from the paper; they are not computed from the small demo bundle.

## Explore the web demo

Open **[gestacare.pages.dev](https://gestacare.pages.dev/)** and choose the singleton or twin cohort. Each cohort contains ten bundled demonstration patients (`PW1`–`PW10`). You can inspect:

- the evolving PTB risk and estimated delivery timeline;
- the features receiving the greatest model attention at each visit; and
- indicator-level cohort summaries and risk-stratified visualisations.

The demo is for research illustration, not medical advice or clinical decision-making.

## Repository layout

```text
configs/       Published hyperparameter configurations
datasets/      Preprocessing, loading, padding, and feature definitions
losses/        Multitask and time-aware objectives
metrics/       AUROC, AUPRC, calibration, regression, and fairness metrics
models/        GestaCare and comparison architectures
pipelines/     Training and evaluation loops
scripts/       Case-study and analysis entry points
utils/         Analysis, logging, and reproducibility helpers
train.py       Train GestaCare or a baseline
test.py        Evaluate a trained model
dl_tune.py     Deep-learning hyperparameter sweeps
ml_tune.py     Classical-ML hyperparameter sweeps
```

## Quick start

The repository contains the implementation and configuration, not the restricted clinical cohort or trained checkpoints.

```bash
git clone https://github.com/MedX-PKU/GestaCare.git
cd GestaCare
uv sync
```

Prepare a private dataset using the data contract below, then select the matching configuration in `configs/`:

```bash
python train.py       # train a configured model
python test.py        # evaluate a trained model
python dl_tune.py     # optional deep-learning sweep
python ml_tune.py     # optional classical-ML sweep
```

## Data contract

Raw EHR data are not redistributed. For local, authorised experiments, processed folds are expected at:

```text
datasets/datasets/{dataset_name}/processed/{date}/fold_{k}/
```

Each fold contains `{mode}_x.pkl`, `{mode}_x_static.pkl`, `{mode}_y.pkl`, `{mode}_pid.pkl`, and `{mode}_time_interval.pkl`, where `{mode}` is `train`, `val`, or `test`. The exact feature dimensions and dates are specified by the selected configuration.

For privacy, raw extracts, patient-level tables, notebooks with embedded outputs, logs, checkpoints, and other experiment artifacts are ignored by Git. Only the small, de-identified demo assets needed by the web demo are versioned.

## Citation

```bibtex
@article{gu2026gestacare,
  title   = {Dynamic prediction of preterm birth and gestational age at delivery based on longitudinal electronic health records},
  author  = {Gu, Lei and Li, Wenqiang and Zhu, Yinghao and Li, Shuang and Wang, Ying and Zhu, Yuanfang and Xi, Hanxu and Ji, Hong and Li, Jiaxin and Zhai, Yujia and Sui, Dehao and Wang, Zixiang and Gao, Junyi and Sun, Bo and Wang, Yasha and Yu, Lequan and Wei, Yuan and Ma, Liantao and Wu, Tianchen},
  journal = {npj Digital Medicine},
  year    = {2026},
  doi     = {10.1038/s41746-026-03071-w},
  url     = {https://doi.org/10.1038/s41746-026-03071-w}
}
```

## License

The code is released under the MIT License. Clinical data remain subject to their original governance and access restrictions.
