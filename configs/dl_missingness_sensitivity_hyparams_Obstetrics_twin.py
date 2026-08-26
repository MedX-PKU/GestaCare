from copy import deepcopy

from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as _dl_best_hparams


_BASE_GESTACARE_OUTCOME_CONFIG = _dl_best_hparams[2]
_BASE_GESTACARE_LOS_CONFIG = _dl_best_hparams[3]

_MISSINGNESS_SPECS = [
    {
        "missingness_threshold": 0.6,
        "missingness_label": "le60",
        "dataset_date": "260513_twin_missing_le60",
        "lab_dim": 21,
        "demo_dim": 28,
        "largest_seq_len": 72,
    },
    {
        "missingness_threshold": 0.7,
        "missingness_label": "le70",
        "dataset_date": "260513_twin_missing_le70",
        "lab_dim": 34,
        "demo_dim": 28,
        "largest_seq_len": 72,
    },
    {
        "missingness_threshold": 0.8,
        "missingness_label": "le80",
        "dataset_date": "260513_twin_missing_le80",
        "lab_dim": 40,
        "demo_dim": 28,
        "largest_seq_len": 72,
    },
]


def _build_config(base_config, spec):
    config = deepcopy(base_config)
    config.update(
        {
            "dataset": "Obstetrics_twin",
            "model": "GestaCare",
            "stage": "missingness_sensitivity",
            "missingness_threshold": spec["missingness_threshold"],
            "missingness_label": spec["missingness_label"],
            "dataset_date": spec["dataset_date"],
            "log_date": spec["dataset_date"],
            "lab_dim": spec["lab_dim"],
            "demo_dim": spec["demo_dim"],
            "largest_seq_len": spec["largest_seq_len"],
        }
    )
    return config


dl_missingness_sensitivity_hparams = []
for _spec in _MISSINGNESS_SPECS:
    dl_missingness_sensitivity_hparams.append(
        _build_config(_BASE_GESTACARE_OUTCOME_CONFIG, _spec)
    )
    dl_missingness_sensitivity_hparams.append(
        _build_config(_BASE_GESTACARE_LOS_CONFIG, _spec)
    )
