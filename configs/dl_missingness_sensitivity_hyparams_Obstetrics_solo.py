from copy import deepcopy

from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as _dl_best_hparams


_BASE_GESTACARE_CONFIG = _dl_best_hparams[0]

_MISSINGNESS_SPECS = [
    {
        "missingness_threshold": 0.6,
        "missingness_label": "le60",
        "dataset_date": "260513_solo_missing_le60",
        "lab_dim": 21,
        "demo_dim": 25,
        "largest_seq_len": 65,
    },
    {
        "missingness_threshold": 0.7,
        "missingness_label": "le70",
        "dataset_date": "260513_solo_missing_le70",
        "lab_dim": 28,
        "demo_dim": 25,
        "largest_seq_len": 65,
    },
    {
        "missingness_threshold": 0.8,
        "missingness_label": "le80",
        "dataset_date": "260513_solo_missing_le80",
        "lab_dim": 40,
        "demo_dim": 25,
        "largest_seq_len": 65,
    },
]


def _build_config(spec):
    config = deepcopy(_BASE_GESTACARE_CONFIG)
    config.update(
        {
            "dataset": "Obstetrics_solo",
            "task": "multitask",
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


dl_missingness_sensitivity_hparams = [_build_config(spec) for spec in _MISSINGNESS_SPECS]
