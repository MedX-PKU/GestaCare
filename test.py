import lightning as L
from copy import deepcopy
from pathlib import Path
import argparse
import pandas as pd
import numpy as np 
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from scipy import stats
import torch 
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as dl_best_hparams_solo
from configs.dl_missingness_sensitivity_hyparams_Obstetrics_solo import (
    dl_missingness_sensitivity_hparams as dl_missingness_sensitivity_hparams_solo,
)
from configs.ml_best_hyparams_Obstetrics_solo import ml_best_hparams as ml_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as dl_best_hparams_twin
from configs.dl_missingness_sensitivity_hyparams_Obstetrics_twin import (
    dl_missingness_sensitivity_hparams as dl_missingness_sensitivity_hparams_twin,
)
from configs.ml_best_hyparams_Obstetrics_twin import ml_best_hparams as ml_best_hparams_twin

from datasets.loader.datamodule import EhrDataModule, EhrDataset
from datasets.loader.load_los_info import get_los_info
from datasets.loader.merge_dynamic_static import merge_dynamic_static
from pipelines import DlPipeline, MlPipeline
from metrics import get_all_metrics, find_optimal_threshold, es_score, osmae_score
import os
from datetime import datetime
from utils.get_logger import get_logger
torch.set_float32_matmul_precision('medium')

DATASET_DEFAULTS = {
    "Obstetrics_solo": {
        "dataset_date": "260513_solo",
        "log_date": "260513_solo",
    },
    "Obstetrics_twin": {
        "dataset_date": "260513_twin",
        "log_date": "260513_twin",
    },
}
SELECTED_FINAL_BASELINE_MODELS = ("XGBoost", "MLP", "GRU", "MCGRU")
FINAL_BASELINE_CONFIG_SETS = {
    "final_baselines": ("solo", "twin"),
    "final_baselines_solo": ("solo",),
    "final_baselines_twin": ("twin",),
}
ML_MODELS = {"RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"}

date = '260513_solo'
dataset_date = '260513_solo'

dataset_to_process = "solo"
TEST_MODE = "internal"

PROSPECTIVE_DATA_DATE = "20260511_prospective_validation"
PROSPECTIVE_COHORTS = [
    "test_prospective_puth",
    "test_prospective_shenzhen",
]
RETROSPECTIVE_POOLED_OOF_COHORT = "retrospective_pooled_oof"
SOLO_RETROSPECTIVE_OOF_MODEL_LOG_DATE = "260513_solo"
SOLO_RETROSPECTIVE_OOF_DATA_DATE = "260522_solo"
TWIN_RETROSPECTIVE_OOF_MODEL_LOG_DATE = "260513_twin"
TWIN_RETROSPECTIVE_OOF_DATA_DATE = "260513_twin"

SOLO_PROSPECTIVE_MODEL_LOG_DATE = "260513_solo"
SOLO_PROSPECTIVE_TRAIN_DATA_DATE = "260513_solo"
TWIN_PROSPECTIVE_MODEL_LOG_DATE = "260513_twin"
TWIN_PROSPECTIVE_TRAIN_DATA_DATE = "260513_twin"

if dataset_to_process == "solo":
    dl_best_hparams = dl_best_hparams_solo
    ml_best_hparams = ml_best_hparams_solo
elif dataset_to_process == "twin":
    dl_best_hparams = dl_best_hparams_twin
    ml_best_hparams = ml_best_hparams_twin


def get_config_dataset_date(config):
    dataset_defaults = DATASET_DEFAULTS.get(config["dataset"], {})
    return config.get("dataset_date", dataset_defaults.get("dataset_date", dataset_date))


def get_config_log_date(config):
    dataset_defaults = DATASET_DEFAULTS.get(config["dataset"], {})
    return config.get("log_date", dataset_defaults.get("log_date", date))


def stamp_config_with_dataset_defaults(config):
    stamped_config = deepcopy(config)
    dataset_defaults = DATASET_DEFAULTS.get(stamped_config["dataset"], {})
    if dataset_defaults:
        stamped_config.setdefault("dataset_date", dataset_defaults["dataset_date"])
        stamped_config.setdefault("log_date", dataset_defaults["log_date"])
    return stamped_config


def get_hparams_for_pregnancy_type(pregnancy_type):
    if pregnancy_type == "solo":
        return dl_best_hparams_solo, ml_best_hparams_solo
    if pregnancy_type == "twin":
        return dl_best_hparams_twin, ml_best_hparams_twin
    raise ValueError(f"Unsupported pregnancy type: {pregnancy_type}")


def get_final_baseline_configs(pregnancy_types, model_names=None):
    selected_model_names = tuple(model_names or SELECTED_FINAL_BASELINE_MODELS)
    selected_configs = []
    task_order = {"outcome": 0, "los": 1, "multitask": 2}

    for pregnancy_type in pregnancy_types:
        dl_hparams, ml_hparams = get_hparams_for_pregnancy_type(pregnancy_type)
        all_configs = list(ml_hparams) + list(dl_hparams)
        for model_name in selected_model_names:
            matching_configs = [
                config for config in all_configs
                if config["model"] == model_name
            ]
            matching_configs.sort(key=lambda config: task_order.get(config["task"], 99))
            selected_configs.extend(
                stamp_config_with_dataset_defaults(config)
                for config in matching_configs
            )

    missing_models = set(selected_model_names) - {config["model"] for config in selected_configs}
    if missing_models:
        raise ValueError(f"No test configs found for selected baseline models: {sorted(missing_models)}")

    return selected_configs


def is_ml_model(config):
    return config["model"] in ML_MODELS


def set_default_largest_seq_len(config):
    if "largest_seq_len" in config:
        return
    if config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 65
    elif config['dataset'] == "Obstetrics_twin":
        config['largest_seq_len'] = 72


def align_largest_seq_len_with_checkpoint(config, checkpoint_path):
    if config.get("model") != "GestaCare":
        return

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    positional_encoding = state_dict.get("ehr_encoder.PositionalEncoding.pe")
    if positional_encoding is None or positional_encoding.ndim < 2:
        return

    inferred_largest_seq_len = int(positional_encoding.shape[1]) - 10
    if inferred_largest_seq_len <= 0:
        return

    configured_largest_seq_len = config.get("largest_seq_len")
    if configured_largest_seq_len != inferred_largest_seq_len:
        print(
            "Aligning GestaCare largest_seq_len with checkpoint: "
            f"{configured_largest_seq_len} -> {inferred_largest_seq_len}"
        )
    config["largest_seq_len"] = inferred_largest_seq_len


def parse_thresholds(thresholds_text):
    if thresholds_text == "all":
        return None
    return {round(float(item.strip()), 2) for item in thresholds_text.split(",") if item.strip()}


def parse_folds(folds_text):
    folds = []
    for part in folds_text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            folds.extend(range(int(start), int(end) + 1))
        else:
            folds.append(int(part))
    return sorted(set(folds))


def filter_configs(configs, thresholds=None, tasks=None, models=None):
    selected_configs = []
    model_filter = set(models) if models is not None else None
    for config in configs:
        if thresholds is not None:
            threshold = config.get("missingness_threshold")
            if threshold is None or round(float(threshold), 2) not in thresholds:
                continue
        if tasks is not None and config.get("task") not in tasks:
            continue
        if model_filter is not None and config.get("model") not in model_filter:
            continue
        selected_configs.append(config)
    if not selected_configs:
        raise ValueError("No test configs matched the selected filters.")
    return selected_configs


def select_test_configs(config_set, thresholds_text, tasks, models=None):
    if config_set == "default":
        configs = [stamp_config_with_dataset_defaults(dl_best_hparams[0])]
        return filter_configs(configs, tasks=tasks, models=models)

    if config_set in FINAL_BASELINE_CONFIG_SETS:
        configs = get_final_baseline_configs(FINAL_BASELINE_CONFIG_SETS[config_set], model_names=models)
        return filter_configs(configs, tasks=tasks, models=models)

    thresholds = parse_thresholds(thresholds_text)
    if config_set == "missingness_sensitivity_solo":
        configs = dl_missingness_sensitivity_hparams_solo
    elif config_set == "missingness_sensitivity_twin":
        configs = dl_missingness_sensitivity_hparams_twin
    elif config_set == "missingness_sensitivity_all":
        configs = dl_missingness_sensitivity_hparams_solo + dl_missingness_sensitivity_hparams_twin
    else:
        raise ValueError(f"Unsupported config set: {config_set}")
    configs = [stamp_config_with_dataset_defaults(config) for config in configs]
    return filter_configs(configs, thresholds=thresholds, tasks=tasks, models=models)


def parse_args():
    parser = argparse.ArgumentParser(description="Test EHR prediction models.")
    parser.add_argument(
        "--test-mode",
        choices=["internal", "prospective", "retrospective_oof"],
        default=TEST_MODE,
        help="Validation mode to run.",
    )
    parser.add_argument(
        "--config-set",
        choices=[
            "default",
            "final_baselines",
            "final_baselines_solo",
            "final_baselines_twin",
            "missingness_sensitivity_solo",
            "missingness_sensitivity_twin",
            "missingness_sensitivity_all",
        ],
        default="default",
        help="Config group to test for internal validation.",
    )
    parser.add_argument(
        "--thresholds",
        default="0.6,0.7,0.8",
        help="Comma-separated missingness thresholds for sensitivity configs, or all.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["multitask", "outcome", "los"],
        default=None,
        help="Optional task filter.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SELECTED_FINAL_BASELINE_MODELS,
        default=None,
        help="Optional model filter. Useful with final_baselines to test a subset.",
    )
    parser.add_argument(
        "--prospective-cohorts",
        nargs="+",
        choices=PROSPECTIVE_COHORTS,
        default=PROSPECTIVE_COHORTS,
        help="Prospective validation cohorts to evaluate.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=1000,
        help="Number of patient-level bootstrap resamples for prospective or pooled OOF validation.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed for patient-level bootstrap resampling.",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="Locked classification threshold for prospective validation. Defaults to the checkpoint value.",
    )
    parser.add_argument(
        "--oof-folds",
        default="0-9",
        help="Comma-separated retrospective OOF folds or ranges, e.g. 0,1,2 or 0-9.",
    )
    parser.add_argument(
        "--reuse-oof-predictions",
        action="store_true",
        help="Reuse existing retrospective pooled OOF prediction CSVs when present.",
    )
    return parser.parse_args()


METRIC_COLUMNS = ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']
PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS = [
    'accuracy', 'auroc', 'auprc', 'sensitivity', 'specificity', 'f1',
    'es', 'mae', 'mse', 'rmse', 'r2', 'osmae',
]
PROSPECTIVE_PERFORMANCE_COLUMNS = [
    'validation_cohort', 'dataset', 'task', 'model', 'fold', 'seed',
    'model_log_date', 'training_dataset_date', 'prospective_dataset_date',
    'checkpoint_path', 'n_patients', 'n_visits',
] + METRIC_COLUMNS
FINAL_PROSPECTIVE_BASE_COLUMNS = [
    'validation_cohort', 'dataset', 'task', 'model', 'model_source', 'model_view',
    'seed', 'model_log_date', 'training_dataset_date', 'prospective_dataset_date',
    'checkpoint_path', 'prediction_table_path', 'bootstrap_table_path',
    'n_patients', 'n_visits', 'bootstrap_iterations', 'bootstrap_seed',
    'decision_threshold',
]
FINAL_PROSPECTIVE_PERFORMANCE_COLUMNS = FINAL_PROSPECTIVE_BASE_COLUMNS + [
    metric_column
    for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS
    for metric_column in (
        metric,
        f'{metric}_ci_lower',
        f'{metric}_ci_upper',
        f'{metric}_bootstrap_valid_n',
        f'{metric}_point_95ci',
    )
]
RETROSPECTIVE_POOLED_OOF_BASE_COLUMNS = [
    'validation_cohort', 'dataset', 'task', 'model', 'model_source', 'model_view',
    'seed', 'model_log_date', 'training_dataset_date', 'validation_dataset_date',
    'folds', 'prediction_table_path', 'bootstrap_table_path',
    'n_patients', 'n_visits', 'bootstrap_iterations', 'bootstrap_seed',
    'decision_threshold_policy', 'decision_threshold_median',
]
RETROSPECTIVE_POOLED_OOF_PERFORMANCE_COLUMNS = RETROSPECTIVE_POOLED_OOF_BASE_COLUMNS + [
    metric_column
    for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS
    for metric_column in (
        metric,
        f'{metric}_ci_lower',
        f'{metric}_ci_upper',
        f'{metric}_bootstrap_valid_n',
        f'{metric}_point_95ci',
    )
]


def format_mean_95ci(values):
    numeric_values = pd.to_numeric(pd.Series(values), errors='coerce').dropna().to_numpy(dtype=float)
    if len(numeric_values) == 0:
        return None

    mean_value = np.mean(numeric_values)
    if len(numeric_values) == 1:
        lower_bound = mean_value
        upper_bound = mean_value
    else:
        standard_error = stats.sem(numeric_values)
        ci_half_width = stats.t.ppf(0.975, len(numeric_values) - 1) * standard_error
        lower_bound = mean_value - ci_half_width
        upper_bound = mean_value + ci_half_width

    return f"{mean_value:.4f} [{lower_bound:.4f}, {upper_bound:.4f}]"


def append_model_summary_row(performance_table, start_index):
    if start_index >= len(performance_table['model']):
        return

    for column in ['dataset', 'dataset_date', 'log_date']:
        if column in performance_table:
            performance_table[column].append(performance_table[column][start_index])
    performance_table['task'].append(performance_table['task'][start_index])
    performance_table['model'].append(performance_table['model'][start_index])
    performance_table['fold'].append('mean_95ci')
    performance_table['seed'].append(performance_table['seed'][start_index])

    for metric in METRIC_COLUMNS:
        performance_table[metric].append(format_mean_95ci(performance_table[metric][start_index:]))


def build_test_path(dataset, target_dataset_date=None):
    target_dataset_date = target_dataset_date or dataset_date
    test_path = f'datasets/datasets/{dataset}/test/{target_dataset_date}'
    os.makedirs(test_path, exist_ok=True)
    return test_path


def build_prospective_result_path(dataset, validation_cohort, prospective_data_date=PROSPECTIVE_DATA_DATE):
    test_path = Path("datasets") / "datasets" / dataset / validation_cohort / prospective_data_date / "results"
    test_path.mkdir(parents=True, exist_ok=True)
    return test_path


def build_fold_data_path(dataset, data_group, data_date, fold):
    return Path("datasets") / "datasets" / dataset / data_group / data_date / f"fold_{fold}"


def build_model_view_data_path(dataset, data_group, data_date, model_view):
    return Path("datasets") / "datasets" / dataset / data_group / data_date / str(model_view)


def build_checkpoint_path(config, model_log_date):
    checkpoint_folder_name = f'{config["model"]}-fold{config["fold"]}-seed{config["seed"]}'
    if config.get("time_aware", False):
        checkpoint_folder_name += "-ta"
    return (
        Path("logs") / model_log_date / "train" / config["dataset"] / config["task"] /
        checkpoint_folder_name / "checkpoints" / "best.ckpt"
    )


def build_final_checkpoint_path(config, model_log_date):
    checkpoint_folder_name = f'{config["model"]}-final-seed{config["seed"]}'
    if config.get("time_aware", False):
        checkpoint_folder_name += "-ta"
    return (
        Path("logs") / model_log_date / "train" / config["dataset"] / config["task"] /
        checkpoint_folder_name / "checkpoints" / "final.ckpt"
    )


def get_ml_artifact_filename(config, final=False):
    if final:
        return "final.json" if config["model"] in ["XGBoost", "CatBoost"] else "final.pkl"
    return "best.json" if config["model"] in ["XGBoost", "CatBoost"] else "best.pkl"


def build_final_ml_artifact_path(config, model_log_date):
    checkpoint_folder_name = f'{config["model"]}-final-seed{config["seed"]}'
    return (
        Path("logs") / model_log_date / "train" / config["dataset"] / config["task"] /
        checkpoint_folder_name / "checkpoints" / get_ml_artifact_filename(config, final=True)
    )


def get_accelerator_and_device():
    if torch.cuda.is_available():
        return "cuda", torch.device("cuda")
    return "cpu", torch.device("cpu")


def get_empty_metrics():
    return {metric: None for metric in METRIC_COLUMNS}


def get_model_display_name(config):
    if config.get("time_aware", False):
        return config["model"] + "-ta"
    return config["model"]


class ProspectiveEhrDataModule(L.LightningDataModule):
    def __init__(self, calibration_data_path, test_data_path, batch_size=32):
        super().__init__()
        self.calibration_data_path = calibration_data_path
        self.test_data_path = test_data_path
        self.batch_size = batch_size
        self.val_dataset = EhrDataset(self.calibration_data_path, mode="val")
        self.test_dataset = EhrDataset(self.test_data_path, mode="test")

    def train_dataloader(self):
        raise RuntimeError("Prospective validation uses frozen models and does not define a train dataloader.")

    def val_dataloader(self):
        multiprocessing_context = 'fork' if torch.backends.mps.is_available() else None
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.pad_collate,
            num_workers=8,
            persistent_workers=True,
            multiprocessing_context=multiprocessing_context,
        )

    def test_dataloader(self):
        multiprocessing_context = 'fork' if torch.backends.mps.is_available() else None
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.pad_collate,
            num_workers=8,
            persistent_workers=True,
            multiprocessing_context=multiprocessing_context,
        )

    pad_collate = EhrDataModule.pad_collate


class FinalProspectiveEhrDataModule(L.LightningDataModule):
    def __init__(self, test_data_path, batch_size=32):
        super().__init__()
        self.test_data_path = test_data_path
        self.batch_size = batch_size
        self.test_dataset = EhrDataset(self.test_data_path, mode="test")

    def train_dataloader(self):
        raise RuntimeError("Final prospective validation uses frozen models and does not define a train dataloader.")

    def test_dataloader(self):
        multiprocessing_context = 'fork' if torch.backends.mps.is_available() else None
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.pad_collate,
            num_workers=8,
            persistent_workers=True,
            multiprocessing_context=multiprocessing_context,
        )

    pad_collate = EhrDataModule.pad_collate


def get_scalar_los_value(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return float(value[0])
    return float(value)


def denormalize_los_values(values, los_info):
    los_mean = get_scalar_los_value(los_info["los_mean"])
    los_std = get_scalar_los_value(los_info["los_std"])
    return np.asarray(values, dtype=float) * los_std + los_mean


def init_metric_dict(metric_columns=PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS):
    return {metric: None for metric in metric_columns}


def compute_classification_metrics(y_true, y_prob, decision_threshold, y_pred_class=None):
    metrics = {
        "accuracy": None,
        "auroc": None,
        "auprc": None,
        "sensitivity": None,
        "specificity": None,
        "f1": None,
    }
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    valid_mask = ~np.isnan(y_true) & ~np.isnan(y_prob)
    y_true = y_true[valid_mask].astype(int)
    y_prob = y_prob[valid_mask]
    if y_pred_class is not None:
        y_pred_class = np.asarray(y_pred_class, dtype=float)[valid_mask]
    if len(y_true) == 0:
        return metrics

    if y_pred_class is None:
        threshold = 0.5 if decision_threshold is None else decision_threshold
        y_pred = (y_prob >= threshold).astype(int)
    else:
        class_mask = ~np.isnan(y_pred_class)
        if class_mask.sum() == 0:
            y_pred = np.array([], dtype=int)
            y_true_for_class = np.array([], dtype=int)
        else:
            y_pred = y_pred_class[class_mask].astype(int)
            y_true_for_class = y_true[class_mask]

    if y_pred_class is None:
        y_true_for_class = y_true

    if len(y_pred) == 0:
        if len(np.unique(y_true)) >= 2:
            metrics["auroc"] = roc_auc_score(y_true, y_prob)
            metrics["auprc"] = average_precision_score(y_true, y_prob)
        return metrics

    metrics["accuracy"] = accuracy_score(y_true_for_class, y_pred)
    metrics["f1"] = f1_score(y_true_for_class, y_pred, zero_division=0)

    positives = y_true_for_class == 1
    negatives = y_true_for_class == 0
    if positives.sum() > 0:
        metrics["sensitivity"] = ((y_pred == 1) & positives).sum() / positives.sum()
    if negatives.sum() > 0:
        metrics["specificity"] = ((y_pred == 0) & negatives).sum() / negatives.sum()
    if len(np.unique(y_true)) >= 2:
        metrics["auroc"] = roc_auc_score(y_true, y_prob)
        metrics["auprc"] = average_precision_score(y_true, y_prob)
    return metrics


def compute_regression_metrics(y_true_los, y_pred_los):
    metrics = {
        "mae": None,
        "mse": None,
        "rmse": None,
        "r2": None,
    }
    y_true_los = np.asarray(y_true_los, dtype=float)
    y_pred_los = np.asarray(y_pred_los, dtype=float)
    valid_mask = ~np.isnan(y_true_los) & ~np.isnan(y_pred_los)
    y_true_los = y_true_los[valid_mask]
    y_pred_los = y_pred_los[valid_mask]
    if len(y_true_los) == 0:
        return metrics

    residual = y_pred_los - y_true_los
    metrics["mae"] = np.mean(np.abs(residual))
    metrics["mse"] = np.mean(np.square(residual))
    metrics["rmse"] = np.sqrt(metrics["mse"])
    total_sum_squares = np.sum(np.square(y_true_los - np.mean(y_true_los)))
    if len(y_true_los) >= 2 and total_sum_squares > 0:
        metrics["r2"] = 1 - np.sum(np.square(residual)) / total_sum_squares
    return metrics


def compute_patient_level_metrics(patient_table, task, los_info, decision_threshold):
    metrics = init_metric_dict()
    if patient_table.empty:
        return metrics

    if task in ["outcome", "multitask"]:
        y_pred_class = patient_table["pred_ptb_class"].to_numpy() if "pred_ptb_class" in patient_table else None
        classification_metrics = compute_classification_metrics(
            patient_table["true_ptb"].to_numpy(),
            patient_table["pred_ptb_probability"].to_numpy(),
            decision_threshold,
            y_pred_class=y_pred_class,
        )
        metrics.update(classification_metrics)

        true_ptb = patient_table["true_ptb"].to_numpy(dtype=float)
        true_los = patient_table["true_los"].to_numpy(dtype=float)
        pred_ptb = patient_table["pred_ptb_probability"].to_numpy(dtype=float)
        valid_mask = ~np.isnan(true_ptb) & ~np.isnan(true_los) & ~np.isnan(pred_ptb)
        if valid_mask.sum() > 0 and np.sum(true_ptb[valid_mask] == 1) > 0:
            los_threshold = get_scalar_los_value(los_info["threshold"])
            metrics.update(es_score(true_ptb[valid_mask], true_los[valid_mask], pred_ptb[valid_mask], los_threshold))

    if task in ["los", "multitask"]:
        metrics.update(
            compute_regression_metrics(
                patient_table["true_los"].to_numpy(),
                patient_table["pred_los"].to_numpy(),
            )
        )

    if task == "multitask":
        required_columns = ["true_ptb", "true_los", "pred_ptb_probability", "pred_los"]
        valid_mask = np.ones(len(patient_table), dtype=bool)
        for column in required_columns:
            valid_mask &= ~patient_table[column].isna().to_numpy()
        if valid_mask.sum() > 0:
            los_threshold = get_scalar_los_value(los_info["threshold"])
            large_los = get_scalar_los_value(los_info["large_los"])
            valid_table = patient_table.loc[valid_mask]
            metrics.update(
                osmae_score(
                    valid_table["true_ptb"].to_numpy(),
                    valid_table["true_los"].to_numpy(),
                    valid_table["pred_ptb_probability"].to_numpy(),
                    valid_table["pred_los"].to_numpy(),
                    large_los,
                    los_threshold,
                )
            )

    return metrics


def build_patient_level_prediction_table(
    pipeline,
    config,
    los_info,
    validation_cohort,
    model_log_date,
    training_dataset_date,
    prospective_data_date,
    checkpoint_path,
    decision_threshold,
):
    test_outputs = getattr(pipeline, "test_outputs", {})
    preds = test_outputs.get("preds", torch.empty(0))
    labels = test_outputs.get("labels", torch.empty(0))
    valid_lens = test_outputs.get("valid_lens_patient", torch.empty(0))
    pids = test_outputs.get("pids_unfiltered_patient", [])

    if preds.numel() == 0 or labels.numel() == 0 or valid_lens.numel() == 0:
        return pd.DataFrame(), {"n_patients": 0, "n_visits": 0}

    preds_np = preds.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    valid_lens_list = valid_lens.detach().cpu().long().tolist()

    rows = []
    visit_offset = 0
    for patient_index, valid_len in enumerate(valid_lens_list):
        if valid_len <= 0:
            continue

        last_visit_index = visit_offset + valid_len - 1
        pred_row = np.atleast_1d(preds_np[last_visit_index])
        label_row = np.atleast_1d(labels_np[last_visit_index])

        true_los_norm = float(label_row[1]) if len(label_row) > 1 else np.nan
        true_los = denormalize_los_values([true_los_norm], los_info)[0] if not np.isnan(true_los_norm) else np.nan
        row = {
            "validation_cohort": validation_cohort,
            "dataset": config["dataset"],
            "task": config["task"],
            "model": get_model_display_name(config),
            "model_source": "final_model",
            "model_view": "final",
            "model_log_date": model_log_date,
            "training_dataset_date": training_dataset_date,
            "prospective_dataset_date": prospective_data_date,
            "checkpoint_path": str(checkpoint_path),
            "pid": pids[patient_index] if patient_index < len(pids) else patient_index,
            "valid_visits": int(valid_len),
            "last_valid_visit_index": int(valid_len - 1),
            "decision_threshold": decision_threshold if config["task"] in ["outcome", "multitask"] else np.nan,
            "true_ptb": float(label_row[0]) if len(label_row) > 0 else np.nan,
            "true_los_norm": true_los_norm,
            "true_los": true_los,
            "pred_ptb_probability": np.nan,
            "pred_ptb_class": np.nan,
            "pred_los_norm": np.nan,
            "pred_los": np.nan,
        }

        if config["task"] in ["outcome", "multitask"]:
            pred_ptb_probability = float(pred_row[0])
            row["pred_ptb_probability"] = pred_ptb_probability
            row["pred_ptb_class"] = int(pred_ptb_probability >= decision_threshold)

        if config["task"] == "los":
            pred_los_norm = float(pred_row[0])
            row["pred_los_norm"] = pred_los_norm
            row["pred_los"] = denormalize_los_values([pred_los_norm], los_info)[0]
        elif config["task"] == "multitask" and len(pred_row) > 1:
            pred_los_norm = float(pred_row[1])
            row["pred_los_norm"] = pred_los_norm
            row["pred_los"] = denormalize_los_values([pred_los_norm], los_info)[0]

        rows.append(row)
        visit_offset += valid_len

    counts = {"n_patients": len(rows), "n_visits": int(sum(valid_lens_list))}
    return pd.DataFrame(rows), counts


def build_retrospective_oof_patient_level_prediction_table(
    pipeline,
    config,
    los_info,
    model_log_date,
    training_dataset_date,
    fold,
    checkpoint_path,
    decision_threshold,
    pid_values,
):
    test_outputs = getattr(pipeline, "test_outputs", {})
    preds = test_outputs.get("preds", torch.empty(0))
    labels = test_outputs.get("labels", torch.empty(0))
    valid_lens = test_outputs.get("valid_lens_patient", torch.empty(0))

    if preds.numel() == 0 or labels.numel() == 0 or valid_lens.numel() == 0:
        return pd.DataFrame(), {"n_patients": 0, "n_visits": 0}, pd.DataFrame()

    preds_np = preds.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    valid_lens_list = valid_lens.detach().cpu().long().tolist()
    pid_values = [str(pid) for pid in pid_values]

    rows = []
    missing_rows = []
    visit_offset = 0
    for patient_index, valid_len in enumerate(valid_lens_list):
        pid = pid_values[patient_index] if patient_index < len(pid_values) else str(patient_index)
        if valid_len <= 0:
            missing_rows.append({"fold": fold, "pid": pid, "reason": "no_valid_prediction_rows"})
            continue

        last_visit_index = visit_offset + valid_len - 1
        pred_row = np.atleast_1d(preds_np[last_visit_index])
        label_row = np.atleast_1d(labels_np[last_visit_index])

        true_los_norm = float(label_row[1]) if len(label_row) > 1 else np.nan
        true_los = denormalize_los_values([true_los_norm], los_info)[0] if not np.isnan(true_los_norm) else np.nan
        row = {
            "validation_cohort": RETROSPECTIVE_POOLED_OOF_COHORT,
            "dataset": config["dataset"],
            "task": config["task"],
            "model": get_model_display_name(config),
            "model_source": "fold_model_pooled_oof",
            "model_view": "fold",
            "fold": fold,
            "seed": config["seed"],
            "model_log_date": model_log_date,
            "training_dataset_date": training_dataset_date,
            "validation_dataset_date": training_dataset_date,
            "checkpoint_path": str(checkpoint_path),
            "pid": pid,
            "valid_visits": int(valid_len),
            "last_valid_visit_index": int(valid_len - 1),
            "decision_threshold": decision_threshold if config["task"] in ["outcome", "multitask"] else np.nan,
            "true_ptb": float(label_row[0]) if len(label_row) > 0 else np.nan,
            "true_los_norm": true_los_norm,
            "true_los": true_los,
            "pred_ptb_probability": np.nan,
            "pred_ptb_class": np.nan,
            "pred_los_norm": np.nan,
            "pred_los": np.nan,
        }

        if config["task"] in ["outcome", "multitask"]:
            pred_ptb_probability = float(pred_row[0])
            row["pred_ptb_probability"] = pred_ptb_probability
            row["pred_ptb_class"] = int(pred_ptb_probability >= decision_threshold)

        if config["task"] == "los":
            pred_los_norm = float(pred_row[0])
            row["pred_los_norm"] = pred_los_norm
            row["pred_los"] = denormalize_los_values([pred_los_norm], los_info)[0]
        elif config["task"] == "multitask" and len(pred_row) > 1:
            pred_los_norm = float(pred_row[1])
            row["pred_los_norm"] = pred_los_norm
            row["pred_los"] = denormalize_los_values([pred_los_norm], los_info)[0]

        rows.append(row)
        visit_offset += valid_len

    counts = {"n_patients": len(rows), "n_visits": int(sum(valid_lens_list))}
    return pd.DataFrame(rows), counts, pd.DataFrame(missing_rows)


def build_patient_level_ml_prediction_table(
    pipeline,
    config,
    los_info,
    dataloader,
    validation_cohort,
    model_log_date,
    training_dataset_date,
    prospective_data_date,
    checkpoint_path,
    decision_threshold,
):
    rows = []
    n_visits = 0

    for batch in dataloader:
        x_dynamic, x_static, labels, lens, pids, mask_nan, _, _ = batch
        merged_features = merge_dynamic_static(x_dynamic, x_static).cpu().numpy()
        labels_np = labels.cpu().numpy()
        mask_nan_np = mask_nan.cpu().numpy()
        lens_list = lens.cpu().long().tolist()
        pids_list = pids.cpu().tolist() if isinstance(pids, torch.Tensor) else list(pids)
        feature_rows = []
        row_infos = []

        for patient_index, seq_len in enumerate(lens_list):
            if seq_len <= 0:
                continue

            valid_mask = mask_nan_np[patient_index, :seq_len, 0] == 0
            valid_indices = np.flatnonzero(valid_mask)
            if valid_indices.size == 0:
                continue

            last_visit_index = int(valid_indices[-1])
            label_row = np.atleast_1d(labels_np[patient_index, last_visit_index])
            true_los_norm = float(label_row[1]) if len(label_row) > 1 else np.nan
            true_los = denormalize_los_values([true_los_norm], los_info)[0] if not np.isnan(true_los_norm) else np.nan

            feature_rows.append(merged_features[patient_index, last_visit_index])
            row_infos.append({
                "patient_index": patient_index,
                "valid_indices": valid_indices,
                "last_visit_index": last_visit_index,
                "label_row": label_row,
                "true_los_norm": true_los_norm,
                "true_los": true_los,
            })

        if not feature_rows:
            continue

        patient_predictions = np.asarray(
            pipeline.predict_calibrated(np.vstack(feature_rows))
        ).reshape(-1)

        for row_info, pred_value in zip(row_infos, patient_predictions):
            patient_index = row_info["patient_index"]
            valid_indices = row_info["valid_indices"]
            label_row = row_info["label_row"]
            pred_value = float(pred_value)

            row = {
                "validation_cohort": validation_cohort,
                "dataset": config["dataset"],
                "task": config["task"],
                "model": get_model_display_name(config),
                "model_source": "final_model",
                "model_view": "final",
                "model_log_date": model_log_date,
                "training_dataset_date": training_dataset_date,
                "prospective_dataset_date": prospective_data_date,
                "checkpoint_path": str(checkpoint_path),
                "pid": pids_list[patient_index] if patient_index < len(pids_list) else patient_index,
                "valid_visits": int(valid_indices.size),
                "last_valid_visit_index": row_info["last_visit_index"],
                "decision_threshold": decision_threshold,
                "true_ptb": float(label_row[0]) if len(label_row) > 0 else np.nan,
                "true_los_norm": row_info["true_los_norm"],
                "true_los": row_info["true_los"],
                "pred_ptb_probability": np.nan,
                "pred_ptb_class": np.nan,
                "pred_los_norm": np.nan,
                "pred_los": np.nan,
            }

            if config["task"] == "outcome":
                row["pred_ptb_probability"] = pred_value
                row["pred_ptb_class"] = int(pred_value >= decision_threshold)
            elif config["task"] == "los":
                row["pred_los_norm"] = pred_value
                row["pred_los"] = denormalize_los_values([pred_value], los_info)[0]

            rows.append(row)
            n_visits += int(valid_indices.size)

    counts = {"n_patients": len(rows), "n_visits": n_visits}
    return pd.DataFrame(rows), counts


def bootstrap_patient_level_metrics(patient_table, task, los_info, decision_threshold, iterations, seed):
    point_metrics = compute_patient_level_metrics(patient_table, task, los_info, decision_threshold)
    bootstrap_rows = []
    if patient_table.empty or iterations <= 0:
        return point_metrics, pd.DataFrame(bootstrap_rows), {
            metric: {"ci_lower": None, "ci_upper": None, "valid_n": 0}
            for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS
        }

    rng = np.random.default_rng(seed)
    row_indices = np.arange(len(patient_table))
    for iteration in range(1, iterations + 1):
        sampled_indices = rng.choice(row_indices, size=len(row_indices), replace=True)
        sampled_table = patient_table.iloc[sampled_indices].reset_index(drop=True)
        metrics = compute_patient_level_metrics(sampled_table, task, los_info, decision_threshold)
        bootstrap_rows.append({"bootstrap_iteration": iteration, **metrics})

    bootstrap_table = pd.DataFrame(bootstrap_rows)
    bootstrap_summary = {}
    for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS:
        metric_values = pd.to_numeric(bootstrap_table.get(metric), errors="coerce").dropna()
        if metric_values.empty:
            bootstrap_summary[metric] = {"ci_lower": None, "ci_upper": None, "valid_n": 0}
        else:
            bootstrap_summary[metric] = {
                "ci_lower": np.percentile(metric_values, 2.5),
                "ci_upper": np.percentile(metric_values, 97.5),
                "valid_n": int(len(metric_values)),
            }
    return point_metrics, bootstrap_table, bootstrap_summary


def format_point_95ci(point, ci_lower, ci_upper):
    if point is None or pd.isna(point) or ci_lower is None or ci_upper is None:
        return None
    return f"{point:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]"


def get_last_valid_visit_metrics(pipeline, task, los_info):
    test_outputs = getattr(pipeline, "test_outputs", {})
    preds = test_outputs.get("preds", torch.empty(0))
    labels = test_outputs.get("labels", torch.empty(0))
    valid_lens = test_outputs.get("valid_lens_patient", torch.empty(0))

    if preds.numel() == 0 or labels.numel() == 0 or valid_lens.numel() == 0:
        return get_empty_metrics(), {"n_patients": 0, "n_visits": 0}

    last_indices = []
    visit_offset = 0
    valid_lens_list = valid_lens.cpu().long().tolist()
    for valid_len in valid_lens_list:
        if valid_len > 0:
            last_indices.append(visit_offset + valid_len - 1)
        visit_offset += valid_len

    if not last_indices:
        return get_empty_metrics(), {"n_patients": 0, "n_visits": int(visit_offset)}

    last_indices = torch.tensor(last_indices, dtype=torch.long)
    patient_level_preds = preds[last_indices]
    patient_level_labels = labels[last_indices]

    metrics_kwargs = {}
    if task in ["outcome", "multitask"]:
        metrics_kwargs["optimal_decision_threshold"] = getattr(pipeline, "optimal_decision_threshold", 0.5)

    metrics = get_all_metrics(
        patient_level_preds.squeeze(-1),
        patient_level_labels,
        task,
        los_info,
        **metrics_kwargs,
    )
    return metrics, {"n_patients": len(last_indices), "n_visits": int(visit_offset)}


def build_prospective_model_specs(config_set="default", model_names=None):
    if config_set in FINAL_BASELINE_CONFIG_SETS:
        return [
            {
                "config": config,
                "model_log_date": get_config_log_date(config),
                "training_dataset_date": get_config_dataset_date(config),
            }
            for config in get_final_baseline_configs(
                FINAL_BASELINE_CONFIG_SETS[config_set],
                model_names=model_names,
            )
        ]

    if config_set != "default":
        raise ValueError(f"Unsupported prospective config set: {config_set}")

    solo_config = deepcopy(dl_best_hparams_solo[0])

    twin_outcome_config = deepcopy(dl_best_hparams_twin[2])

    twin_los_config = deepcopy(dl_best_hparams_twin[3])

    return [
        {
            "config": solo_config,
            "model_log_date": SOLO_PROSPECTIVE_MODEL_LOG_DATE,
            "training_dataset_date": SOLO_PROSPECTIVE_TRAIN_DATA_DATE,
        },
        {
            "config": twin_outcome_config,
            "model_log_date": TWIN_PROSPECTIVE_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_PROSPECTIVE_TRAIN_DATA_DATE,
        },
        {
            "config": twin_los_config,
            "model_log_date": TWIN_PROSPECTIVE_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_PROSPECTIVE_TRAIN_DATA_DATE,
        },
    ]


def build_retrospective_oof_model_specs():
    solo_config = deepcopy(dl_best_hparams_solo[0])
    twin_outcome_config = deepcopy(dl_best_hparams_twin[2])
    twin_los_config = deepcopy(dl_best_hparams_twin[3])

    return [
        {
            "config": solo_config,
            "model_log_date": SOLO_RETROSPECTIVE_OOF_MODEL_LOG_DATE,
            "training_dataset_date": SOLO_RETROSPECTIVE_OOF_DATA_DATE,
        },
        {
            "config": twin_outcome_config,
            "model_log_date": TWIN_RETROSPECTIVE_OOF_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_RETROSPECTIVE_OOF_DATA_DATE,
        },
        {
            "config": twin_los_config,
            "model_log_date": TWIN_RETROSPECTIVE_OOF_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_RETROSPECTIVE_OOF_DATA_DATE,
        },
    ]


def init_prospective_performance_table():
    return {column: [] for column in PROSPECTIVE_PERFORMANCE_COLUMNS}


def append_prospective_performance_row(
    performance_table,
    validation_cohort,
    config,
    model_log_date,
    training_dataset_date,
    prospective_data_date,
    checkpoint_path,
    perf,
    counts,
):
    row = {
        'validation_cohort': validation_cohort,
        'dataset': config['dataset'],
        'task': config['task'],
        'model': get_model_display_name(config),
        'fold': config['fold'],
        'seed': config['seed'],
        'model_log_date': model_log_date,
        'training_dataset_date': training_dataset_date,
        'prospective_dataset_date': prospective_data_date,
        'checkpoint_path': str(checkpoint_path) if checkpoint_path else None,
        'n_patients': counts.get('n_patients'),
        'n_visits': counts.get('n_visits'),
    }
    for metric in METRIC_COLUMNS:
        row[metric] = perf.get(metric)

    for column in PROSPECTIVE_PERFORMANCE_COLUMNS:
        performance_table[column].append(row[column])


def append_prospective_summary_row(performance_table, start_index):
    if start_index >= len(performance_table['model']):
        return

    summary_row = {column: None for column in PROSPECTIVE_PERFORMANCE_COLUMNS}
    for column in [
        'validation_cohort', 'dataset', 'task', 'model', 'seed',
        'model_log_date', 'training_dataset_date', 'prospective_dataset_date',
    ]:
        summary_row[column] = performance_table[column][start_index]
    summary_row['fold'] = 'mean_95ci'

    for metric in METRIC_COLUMNS:
        summary_row[metric] = format_mean_95ci(performance_table[metric][start_index:])

    for column in PROSPECTIVE_PERFORMANCE_COLUMNS:
        performance_table[column].append(summary_row[column])


def init_final_prospective_performance_table():
    return {column: [] for column in FINAL_PROSPECTIVE_PERFORMANCE_COLUMNS}


def append_final_prospective_performance_row(
    performance_table,
    validation_cohort,
    config,
    model_log_date,
    training_dataset_date,
    prospective_data_date,
    checkpoint_path,
    prediction_table_path,
    bootstrap_table_path,
    counts,
    point_metrics,
    bootstrap_summary,
    bootstrap_iterations,
    bootstrap_seed,
    decision_threshold,
):
    row = {
        'validation_cohort': validation_cohort,
        'dataset': config['dataset'],
        'task': config['task'],
        'model': get_model_display_name(config),
        'model_source': 'final_model',
        'model_view': 'final',
        'seed': config['seed'],
        'model_log_date': model_log_date,
        'training_dataset_date': training_dataset_date,
        'prospective_dataset_date': prospective_data_date,
        'checkpoint_path': str(checkpoint_path) if checkpoint_path else None,
        'prediction_table_path': str(prediction_table_path) if prediction_table_path else None,
        'bootstrap_table_path': str(bootstrap_table_path) if bootstrap_table_path else None,
        'n_patients': counts.get('n_patients'),
        'n_visits': counts.get('n_visits'),
        'bootstrap_iterations': bootstrap_iterations,
        'bootstrap_seed': bootstrap_seed,
        'decision_threshold': decision_threshold,
    }

    for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS:
        point = point_metrics.get(metric)
        metric_summary = bootstrap_summary.get(metric, {})
        ci_lower = metric_summary.get("ci_lower")
        ci_upper = metric_summary.get("ci_upper")
        row[metric] = point
        row[f'{metric}_ci_lower'] = ci_lower
        row[f'{metric}_ci_upper'] = ci_upper
        row[f'{metric}_bootstrap_valid_n'] = metric_summary.get("valid_n", 0)
        row[f'{metric}_point_95ci'] = format_point_95ci(point, ci_lower, ci_upper)

    for column in FINAL_PROSPECTIVE_PERFORMANCE_COLUMNS:
        performance_table[column].append(row.get(column))


def init_retrospective_pooled_oof_performance_table():
    return {column: [] for column in RETROSPECTIVE_POOLED_OOF_PERFORMANCE_COLUMNS}


def append_retrospective_pooled_oof_performance_row(
    performance_table,
    config,
    model_log_date,
    training_dataset_date,
    folds,
    prediction_table_path,
    bootstrap_table_path,
    counts,
    point_metrics,
    bootstrap_summary,
    bootstrap_iterations,
    bootstrap_seed,
    patient_table,
):
    decision_threshold = None
    if config["task"] in ["outcome", "multitask"] and "decision_threshold" in patient_table:
        decision_threshold = pd.to_numeric(patient_table["decision_threshold"], errors="coerce").median()
        if pd.isna(decision_threshold):
            decision_threshold = None
    row = {
        'validation_cohort': RETROSPECTIVE_POOLED_OOF_COHORT,
        'dataset': config['dataset'],
        'task': config['task'],
        'model': get_model_display_name(config),
        'model_source': 'fold_model_pooled_oof',
        'model_view': 'fold',
        'seed': config['seed'],
        'model_log_date': model_log_date,
        'training_dataset_date': training_dataset_date,
        'validation_dataset_date': training_dataset_date,
        'folds': ",".join(str(fold) for fold in folds),
        'prediction_table_path': str(prediction_table_path) if prediction_table_path else None,
        'bootstrap_table_path': str(bootstrap_table_path) if bootstrap_table_path else None,
        'n_patients': counts.get('n_patients'),
        'n_visits': counts.get('n_visits'),
        'bootstrap_iterations': bootstrap_iterations,
        'bootstrap_seed': bootstrap_seed,
        'decision_threshold_policy': 'fold_specific_validation_f1' if config['task'] in ['outcome', 'multitask'] else None,
        'decision_threshold_median': decision_threshold,
    }

    for metric in PROSPECTIVE_BOOTSTRAP_METRIC_COLUMNS:
        point = point_metrics.get(metric)
        metric_summary = bootstrap_summary.get(metric, {})
        ci_lower = metric_summary.get("ci_lower")
        ci_upper = metric_summary.get("ci_upper")
        row[metric] = point
        row[f'{metric}_ci_lower'] = ci_lower
        row[f'{metric}_ci_upper'] = ci_upper
        row[f'{metric}_bootstrap_valid_n'] = metric_summary.get("valid_n", 0)
        row[f'{metric}_point_95ci'] = format_point_95ci(point, ci_lower, ci_upper)

    for column in RETROSPECTIVE_POOLED_OOF_PERFORMANCE_COLUMNS:
        performance_table[column].append(row.get(column))


def run_ml_experiment(config):
    target_dataset_date = get_config_dataset_date(config)
    target_log_date = get_config_log_date(config)
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/fold_{config["fold"]}')
    current_run_config = config.copy()
    current_run_config.update({"los_info": los_config})

    ml_model_wrapper_path_folder = f'logs/{target_log_date}/train/{current_run_config["dataset"]}/{current_run_config["task"]}/{current_run_config["model"]}-fold{current_run_config["fold"]}-seed{current_run_config["seed"]}/checkpoints/'
    json_file = {
        "XGBoost": "best.json",
        "CatBoost": "best.json",
        "RF": "best.pkl",
        "DT": "best.pkl",
        "LR": "best.pkl",
    }
    native_model_filename = json_file.get(current_run_config["model"], "best.json")

    if not os.path.exists(ml_model_wrapper_path_folder):
        print( f"Error: Pre-trained ML model wrapper file not found at the following path: {ml_model_wrapper_path_folder}.Skipping this configuration.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}

    print(f"Loading pre-trained ML model wrapper from the following path: {ml_model_wrapper_path_folder}")
    try:
        pipeline = MlPipeline(current_run_config)
        pipeline.model.load_model_internal(ml_model_wrapper_path_folder, filename=native_model_filename)
        print(f"ML model (native XGBoost) successfully loaded into pipeline instance from {os.path.join(ml_model_wrapper_path_folder, native_model_filename)}.")


    except FileNotFoundError:
        print(f"Error: ML model wrapper checkpoint file not found at {ml_model_wrapper_path_folder}. Skipping.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}
    except Exception as e:
        print(f"Error occurred while loading ML model wrapper: {e}. Skipping.")
        import traceback
        traceback.print_exc()
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # train/val/test
    val_loader = dm.val_dataloader() 

    # === 校准 ===
    if pipeline.task == "outcome":
        print("Fitting ML classification calibration...")
        pipeline.fit_classification_calibration(val_loader)
    elif pipeline.task == "los":
        print("Fitting ML regression calibration...")
        pipeline.fit_regression_calibration(val_loader)
    elif pipeline.task == "multitask":
        if hasattr(pipeline, 'fit_classification_calibration'):
            print("Performing classification calibration on the loaded ML model (multitask-outcome part)...")
            pipeline.fit_classification_calibration(val_loader)
        if hasattr(pipeline, 'fit_regression_calibration'):
            print( "Performing regression calibration on the loaded ML model (multitask-los part)...")
            pipeline.fit_regression_calibration(val_loader)

    if pipeline.task == "outcome" or (pipeline.task == "multitask" and hasattr(pipeline, '_get_calibrated_preds_and_true_labels_for_outcome')):
        print("Optimizing decision threshold for ML model...")
        try:
            probs_val_np, true_labels_val_np = pipeline._get_calibrated_preds_and_true_labels_for_outcome(val_loader)

            if probs_val_np.size > 0 and true_labels_val_np.size > 0:
                best_threshold, best_f1_score = find_optimal_threshold(true_labels_val_np, probs_val_np, metric='f1')
                pipeline.optimal_decision_threshold = best_threshold
                print(f"ML Optimal threshold: {best_threshold:.4f} (F1: {best_f1_score:.4f})")
            else:
                print("Warning: Not enough data for ML threshold optimization. Using default 0.5.")
                pipeline.optimal_decision_threshold = 0.5
        except AttributeError:
             print("Warning: `_get_calibrated_preds_and_true_labels_for_outcome` not found in MlPipeline1. Skipping threshold optimization.")
             pipeline.optimal_decision_threshold = 0.5
        except Exception as e:
            print(f"Error during ML threshold optimization: {e}. Using default 0.5.")
            pipeline.optimal_decision_threshold = 0.5

    trainer = L.Trainer(accelerator="cuda", max_epochs=1, logger=False, num_sanity_val_steps=0)
    trainer.test(pipeline, dm)
    perf = pipeline.test_performance
    return perf

def run_dl_experiment(config):
    print('The current model is:', config['model'], 'Task is:', config['task'], 'Hidden layer dimension is:',config['hidden_dim'])
    target_dataset_date = get_config_dataset_date(config)
    target_log_date = get_config_log_date(config)
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/fold_{config["fold"]}')
    config.update({"los_info": los_config})
    set_default_largest_seq_len(config)

    accelerator = "cuda"
    target_device = torch.device("cuda")
    print(f"Using device: {target_device} with accelerator: {accelerator}")

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # checkpoint
    checkpoint_path = f'logs/{target_log_date}/train/{config["dataset"]}/{config["task"]}/{config["model"]}-fold{config["fold"]}-seed{config["seed"]}/checkpoints/best.ckpt'
    if "time_aware" in config and config["time_aware"] == True:
        checkpoint_path = f'logs/{target_log_date}/train/{config["dataset"]}/{config["task"]}/{config["model"]}-fold{config["fold"]}-seed{config["seed"]}-ta/checkpoints/best.ckpt' # time-aware loss applied

    if not pd.io.common.file_exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found at {checkpoint_path}. Skipping.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}
    pipeline = DlPipeline.load_from_checkpoint(
        checkpoint_path, 
        config=config, 
        strict=False, 
        map_location=target_device 
    )
    pipeline.to(target_device) 
    pipeline.eval() 
    val_loader = dm.val_dataloader()

    if pipeline.task == "outcome" or pipeline.task == "multitask":
        print("Fitting DL classification calibration (temperature scaling)...")
        pipeline.fit_calibration_temperature(val_loader) 
    
    if pipeline.task == "los" or pipeline.task == "multitask":
        print("Fitting DL regression calibration (linear scaling)...")
        pipeline.fit_regression_calibration(val_loader) 

    if pipeline.task == "outcome" or pipeline.task == "multitask":
        print("Optimizing decision threshold for DL model...")
        calibrated_probs_val, true_labels_val = pipeline.get_calibrated_probs_and_labels_for_threshold_tuning(val_loader)
        
        if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
            calibrated_probs_val_np = calibrated_probs_val.cpu().numpy()
            true_labels_val_np = true_labels_val.cpu().numpy()
            
            best_threshold, best_f1_score = find_optimal_threshold(true_labels_val_np, calibrated_probs_val_np)
            pipeline.optimal_decision_threshold = best_threshold 
            print(f"DL Optimal threshold: {best_threshold:.4f} (best score: {best_f1_score:.4f})")
        else:
            print("Warning: Not enough data for DL threshold optimization. Using default 0.5.")
            pipeline.optimal_decision_threshold = getattr(pipeline, 'optimal_decision_threshold', 0.5) 

    trainer = L.Trainer(accelerator='cuda', max_epochs=1, logger=False, num_sanity_val_steps=0, enable_checkpointing=False)
    print("Running final test for DL model...")
    trainer.test(model=pipeline, datamodule=dm) 
    
    perf = pipeline.test_performance
    print(f"--- DL Experiment DONE for model: {config['model']}, fold: {config['fold']} ---")
    return perf


def run_retrospective_oof_dl_experiment(config, model_log_date, training_dataset_date, fold):
    print(
        "Retrospective pooled OOF testing:",
        config['dataset'],
        config['task'],
        get_model_display_name(config),
        f"fold={fold}",
    )

    data_path = build_fold_data_path(
        config["dataset"],
        "processed",
        training_dataset_date,
        fold,
    )
    checkpoint_path = build_checkpoint_path(config, model_log_date)

    if not data_path.exists():
        print(f"ERROR: Retrospective fold data path not found: {data_path}. Skipping.")
        return None
    if not checkpoint_path.exists():
        print(f"ERROR: Fold checkpoint not found at {checkpoint_path}. Skipping.")
        return None

    current_config = deepcopy(config)
    los_info = get_los_info(data_path)
    current_config["los_info"] = los_info
    set_default_largest_seq_len(current_config)
    align_largest_seq_len_with_checkpoint(current_config, checkpoint_path)

    accelerator, target_device = get_accelerator_and_device()
    print(f"Using device: {target_device} with accelerator: {accelerator}")

    dm = EhrDataModule(str(data_path), batch_size=current_config["batch_size"])
    pipeline = DlPipeline.load_from_checkpoint(
        checkpoint_path,
        config=current_config,
        strict=False,
        map_location=target_device,
    )
    pipeline.to(target_device)
    pipeline.eval()

    val_loader = dm.val_dataloader()
    if pipeline.task in ["outcome", "multitask"]:
        print("Fitting DL classification calibration on the fold validation split.")
        pipeline.fit_calibration_temperature(val_loader)

    if pipeline.task in ["los", "multitask"]:
        print("Fitting DL regression calibration on the fold validation split.")
        pipeline.fit_regression_calibration(val_loader)

    if pipeline.task in ["outcome", "multitask"]:
        print("Optimizing decision threshold on the fold validation split.")
        calibrated_probs_val, true_labels_val = pipeline.get_calibrated_probs_and_labels_for_threshold_tuning(
            val_loader
        )
        if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
            best_threshold, best_f1_score = find_optimal_threshold(
                true_labels_val.cpu().numpy(),
                calibrated_probs_val.cpu().numpy(),
            )
            pipeline.optimal_decision_threshold = best_threshold
            print(f"DL optimal threshold: {best_threshold:.4f} (best score: {best_f1_score:.4f})")
        else:
            print("Warning: Not enough fold validation data for threshold optimization. Using restored/default threshold.")
            pipeline.optimal_decision_threshold = getattr(pipeline, 'optimal_decision_threshold', 0.5)

    decision_threshold = getattr(pipeline, 'optimal_decision_threshold', 0.5)

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=1,
        logger=False,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
    )
    print("Running retrospective held-out fold test.")
    trainer.test(model=pipeline, datamodule=dm)

    patient_table, counts, missing_table = build_retrospective_oof_patient_level_prediction_table(
        pipeline=pipeline,
        config=current_config,
        los_info=los_info,
        model_log_date=model_log_date,
        training_dataset_date=training_dataset_date,
        fold=fold,
        checkpoint_path=checkpoint_path,
        decision_threshold=decision_threshold,
        pid_values=dm.test_dataset.pid,
    )

    print(
        f"--- Retrospective OOF fold test DONE for {config['dataset']}, "
        f"{get_model_display_name(config)}, fold {fold}; patients={counts['n_patients']} ---"
    )
    return {
        "config": current_config,
        "checkpoint_path": checkpoint_path,
        "patient_table": patient_table,
        "missing_table": missing_table,
        "counts": counts,
        "decision_threshold": decision_threshold,
        "los_info": los_info,
    }


def run_final_prospective_ml_experiment(
    config,
    model_log_date,
    training_dataset_date,
    validation_cohort,
    prospective_data_date,
    bootstrap_iterations,
    bootstrap_seed,
    decision_threshold_override=None,
):
    print(
        "Final-model prospective ML testing:",
        validation_cohort,
        config['dataset'],
        config['task'],
        get_model_display_name(config),
    )

    training_data_path = build_model_view_data_path(
        config["dataset"],
        "processed",
        training_dataset_date,
        "final",
    )
    test_data_path = build_model_view_data_path(
        config["dataset"],
        validation_cohort,
        prospective_data_date,
        "final",
    )
    artifact_path = build_final_ml_artifact_path(config, model_log_date)

    if not training_data_path.exists():
        print(f"ERROR: Final training data path not found: {training_data_path}. Skipping.")
        return None
    if not test_data_path.exists():
        print(f"ERROR: Final prospective data path not found: {test_data_path}. Skipping.")
        return None
    if not artifact_path.exists():
        print(f"ERROR: Final ML artifact not found at {artifact_path}. Skipping.")
        return None

    current_config = deepcopy(config)
    current_config["los_info"] = get_los_info(training_data_path)
    set_default_largest_seq_len(current_config)

    pipeline = MlPipeline(current_config)
    pipeline.model.load_model_internal(
        str(artifact_path.parent),
        filename=artifact_path.name,
    )

    if decision_threshold_override is not None:
        pipeline.optimal_decision_threshold = float(decision_threshold_override)
    decision_threshold = getattr(pipeline, "optimal_decision_threshold", 0.5)

    dm = FinalProspectiveEhrDataModule(
        test_data_path=str(test_data_path),
        batch_size=current_config["batch_size"],
    )
    print("Running final-model prospective ML inference without validation-set calibration or threshold tuning...")
    patient_table, counts = build_patient_level_ml_prediction_table(
        pipeline=pipeline,
        config=current_config,
        los_info=current_config["los_info"],
        dataloader=dm.test_dataloader(),
        validation_cohort=validation_cohort,
        model_log_date=model_log_date,
        training_dataset_date=training_dataset_date,
        prospective_data_date=prospective_data_date,
        checkpoint_path=artifact_path,
        decision_threshold=decision_threshold,
    )
    point_metrics, bootstrap_table, bootstrap_summary = bootstrap_patient_level_metrics(
        patient_table=patient_table,
        task=current_config["task"],
        los_info=current_config["los_info"],
        decision_threshold=decision_threshold,
        iterations=bootstrap_iterations,
        seed=bootstrap_seed,
    )

    result_path = build_prospective_result_path(current_config["dataset"], validation_cohort, prospective_data_date)
    output_stem = (
        f'prospective_final_{get_model_display_name(current_config)}_'
        f'{current_config["task"]}_{current_config["dataset"]}'
    )
    prediction_table_path = result_path / f'predictions_{output_stem}.csv'
    bootstrap_table_path = result_path / f'bootstrap_{output_stem}.csv'
    patient_table.to_csv(prediction_table_path, index=False)
    bootstrap_table.to_csv(bootstrap_table_path, index=False)

    print(f"Saved patient-level prediction table to: {prediction_table_path}")
    print(f"Saved bootstrap replicate table to: {bootstrap_table_path}")
    print(
        f"--- Final-model prospective ML test DONE for {validation_cohort}, "
        f"{current_config['dataset']}, {get_model_display_name(current_config)} ---"
    )

    return {
        "config": current_config,
        "checkpoint_path": artifact_path,
        "prediction_table_path": prediction_table_path,
        "bootstrap_table_path": bootstrap_table_path,
        "counts": counts,
        "point_metrics": point_metrics,
        "bootstrap_summary": bootstrap_summary,
        "decision_threshold": decision_threshold,
    }


def run_final_prospective_dl_experiment(
    config,
    model_log_date,
    training_dataset_date,
    validation_cohort,
    prospective_data_date,
    bootstrap_iterations,
    bootstrap_seed,
    decision_threshold_override=None,
):
    print(
        "Final-model prospective testing:",
        validation_cohort,
        config['dataset'],
        config['task'],
        get_model_display_name(config),
    )

    training_data_path = build_model_view_data_path(
        config["dataset"],
        "processed",
        training_dataset_date,
        "final",
    )
    test_data_path = build_model_view_data_path(
        config["dataset"],
        validation_cohort,
        prospective_data_date,
        "final",
    )
    checkpoint_path = build_final_checkpoint_path(config, model_log_date)

    if not training_data_path.exists():
        print(f"ERROR: Final training data path not found: {training_data_path}. Skipping.")
        return None
    if not test_data_path.exists():
        print(f"ERROR: Final prospective data path not found: {test_data_path}. Skipping.")
        return None
    if not checkpoint_path.exists():
        print(f"ERROR: Final checkpoint not found at {checkpoint_path}. Skipping.")
        return None

    current_config = deepcopy(config)
    current_config["los_info"] = get_los_info(training_data_path)
    set_default_largest_seq_len(current_config)

    accelerator, target_device = get_accelerator_and_device()
    print(f"Using device: {target_device} with accelerator: {accelerator}")

    dm = FinalProspectiveEhrDataModule(
        test_data_path=str(test_data_path),
        batch_size=current_config["batch_size"],
    )

    pipeline = DlPipeline.load_from_checkpoint(
        checkpoint_path,
        config=current_config,
        strict=False,
        map_location=target_device,
    )
    pipeline.to(target_device)
    pipeline.eval()

    if decision_threshold_override is not None:
        pipeline.optimal_decision_threshold = float(decision_threshold_override)
    decision_threshold = getattr(pipeline, "optimal_decision_threshold", 0.5)

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=1,
        logger=False,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
    )
    print("Running final-model prospective inference without validation-set calibration or threshold tuning...")
    trainer.test(model=pipeline, datamodule=dm)

    patient_table, counts = build_patient_level_prediction_table(
        pipeline=pipeline,
        config=current_config,
        los_info=current_config["los_info"],
        validation_cohort=validation_cohort,
        model_log_date=model_log_date,
        training_dataset_date=training_dataset_date,
        prospective_data_date=prospective_data_date,
        checkpoint_path=checkpoint_path,
        decision_threshold=decision_threshold,
    )
    point_metrics, bootstrap_table, bootstrap_summary = bootstrap_patient_level_metrics(
        patient_table=patient_table,
        task=current_config["task"],
        los_info=current_config["los_info"],
        decision_threshold=decision_threshold,
        iterations=bootstrap_iterations,
        seed=bootstrap_seed,
    )

    result_path = build_prospective_result_path(current_config["dataset"], validation_cohort, prospective_data_date)
    output_stem = (
        f'prospective_final_{get_model_display_name(current_config)}_'
        f'{current_config["task"]}_{current_config["dataset"]}'
    )
    prediction_table_path = result_path / f'predictions_{output_stem}.csv'
    bootstrap_table_path = result_path / f'bootstrap_{output_stem}.csv'
    patient_table.to_csv(prediction_table_path, index=False)
    bootstrap_table.to_csv(bootstrap_table_path, index=False)

    print(f"Saved patient-level prediction table to: {prediction_table_path}")
    print(f"Saved bootstrap replicate table to: {bootstrap_table_path}")
    print(
        f"--- Final-model prospective test DONE for {validation_cohort}, "
        f"{current_config['dataset']}, {get_model_display_name(current_config)} ---"
    )

    return {
        "config": current_config,
        "checkpoint_path": checkpoint_path,
        "prediction_table_path": prediction_table_path,
        "bootstrap_table_path": bootstrap_table_path,
        "counts": counts,
        "point_metrics": point_metrics,
        "bootstrap_summary": bootstrap_summary,
        "decision_threshold": decision_threshold,
    }


def run_prospective_dl_experiment(config, model_log_date, training_dataset_date, validation_cohort, prospective_data_date):
    print(
        "Prospective testing:",
        validation_cohort,
        config['dataset'],
        config['task'],
        get_model_display_name(config),
        f"fold={config['fold']}",
    )

    calibration_data_path = build_fold_data_path(
        config["dataset"],
        "processed",
        training_dataset_date,
        config["fold"],
    )
    test_data_path = build_fold_data_path(
        config["dataset"],
        validation_cohort,
        prospective_data_date,
        config["fold"],
    )

    checkpoint_path = build_checkpoint_path(config, model_log_date)
    if not calibration_data_path.exists():
        print(f"ERROR: Calibration data path not found: {calibration_data_path}. Skipping.")
        return get_empty_metrics(), {"n_patients": None, "n_visits": None}, checkpoint_path
    if not test_data_path.exists():
        print(f"ERROR: Prospective test data path not found: {test_data_path}. Skipping.")
        return get_empty_metrics(), {"n_patients": None, "n_visits": None}, checkpoint_path
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}. Skipping.")
        return get_empty_metrics(), {"n_patients": None, "n_visits": None}, checkpoint_path

    current_config = deepcopy(config)
    calibration_los_info = get_los_info(calibration_data_path)
    test_los_info = get_los_info(test_data_path)
    current_config["los_info"] = calibration_los_info

    if current_config['dataset'] == "Obstetrics_solo":
        current_config['largest_seq_len'] = 52
    elif current_config['dataset'] == "Obstetrics_twin":
        current_config['largest_seq_len'] = 72

    accelerator, target_device = get_accelerator_and_device()
    print(f"Using device: {target_device} with accelerator: {accelerator}")

    dm = ProspectiveEhrDataModule(
        calibration_data_path=str(calibration_data_path),
        test_data_path=str(test_data_path),
        batch_size=current_config["batch_size"],
    )

    pipeline = DlPipeline.load_from_checkpoint(
        checkpoint_path,
        config=current_config,
        strict=False,
        map_location=target_device,
    )
    pipeline.to(target_device)
    pipeline.eval()

    val_loader = dm.val_dataloader()

    if pipeline.task in ["outcome", "multitask"]:
        print("Fitting DL classification calibration on the original internal validation fold...")
        pipeline.fit_calibration_temperature(val_loader)

    if pipeline.task in ["los", "multitask"]:
        print("Fitting DL regression calibration on the original internal validation fold...")
        pipeline.fit_regression_calibration(val_loader)

    if pipeline.task in ["outcome", "multitask"]:
        print("Optimizing decision threshold on the original internal validation fold...")
        calibrated_probs_val, true_labels_val = pipeline.get_calibrated_probs_and_labels_for_threshold_tuning(val_loader)
        if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
            calibrated_probs_val_np = calibrated_probs_val.cpu().numpy()
            true_labels_val_np = true_labels_val.cpu().numpy()
            best_threshold, best_f1_score = find_optimal_threshold(true_labels_val_np, calibrated_probs_val_np)
            pipeline.optimal_decision_threshold = best_threshold
            print(f"DL optimal threshold: {best_threshold:.4f} (best score: {best_f1_score:.4f})")
        else:
            print("Warning: Not enough internal validation data for threshold optimization. Using default 0.5.")
            pipeline.optimal_decision_threshold = getattr(pipeline, 'optimal_decision_threshold', 0.5)

    pipeline.los_info = test_los_info
    if hasattr(pipeline, "config"):
        pipeline.config["los_info"] = test_los_info

    trainer = L.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=1,
        logger=False,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
    )
    print("Running prospective test...")
    trainer.test(model=pipeline, datamodule=dm)

    perf, counts = get_last_valid_visit_metrics(pipeline, pipeline.task, test_los_info)
    print(
        f"--- Prospective test DONE for {validation_cohort}, "
        f"{config['dataset']}, {get_model_display_name(config)}, fold {config['fold']} ---"
    )
    return perf, counts, checkpoint_path


def run_prospective_suite(args):
    model_specs = build_prospective_model_specs(args.config_set, model_names=args.models)
    for validation_cohort in args.prospective_cohorts:
        for spec in model_specs:
            base_config = spec["config"]
            if args.tasks is not None and base_config["task"] not in args.tasks:
                continue

            config = deepcopy(base_config)
            config["seed"] = 42
            config["fold"] = "final"
            run_func = run_final_prospective_ml_experiment if is_ml_model(config) else run_final_prospective_dl_experiment
            result = run_func(
                config=config,
                model_log_date=spec["model_log_date"],
                training_dataset_date=spec["training_dataset_date"],
                validation_cohort=validation_cohort,
                prospective_data_date=PROSPECTIVE_DATA_DATE,
                bootstrap_iterations=args.bootstrap_iterations,
                bootstrap_seed=args.bootstrap_seed,
                decision_threshold_override=args.decision_threshold,
            )
            if result is None:
                continue

            performance_table = init_final_prospective_performance_table()
            append_final_prospective_performance_row(
                performance_table=performance_table,
                validation_cohort=validation_cohort,
                config=result["config"],
                model_log_date=spec["model_log_date"],
                training_dataset_date=spec["training_dataset_date"],
                prospective_data_date=PROSPECTIVE_DATA_DATE,
                checkpoint_path=result["checkpoint_path"],
                prediction_table_path=result["prediction_table_path"],
                bootstrap_table_path=result["bootstrap_table_path"],
                counts=result["counts"],
                point_metrics=result["point_metrics"],
                bootstrap_summary=result["bootstrap_summary"],
                bootstrap_iterations=args.bootstrap_iterations,
                bootstrap_seed=args.bootstrap_seed,
                decision_threshold=result["decision_threshold"],
            )
            result_path = build_prospective_result_path(base_config["dataset"], validation_cohort)
            output_path = (
                result_path /
                f'perf_prospective_final_{get_model_display_name(base_config)}_{base_config["task"]}_{base_config["dataset"]}.csv'
            )
            pd.DataFrame(performance_table).to_csv(output_path, index=False)
            print(f"Saved final-model prospective performance table to: {output_path}")


def run_retrospective_pooled_oof_suite(args):
    folds = parse_folds(args.oof_folds)
    model_specs = build_retrospective_oof_model_specs()
    for spec in model_specs:
        base_config = spec["config"]
        model_name = get_model_display_name(base_config)
        if args.tasks is not None and base_config["task"] not in args.tasks:
            continue
        if args.models is not None and base_config["model"] not in args.models and model_name not in args.models:
            continue

        config = deepcopy(base_config)
        config["seed"] = 42
        training_dataset_date = spec["training_dataset_date"]
        model_log_date = spec["model_log_date"]
        result_path = Path(build_test_path(config["dataset"], training_dataset_date))
        output_stem = f'retrospective_pooled_oof_{model_name}_{config["task"]}_{config["dataset"]}'
        prediction_table_path = result_path / f'predictions_{output_stem}.csv'
        bootstrap_table_path = result_path / f'bootstrap_{output_stem}.csv'
        performance_table_path = result_path / f'perf_{output_stem}.csv'
        missing_table_path = result_path / f'missing_predictions_{output_stem}.csv'

        fold_patient_tables = []
        fold_missing_tables = []
        if args.reuse_oof_predictions and prediction_table_path.exists():
            print(f"Reusing retrospective pooled OOF patient predictions: {prediction_table_path}")
            pooled_patient_table = pd.read_csv(prediction_table_path, dtype={"pid": str})
        else:
            for fold in folds:
                fold_config = deepcopy(config)
                fold_config["fold"] = fold
                result = run_retrospective_oof_dl_experiment(
                    config=fold_config,
                    model_log_date=model_log_date,
                    training_dataset_date=training_dataset_date,
                    fold=fold,
                )
                if result is None:
                    continue
                if not result["patient_table"].empty:
                    fold_patient_tables.append(result["patient_table"])
                if not result["missing_table"].empty:
                    fold_missing_tables.append(result["missing_table"])

            if not fold_patient_tables:
                print(f"No retrospective pooled OOF predictions were generated for {config['dataset']} {config['task']} {model_name}.")
                continue
            pooled_patient_table = pd.concat(fold_patient_tables, ignore_index=True)
            duplicate_pids = pooled_patient_table.duplicated(subset=["pid"], keep=False)
            if duplicate_pids.any():
                examples = pooled_patient_table.loc[duplicate_pids, ["pid", "fold"]].head(10).to_dict(orient="records")
                raise ValueError(
                    f"Retrospective pooled OOF predictions contain repeated patients for "
                    f"{config['dataset']} {config['task']} {model_name}: {examples}"
                )
            pooled_patient_table.to_csv(prediction_table_path, index=False)
            print(f"Saved retrospective pooled OOF patient predictions to: {prediction_table_path}")

            if fold_missing_tables:
                missing_table = pd.concat(fold_missing_tables, ignore_index=True)
                missing_table.to_csv(missing_table_path, index=False)
                print(f"Saved retrospective pooled OOF missing-patient audit to: {missing_table_path}")

        los_info = get_los_info(
            build_fold_data_path(config["dataset"], "processed", training_dataset_date, folds[0])
        )
        counts = {
            "n_patients": int(len(pooled_patient_table)),
            "n_visits": int(pd.to_numeric(pooled_patient_table["valid_visits"], errors="coerce").fillna(0).sum()),
        }
        point_metrics, bootstrap_table, bootstrap_summary = bootstrap_patient_level_metrics(
            patient_table=pooled_patient_table,
            task=config["task"],
            los_info=los_info,
            decision_threshold=None,
            iterations=args.bootstrap_iterations,
            seed=args.bootstrap_seed,
        )
        bootstrap_table.to_csv(bootstrap_table_path, index=False)
        print(f"Saved retrospective pooled OOF bootstrap replicate table to: {bootstrap_table_path}")

        performance_table = init_retrospective_pooled_oof_performance_table()
        append_retrospective_pooled_oof_performance_row(
            performance_table=performance_table,
            config=config,
            model_log_date=model_log_date,
            training_dataset_date=training_dataset_date,
            folds=folds,
            prediction_table_path=prediction_table_path,
            bootstrap_table_path=bootstrap_table_path,
            counts=counts,
            point_metrics=point_metrics,
            bootstrap_summary=bootstrap_summary,
            bootstrap_iterations=args.bootstrap_iterations,
            bootstrap_seed=args.bootstrap_seed,
            patient_table=pooled_patient_table,
        )
        pd.DataFrame(performance_table).to_csv(performance_table_path, index=False)
        print(f"Saved retrospective pooled OOF performance table to: {performance_table_path}")


def init_internal_performance_table():
    return {
        'dataset': [],
        'dataset_date': [],
        'log_date': [],
        'task': [],
        'model': [],
        'fold': [],
        'seed': [],
        'accuracy': [],
        'auroc': [],
        'auprc': [],
        'es': [],
        'mae': [],
        'mse': [],
        'rmse': [],
        'r2': [],
        'osmae': [],
    }


def run_internal_suite(best_hparams=None):
    if best_hparams is None:
        best_hparams = [dl_best_hparams[0]]
    performance_table = init_internal_performance_table()
    for i in range(0, len(best_hparams)):

        config = deepcopy(best_hparams[i])
        current_dataset_date = get_config_dataset_date(config)
        current_log_date = get_config_log_date(config)
        print(f"Testing... {i}/{len(best_hparams)}")
        run_func = run_ml_experiment if config["model"] in ["RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"] else run_dl_experiment
        seeds = [42]
        folds = list(range(10))
        model_start_index = len(performance_table['model'])
        for fold in folds:
            config["fold"] = fold
            for seed in seeds:
                config["seed"] = seed
                perf = run_func(config)
                print(f"{config}, Test Performance: {perf}")

                if "time_aware" in config and config["time_aware"] == True:
                    model_name = config['model']+"-ta"
                else:
                    model_name = config['model']

                performance_table['dataset'].append(config['dataset'])
                performance_table['dataset_date'].append(current_dataset_date)
                performance_table['log_date'].append(current_log_date)
                performance_table['task'].append(config['task'])
                performance_table['model'].append(model_name)
                performance_table['fold'].append(config['fold'])
                performance_table['seed'].append(config['seed'])
                if config['task'] == 'outcome':
                    performance_table['accuracy'].append(perf['accuracy'])
                    performance_table['auroc'].append(perf['auroc'])
                    performance_table['auprc'].append(perf['auprc'])
                    performance_table['es'].append(perf['es'])
                    performance_table['mae'].append(None)
                    performance_table['mse'].append(None)
                    performance_table['rmse'].append(None)
                    performance_table['r2'].append(None)
                    performance_table['osmae'].append(None)
                elif config['task'] == 'los':
                    performance_table['accuracy'].append(None)
                    performance_table['auroc'].append(None)
                    performance_table['auprc'].append(None)
                    performance_table['es'].append(None)
                    performance_table['mae'].append(perf['mae'])
                    performance_table['mse'].append(perf['mse'])
                    performance_table['rmse'].append(perf['rmse'])
                    performance_table['r2'].append(perf['r2'])
                    performance_table['osmae'].append(None)
                else:
                    performance_table['accuracy'].append(perf['accuracy'])
                    performance_table['auroc'].append(perf['auroc'])
                    performance_table['auprc'].append(perf['auprc'])
                    performance_table['es'].append(perf['es'])
                    performance_table['mae'].append(perf['mae'])
                    performance_table['mse'].append(perf['mse'])
                    performance_table['rmse'].append(perf['rmse'])
                    performance_table['r2'].append(perf['r2'])
                    performance_table['osmae'].append(perf['osmae'])
        append_model_summary_row(performance_table, model_start_index)
    performance_df = pd.DataFrame(performance_table)
    if not performance_df.empty:
        for (current_dataset, current_dataset_date), group_df in performance_df.groupby(
            ['dataset', 'dataset_date'],
            sort=False,
        ):
            test_log_path = build_test_path(current_dataset, current_dataset_date)
            output_path = f"{test_log_path}/perf_experiments_{current_dataset}_{current_dataset_date}.csv"
            group_df.to_csv(output_path, index=False)
            print(f"Saved internal performance table to: {output_path}")


if __name__ == "__main__":
    args = parse_args()
    if args.test_mode == "prospective":
        run_prospective_suite(args)
    elif args.test_mode == "retrospective_oof":
        run_retrospective_pooled_oof_suite(args)
    else:
        selected_hparams = select_test_configs(args.config_set, args.thresholds, args.tasks, args.models)
        run_internal_suite(selected_hparams)
