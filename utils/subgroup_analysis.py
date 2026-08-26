"""
Subgroup analysis for out-of-fold retrospective validation outputs.

The primary subgroup analysis follows the rebuttal protocol and uses the
retrospective PUTH model-development test folds. Each patient contributes only
the prediction from the fold in which the patient was held out. This module
treats processed pickles and source metadata files as read-only inputs, then
writes subgroup-analysis outputs under datasets/datasets/subgroup_analysis/.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as dl_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as dl_best_hparams_twin
from datasets.loader.load_los_info import get_los_info
from datasets.preprocess_perspective import (
    PUTH_DROPBOX_BASE,
    SHENZHEN_DROPBOX_BASE,
    positive_event_mask,
)
from metrics import find_optimal_threshold
from pipelines import DlPipeline
from test import (
    PROSPECTIVE_DATA_DATE,
    ProspectiveEhrDataModule,
    build_checkpoint_path,
    build_fold_data_path,
    get_accelerator_and_device,
    get_model_display_name,
)
from utils.get_logger import get_logger


INTERNAL_COHORT = "internal_test"
VALIDATION_COHORTS = [INTERNAL_COHORT]
# Checkpoints are loaded from the 260513 model runs, while retrospective
# subgroup denominators/metadata use the 260522 cohort matching the manuscript.
SOLO_MODEL_LOG_DATE = "260513_solo"
SOLO_TRAINING_DATA_DATE = "260522_solo"
TWIN_MODEL_LOG_DATE = "260513_twin"
TWIN_TRAINING_DATA_DATE = "260522_twin"
DEFAULT_OUTPUT_DIR = (
    Path("datasets")
    / "datasets"
    / "subgroup_analysis"
    / "retrospective_internal"
)

METRIC_NAMES = [
    "auroc",
    "auprc",
    "accuracy",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "f1",
    "mae",
    "rmse",
    "r2",
    "pearson_r",
]

PATIENT_BASE_COLUMNS = [
    "validation_cohort",
    "dataset",
    "task",
    "model",
    "fold",
    "seed",
    "model_log_date",
    "training_dataset_date",
    "validation_dataset_date",
]
POOLED_OOF_BASE_COLUMNS = [column for column in PATIENT_BASE_COLUMNS if column != "fold"]

PUTH_METADATA_COLUMNS = [
    "pid",
    "cs",
    "pid_cs",
    "Multiple_pregnancy",
    "age",
    "parity",
    "gravidity",
    "gestational_age",
    "gestational_week",
    "gestational_day",
    "perterm_1",
    "GDM",
    "DM",
    "hdp",
    "ch",
    "pe",
    "ch_pe",
    "Kidney_1",
    "Kidney_2",
    "Kidney_3",
    "Autoimmune_1",
    "hysteromyoma",
    "adenomyosis",
    "PCOS",
    "Autoimmune_2",
    "Respiratory_1",
    "Respiratory_2",
]

SHENZHEN_METADATA_COLUMNS = [
    "FID",
    "Fetuses",
    "PTB",
    "Age",
    "GA",
    "P",
    "PGDM",
    "GDM",
    "GH",
    "PE",
]

RAW_INTERNAL_PARITY_COLUMNS = [
    "pid_cs",
    "产次",
    "孕次",
]

_PUTH_METADATA_CACHE = None
_SHENZHEN_METADATA_CACHE = None
_INTERNAL_PARITY_METADATA_CACHE = None


def setup_logger(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    return get_logger(
        "subgroup_analysis",
        log_dir / "subgroup_analysis.log",
    )


def parse_folds(folds_text: str) -> list[int]:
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
    folds = sorted(set(folds))
    invalid = [fold for fold in folds if fold < 0 or fold > 9]
    if invalid:
        raise ValueError(f"Fold indices must be within 0-9, got {invalid}")
    return folds


def selected_cohorts(cohort_arg: str) -> list[str]:
    if cohort_arg == "all":
        return list(VALIDATION_COHORTS)
    return [cohort_arg]


def selected_model_specs(dataset_arg: str, task_arg: str, model_arg: str) -> list[dict]:
    specs = build_current_model_specs()
    selected = []
    for spec in specs:
        config = spec["config"]
        if dataset_arg != "all" and config["dataset"] != dataset_arg:
            continue
        if task_arg != "all" and config["task"] != task_arg:
            continue
        if (
            model_arg != "all"
            and get_model_display_name(config) != model_arg
            and config["model"] != model_arg
        ):
            continue
        selected.append(spec)
    if not selected:
        raise ValueError("No model specs matched the selected filters.")
    return selected


def build_current_model_specs() -> list[dict]:
    """Return the current model/data versions used for subgroup analysis."""
    solo_config = deepcopy(dl_best_hparams_solo[0])
    twin_outcome_config = deepcopy(dl_best_hparams_twin[2])
    twin_los_config = deepcopy(dl_best_hparams_twin[3])

    return [
        {
            "config": solo_config,
            "model_log_date": SOLO_MODEL_LOG_DATE,
            "training_dataset_date": SOLO_TRAINING_DATA_DATE,
        },
        {
            "config": twin_outcome_config,
            "model_log_date": TWIN_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_TRAINING_DATA_DATE,
        },
        {
            "config": twin_los_config,
            "model_log_date": TWIN_MODEL_LOG_DATE,
            "training_dataset_date": TWIN_TRAINING_DATA_DATE,
        },
    ]


def prediction_path(output_dir: Path, cohort: str, dataset: str, task: str, model: str, fold: int) -> Path:
    filename = f"visit_predictions_{cohort}_{dataset}_{task}_{model}_fold{fold}.csv"
    return output_dir / "visit_predictions" / filename


def read_excel_columns(path: Path, columns: list[str], dtype: dict | None = None) -> pd.DataFrame:
    header = pd.read_excel(path, nrows=0)
    usecols = [column for column in columns if column in header.columns]
    return pd.read_excel(path, usecols=usecols, dtype=dtype)


def any_positive(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(False, index=df.index)
    for column in columns:
        if column in df.columns:
            result |= positive_event_mask(df[column])
    return result


def age_group(age_series: pd.Series) -> pd.Series:
    age = pd.to_numeric(age_series, errors="coerce")
    group = pd.Series(pd.NA, index=age.index, dtype="object")
    group = group.mask(age < 35, "<35 years")
    group = group.mask(age >= 35, ">=35 years")
    return group


def parity_group_from_numeric(gravidity: pd.Series, parity: pd.Series | None = None) -> pd.Series:
    gravida = pd.to_numeric(gravidity, errors="coerce")
    group = pd.Series(pd.NA, index=gravida.index, dtype="object")
    group = group.mask(gravida == 1, "Primigravida")
    group = group.mask(gravida > 1, "Multigravida")

    if parity is not None:
        parity_value = pd.to_numeric(parity, errors="coerce")
        group = group.mask(group.isna() & parity_value.eq(0), "Primigravida")
        group = group.mask(group.isna() & parity_value.gt(0), "Multigravida")

    return group


def parity_group_from_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    group = pd.Series(pd.NA, index=series.index, dtype="object")
    group = group.mask(text.str.contains("primi", na=False), "Primigravida")
    group = group.mask(text.str.contains("multi", na=False), "Multigravida")
    return group


def ptb_severity_group(delivery_ga_weeks: pd.Series) -> pd.Series:
    ga = pd.to_numeric(delivery_ga_weeks, errors="coerce")
    group = pd.Series(pd.NA, index=ga.index, dtype="object")
    group = group.mask(ga < 32, "Very preterm")
    group = group.mask((ga >= 32) & (ga < 37), "Moderate-to-late preterm")
    group = group.mask(ga >= 37, "Term")
    return group


def yes_no_group(mask: pd.Series, yes_label: str, no_label: str) -> pd.Series:
    return pd.Series(np.where(mask.fillna(False), yes_label, no_label), index=mask.index)


def build_puth_metadata(logger) -> pd.DataFrame:
    global _PUTH_METADATA_CACHE
    if _PUTH_METADATA_CACHE is not None:
        return _PUTH_METADATA_CACHE.copy()

    path = PUTH_DROPBOX_BASE / "病历数据202407-202506.xlsx"
    logger.info(f"Loading PUTH subgroup metadata from: {path}")
    df = read_excel_columns(
        path,
        PUTH_METADATA_COLUMNS,
        dtype={"pid": str, "cs": str, "pid_cs": str},
    )

    if "pid_cs" in df.columns:
        pid = df["pid_cs"].astype("string")
    else:
        pid = df["pid"].astype("string") + "_" + df["cs"].astype("string")

    hdp = any_positive(df, ["hdp", "ch", "pe", "ch_pe"])
    diabetes = any_positive(df, ["GDM", "DM"])
    any_major_common = hdp | diabetes | any_positive(
        df,
        [
            "Kidney_1",
            "Kidney_2",
            "Kidney_3",
            "Autoimmune_1",
            "hysteromyoma",
            "adenomyosis",
            "PCOS",
        ],
    )
    any_major_twin_extra = any_positive(df, ["Autoimmune_2", "Respiratory_1", "Respiratory_2"])

    delivery_ga = pd.to_numeric(df.get("gestational_age"), errors="coerce")
    if delivery_ga.isna().all() and {"gestational_week", "gestational_day"}.issubset(df.columns):
        delivery_ga = (
            pd.to_numeric(df["gestational_week"], errors="coerce")
            + pd.to_numeric(df["gestational_day"], errors="coerce") / 7
        )

    pregnancy_text = df.get("Multiple_pregnancy", pd.Series(pd.NA, index=df.index)).astype("string")
    pregnancy_type = pd.Series(pd.NA, index=df.index, dtype="object")
    pregnancy_type = pregnancy_type.mask(pregnancy_text.str.contains("单胎|Singleton", na=False), "solo")
    pregnancy_type = pregnancy_type.mask(pregnancy_text.str.contains("双胎|Twin", na=False), "twin")

    any_major = any_major_common | (pregnancy_type.eq("twin") & any_major_twin_extra)
    parity = df["parity"] if "parity" in df.columns else None

    metadata = pd.DataFrame(
        {
            "PID": pid,
            "source_cohort": "puth",
            "pregnancy_type": pregnancy_type,
            "maternal_age_years": pd.to_numeric(df.get("age"), errors="coerce"),
            "maternal_age_group": age_group(df.get("age", pd.Series(pd.NA, index=df.index))),
            "gravidity": pd.to_numeric(df.get("gravidity"), errors="coerce"),
            "parity": pd.to_numeric(df.get("parity"), errors="coerce"),
            "parity_group": parity_group_from_numeric(df.get("gravidity"), parity),
            "delivery_ga_weeks_source": delivery_ga,
            "ptb_label_source": (delivery_ga < 37).astype("float"),
            "ptb_severity_group": ptb_severity_group(delivery_ga),
            "hdp_indicator": hdp.astype(int),
            "diabetes_indicator": diabetes.astype(int),
            "any_major_comorbidity_indicator": any_major.astype(int),
            "hdp_group": yes_no_group(hdp, "HDP yes", "HDP no"),
            "diabetes_group": yes_no_group(diabetes, "Diabetes yes", "Diabetes no"),
            "any_major_comorbidity_group": yes_no_group(
                any_major,
                "Any major comorbidity yes",
                "Any major comorbidity no",
            ),
        }
    )
    _PUTH_METADATA_CACHE = metadata.drop_duplicates(subset=["PID"])
    return _PUTH_METADATA_CACHE.copy()


def build_shenzhen_metadata(logger) -> pd.DataFrame:
    global _SHENZHEN_METADATA_CACHE
    if _SHENZHEN_METADATA_CACHE is not None:
        return _SHENZHEN_METADATA_CACHE.copy()

    path = SHENZHEN_DROPBOX_BASE / "basic_filtered_20260506.xlsx"
    logger.info(f"Loading Shenzhen subgroup metadata from: {path}")
    df = read_excel_columns(path, SHENZHEN_METADATA_COLUMNS, dtype={"FID": str})

    hdp = any_positive(df, ["GH", "PE"])
    diabetes = any_positive(df, ["GDM", "PGDM"])
    any_major = hdp | diabetes

    pregnancy_text = df.get("Fetuses", pd.Series(pd.NA, index=df.index)).astype("string")
    pregnancy_type = pd.Series("twin", index=df.index, dtype="object")
    pregnancy_type = pregnancy_type.mask(
        pregnancy_text.str.lower().str.startswith("singleton", na=False),
        "solo",
    )

    delivery_ga = pd.to_numeric(df.get("GA"), errors="coerce")
    metadata = pd.DataFrame(
        {
            "PID": df["FID"].astype("string"),
            "source_cohort": "shenzhen",
            "pregnancy_type": pregnancy_type,
            "maternal_age_years": pd.to_numeric(df.get("Age"), errors="coerce"),
            "maternal_age_group": age_group(df.get("Age", pd.Series(pd.NA, index=df.index))),
            "gravidity": np.nan,
            "parity": np.nan,
            "parity_group": parity_group_from_text(df.get("P", pd.Series(pd.NA, index=df.index))),
            "delivery_ga_weeks_source": delivery_ga,
            "ptb_label_source": (df.get("PTB", "").astype("string").str.upper() == "YES").astype("float"),
            "ptb_severity_group": ptb_severity_group(delivery_ga),
            "hdp_indicator": hdp.astype(int),
            "diabetes_indicator": diabetes.astype(int),
            "any_major_comorbidity_indicator": any_major.astype(int),
            "hdp_group": yes_no_group(hdp, "HDP yes", "HDP no"),
            "diabetes_group": yes_no_group(diabetes, "Diabetes yes", "Diabetes no"),
            "any_major_comorbidity_group": yes_no_group(
                any_major,
                "Available major comorbidity yes",
                "Available major comorbidity no",
            ),
        }
    )
    _SHENZHEN_METADATA_CACHE = metadata.drop_duplicates(subset=["PID"])
    return _SHENZHEN_METADATA_CACHE.copy()


def load_internal_parity_metadata(logger) -> pd.DataFrame:
    global _INTERNAL_PARITY_METADATA_CACHE
    if _INTERNAL_PARITY_METADATA_CACHE is not None:
        return _INTERNAL_PARITY_METADATA_CACHE.copy()

    path = Path("datasets") / "datasets" / "Obstetrics" / "raw" / "【结构化】病历数据.xlsx"
    logger.info(f"Loading internal parity metadata from: {path}")
    df = read_excel_columns(path, RAW_INTERNAL_PARITY_COLUMNS, dtype={"pid_cs": str})
    if "pid_cs" not in df.columns:
        _INTERNAL_PARITY_METADATA_CACHE = pd.DataFrame(columns=["PID", "parity_raw", "gravidity_raw"])
        return _INTERNAL_PARITY_METADATA_CACHE.copy()
    _INTERNAL_PARITY_METADATA_CACHE = (
        df.rename(columns={"pid_cs": "PID", "产次": "parity_raw", "孕次": "gravidity_raw"})
        .drop_duplicates(subset=["PID"])
    )
    return _INTERNAL_PARITY_METADATA_CACHE.copy()


def build_internal_metadata(dataset: str, training_dataset_date: str, logger) -> pd.DataFrame:
    dataset_type = "solo" if dataset == "Obstetrics_solo" else "twin"
    path = (
        Path("datasets")
        / "datasets"
        / dataset
        / "checkpoint"
        / training_dataset_date
        / f"{dataset_type}_static_data_checkpoint.csv"
    )
    logger.info(f"Loading internal subgroup metadata from: {path}")
    df = pd.read_csv(path, dtype={"PID": str})

    parity_metadata = load_internal_parity_metadata(logger)
    if not parity_metadata.empty:
        df = df.merge(parity_metadata, on="PID", how="left", validate="one_to_one")
    else:
        df["parity_raw"] = np.nan
        df["gravidity_raw"] = np.nan

    hdp = any_positive(
        df,
        [
            "妊娠期高血压",
            "妊娠合并高血压",
            "子痫前期",
            "慢性高血压伴发子痫前期",
            "妊娠期高血压疾病",
        ],
    )
    diabetes = any_positive(df, ["妊娠期糖尿病", "孕前糖尿病"])
    any_major_common = hdp | diabetes | any_positive(
        df,
        [
            "肾病综合征",
            "急性肾损伤",
            "肾盂肾炎",
            "系统性红斑狼疮",
            "妊娠合并子宫肌瘤",
            "妊娠合并子宫腺肌病",
            "多囊卵巢综合征",
        ],
    )
    any_major_twin_extra = any_positive(
        df,
        ["抗磷脂抗体综合征", "阻塞性睡眠呼吸暂停", "阻塞性睡眠呼吸障碍"],
    )
    any_major = any_major_common | ((dataset_type == "twin") & any_major_twin_extra)

    delivery_ga = pd.to_numeric(
        df.get("分娩孕周_cal", pd.Series(pd.NA, index=df.index)),
        errors="coerce",
    )
    maternal_age = pd.to_numeric(
        df.get("孕妇年龄", pd.Series(pd.NA, index=df.index)),
        errors="coerce",
    )
    gravidity = pd.to_numeric(df.get("gravidity_raw", pd.Series(pd.NA, index=df.index)), errors="coerce")
    parity = pd.to_numeric(df.get("parity_raw", pd.Series(pd.NA, index=df.index)), errors="coerce")

    metadata = pd.DataFrame(
        {
            "PID": df["PID"].astype("string"),
            "source_cohort": "internal_puth",
            "pregnancy_type": dataset_type,
            "maternal_age_years": maternal_age,
            "maternal_age_group": age_group(maternal_age),
            "gravidity": gravidity,
            "parity": parity,
            "parity_group": parity_group_from_numeric(gravidity, parity),
            "delivery_ga_weeks_source": delivery_ga,
            "ptb_label_source": (delivery_ga < 37).astype("float"),
            "ptb_severity_group": ptb_severity_group(delivery_ga),
            "hdp_indicator": hdp.astype(int),
            "diabetes_indicator": diabetes.astype(int),
            "any_major_comorbidity_indicator": any_major.astype(int),
            "hdp_group": yes_no_group(hdp, "HDP yes", "HDP no"),
            "diabetes_group": yes_no_group(diabetes, "Diabetes yes", "Diabetes no"),
            "any_major_comorbidity_group": yes_no_group(
                any_major,
                "Any major comorbidity yes",
                "Any major comorbidity no",
            ),
        }
    )
    return metadata.drop_duplicates(subset=["PID"])


def load_metadata_for_context(cohort: str, dataset: str, training_dataset_date: str, logger) -> pd.DataFrame:
    if cohort == INTERNAL_COHORT:
        return build_internal_metadata(dataset, training_dataset_date, logger)
    if cohort == "test_prospective_puth":
        return build_puth_metadata(logger)
    if cohort == "test_prospective_shenzhen":
        return build_shenzhen_metadata(logger)
    raise ValueError(f"Unsupported validation cohort: {cohort}")


def load_pickle(path: Path, filename: str):
    return pd.read_pickle(path / filename)


def reverse_los(values, los_info):
    return values * los_info["los_std"] + los_info["los_mean"]


def get_validation_data_path(config: dict, spec: dict, cohort: str, prospective_data_date: str) -> tuple[Path, str]:
    if cohort == INTERNAL_COHORT:
        validation_data_date = spec["training_dataset_date"]
        data_path = build_fold_data_path(
            config["dataset"],
            "processed",
            validation_data_date,
            config["fold"],
        )
    else:
        validation_data_date = prospective_data_date
        data_path = build_fold_data_path(
            config["dataset"],
            cohort,
            validation_data_date,
            config["fold"],
        )
    return data_path, validation_data_date


def run_fold_inference(config: dict, spec: dict, cohort: str, prospective_data_date: str, logger):
    calibration_data_path = build_fold_data_path(
        config["dataset"],
        "processed",
        spec["training_dataset_date"],
        config["fold"],
    )
    test_data_path, validation_data_date = get_validation_data_path(
        config,
        spec,
        cohort,
        prospective_data_date,
    )
    checkpoint_path = build_checkpoint_path(config, spec["model_log_date"])

    for required_path in [calibration_data_path, test_data_path, checkpoint_path]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required subgroup-analysis input not found: {required_path}")

    current_config = deepcopy(config)
    calibration_los_info = get_los_info(calibration_data_path)
    test_los_info = get_los_info(test_data_path)
    current_config["los_info"] = calibration_los_info

    if current_config["dataset"] == "Obstetrics_solo":
        current_config["largest_seq_len"] = 65
    elif current_config["dataset"] == "Obstetrics_twin":
        current_config["largest_seq_len"] = 72

    accelerator, target_device = get_accelerator_and_device()
    logger.info(
        f"Running inference: {cohort}, {config['dataset']}, {config['task']}, "
        f"{get_model_display_name(config)}, fold {config['fold']}, device {target_device}"
    )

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
        logger.info("Fitting classification calibration on the original validation fold.")
        pipeline.fit_calibration_temperature(val_loader)

    if pipeline.task in ["los", "multitask"]:
        logger.info("Fitting regression calibration on the original validation fold.")
        pipeline.fit_regression_calibration(val_loader)

    if pipeline.task in ["outcome", "multitask"]:
        logger.info("Optimizing decision threshold on the original validation fold.")
        calibrated_probs_val, true_labels_val = pipeline.get_calibrated_probs_and_labels_for_threshold_tuning(
            val_loader
        )
        if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
            threshold, score = find_optimal_threshold(
                true_labels_val.cpu().numpy(),
                calibrated_probs_val.cpu().numpy(),
            )
            pipeline.optimal_decision_threshold = threshold
            logger.info(f"Decision threshold: {threshold:.4f}; validation score: {score:.4f}")
        else:
            pipeline.optimal_decision_threshold = getattr(pipeline, "optimal_decision_threshold", 0.5)
            logger.info(f"Using default/restored decision threshold: {pipeline.optimal_decision_threshold:.4f}")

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
        enable_progress_bar=False,
    )
    trainer.test(model=pipeline, datamodule=dm)

    return pipeline, test_data_path, test_los_info, checkpoint_path, validation_data_date


def build_visit_prediction_table(
    pipeline,
    test_data_path: Path,
    los_info: dict,
    checkpoint_path: Path,
    config: dict,
    spec: dict,
    cohort: str,
    validation_data_date: str,
) -> pd.DataFrame:
    outputs = pipeline.test_outputs
    preds = outputs.get("preds", torch.empty(0)).detach().cpu().numpy()
    labels = outputs.get("labels", torch.empty(0)).detach().cpu().numpy()

    if preds.ndim == 1:
        preds = preds.reshape(-1, 1)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)

    pid_list = load_pickle(test_data_path, "test_pid.pkl")
    nan_mask_list = load_pickle(test_data_path, "test_y_nan_mask.pkl")
    pregnant_week_list = load_pickle(test_data_path, "test_pregnant_week.pkl")

    expected_valid = int(sum(np.sum(np.asarray(mask_seq) == 0) for mask_seq in nan_mask_list))
    if expected_valid != len(preds):
        raise ValueError(
            f"Prediction count mismatch for {test_data_path}: "
            f"{len(preds)} predictions vs {expected_valid} valid visits from masks."
        )

    model_name = get_model_display_name(config)
    threshold = getattr(pipeline, "optimal_decision_threshold", 0.5)
    rows = []
    pred_offset = 0

    for patient_index, pid in enumerate(pid_list):
        mask_seq = np.asarray(nan_mask_list[patient_index]).reshape(-1)
        pregnant_week_seq = np.asarray(pregnant_week_list[patient_index], dtype=float).reshape(-1)
        valid_positions = np.where(mask_seq == 0)[0]

        for valid_visit_order, visit_index in enumerate(valid_positions):
            pred = preds[pred_offset]
            label = labels[pred_offset]
            prediction_ga = float(pregnant_week_seq[visit_index])
            true_remaining = float(reverse_los(label[1], los_info)) if labels.shape[1] > 1 else np.nan
            delivery_ga = prediction_ga + true_remaining if np.isfinite(true_remaining) else np.nan

            pred_ptb_probability = np.nan
            pred_ptb_class = np.nan
            pred_remaining = np.nan
            pred_delivery_ga = np.nan

            if config["task"] == "outcome":
                pred_ptb_probability = float(pred[0])
            elif config["task"] == "los":
                pred_remaining = float(reverse_los(pred[0], los_info))
                pred_delivery_ga = prediction_ga + pred_remaining
            elif config["task"] == "multitask":
                pred_ptb_probability = float(pred[0])
                pred_remaining = float(reverse_los(pred[1], los_info))
                pred_delivery_ga = prediction_ga + pred_remaining

            if np.isfinite(pred_ptb_probability):
                pred_ptb_class = int(pred_ptb_probability >= threshold)

            rows.append(
                {
                    "PID": pid,
                    "validation_cohort": cohort,
                    "dataset": config["dataset"],
                    "task": config["task"],
                    "model": model_name,
                    "fold": config["fold"],
                    "seed": config["seed"],
                    "model_log_date": spec["model_log_date"],
                    "training_dataset_date": spec["training_dataset_date"],
                    "validation_dataset_date": validation_data_date,
                    "checkpoint_path": str(checkpoint_path),
                    "patient_index": patient_index,
                    "visit_index": int(visit_index),
                    "valid_visit_order": int(valid_visit_order),
                    "prediction_ga_weeks": prediction_ga,
                    "ptb_label": int(round(float(label[0]))),
                    "true_remaining_weeks": true_remaining,
                    "delivery_ga_weeks": delivery_ga,
                    "pred_ptb_probability": pred_ptb_probability,
                    "decision_threshold": threshold,
                    "pred_ptb_class": pred_ptb_class,
                    "pred_remaining_weeks": pred_remaining,
                    "pred_delivery_ga_weeks": pred_delivery_ga,
                }
            )
            pred_offset += 1

    return pd.DataFrame(rows)


def merge_subgroup_metadata(predictions: pd.DataFrame, metadata: pd.DataFrame, logger) -> pd.DataFrame:
    merged = predictions.merge(metadata, on="PID", how="left", validate="many_to_one")
    missing_metadata = merged["source_cohort"].isna().sum()
    if missing_metadata:
        logger.info(f"Rows without subgroup metadata: {missing_metadata}")

    source_ga = pd.to_numeric(merged["delivery_ga_weeks_source"], errors="coerce")
    derived_ga = pd.to_numeric(merged["delivery_ga_weeks"], errors="coerce")
    merged["delivery_ga_weeks_for_subgroup"] = source_ga.fillna(derived_ga)

    merged["ptb_severity_group"] = merged["ptb_severity_group"].where(
        merged["ptb_severity_group"].notna(),
        ptb_severity_group(merged["delivery_ga_weeks_for_subgroup"]),
    )
    return merged


def prediction_ga_window(prediction_ga: pd.Series) -> pd.Series:
    ga = pd.to_numeric(prediction_ga, errors="coerce")
    window = pd.Series(pd.NA, index=ga.index, dtype="object")
    window = window.mask((ga >= 14) & (ga < 24), "14+0 to 23+6")
    window = window.mask((ga >= 24) & (ga < 28), "24+0 to 27+6")
    window = window.mask((ga >= 28) & (ga < 32), "28+0 to 31+6")
    window = window.mask(ga >= 32, ">=32+0")
    return window


def select_last_visit_per_patient(visit_df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = PATIENT_BASE_COLUMNS + ["PID", "visit_index"]
    sorted_df = visit_df.sort_values(sort_cols)
    return (
        sorted_df.groupby(PATIENT_BASE_COLUMNS + ["PID"], dropna=False, as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )


def select_last_visit_per_prediction_window(visit_df: pd.DataFrame) -> pd.DataFrame:
    df = visit_df.copy()
    df["prediction_ga_window"] = prediction_ga_window(df["prediction_ga_weeks"])
    df = df[df["prediction_ga_window"].notna()].copy()
    sort_cols = PATIENT_BASE_COLUMNS + ["PID", "prediction_ga_window", "visit_index"]
    sorted_df = df.sort_values(sort_cols)
    return (
        sorted_df.groupby(PATIENT_BASE_COLUMNS + ["PID", "prediction_ga_window"], dropna=False, as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return numerator / denominator


def compute_metric_values(
    y_true,
    y_prob,
    y_delivery_ga,
    pred_delivery_ga,
    threshold,
    y_pred_class=None,
) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    y_delivery_ga = np.asarray(y_delivery_ga, dtype=float)
    pred_delivery_ga = np.asarray(pred_delivery_ga, dtype=float)
    if y_pred_class is not None:
        y_pred_class = np.asarray(y_pred_class, dtype=float)

    metrics = {name: np.nan for name in METRIC_NAMES}

    cls_mask = np.isfinite(y_true) & np.isfinite(y_prob)
    if y_pred_class is not None:
        cls_mask &= np.isfinite(y_pred_class)
    if cls_mask.any():
        y_true_cls = y_true[cls_mask].astype(int)
        y_prob_cls = y_prob[cls_mask]
        if y_pred_class is not None:
            # Pooled OOF rows can use fold-specific thresholds; preserve the stored hard labels.
            y_pred_cls = y_pred_class[cls_mask].astype(int)
        else:
            y_pred_cls = (y_prob_cls >= threshold).astype(int)
        metrics["accuracy"] = accuracy_score(y_true_cls, y_pred_cls)
        metrics["f1"] = f1_score(y_true_cls, y_pred_cls, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1]).ravel()
        metrics["sensitivity"] = safe_divide(tp, tp + fn)
        metrics["specificity"] = safe_divide(tn, tn + fp)
        metrics["ppv"] = safe_divide(tp, tp + fp)
        metrics["npv"] = safe_divide(tn, tn + fn)

        if len(np.unique(y_true_cls)) == 2:
            metrics["auroc"] = roc_auc_score(y_true_cls, y_prob_cls)
            metrics["auprc"] = average_precision_score(y_true_cls, y_prob_cls)

    reg_mask = np.isfinite(y_delivery_ga) & np.isfinite(pred_delivery_ga)
    if reg_mask.any():
        y_true_reg = y_delivery_ga[reg_mask]
        y_pred_reg = pred_delivery_ga[reg_mask]
        metrics["mae"] = mean_absolute_error(y_true_reg, y_pred_reg)
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true_reg, y_pred_reg))
        if len(y_true_reg) >= 2:
            metrics["r2"] = r2_score(y_true_reg, y_pred_reg)
            if np.std(y_true_reg) > 0 and np.std(y_pred_reg) > 0:
                metrics["pearson_r"] = stats.pearsonr(y_true_reg, y_pred_reg).statistic

    return metrics


def get_decision_threshold(df: pd.DataFrame) -> tuple[float, str]:
    threshold_values = pd.to_numeric(df["decision_threshold"], errors="coerce").dropna().unique()
    if len(threshold_values) == 0:
        return 0.5, "default"
    if len(threshold_values) == 1:
        return float(threshold_values[0]), "single"
    return np.nan, "fold_specific"


def bootstrap_metric_ci(
    df: pd.DataFrame,
    y_true_col: str,
    n_bootstrap: int,
    random_state: int,
) -> dict:
    ci = {}
    for metric in METRIC_NAMES:
        ci[f"{metric}_ci_lower"] = np.nan
        ci[f"{metric}_ci_upper"] = np.nan

    if n_bootstrap <= 0 or df.empty:
        return ci

    threshold, _ = get_decision_threshold(df)
    y_true = pd.to_numeric(df[y_true_col], errors="coerce").to_numpy(dtype=float)
    y_prob = pd.to_numeric(df["pred_ptb_probability"], errors="coerce").to_numpy(dtype=float)
    y_pred_class = pd.to_numeric(df["pred_ptb_class"], errors="coerce").to_numpy(dtype=float)
    y_delivery_ga = pd.to_numeric(df["delivery_ga_weeks_for_subgroup"], errors="coerce").to_numpy(dtype=float)
    pred_delivery_ga = pd.to_numeric(df["pred_delivery_ga_weeks"], errors="coerce").to_numpy(dtype=float)

    rng = np.random.default_rng(random_state)
    metric_samples = {metric: [] for metric in METRIC_NAMES}
    n = len(df)
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        sampled = compute_metric_values(
            y_true[sample_idx],
            y_prob[sample_idx],
            y_delivery_ga[sample_idx],
            pred_delivery_ga[sample_idx],
            threshold,
            y_pred_class=y_pred_class[sample_idx],
        )
        for metric, value in sampled.items():
            if np.isfinite(value):
                metric_samples[metric].append(value)

    for metric, values in metric_samples.items():
        if values:
            ci[f"{metric}_ci_lower"], ci[f"{metric}_ci_upper"] = np.percentile(values, [2.5, 97.5])
    return ci


def compute_group_metrics(
    df: pd.DataFrame,
    row_type: str,
    dimension: str,
    stratum: str,
    y_true_col: str,
    n_bootstrap: int,
    random_state: int,
    base_columns: list[str] | None = None,
    extra_values: dict | None = None,
) -> dict:
    base_columns = PATIENT_BASE_COLUMNS if base_columns is None else base_columns
    threshold, threshold_mode = get_decision_threshold(df)
    y_true = pd.to_numeric(df[y_true_col], errors="coerce")
    metrics = compute_metric_values(
        y_true,
        pd.to_numeric(df["pred_ptb_probability"], errors="coerce"),
        pd.to_numeric(df["delivery_ga_weeks_for_subgroup"], errors="coerce"),
        pd.to_numeric(df["pred_delivery_ga_weeks"], errors="coerce"),
        threshold,
        y_pred_class=pd.to_numeric(df["pred_ptb_class"], errors="coerce"),
    )
    ci = bootstrap_metric_ci(df, y_true_col, n_bootstrap, random_state)

    row = {column: df[column].iloc[0] for column in base_columns}
    if extra_values:
        row.update(extra_values)
    row.update(
        {
            "row_type": row_type,
            "dimension": dimension,
            "stratum": stratum,
            "n": int(len(df)),
            "n_events": int(y_true.fillna(0).sum()),
            "decision_threshold": threshold,
            "threshold_mode": threshold_mode,
        }
    )
    row.update(metrics)
    row.update(ci)
    return row


def add_standard_subgroup_rows(
    rows: list[dict],
    df: pd.DataFrame,
    row_type: str,
    dimension: str,
    column: str,
    n_bootstrap: int,
    random_state: int,
    base_columns: list[str] | None = None,
    extra_values: dict | None = None,
):
    for stratum, group_df in df[df[column].notna()].groupby(column, dropna=False):
        if group_df.empty:
            continue
        rows.append(
            compute_group_metrics(
                group_df,
                row_type=row_type,
                dimension=dimension,
                stratum=str(stratum),
                y_true_col="ptb_label",
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                base_columns=base_columns,
                extra_values=extra_values,
            )
        )


def add_ptb_severity_contrast_rows(
    rows: list[dict],
    df: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    base_columns: list[str] | None = None,
    extra_values: dict | None = None,
):
    ga = pd.to_numeric(df["delivery_ga_weeks_for_subgroup"], errors="coerce")

    contrasts = [
        ("Very preterm vs term", ga.lt(32) | ga.ge(37), ga.lt(32)),
        (
            "Moderate-to-late preterm vs term",
            ((ga >= 32) & (ga < 37)) | ga.ge(37),
            (ga >= 32) & (ga < 37),
        ),
    ]
    for stratum, include_mask, event_mask in contrasts:
        contrast_df = df[include_mask].copy()
        if contrast_df.empty:
            continue
        contrast_df["ptb_severity_binary_label"] = event_mask[include_mask].astype(int).to_numpy()
        rows.append(
            compute_group_metrics(
                contrast_df,
                row_type="patient_last_visit",
                dimension="ptb_severity_contrast",
                stratum=stratum,
                y_true_col="ptb_severity_binary_label",
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                base_columns=base_columns,
                extra_values=extra_values,
            )
        )


def build_subgroup_metrics(
    patient_df: pd.DataFrame,
    window_df: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    group_cols: list[str] | None = None,
    base_columns: list[str] | None = None,
    extra_values_fn=None,
) -> pd.DataFrame:
    rows = []
    group_cols = PATIENT_BASE_COLUMNS if group_cols is None else group_cols
    base_columns = PATIENT_BASE_COLUMNS if base_columns is None else base_columns

    for _, group_df in patient_df.groupby(group_cols, dropna=False):
        extra_values = extra_values_fn(group_df) if extra_values_fn else None
        rows.append(
            compute_group_metrics(
                group_df,
                row_type="patient_last_visit",
                dimension="overall",
                stratum="Overall",
                y_true_col="ptb_label",
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                base_columns=base_columns,
                extra_values=extra_values,
            )
        )
        for dimension, column in [
            ("maternal_age", "maternal_age_group"),
            ("parity", "parity_group"),
            ("hdp", "hdp_group"),
            ("diabetes", "diabetes_group"),
            ("any_major_comorbidity", "any_major_comorbidity_group"),
        ]:
            add_standard_subgroup_rows(
                rows,
                group_df,
                row_type="patient_last_visit",
                dimension=dimension,
                column=column,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                base_columns=base_columns,
                extra_values=extra_values,
            )
        add_ptb_severity_contrast_rows(
            rows,
            group_df,
            n_bootstrap,
            random_state,
            base_columns=base_columns,
            extra_values=extra_values,
        )

    for _, group_df in window_df.groupby(group_cols, dropna=False):
        extra_values = extra_values_fn(group_df) if extra_values_fn else None
        add_standard_subgroup_rows(
            rows,
            group_df,
            row_type="patient_prediction_ga_window",
            dimension="prediction_ga_window",
            column="prediction_ga_window",
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            base_columns=base_columns,
            extra_values=extra_values,
        )

    return pd.DataFrame(rows)


def validate_pooled_oof_rows(
    df: pd.DataFrame,
    id_columns: list[str],
    table_name: str,
):
    if df.empty:
        return
    duplicate_columns = POOLED_OOF_BASE_COLUMNS + id_columns
    duplicates = df.duplicated(subset=duplicate_columns, keep=False)
    if duplicates.any():
        example = df.loc[duplicates, duplicate_columns].head(5).to_dict(orient="records")
        raise ValueError(
            f"{table_name} contains patients repeated across held-out folds; "
            f"pooled OOF metrics require one row per {'/'.join(id_columns)}. "
            f"Examples: {example}"
        )


def pooled_oof_extra_values(group_df: pd.DataFrame) -> dict:
    return {
        "fold": "pooled_oof",
        "n_folds": int(pd.to_numeric(group_df["fold"], errors="coerce").nunique()),
    }


def build_pooled_oof_subgroup_metrics(
    patient_df: pd.DataFrame,
    window_df: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
) -> pd.DataFrame:
    validate_pooled_oof_rows(patient_df, ["PID"], "patient-level pooled OOF table")
    validate_pooled_oof_rows(
        window_df,
        ["PID", "prediction_ga_window"],
        "prediction-GA-window pooled OOF table",
    )
    return build_subgroup_metrics(
        patient_df,
        window_df,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
        group_cols=POOLED_OOF_BASE_COLUMNS,
        base_columns=POOLED_OOF_BASE_COLUMNS,
        extra_values_fn=pooled_oof_extra_values,
    )


def summarize_metrics_by_fold(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return metrics_df.copy()

    summary_group_cols = [
        column for column in PATIENT_BASE_COLUMNS
        if column not in {"fold", "checkpoint_path"}
    ] + ["row_type", "dimension", "stratum"]
    numeric_cols = ["n", "n_events", "decision_threshold"] + METRIC_NAMES
    ci_cols = [f"{metric}_ci_lower" for metric in METRIC_NAMES] + [
        f"{metric}_ci_upper" for metric in METRIC_NAMES
    ]
    numeric_cols += [col for col in ci_cols if col in metrics_df.columns]

    rows = []
    for keys, group_df in metrics_df.groupby(summary_group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(summary_group_cols, keys))
        row["n_folds"] = int(group_df["fold"].nunique())
        for col in numeric_cols:
            values = pd.to_numeric(group_df[col], errors="coerce")
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_sd"] = values.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def save_dataframe(df: pd.DataFrame, path: Path, logger):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Saved: {path}")


def run(args):
    output_dir = Path(args.output_dir)
    logger = setup_logger(output_dir)
    folds = parse_folds(args.folds)
    cohorts = selected_cohorts(args.cohort)
    specs = selected_model_specs(args.dataset, args.task, args.model)

    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Cohorts: {cohorts}")
    logger.info(f"Folds: {folds}")
    logger.info(
        "Model specs: "
        + ", ".join(
            f"{spec['config']['dataset']}/{spec['config']['task']}/{get_model_display_name(spec['config'])}"
            for spec in specs
        )
    )

    metadata_by_context = {}
    for cohort in cohorts:
        for spec in specs:
            config = spec["config"]
            metadata_key = (cohort, config["dataset"], spec["training_dataset_date"])
            if metadata_key not in metadata_by_context:
                metadata_by_context[metadata_key] = load_metadata_for_context(
                    cohort,
                    config["dataset"],
                    spec["training_dataset_date"],
                    logger,
                )

    if args.dry_run:
        logger.info("Dry run complete. No model inference or metric output was generated.")
        return

    all_visit_predictions = []
    for cohort in cohorts:
        for spec in specs:
            base_config = spec["config"]
            metadata = metadata_by_context[(cohort, base_config["dataset"], spec["training_dataset_date"])]
            for fold in folds:
                config = deepcopy(base_config)
                config["fold"] = fold
                config["seed"] = 42
                pred_path = prediction_path(
                    output_dir,
                    cohort,
                    config["dataset"],
                    config["task"],
                    get_model_display_name(config),
                    fold,
                )

                if args.reuse_predictions and pred_path.exists():
                    logger.info(f"Reusing existing visit predictions: {pred_path}")
                    visit_df = pd.read_csv(pred_path)
                else:
                    pipeline, test_data_path, los_info, checkpoint_path, validation_data_date = run_fold_inference(
                        config,
                        spec,
                        cohort,
                        args.prospective_data_date,
                        logger,
                    )
                    visit_df = build_visit_prediction_table(
                        pipeline,
                        test_data_path,
                        los_info,
                        checkpoint_path,
                        config,
                        spec,
                        cohort,
                        validation_data_date,
                    )
                    save_dataframe(visit_df, pred_path, logger)

                visit_df = merge_subgroup_metadata(visit_df, metadata, logger)
                all_visit_predictions.append(visit_df)

    if not all_visit_predictions:
        logger.info("No prediction tables were generated.")
        return

    visit_predictions = pd.concat(all_visit_predictions, ignore_index=True)
    patient_predictions = select_last_visit_per_patient(visit_predictions)
    window_predictions = select_last_visit_per_prediction_window(visit_predictions)

    metrics_by_fold = build_subgroup_metrics(
        patient_predictions,
        window_predictions,
        n_bootstrap=0,
        random_state=args.random_state,
    )
    metrics_summary = summarize_metrics_by_fold(metrics_by_fold)
    metrics_pooled_oof = build_pooled_oof_subgroup_metrics(
        patient_predictions,
        window_predictions,
        n_bootstrap=args.n_bootstrap,
        random_state=args.random_state,
    )

    save_dataframe(visit_predictions, output_dir / "validation_visit_predictions_with_subgroups.csv", logger)
    save_dataframe(patient_predictions, output_dir / "validation_patient_predictions_with_subgroups.csv", logger)
    save_dataframe(
        window_predictions,
        output_dir / "validation_prediction_ga_window_predictions_with_subgroups.csv",
        logger,
    )
    save_dataframe(metrics_by_fold, output_dir / "validation_subgroup_metrics_by_fold.csv", logger)
    save_dataframe(metrics_summary, output_dir / "validation_subgroup_metrics_summary.csv", logger)
    save_dataframe(metrics_pooled_oof, output_dir / "validation_subgroup_metrics_pooled_oof.csv", logger)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run retrospective PUTH subgroup analysis without modifying preprocessing outputs. "
            "Each patient contributes one out-of-fold held-out test prediction."
        )
    )
    parser.add_argument(
        "--cohort",
        choices=["all", *VALIDATION_COHORTS],
        default=INTERNAL_COHORT,
        help="Cohort to analyze. The planned subgroup analysis uses retrospective PUTH held-out test folds.",
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "Obstetrics_solo", "Obstetrics_twin"],
        default="all",
        help="Dataset to analyze.",
    )
    parser.add_argument(
        "--task",
        choices=["all", "outcome", "los", "multitask"],
        default="all",
        help="Model task to analyze.",
    )
    parser.add_argument(
        "--model",
        default="all",
        help="Model display name to analyze, or all.",
    )
    parser.add_argument(
        "--folds",
        default="0-9",
        help="Comma-separated folds or ranges, e.g. 0,1,2 or 0-9.",
    )
    parser.add_argument(
        "--prospective-data-date",
        default=PROSPECTIVE_DATA_DATE,
        help="Prospective dataset date retained for compatibility; retrospective PUTH testing uses each model's training_dataset_date.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for subgroup-analysis outputs.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of patient-level bootstrap resamples for pooled OOF 95%% CIs. Use 0 to skip.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--reuse-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse existing per-fold visit prediction CSV files when available.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load metadata and print selected work without running inference.",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
