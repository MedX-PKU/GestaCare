"""
Spontaneous and medically indicated PTB analysis for the rebuttal experiments.

Retrospective PUTH analysis uses pooled out-of-fold predictions: each patient is
predicted only by the fold-specific GestaCare model for the fold where that
patient was held out. This avoids applying a final full-data model back onto the
same full retrospective cohort.

Prospective subtype analysis uses the locked final GestaCare checkpoints on the
independent PUTH prospective validation cohort. Shenzhen prospective data are
not subtype-analyzed because they do not include a reliable spontaneous vs
medically indicated PTB label.

The analysis is descriptive. It does not retrain models, tune subtype-specific
thresholds, save calibrated checkpoints, or modify preprocessing outputs.

Run from the repository root, for example:
    python -m utils.spontaneous_indicated_ptb_analysis --dry-run
    python -m utils.spontaneous_indicated_ptb_analysis --cohorts solo --n-bootstrap 1000
    python -m utils.spontaneous_indicated_ptb_analysis --cohorts all --no-reuse-predictions
    python -m utils.spontaneous_indicated_ptb_analysis --cohorts twin --reuse-predictions
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from math import ceil
from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as dl_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as dl_best_hparams_twin
from datasets.loader.load_los_info import get_los_info
from datasets.preprocess_perspective import PUTH_DROPBOX_BASE, SHENZHEN_DROPBOX_BASE
from metrics import find_optimal_threshold
from pipelines import DlPipeline
from test import (
    FinalProspectiveEhrDataModule,
    PROSPECTIVE_DATA_DATE,
    ProspectiveEhrDataModule,
    build_checkpoint_path,
    build_fold_data_path,
    build_final_checkpoint_path,
    get_accelerator_and_device,
    get_model_display_name,
)
from utils.get_logger import get_logger
from utils.dynamic_feature_statistics import FEATURE_DISPLAY_NAMES
from utils.set_font import (
    AXIS_LABEL_FONT_SIZE,
    DEFAULT_FONT_SIZE,
    FONT_NAME,
    FONT_STYLE,
    FONT_WEIGHT,
    TICK_LABEL_FONT_SIZE,
    set_font,
)
from utils.subgroup_analysis import (
    build_visit_prediction_table,
    parse_folds,
    save_dataframe,
    select_last_visit_per_patient,
)


SOLO_MODEL_LOG_DATE = "260513_solo"
SOLO_DATA_DATE = "260522_solo"
TWIN_MODEL_LOG_DATE = "260513_twin"
TWIN_DATA_DATE = "260522_twin"

DEFAULT_OUTPUT_DIR = (
    Path("datasets")
    / "datasets"
    / "spontaneous_indicated_ptb_analysis"
    / "retrospective_internal"
)
RETROSPECTIVE_MODEL_SOURCE = "pooled_oof_fold_model"
PROSPECTIVE_MODEL_SOURCE = "prospective_final_model"
RETROSPECTIVE_VALIDATION_COHORT = "retrospective_puth_oof"
PROSPECTIVE_PUTH_COHORT = "test_prospective_puth"
PROSPECTIVE_SHENZHEN_COHORT = "test_prospective_shenzhen"
DEFAULT_SPLIT = "test"
DEFAULT_TRAJECTORY_FEATURES = "all"
RETROSPECTIVE_RAW_MEDICAL_RECORD_PATH = (
    Path("datasets")
    / "datasets"
    / "Obstetrics"
    / "raw"
    / "【结构化】病历数据.xlsx"
)
SUBTYPE_PLOT_LABELS = {
    "spontaneous_ptb": "Spontaneous PTB",
    "indicated_ptb": "Medically indicated PTB",
    "term_delivery": "Term delivery",
}
SUBTYPE_PLOT_COLORS = {
    "spontaneous_ptb": "#0b6e99",
    "indicated_ptb": "#c75000",
    "term_delivery": "#4d7f2a",
}

KNOWN_SUBTYPE_VALUES = {"自发性早产", "医源性早产", "足月分娩"}
CLASSIFICATION_METRICS = [
    "accuracy",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "f1",
]
REGRESSION_METRICS = ["mae", "mse", "rmse"]


def setup_logger(output_dir: Path):
    log_dir = output_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(
        "spontaneous_indicated_ptb_analysis",
        log_dir / "spontaneous_indicated_ptb_analysis.log",
    )
    logger.handlers = list(dict.fromkeys(logger.handlers))
    return logger


def set_default_largest_seq_len(config: dict):
    if "largest_seq_len" in config:
        return
    if config["dataset"] == "Obstetrics_solo":
        config["largest_seq_len"] = 65
    elif config["dataset"] == "Obstetrics_twin":
        config["largest_seq_len"] = 72


def set_retrospective_largest_seq_len(config: dict):
    if config["dataset"] == "Obstetrics_solo":
        config["largest_seq_len"] = 65
    elif config["dataset"] == "Obstetrics_twin":
        config["largest_seq_len"] = 72


def set_final_largest_seq_len(config: dict):
    if config["dataset"] == "Obstetrics_solo":
        config["largest_seq_len"] = 52
    elif config["dataset"] == "Obstetrics_twin":
        config["largest_seq_len"] = 72


def processed_dir(dataset: str, data_date: str) -> Path:
    return Path("datasets") / "datasets" / dataset / "processed" / data_date


def checkpoint_dir(dataset: str, data_date: str) -> Path:
    return Path("datasets") / "datasets" / dataset / "checkpoint" / data_date


def resolve_final_data_path(path: Path) -> Path:
    path = Path(path)
    if (path / f"{DEFAULT_SPLIT}_y.pkl").exists():
        return path
    final_path = path / "final"
    if (final_path / f"{DEFAULT_SPLIT}_y.pkl").exists():
        return final_path
    return path


def final_data_path(dataset: str, data_date: str) -> Path:
    return processed_dir(dataset, data_date) / "final"


def prospective_data_path(dataset: str, cohort: str, prospective_data_date: str) -> Path:
    return Path("datasets") / "datasets" / dataset / cohort / prospective_data_date / "final"


def load_dynamic_feature_names(data_path: Path) -> list[str]:
    feature_norm_info = pd.read_pickle(data_path / "feature_norm_info.pkl")
    dynamic_features = list(feature_norm_info["dynamic_features"])
    if len(dynamic_features) != 50:
        raise ValueError(
            f"Expected 50 dynamic features in processed feature metadata, "
            f"got {len(dynamic_features)} from {data_path / 'feature_norm_info.pkl'}"
        )
    return dynamic_features


def build_model_specs() -> dict[str, dict]:
    solo_multitask = deepcopy(dl_best_hparams_solo[0])
    twin_outcome = deepcopy(dl_best_hparams_twin[2])
    twin_los = deepcopy(dl_best_hparams_twin[3])

    return {
        "solo": {
            "pregnancy_type": "singleton",
            "dataset_type": "solo",
            "expected_static_n": 56373,
            "data_date": SOLO_DATA_DATE,
            "processed_root": processed_dir("Obstetrics_solo", SOLO_DATA_DATE),
            "data_path": final_data_path("Obstetrics_solo", SOLO_DATA_DATE),
            "classification": {
                "config": solo_multitask,
                "model_log_date": SOLO_MODEL_LOG_DATE,
                "training_dataset_date": SOLO_DATA_DATE,
            },
            "regression": None,
        },
        "twin": {
            "pregnancy_type": "twin",
            "dataset_type": "twin",
            "expected_static_n": 3577,
            "data_date": TWIN_DATA_DATE,
            "processed_root": processed_dir("Obstetrics_twin", TWIN_DATA_DATE),
            "data_path": final_data_path("Obstetrics_twin", TWIN_DATA_DATE),
            "classification": {
                "config": twin_outcome,
                "model_log_date": TWIN_MODEL_LOG_DATE,
                "training_dataset_date": TWIN_DATA_DATE,
            },
            "regression": {
                "config": twin_los,
                "model_log_date": TWIN_MODEL_LOG_DATE,
                "training_dataset_date": TWIN_DATA_DATE,
            },
        },
    }


def parse_cohorts(cohorts_text: str) -> list[str]:
    if cohorts_text == "all":
        return ["solo", "twin"]
    cohorts = []
    for part in cohorts_text.split(","):
        part = part.strip()
        if not part:
            continue
        if part not in {"solo", "twin"}:
            raise ValueError(f"Unsupported cohort: {part}")
        cohorts.append(part)
    return sorted(set(cohorts), key=["solo", "twin"].index)


def load_pickle(path: Path, filename: str):
    return pd.read_pickle(path / filename)


def check_data_files(data_path: Path, label: str):
    if not data_path.exists():
        raise FileNotFoundError(f"{label} data path not found: {data_path}")
    for suffix in ["x", "x_static", "y", "y_nan_mask", "pid", "pregnant_week"]:
        required = data_path / f"{DEFAULT_SPLIT}_{suffix}.pkl"
        if not required.exists():
            raise FileNotFoundError(f"Required {label} data file not found: {required}")
    los_info_path = data_path / "los_info.pkl"
    if not los_info_path.exists():
        raise FileNotFoundError(f"Required {label} LOS normalization file not found: {los_info_path}")


def check_retrospective_inputs(settings: dict, folds: list[int], logger):
    processed_root = Path(settings["processed_root"])
    if not processed_root.exists():
        raise FileNotFoundError(f"Retrospective processed root not found: {processed_root}")
    logger.info(f"{settings['pregnancy_type']} retrospective processed root: {processed_root}")

    for fold in folds:
        fold_path = processed_root / f"fold_{fold}"
        check_data_files(fold_path, f"retrospective fold {fold}")

    for role in ["classification", "regression"]:
        spec = settings.get(role)
        if spec is None:
            continue
        for fold in folds:
            config = deepcopy(spec["config"])
            config["fold"] = fold
            config["seed"] = 42
            checkpoint_path = build_checkpoint_path(config, spec["model_log_date"])
            logger.info(f"{settings['pregnancy_type']} {role} fold {fold} checkpoint: {checkpoint_path}")
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Required fold checkpoint not found: {checkpoint_path}")


def check_prospective_puth_inputs(settings: dict, prospective_data_date: str, logger) -> bool:
    dataset = settings["classification"]["config"]["dataset"]
    puth_data_path = prospective_data_path(dataset, PROSPECTIVE_PUTH_COHORT, prospective_data_date)
    logger.info(f"{settings['pregnancy_type']} PUTH prospective data path: {puth_data_path}")
    if not puth_data_path.exists():
        logger.info(f"Skipping {settings['pregnancy_type']} PUTH prospective subtype analysis; data path not found.")
        return False
    check_data_files(puth_data_path, "PUTH prospective")

    for role in ["classification", "regression"]:
        spec = settings.get(role)
        if spec is None:
            continue
        config = deepcopy(spec["config"])
        config["seed"] = 42
        checkpoint_path = build_final_checkpoint_path(config, spec["model_log_date"])
        logger.info(f"{settings['pregnancy_type']} {role} final checkpoint: {checkpoint_path}")
        if not checkpoint_path.exists():
            logger.info(
                f"Skipping {settings['pregnancy_type']} PUTH prospective subtype analysis; "
                f"final checkpoint not found: {checkpoint_path}"
            )
            return False
    return True


def log_shenzhen_subtype_skip(logger):
    path = SHENZHEN_DROPBOX_BASE / "basic_filtered_20260506.xlsx"
    try:
        columns = pd.read_excel(path, nrows=0).columns.astype(str).tolist()
        subtype_columns = [
            column for column in columns
            if "sptb" in column.lower() or "自发" in column or "医源" in column
        ]
        logger.info(
            f"Skipping Shenzhen prospective subtype analysis. "
            f"No spontaneous/medically indicated PTB subtype column is available in {path}. "
            f"Subtype-like columns found: {subtype_columns or 'none'}; available PTB columns include "
            f"{[column for column in columns if column in {'PTB', 'HPTB'}]}."
        )
    except Exception as exc:
        logger.info(
            f"Skipping Shenzhen prospective subtype analysis. Could not inspect {path}: {exc}"
        )


def run_calibrated_inference(
    settings: dict,
    spec: dict,
    data_path: Path,
    checkpoint_path: Path,
    config: dict,
    cohort: str,
    validation_data_date: str,
    logger,
) -> pd.DataFrame:
    current_config = deepcopy(config)
    set_retrospective_largest_seq_len(current_config)
    calibration_los_info = get_los_info(data_path)
    test_los_info = get_los_info(data_path)
    current_config["los_info"] = calibration_los_info

    accelerator, target_device = get_accelerator_and_device()
    model_name = get_model_display_name(current_config)
    logger.info(
        f"Running calibrated inference for {settings['pregnancy_type']} "
        f"{current_config['task']}/{model_name}, cohort={cohort}, "
        f"fold={current_config['fold']}, device={target_device}"
    )
    dm = ProspectiveEhrDataModule(
        calibration_data_path=str(data_path),
        test_data_path=str(data_path),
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
        logger.info("Fitting classification calibration on the validation split.")
        pipeline.fit_calibration_temperature(val_loader)

    if pipeline.task in ["los", "multitask"]:
        logger.info("Fitting regression calibration on the validation split.")
        pipeline.fit_regression_calibration(val_loader)

    if pipeline.task in ["outcome", "multitask"]:
        logger.info("Optimizing decision threshold on the validation split.")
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

    return build_visit_prediction_table(
        pipeline=pipeline,
        test_data_path=data_path,
        los_info=test_los_info,
        checkpoint_path=checkpoint_path,
        config=current_config,
        spec=spec,
        cohort=cohort,
        validation_data_date=validation_data_date,
    )


def run_prospective_final_inference(
    settings: dict,
    spec: dict,
    test_data_path: Path,
    checkpoint_path: Path,
    config: dict,
    cohort: str,
    validation_data_date: str,
    logger,
) -> pd.DataFrame:
    current_config = deepcopy(config)
    set_final_largest_seq_len(current_config)
    test_los_info = get_los_info(test_data_path)
    current_config["los_info"] = test_los_info

    accelerator, target_device = get_accelerator_and_device()
    model_name = get_model_display_name(current_config)
    logger.info(
        f"Running uncalibrated final-model prospective inference for {settings['pregnancy_type']} "
        f"{current_config['task']}/{model_name}, cohort={cohort}, device={target_device}"
    )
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
    logger.info(
        f"Using final checkpoint decision threshold: "
        f"{getattr(pipeline, 'optimal_decision_threshold', 0.5):.4f}. "
        "No prospective calibration or threshold tuning is performed."
    )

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

    return build_visit_prediction_table(
        pipeline=pipeline,
        test_data_path=test_data_path,
        los_info=test_los_info,
        checkpoint_path=checkpoint_path,
        config=current_config,
        spec=spec,
        cohort=cohort,
        validation_data_date=validation_data_date,
    )


def validate_patient_prediction_uniqueness(df: pd.DataFrame, table_name: str):
    duplicates = df.duplicated(subset=["PID"], keep=False)
    if duplicates.any():
        example = df.loc[duplicates, ["PID", "fold"]].head(10).to_dict(orient="records")
        raise ValueError(
            f"{table_name} contains repeated patients after pooling folds. "
            f"Each patient must contribute one out-of-fold prediction. Examples: {example}"
        )


def validate_fold_test_pid_alignment(visit_df: pd.DataFrame, fold_pid_list, label: str, logger):
    expected = pd.Series(fold_pid_list, dtype="string").dropna().drop_duplicates()
    observed = visit_df["PID"].astype("string").dropna().drop_duplicates()
    missing = expected[~expected.isin(set(observed))]
    unexpected = observed[~observed.isin(set(expected))]
    if len(unexpected):
        raise ValueError(
            f"{label} predictions do not match the fold test_pid.pkl. "
            f"unexpected={unexpected.head(10).tolist()}"
        )
    if len(missing):
        logger.info(
            f"{label}: {len(missing)} held-out patients from test_pid.pkl have no valid "
            f"prediction rows and are excluded from patient-level metrics. "
            f"Examples: {missing.head(10).tolist()}"
        )


def validate_prediction_metadata_coverage(predictions: pd.DataFrame, metadata: pd.DataFrame, label: str, logger):
    prediction_pids = predictions["PID"].astype("string")
    metadata_pids = set(metadata["PID"].astype("string"))
    missing = prediction_pids[~prediction_pids.isin(metadata_pids)]
    logger.info(
        f"{label}: {prediction_pids.nunique()} unique predicted patients; "
        f"{len(missing)} rows without subtype metadata."
    )
    if len(missing):
        examples = missing.drop_duplicates().head(10).tolist()
        raise ValueError(f"{label} predictions contain PIDs missing from subtype metadata: {examples}")


def audit_pooled_oof_pid_coverage(
    settings: dict,
    spec: dict,
    folds: list[int],
    patient_df: pd.DataFrame,
    prediction_dir: Path,
    model_name: str,
    logger,
):
    config_template = deepcopy(spec["config"])
    expected_rows = []
    for fold in folds:
        config = deepcopy(config_template)
        data_path = build_fold_data_path(
            config["dataset"],
            "processed",
            spec["training_dataset_date"],
            fold,
        )
        for pid in load_pickle(data_path, "test_pid.pkl"):
            expected_rows.append({"fold": fold, "PID": str(pid), "test_pid_path": str(data_path / "test_pid.pkl")})

    expected = pd.DataFrame(expected_rows)
    patient_pids = patient_df["PID"].astype("string").dropna().drop_duplicates()
    expected_pids = expected["PID"].astype("string").dropna().drop_duplicates()
    unexpected = patient_pids[~patient_pids.isin(set(expected_pids))]
    if len(unexpected):
        raise ValueError(
            f"{settings['pregnancy_type']} {config_template['task']}/{model_name} pooled OOF "
            f"patient predictions contain PIDs not found in fold test_pid.pkl files: "
            f"{unexpected.head(10).tolist()}"
        )

    expected["has_patient_prediction"] = expected["PID"].astype("string").isin(set(patient_pids))
    missing = expected[~expected["has_patient_prediction"]].copy()
    logger.info(
        f"{settings['pregnancy_type']} {config_template['task']}/{model_name} pooled OOF PID coverage: "
        f"{len(patient_pids)}/{expected_pids.nunique()} unique test_pid.pkl patients have patient-level predictions; "
        f"missing_no_valid_prediction_rows={len(missing)}"
    )
    if not missing.empty:
        save_dataframe(
            missing,
            prediction_dir
            / f"missing_patient_predictions_{settings['pregnancy_type']}_{config_template['task']}_{model_name}_pooled_oof.csv",
            logger,
        )


def build_retrospective_oof_patient_predictions(
    settings: dict,
    spec: dict,
    folds: list[int],
    output_dir: Path,
    reuse_predictions: bool,
    logger,
) -> pd.DataFrame:
    config_template = deepcopy(spec["config"])
    model_name = get_model_display_name(config_template)
    prediction_dir = output_dir / "pooled_oof_predictions"
    patient_path = (
        prediction_dir
        / f"patient_predictions_{settings['pregnancy_type']}_{config_template['task']}_{model_name}_pooled_oof.csv"
    )
    if reuse_predictions and patient_path.exists():
        logger.info(f"Reusing pooled OOF patient predictions: {patient_path}")
        patient_df = pd.read_csv(patient_path)
        validate_patient_prediction_uniqueness(patient_df, str(patient_path))
        audit_pooled_oof_pid_coverage(
            settings=settings,
            spec=spec,
            folds=folds,
            patient_df=patient_df,
            prediction_dir=prediction_dir,
            model_name=model_name,
            logger=logger,
        )
        return patient_df

    fold_patient_tables = []
    fold_visit_tables = []
    for fold in folds:
        config = deepcopy(config_template)
        config["fold"] = fold
        config["seed"] = 42
        data_path = build_fold_data_path(
            config["dataset"],
            "processed",
            spec["training_dataset_date"],
            fold,
        )
        checkpoint_path = build_checkpoint_path(config, spec["model_log_date"])
        fold_pid_list = load_pickle(data_path, "test_pid.pkl")
        logger.info(
            f"{settings['pregnancy_type']} {config['task']}/{model_name} fold {fold}: "
            f"using {len(fold_pid_list)} held-out patients from {data_path / 'test_pid.pkl'}"
        )
        visit_df = run_calibrated_inference(
            settings=settings,
            spec=spec,
            data_path=data_path,
            checkpoint_path=checkpoint_path,
            config=config,
            cohort=RETROSPECTIVE_VALIDATION_COHORT,
            validation_data_date=spec["training_dataset_date"],
            logger=logger,
        )
        validate_fold_test_pid_alignment(
            visit_df,
            fold_pid_list,
            f"{settings['pregnancy_type']} {config['task']}/{model_name} fold {fold}",
            logger,
        )
        fold_visit_path = (
            prediction_dir
            / f"visit_predictions_{settings['pregnancy_type']}_{config['task']}_{model_name}_fold{fold}.csv"
        )
        save_dataframe(visit_df, fold_visit_path, logger)
        patient_df = select_last_visit_per_patient(visit_df)
        fold_visit_tables.append(visit_df)
        fold_patient_tables.append(patient_df)

    visit_predictions = pd.concat(fold_visit_tables, ignore_index=True)
    patient_predictions = pd.concat(fold_patient_tables, ignore_index=True)
    validate_patient_prediction_uniqueness(patient_predictions, str(patient_path))
    save_dataframe(
        visit_predictions,
        prediction_dir / f"visit_predictions_{settings['pregnancy_type']}_{config_template['task']}_{model_name}_pooled_oof.csv",
        logger,
    )
    save_dataframe(patient_predictions, patient_path, logger)
    audit_pooled_oof_pid_coverage(
        settings=settings,
        spec=spec,
        folds=folds,
        patient_df=patient_predictions,
        prediction_dir=prediction_dir,
        model_name=model_name,
        logger=logger,
    )
    return patient_predictions


def build_prospective_final_patient_predictions(
    settings: dict,
    spec: dict,
    prospective_data_date: str,
    output_dir: Path,
    reuse_predictions: bool,
    logger,
) -> pd.DataFrame | None:
    config = deepcopy(spec["config"])
    config["fold"] = "final"
    config["seed"] = 42
    model_name = get_model_display_name(config)
    prediction_dir = output_dir / "prospective_puth_final_model_predictions"
    patient_path = (
        prediction_dir
        / f"patient_predictions_{settings['pregnancy_type']}_{config['task']}_{model_name}_prospective_puth.csv"
    )
    if reuse_predictions and patient_path.exists():
        logger.info(f"Reusing PUTH prospective final-model patient predictions: {patient_path}")
        return pd.read_csv(patient_path)

    test_data_path = prospective_data_path(
        config["dataset"],
        PROSPECTIVE_PUTH_COHORT,
        prospective_data_date,
    )
    checkpoint_path = build_final_checkpoint_path(config, spec["model_log_date"])
    if not test_data_path.exists() or not checkpoint_path.exists():
        logger.info(
            f"Skipping PUTH prospective final-model inference for {settings['pregnancy_type']} "
            f"{config['task']}/{model_name}; missing data or checkpoint."
        )
        return None

    visit_df = run_prospective_final_inference(
        settings=settings,
        spec=spec,
        test_data_path=test_data_path,
        checkpoint_path=checkpoint_path,
        config=config,
        cohort=PROSPECTIVE_PUTH_COHORT,
        validation_data_date=prospective_data_date,
        logger=logger,
    )
    save_dataframe(
        visit_df,
        prediction_dir / f"visit_predictions_{settings['pregnancy_type']}_{config['task']}_{model_name}_prospective_puth.csv",
        logger,
    )
    patient_df = select_last_visit_per_patient(visit_df)
    save_dataframe(patient_df, patient_path, logger)
    return patient_df


def load_subtype_metadata(settings: dict, logger) -> pd.DataFrame:
    dataset = settings["classification"]["config"]["dataset"]
    data_date = settings["data_date"]
    dataset_type = settings["dataset_type"]
    static_path = checkpoint_dir(dataset, data_date) / f"{dataset_type}_static_data_checkpoint.csv"
    raw_path = RETROSPECTIVE_RAW_MEDICAL_RECORD_PATH
    logger.info(f"Loading subtype labels from raw medical records: {raw_path}")
    logger.info(f"Loading screened static delivery metadata from: {static_path}")

    static = pd.read_csv(static_path, dtype={"PID": str}, usecols=lambda c: c in {"PID", "分娩孕周_cal"})
    raw_columns = {
        "患者唯一ID",
        "分娩时的住院次数",
        "胎儿娩出日期",
        "末次月经_经过超声校正",
        "sptb_1_1",
    }
    raw = pd.read_excel(raw_path, usecols=lambda c: c in raw_columns)
    raw = raw.rename(
        columns={
            "患者唯一ID": "PTID",
            "胎儿娩出日期": "delivery_date",
            "末次月经_经过超声校正": "lmp_date",
        }
    )
    raw["PID"] = raw["PTID"].astype(str) + "_" + raw["分娩时的住院次数"].astype(str)
    duplicate_raw_pids = raw["PID"].duplicated().sum()
    if duplicate_raw_pids:
        logger.info(
            f"Raw medical record table contains {duplicate_raw_pids} duplicated PID rows; "
            "using the first row per PID to mirror preprocessing."
        )
        raw = raw.drop_duplicates(subset=["PID"], keep="first")

    raw = raw[["PID", "sptb_1_1", "delivery_date", "lmp_date"]].copy()
    raw["PID"] = raw["PID"].astype("string")
    static["PID"] = static["PID"].astype("string")
    metadata = static.merge(raw, on="PID", how="left", validate="one_to_one")

    duplicate_pids = metadata["PID"].duplicated().sum()
    if duplicate_pids:
        raise ValueError(f"Subtype metadata contains duplicated PIDs: {duplicate_pids}")
    expected_static_n = settings.get("expected_static_n")
    if expected_static_n is not None and len(metadata) != expected_static_n:
        raise ValueError(
            f"{settings['pregnancy_type']} subtype metadata has {len(metadata)} rows, "
            f"expected {expected_static_n} screened cohort rows."
        )
    missing_raw = metadata["sptb_1_1"].isna().sum()
    if missing_raw:
        examples = metadata.loc[metadata["sptb_1_1"].isna(), "PID"].head(10).tolist()
        raise ValueError(
            f"{settings['pregnancy_type']} screened cohort has {missing_raw} PIDs missing "
            f"from raw medical record subtype labels. Examples: {examples}"
        )
    logger.info(
        f"{settings['pregnancy_type']} screened static cohort metadata rows: {len(metadata)}; "
        f"raw subtype counts: {metadata['sptb_1_1'].astype('string').str.strip().value_counts(dropna=False).to_dict()}"
    )
    metadata = metadata.rename(columns={"分娩孕周_cal": "delivery_ga_weeks_source"})
    metadata["PID"] = metadata["PID"].astype("string")
    metadata["normalized_sptb_1_1"] = metadata["sptb_1_1"].astype("string").str.strip()
    metadata["subtype_source"] = "raw_medical_record"
    metadata["subtype_source_path"] = str(raw_path)
    return metadata


def load_puth_prospective_subtype_metadata(settings: dict, logger) -> pd.DataFrame:
    dataset_type = settings["dataset_type"]
    path = PUTH_DROPBOX_BASE / "病历数据202407-202506.xlsx"
    columns = [
        "pid",
        "cs",
        "pid_cs",
        "Multiple_pregnancy",
        "gestational_age",
        "gestational_week",
        "gestational_day",
        "sptb_1_1",
    ]
    logger.info(f"Loading PUTH prospective subtype labels from: {path}")
    df = pd.read_excel(path, usecols=lambda c: c in set(columns), dtype={"pid": str, "cs": str, "pid_cs": str})
    if "pid_cs" in df.columns:
        pid = df["pid_cs"].astype("string")
    else:
        pid = df["pid"].astype("string") + "_" + df["cs"].astype("string")

    pregnancy_text = df.get("Multiple_pregnancy", pd.Series(pd.NA, index=df.index)).astype("string")
    pregnancy_type = pd.Series(pd.NA, index=df.index, dtype="object")
    pregnancy_type = pregnancy_type.mask(pregnancy_text.str.contains("单胎|Singleton", na=False), "solo")
    pregnancy_type = pregnancy_type.mask(pregnancy_text.str.contains("双胎|Twin", na=False), "twin")

    delivery_ga = pd.to_numeric(df.get("gestational_age"), errors="coerce")
    if delivery_ga.isna().all() and {"gestational_week", "gestational_day"}.issubset(df.columns):
        delivery_ga = (
            pd.to_numeric(df["gestational_week"], errors="coerce")
            + pd.to_numeric(df["gestational_day"], errors="coerce") / 7
        )

    metadata = pd.DataFrame(
        {
            "PID": pid,
            "pregnancy_type_source": pregnancy_type,
            "sptb_1_1": df.get("sptb_1_1", pd.Series(pd.NA, index=df.index)),
            "delivery_ga_weeks_source": delivery_ga,
        }
    )
    metadata = metadata[metadata["pregnancy_type_source"] == dataset_type].copy()
    metadata["PID"] = metadata["PID"].astype("string")
    metadata["normalized_sptb_1_1"] = metadata["sptb_1_1"].astype("string").str.strip()
    metadata["subtype_source"] = "puth_prospective_medical_record"
    metadata["subtype_source_path"] = str(path)
    duplicate_pids = metadata["PID"].duplicated().sum()
    if duplicate_pids:
        raise ValueError(f"PUTH prospective subtype metadata contains duplicated PIDs: {duplicate_pids}")
    logger.info(
        f"{settings['pregnancy_type']} PUTH prospective subtype metadata rows: {len(metadata)}; "
        f"subtype counts: {metadata['normalized_sptb_1_1'].value_counts(dropna=False).to_dict()}"
    )
    return metadata


def classify_subtype(row) -> tuple[str, str]:
    subtype = row["normalized_sptb_1_1"]

    if pd.isna(subtype) or subtype == "" or subtype not in KNOWN_SUBTYPE_VALUES:
        return "missing_subtype", "missing"

    if subtype == "自发性早产":
        return "spontaneous_ptb", "usable"
    if subtype == "医源性早产":
        return "indicated_ptb", "usable"
    if subtype == "足月分娩":
        return "term_delivery", "usable"
    return "missing_subtype", "missing"


def build_combined_patient_table(
    cohort: str,
    settings: dict,
    classification_df: pd.DataFrame,
    regression_df: pd.DataFrame | None,
    metadata: pd.DataFrame,
    model_source: str,
    analysis_data_path: Path,
    analysis_dataset_date: str,
    logger,
) -> pd.DataFrame:
    cls = classification_df.copy()
    cls["PID"] = cls["PID"].astype("string")

    keep_columns = [
        "PID",
        "validation_cohort",
        "dataset",
        "task",
        "model",
        "fold",
        "seed",
        "model_log_date",
        "training_dataset_date",
        "validation_dataset_date",
        "checkpoint_path",
        "prediction_ga_weeks",
        "ptb_label",
        "true_remaining_weeks",
        "delivery_ga_weeks",
        "pred_ptb_probability",
        "decision_threshold",
        "pred_ptb_class",
        "pred_remaining_weeks",
        "pred_delivery_ga_weeks",
    ]
    cls = cls[[column for column in keep_columns if column in cls.columns]]
    cls = cls.rename(
        columns={
            "task": "classification_task",
            "model": "classification_model",
            "model_log_date": "classification_model_log_date",
            "checkpoint_path": "classification_checkpoint_path",
            "pred_remaining_weeks": "classification_pred_remaining_weeks",
            "pred_delivery_ga_weeks": "classification_pred_delivery_ga_weeks",
        }
    )

    if regression_df is not None:
        reg = regression_df.copy()
        reg["PID"] = reg["PID"].astype("string")
        reg = reg[
            [
                "PID",
                "task",
                "model",
                "model_log_date",
                "checkpoint_path",
                "prediction_ga_weeks",
                "true_remaining_weeks",
                "delivery_ga_weeks",
                "pred_remaining_weeks",
                "pred_delivery_ga_weeks",
            ]
        ].rename(
            columns={
                "task": "regression_task",
                "model": "regression_model",
                "model_log_date": "regression_model_log_date",
                "checkpoint_path": "regression_checkpoint_path",
                "prediction_ga_weeks": "regression_prediction_ga_weeks",
                "true_remaining_weeks": "regression_true_remaining_weeks",
                "delivery_ga_weeks": "regression_delivery_ga_weeks",
            }
        )
        before = len(cls)
        cls = cls.merge(reg, on="PID", how="left", validate="one_to_one")
        missing_regression = cls["pred_delivery_ga_weeks"].isna().sum()
        logger.info(
            f"{settings['pregnancy_type']} merged regression predictions: "
            f"{before} classification rows, missing regression rows={missing_regression}"
        )
        cls["true_remaining_weeks"] = cls["regression_true_remaining_weeks"].fillna(cls["true_remaining_weeks"])
        cls["delivery_ga_weeks"] = cls["regression_delivery_ga_weeks"].fillna(cls["delivery_ga_weeks"])
    else:
        cls["regression_task"] = cls["classification_task"]
        cls["regression_model"] = cls["classification_model"]
        cls["regression_model_log_date"] = cls["classification_model_log_date"]
        cls["regression_checkpoint_path"] = cls["classification_checkpoint_path"]
        cls["regression_prediction_ga_weeks"] = cls["prediction_ga_weeks"]
        cls["pred_remaining_weeks"] = cls["classification_pred_remaining_weeks"]
        cls["pred_delivery_ga_weeks"] = cls["classification_pred_delivery_ga_weeks"]

    merged = cls.merge(metadata, on="PID", how="left", validate="one_to_one")
    missing_subtype_metadata = merged["sptb_1_1"].isna().sum()
    if missing_subtype_metadata:
        logger.info(f"{settings['pregnancy_type']} rows without subtype metadata: {missing_subtype_metadata}")

    source_ga = pd.to_numeric(merged["delivery_ga_weeks_source"], errors="coerce")
    derived_ga = pd.to_numeric(merged["delivery_ga_weeks"], errors="coerce")
    merged["delivery_ga_weeks"] = source_ga.fillna(derived_ga)
    merged["pred_delivery_ga_weeks"] = pd.to_numeric(
        merged["pred_delivery_ga_weeks"],
        errors="coerce",
    )
    if "pred_remaining_weeks" not in merged.columns:
        merged["pred_remaining_weeks"] = np.nan

    subtype_status = merged.apply(classify_subtype, axis=1, result_type="expand")
    merged["ptb_subtype_group"] = subtype_status[0]
    merged["subtype_label_status"] = subtype_status[1]
    merged["all_cause_ptb_from_subtype"] = (
        merged["normalized_sptb_1_1"].astype("string").str.contains("早产", na=False).astype(int)
    )
    merged["pregnancy_type"] = settings["pregnancy_type"]
    merged["cohort"] = cohort
    merged["model_source"] = model_source
    merged["classification_dataset_date"] = analysis_dataset_date
    merged["analysis_data_path"] = str(analysis_data_path)

    ordered_columns = [
        "PID",
        "pregnancy_type",
        "cohort",
        "model_source",
        "dataset",
        "classification_task",
        "classification_model",
        "classification_model_log_date",
        "classification_checkpoint_path",
        "regression_task",
        "regression_model",
        "regression_model_log_date",
        "regression_checkpoint_path",
        "classification_dataset_date",
        "analysis_data_path",
        "delivery_ga_weeks",
        "ptb_label",
        "sptb_1_1",
        "normalized_sptb_1_1",
        "subtype_source",
        "subtype_source_path",
        "ptb_subtype_group",
        "subtype_label_status",
        "all_cause_ptb_from_subtype",
        "pred_ptb_probability",
        "pred_ptb_class",
        "pred_delivery_ga_weeks",
        "pred_remaining_weeks",
        "true_remaining_weeks",
        "prediction_ga_weeks",
        "decision_threshold",
    ]
    remaining_columns = [column for column in merged.columns if column not in ordered_columns]
    return merged[[column for column in ordered_columns if column in merged.columns] + remaining_columns]


def quantile(series: pd.Series, q: float) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return np.nan
    return float(values.quantile(q))


def iqr_values(series: pd.Series) -> tuple[float, float, float]:
    return quantile(series, 0.5), quantile(series, 0.25), quantile(series, 0.75)


def add_group_key(row: dict, pregnancy_type: str, table: pd.DataFrame) -> dict:
    row["pregnancy_type"] = pregnancy_type
    row["n"] = int(len(table))
    row["n_events"] = int(pd.to_numeric(table["ptb_label"], errors="coerce").fillna(0).sum())
    return row


def iter_pregnancy_groups(patient_table: pd.DataFrame):
    for pregnancy_type, group_df in patient_table.groupby("pregnancy_type", dropna=False):
        yield str(pregnancy_type), group_df
    if patient_table["pregnancy_type"].nunique(dropna=False) > 1:
        yield "overall", patient_table


def build_counts_table(patient_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pregnancy_type, group_df in iter_pregnancy_groups(patient_table):
        row = add_group_key(
            {
                "all_cause_ptb_count": int(pd.to_numeric(group_df["ptb_label"], errors="coerce").fillna(0).sum()),
                "spontaneous_ptb_count": int((group_df["ptb_subtype_group"] == "spontaneous_ptb").sum()),
                "medically_indicated_ptb_count": int((group_df["ptb_subtype_group"] == "indicated_ptb").sum()),
                "term_delivery_count": int((group_df["ptb_subtype_group"] == "term_delivery").sum()),
                "missing_subtype_count": int((group_df["ptb_subtype_group"] == "missing_subtype").sum()),
                "usable_subtype_count": int((group_df["subtype_label_status"] == "usable").sum()),
            },
            pregnancy_type,
            group_df,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_score_summary_table(patient_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pregnancy_type, group_df in iter_pregnancy_groups(patient_table):
        for subtype, subtype_df in group_df.groupby("ptb_subtype_group", dropna=False):
            delivery_median, delivery_q1, delivery_q3 = iqr_values(subtype_df["delivery_ga_weeks"])
            prob_median, prob_q1, prob_q3 = iqr_values(subtype_df["pred_ptb_probability"])
            pred_ga_median, pred_ga_q1, pred_ga_q3 = iqr_values(subtype_df["pred_delivery_ga_weeks"])
            remaining_median, remaining_q1, remaining_q3 = iqr_values(subtype_df["pred_remaining_weeks"])
            pred_class = pd.to_numeric(subtype_df["pred_ptb_class"], errors="coerce")
            row = add_group_key(
                {
                    "ptb_subtype_group": subtype,
                    "delivery_ga_median": delivery_median,
                    "delivery_ga_q1": delivery_q1,
                    "delivery_ga_q3": delivery_q3,
                    "pred_ptb_probability_median": prob_median,
                    "pred_ptb_probability_q1": prob_q1,
                    "pred_ptb_probability_q3": prob_q3,
                    "locked_threshold_positive_rate": float(pred_class.mean()) if pred_class.notna().any() else np.nan,
                    "pred_delivery_ga_median": pred_ga_median,
                    "pred_delivery_ga_q1": pred_ga_q1,
                    "pred_delivery_ga_q3": pred_ga_q3,
                    "pred_remaining_weeks_median": remaining_median,
                    "pred_remaining_weeks_q1": remaining_q1,
                    "pred_remaining_weeks_q3": remaining_q3,
                },
                pregnancy_type,
                subtype_df,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return np.nan
    return numerator / denominator


def compute_classification_metric_values(y_true, y_prob, y_pred_class=None) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_pred_class is None:
        y_pred_class = np.where(np.isfinite(y_prob), y_prob >= 0.5, np.nan)
    y_pred_class = np.asarray(y_pred_class, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask].astype(int)
    y_prob = y_prob[mask]
    y_pred = y_pred_class[mask]
    class_mask = np.isfinite(y_pred)
    y_true_for_class = y_true[class_mask]
    y_pred = y_pred[class_mask].astype(int)

    metrics = {metric: np.nan for metric in CLASSIFICATION_METRICS}
    if len(y_true) > 0 and len(np.unique(y_true)) >= 2:
        metrics["auroc"] = roc_auc_score(y_true, y_prob)
        metrics["auprc"] = average_precision_score(y_true, y_prob)

    if len(y_true_for_class) == 0:
        return metrics

    metrics["accuracy"] = accuracy_score(y_true_for_class, y_pred)
    metrics["f1"] = f1_score(y_true_for_class, y_pred, zero_division=0)
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true_for_class, y_pred, labels=labels).ravel()
    metrics["sensitivity"] = safe_divide(tp, tp + fn)
    metrics["specificity"] = safe_divide(tn, tn + fp)
    metrics["ppv"] = safe_divide(tp, tp + fp)
    metrics["npv"] = safe_divide(tn, tn + fn)
    return metrics


def compute_regression_metric_values(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    metrics = {metric: np.nan for metric in REGRESSION_METRICS}
    if len(y_true) == 0:
        return metrics
    metrics["mae"] = mean_absolute_error(y_true, y_pred)
    metrics["mse"] = mean_squared_error(y_true, y_pred)
    metrics["rmse"] = float(np.sqrt(metrics["mse"]))
    return metrics


def bootstrap_ci(table: pd.DataFrame, metric_fn, metric_names: list[str], n_bootstrap: int, random_state: int) -> dict:
    ci = {}
    for metric in metric_names:
        ci[f"{metric}_ci_lower"] = np.nan
        ci[f"{metric}_ci_upper"] = np.nan
        ci[f"{metric}_bootstrap_valid_n"] = 0
    if table.empty or n_bootstrap <= 0:
        return ci

    rng = np.random.default_rng(random_state)
    indices = np.arange(len(table))
    values = {metric: [] for metric in metric_names}
    for _ in range(n_bootstrap):
        sample = table.iloc[rng.choice(indices, size=len(indices), replace=True)]
        metrics = metric_fn(sample)
        for metric in metric_names:
            value = metrics.get(metric, np.nan)
            if pd.notna(value):
                values[metric].append(float(value))

    for metric, metric_values in values.items():
        if metric_values:
            ci[f"{metric}_ci_lower"] = float(np.percentile(metric_values, 2.5))
            ci[f"{metric}_ci_upper"] = float(np.percentile(metric_values, 97.5))
            ci[f"{metric}_bootstrap_valid_n"] = len(metric_values)
    return ci


def contrast_table(group_df: pd.DataFrame, contrast: str) -> pd.DataFrame:
    usable = group_df[group_df["subtype_label_status"] == "usable"].copy()
    if contrast == "spontaneous_ptb_vs_term_delivery":
        table = usable[usable["ptb_subtype_group"].isin(["spontaneous_ptb", "term_delivery"])].copy()
        table["contrast_label"] = (table["ptb_subtype_group"] == "spontaneous_ptb").astype(int)
        return table
    if contrast == "medically_indicated_ptb_vs_term_delivery":
        table = usable[usable["ptb_subtype_group"].isin(["indicated_ptb", "term_delivery"])].copy()
        table["contrast_label"] = (table["ptb_subtype_group"] == "indicated_ptb").astype(int)
        return table
    if contrast == "all_cause_ptb_vs_term_delivery":
        table = usable[usable["ptb_subtype_group"].isin(["spontaneous_ptb", "indicated_ptb", "term_delivery"])].copy()
        table["contrast_label"] = table["ptb_subtype_group"].isin(["spontaneous_ptb", "indicated_ptb"]).astype(int)
        return table
    raise ValueError(f"Unsupported contrast: {contrast}")


def build_classification_metrics_table(patient_table: pd.DataFrame, n_bootstrap: int, random_state: int) -> pd.DataFrame:
    rows = []
    contrasts = [
        "spontaneous_ptb_vs_term_delivery",
        "medically_indicated_ptb_vs_term_delivery",
        "all_cause_ptb_vs_term_delivery",
    ]
    for pregnancy_type, group_df in iter_pregnancy_groups(patient_table):
        for contrast in contrasts:
            table = contrast_table(group_df, contrast)

            def metric_fn(sample):
                return compute_classification_metric_values(
                    sample["contrast_label"],
                    sample["pred_ptb_probability"],
                    sample["pred_ptb_class"],
                )

            metrics = metric_fn(table)
            ci = bootstrap_ci(table, metric_fn, CLASSIFICATION_METRICS, n_bootstrap, random_state)
            row = {
                "pregnancy_type": pregnancy_type,
                "contrast": contrast,
                "n": int(len(table)),
                "n_events": int(table["contrast_label"].sum()) if not table.empty else 0,
                "n_term": int((table["contrast_label"] == 0).sum()) if not table.empty else 0,
                "decision_threshold": quantile(table["decision_threshold"], 0.5) if not table.empty else np.nan,
            }
            row.update(metrics)
            row.update(ci)
            rows.append(row)
    return pd.DataFrame(rows)


def build_regression_metrics_table(patient_table: pd.DataFrame, n_bootstrap: int, random_state: int) -> pd.DataFrame:
    rows = []
    valid_groups = ["spontaneous_ptb", "indicated_ptb", "term_delivery"]
    targets = [
        ("delivery_ga_weeks", "delivery_ga_weeks", "pred_delivery_ga_weeks"),
        ("remaining_weeks", "true_remaining_weeks", "pred_remaining_weeks"),
    ]
    for pregnancy_type, group_df in iter_pregnancy_groups(patient_table):
        usable = group_df[group_df["subtype_label_status"] == "usable"].copy()
        for subtype in valid_groups:
            subtype_df = usable[usable["ptb_subtype_group"] == subtype].copy()
            for target_name, y_true_col, y_pred_col in targets:
                if y_true_col not in subtype_df.columns or y_pred_col not in subtype_df.columns:
                    continue

                def metric_fn(sample):
                    return compute_regression_metric_values(sample[y_true_col], sample[y_pred_col])

                metrics = metric_fn(subtype_df)
                ci = bootstrap_ci(subtype_df, metric_fn, REGRESSION_METRICS, n_bootstrap, random_state)
                row = {
                    "pregnancy_type": pregnancy_type,
                    "ptb_subtype_group": subtype,
                    "target": target_name,
                    "n": int(len(subtype_df)),
                    "n_valid_pairs": int(
                        (
                            pd.to_numeric(subtype_df[y_true_col], errors="coerce").notna()
                            & pd.to_numeric(subtype_df[y_pred_col], errors="coerce").notna()
                        ).sum()
                    ),
                }
                row.update(metrics)
                row.update(ci)
                rows.append(row)
    return pd.DataFrame(rows)


def build_score_difference_table(patient_table: pd.DataFrame, n_bootstrap: int, random_state: int) -> pd.DataFrame:
    rows = []
    for pregnancy_type, group_df in iter_pregnancy_groups(patient_table):
        usable = group_df[group_df["subtype_label_status"] == "usable"].copy()
        spontaneous = usable[usable["ptb_subtype_group"] == "spontaneous_ptb"]["pred_ptb_probability"].dropna()
        indicated = usable[usable["ptb_subtype_group"] == "indicated_ptb"]["pred_ptb_probability"].dropna()
        point = float(indicated.median() - spontaneous.median()) if len(spontaneous) and len(indicated) else np.nan
        ci_lower = np.nan
        ci_upper = np.nan
        valid_n = 0
        if len(spontaneous) and len(indicated) and n_bootstrap > 0:
            rng = np.random.default_rng(random_state)
            diffs = []
            spontaneous_values = spontaneous.to_numpy(dtype=float)
            indicated_values = indicated.to_numpy(dtype=float)
            for _ in range(n_bootstrap):
                spontaneous_sample = rng.choice(spontaneous_values, size=len(spontaneous_values), replace=True)
                indicated_sample = rng.choice(indicated_values, size=len(indicated_values), replace=True)
                diffs.append(float(np.median(indicated_sample) - np.median(spontaneous_sample)))
            ci_lower = float(np.percentile(diffs, 2.5))
            ci_upper = float(np.percentile(diffs, 97.5))
            valid_n = len(diffs)
        rows.append(
            {
                "pregnancy_type": pregnancy_type,
                "comparison": "indicated_ptb_minus_spontaneous_ptb",
                "n_spontaneous_ptb": int(len(spontaneous)),
                "n_indicated_ptb": int(len(indicated)),
                "median_difference_pred_ptb_probability": point,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "bootstrap_valid_n": valid_n,
            }
        )
    return pd.DataFrame(rows)


def parse_feature_list(feature_text: str) -> list[str]:
    if feature_text.strip().lower() == "all":
        return ["all"]
    features = []
    for part in feature_text.split(","):
        feature = part.strip()
        if feature:
            features.append(feature)
    return features


def select_trajectory_features(requested_features: list[str], dynamic_features: list[str]) -> list[str]:
    if requested_features == ["all"]:
        return list(dynamic_features)
    return [feature for feature in requested_features if feature in dynamic_features]


def prepare_observed_patient_week_trajectories(
    settings: dict,
    cohort_patient_table: pd.DataFrame,
    features: list[str],
    logger,
) -> pd.DataFrame:
    dataset = settings["classification"]["config"]["dataset"]
    data_date = settings["data_date"]
    dataset_type = settings["dataset_type"]
    dynamic_path = checkpoint_dir(dataset, data_date) / f"{dataset_type}_dynamic_data_checkpoint.csv"
    label_path = checkpoint_dir(dataset, data_date) / f"{dataset_type}_static_label_checkpoint.csv"
    logger.info(f"Loading observed dynamic records from: {dynamic_path}")

    usecols = ["PID", "报告时间", *features]
    dynamic = pd.read_csv(dynamic_path, dtype={"PID": str}, usecols=lambda c: c in set(usecols))
    labels = pd.read_csv(label_path, dtype={"PID": str})
    labels = labels.rename(columns={"label:sptb": "sptb_1_1"})
    subtype_cols = [
        "PID",
        "ptb_subtype_group",
        "subtype_label_status",
        "pregnancy_type",
        "delivery_ga_weeks",
    ]
    subtype = cohort_patient_table[subtype_cols].drop_duplicates(subset=["PID"])
    subtype = subtype[subtype["ptb_subtype_group"].isin(SUBTYPE_PLOT_LABELS)].copy()

    df = dynamic.merge(
        labels[["PID", "分娩日期", "末次月经日期", "sptb_1_1"]],
        on="PID",
        how="inner",
        validate="many_to_one",
    ).merge(
        subtype,
        on="PID",
        how="inner",
        validate="many_to_one",
    )
    df["报告时间"] = pd.to_datetime(df["报告时间"], errors="coerce")
    df["分娩日期"] = pd.to_datetime(df["分娩日期"], errors="coerce")
    df["末次月经日期"] = pd.to_datetime(df["末次月经日期"], errors="coerce")
    df["gestational_age_weeks"] = (df["报告时间"] - df["末次月经日期"]).dt.days / 7
    df = df[
        (df["gestational_age_weeks"] >= 14)
        & (df["gestational_age_weeks"] <= 40)
        & (df["报告时间"] <= df["分娩日期"])
    ].copy()
    long_df = df.melt(
        id_vars=["PID", "pregnancy_type", "ptb_subtype_group", "gestational_age_weeks"],
        value_vars=features,
        var_name="feature",
        value_name="value",
    )
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df = long_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["value", "gestational_age_weeks"])
    long_df["gestational_week_bin"] = np.floor(long_df["gestational_age_weeks"]).astype(int)
    long_df["feature_display_name"] = long_df["feature"].map(lambda x: FEATURE_DISPLAY_NAMES.get(x, x))
    patient_week = (
        long_df
        .groupby(
            ["PID", "pregnancy_type", "ptb_subtype_group", "feature", "feature_display_name", "gestational_week_bin"],
            dropna=False,
            as_index=False,
        )
        .agg(
            gestational_age_weeks=("gestational_age_weeks", "median"),
            value=("value", "median"),
            n_records=("value", "size"),
        )
    )
    return patient_week


def nearest_window_bounds(sorted_x: np.ndarray, x_point: float, neighbor_count: int) -> tuple[int, int]:
    n_values = len(sorted_x)
    if neighbor_count >= n_values:
        return 0, n_values
    start = int(np.searchsorted(sorted_x, x_point) - neighbor_count // 2)
    start = max(0, min(start, n_values - neighbor_count))
    while start > 0 and abs(sorted_x[start + neighbor_count - 1] - x_point) > abs(sorted_x[start - 1] - x_point):
        start -= 1
    while (
        start + neighbor_count < n_values
        and abs(sorted_x[start] - x_point) > abs(sorted_x[start + neighbor_count] - x_point)
    ):
        start += 1
    return start, start + neighbor_count


def fit_local_quadratic_yhat(
    sorted_x: np.ndarray,
    sorted_y: np.ndarray,
    x_point: float,
    neighbor_count: int,
    min_points: int,
) -> float | None:
    start, end = nearest_window_bounds(sorted_x, x_point, neighbor_count)
    local_x = sorted_x[start:end]
    local_y = sorted_y[start:end]
    local_distances = np.abs(local_x - x_point)

    bandwidth = np.nanmax(local_distances)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        duplicate_mask = sorted_x == x_point
        if duplicate_mask.sum() < min_points:
            return None
        local_x = sorted_x[duplicate_mask]
        local_y = sorted_y[duplicate_mask]
        centered_x = local_x - x_point
        weights = np.ones_like(local_y, dtype=float)
    else:
        scaled_distance = np.clip(local_distances / bandwidth, 0, 1)
        weights = (1 - scaled_distance**3) ** 3
        centered_x = local_x - x_point

    finite_mask = np.isfinite(centered_x) & np.isfinite(local_y) & np.isfinite(weights) & (weights > 0)
    centered_x = centered_x[finite_mask]
    local_y = local_y[finite_mask]
    weights = weights[finite_mask]
    if len(local_y) < min_points:
        return None

    degree = min(2, max(0, len(np.unique(centered_x)) - 1), len(local_y) - 1)
    design = np.column_stack([centered_x**power for power in range(degree + 1)])
    xtwx = (design.T * weights) @ design
    xtwy = design.T @ (weights * local_y)
    try:
        beta = np.linalg.solve(xtwx, xtwy)
    except np.linalg.LinAlgError:
        try:
            beta = np.linalg.pinv(xtwx) @ xtwy
        except np.linalg.LinAlgError:
            return None
    return float(beta[0])


def loess_on_grid(x_values, y_values, x_grid, span=0.75, min_points=5) -> np.ndarray:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    result = np.full(len(x_grid), np.nan, dtype=float)
    if len(x) < min_points or np.nanstd(x) == 0:
        return result
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    neighbor_count = min(len(x), max(min_points, int(ceil(span * len(x)))))
    for idx, x_point in enumerate(x_grid):
        fitted = fit_local_quadratic_yhat(x, y, x_point, neighbor_count, min_points)
        if fitted is not None:
            result[idx] = fitted
    return result


def build_trajectory_curve_points(
    patient_week: pd.DataFrame,
    trajectory_bootstrap: int,
    random_state: int,
    span: float,
    grid_size: int,
    min_points: int,
    logger=None,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(random_state)
    x_grid = np.linspace(14, 40, grid_size)

    group_cols = ["pregnancy_type", "ptb_subtype_group", "feature", "feature_display_name"]
    trajectory_groups = list(patient_week.groupby(group_cols, dropna=False))
    for group_idx, (keys, group_df) in enumerate(trajectory_groups, start=1):
        pregnancy_type, subtype, feature, feature_display_name = keys
        patient_ids = group_df["PID"].drop_duplicates().to_numpy()
        if logger is not None:
            logger.info(
                f"Fitting trajectory {group_idx}/{len(trajectory_groups)}: "
                f"{pregnancy_type}/{subtype}/{feature}, "
                f"patients={len(patient_ids)}, patient-weeks={len(group_df)}, "
                f"bootstrap={trajectory_bootstrap}"
            )
        if len(patient_ids) < min_points or len(group_df) < min_points:
            point_curve = np.full(len(x_grid), np.nan)
        else:
            point_curve = loess_on_grid(
                group_df["gestational_age_weeks"],
                group_df["value"],
                x_grid,
                span=span,
                min_points=min_points,
            )
        bootstrap_curves = []
        if len(patient_ids) >= min_points and trajectory_bootstrap > 0:
            grouped = {
                pid: (
                    rows_df["gestational_age_weeks"].to_numpy(dtype=float),
                    rows_df["value"].to_numpy(dtype=float),
                )
                for pid, rows_df in group_df.groupby("PID", sort=False)
            }
            for _ in range(trajectory_bootstrap):
                sampled_ids = rng.choice(patient_ids, size=len(patient_ids), replace=True)
                sampled_x = np.concatenate([grouped[pid][0] for pid in sampled_ids])
                sampled_y = np.concatenate([grouped[pid][1] for pid in sampled_ids])
                bootstrap_curves.append(
                    loess_on_grid(
                        sampled_x,
                        sampled_y,
                        x_grid,
                        span=span,
                        min_points=min_points,
                    )
                )
        if bootstrap_curves:
            boot = np.vstack(bootstrap_curves)
            lower = np.nanpercentile(boot, 2.5, axis=0)
            upper = np.nanpercentile(boot, 97.5, axis=0)
            valid_n = np.sum(np.isfinite(boot), axis=0)
        else:
            lower = np.full(len(x_grid), np.nan)
            upper = np.full(len(x_grid), np.nan)
            valid_n = np.zeros(len(x_grid), dtype=int)

        n_patients = group_df["PID"].nunique()
        n_patient_weeks = len(group_df)
        for x_value, y_value, low, high, boot_n in zip(x_grid, point_curve, lower, upper, valid_n):
            rows.append(
                {
                    "pregnancy_type": pregnancy_type,
                    "ptb_subtype_group": subtype,
                    "feature": feature,
                    "feature_display_name": feature_display_name,
                    "gestational_age_weeks": float(x_value),
                    "loess_value": float(y_value) if np.isfinite(y_value) else np.nan,
                    "ci_lower": float(low) if np.isfinite(low) else np.nan,
                    "ci_upper": float(high) if np.isfinite(high) else np.nan,
                    "bootstrap_valid_n": int(boot_n),
                    "trajectory_bootstrap_requested": int(trajectory_bootstrap),
                    "loess_span": float(span),
                    "loess_grid_size": int(grid_size),
                    "loess_min_points": int(min_points),
                    "n_patients": int(n_patients),
                    "n_patient_weeks": int(n_patient_weeks),
                }
            )
    return pd.DataFrame(rows)


def apply_subtype_trajectory_axes_style(ax, show_x_tick_labels=True):
    ax.set_facecolor("white")
    ax.set_xlim(14, 40)
    ax.set_xticks([14, 20, 28, 32, 37, 40])
    ax.grid(axis="y", color="#dfdfe1", linewidth=0.3)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE, length=3, width=0.3, colors="black")
    if not show_x_tick_labels:
        ax.tick_params(axis="x", labelbottom=False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.5)

    ax.title.set_fontfamily(FONT_NAME)
    ax.title.set_fontstyle(FONT_STYLE)
    ax.title.set_fontweight(FONT_WEIGHT)
    ax.title.set_fontsize(DEFAULT_FONT_SIZE)


def plot_trajectory_figures(curve_points: pd.DataFrame, output_dir: Path, pregnancy_type: str, logger):
    figure_dir = output_dir / "ptb_subtype_feature_trajectory_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    variables = sorted(curve_points["feature_display_name"].dropna().unique().tolist())
    if not variables:
        return
    ncols = 5
    nrows = ceil(len(variables) / ncols)
    set_font()
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": [FONT_NAME]}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 16), squeeze=False)
        fig.patch.set_facecolor("white")
        for idx, (ax, variable) in enumerate(zip(axes.ravel(), variables)):
            row_idx = idx // ncols
            feature_df = curve_points[curve_points["feature_display_name"] == variable]
            for subtype, label in SUBTYPE_PLOT_LABELS.items():
                group_df = feature_df[feature_df["ptb_subtype_group"] == subtype].sort_values("gestational_age_weeks")
                if group_df.empty:
                    continue
                x = group_df["gestational_age_weeks"].to_numpy(dtype=float)
                y = group_df["loess_value"].to_numpy(dtype=float)
                low = group_df["ci_lower"].to_numpy(dtype=float)
                high = group_df["ci_upper"].to_numpy(dtype=float)
                color = SUBTYPE_PLOT_COLORS[subtype]
                ax.plot(x, y, color=color, linewidth=0.8, label=label)
                valid_ci = np.isfinite(low) & np.isfinite(high)
                if valid_ci.any():
                    ax.fill_between(x[valid_ci], low[valid_ci], high[valid_ci], color=color, alpha=0.25, linewidth=0)
            ax.set_title(variable, pad=3)
            ax.set_xlabel("")
            ax.set_ylabel("")
            apply_subtype_trajectory_axes_style(ax, show_x_tick_labels=row_idx == nrows - 1)
        for ax in axes.ravel()[len(variables):]:
            ax.axis("off")
        legend_handles = [
            Line2D([], [], linestyle="none", alpha=0),
            *[
                (
                    Patch(facecolor=SUBTYPE_PLOT_COLORS[subtype], alpha=0.25, edgecolor="none"),
                    Line2D([0], [0], color=SUBTYPE_PLOT_COLORS[subtype], lw=0.8),
                )
                for subtype in SUBTYPE_PLOT_LABELS
            ],
        ]
        legend = fig.legend(
            handles=legend_handles,
            labels=["Group", *[SUBTYPE_PLOT_LABELS[subtype] for subtype in SUBTYPE_PLOT_LABELS]],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.017),
            ncol=4,
            frameon=False,
            fontsize=TICK_LABEL_FONT_SIZE,
            handlelength=1.6,
            handletextpad=0.5,
            columnspacing=1.2,
            borderaxespad=0.0,
            handler_map={tuple: HandlerTuple(ndivide=1)},
        )
        legend_texts = legend.get_texts()
        if legend_texts:
            legend_texts[0].set_fontsize(TICK_LABEL_FONT_SIZE + 2)
        fig.text(
            0.5,
            0.045,
            "Gestational age (weeks)",
            ha="center",
            va="center",
            fontsize=AXIS_LABEL_FONT_SIZE,
            fontfamily=FONT_NAME,
            fontstyle=FONT_STYLE,
            fontweight=FONT_WEIGHT,
        )
        fig.subplots_adjust(
            left=0.055,
            right=0.99,
            top=0.985,
            bottom=0.075,
            wspace=0.35,
            hspace=0.43,
        )
        figure_path = figure_dir / f"{pregnancy_type}_ptb_subtype_feature_trajectories.pdf"
        fig.savefig(figure_path, dpi=600, format="pdf", bbox_inches="tight")
        plt.close(fig)
    logger.info(f"Feature-trajectory figure saved to: {figure_path}")


def build_feature_visualizations(
    patient_table: pd.DataFrame,
    settings_by_cohort: dict[str, dict],
    cohorts: list[str],
    output_dir: Path,
    args,
    logger,
):
    requested_trajectory_features = parse_feature_list(args.trajectory_features)

    if args.skip_feature_trajectories:
        return

    for cohort in cohorts:
        settings = settings_by_cohort[cohort]
        cohort_patient_table = patient_table[patient_table["cohort"] == cohort].copy()
        dynamic_features = load_dynamic_feature_names(settings["data_path"])
        trajectory_features = select_trajectory_features(
            requested_trajectory_features,
            dynamic_features,
        )
        if not trajectory_features:
            logger.info(f"No supported trajectory features selected for {settings['pregnancy_type']}.")
            continue
        logger.info(
            f"{settings['pregnancy_type']} trajectory features: "
            + ", ".join(trajectory_features)
        )
        patient_week = prepare_observed_patient_week_trajectories(
            settings,
            cohort_patient_table,
            trajectory_features,
            logger,
        )
        curve_points = build_trajectory_curve_points(
            patient_week,
            trajectory_bootstrap=args.trajectory_bootstrap,
            random_state=args.random_state,
            span=args.trajectory_span,
            grid_size=args.trajectory_grid_size,
            min_points=args.trajectory_min_points,
            logger=logger,
        )
        save_dataframe(
            patient_week,
            output_dir / f"ptb_subtype_feature_trajectories_observed_patient_week_{settings['pregnancy_type']}.csv",
            logger,
        )
        save_dataframe(
            curve_points,
            output_dir / f"ptb_subtype_feature_trajectory_curve_points_{settings['pregnancy_type']}.csv",
            logger,
        )
        plot_trajectory_figures(curve_points, output_dir, settings["pregnancy_type"], logger)


def build_analysis_outputs(
    patient_table: pd.DataFrame,
    output_dir: Path,
    output_prefix: str,
    n_bootstrap: int,
    random_state: int,
    logger,
):
    counts_table = build_counts_table(patient_table)
    score_summary = build_score_summary_table(patient_table)
    classification_metrics = build_classification_metrics_table(
        patient_table,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    regression_metrics = build_regression_metrics_table(
        patient_table,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    score_difference = build_score_difference_table(
        patient_table,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )

    save_dataframe(patient_table, output_dir / f"{output_prefix}_patient_predictions.csv", logger)
    save_dataframe(counts_table, output_dir / f"{output_prefix}_counts_patient_level.csv", logger)
    save_dataframe(score_summary, output_dir / f"{output_prefix}_score_summary_patient_level.csv", logger)
    save_dataframe(classification_metrics, output_dir / f"{output_prefix}_classification_metrics_patient_level.csv", logger)
    save_dataframe(regression_metrics, output_dir / f"{output_prefix}_regression_metrics_patient_level.csv", logger)
    save_dataframe(score_difference, output_dir / f"{output_prefix}_score_difference_patient_level.csv", logger)


def build_retrospective_patient_tables(settings_by_cohort, cohorts, folds, output_dir, args, logger) -> pd.DataFrame:
    patient_tables = []
    for cohort in cohorts:
        settings = settings_by_cohort[cohort]
        classification_df = build_retrospective_oof_patient_predictions(
            settings=settings,
            spec=settings["classification"],
            folds=folds,
            output_dir=output_dir,
            reuse_predictions=args.reuse_predictions,
            logger=logger,
        )
        regression_df = None
        if settings.get("regression") is not None:
            regression_df = build_retrospective_oof_patient_predictions(
                settings=settings,
                spec=settings["regression"],
                folds=folds,
                output_dir=output_dir,
                reuse_predictions=args.reuse_predictions,
                logger=logger,
            )
        metadata = load_subtype_metadata(settings, logger)
        validate_prediction_metadata_coverage(
            classification_df,
            metadata,
            f"{settings['pregnancy_type']} retrospective pooled OOF",
            logger,
        )
        combined = build_combined_patient_table(
            cohort=cohort,
            settings=settings,
            classification_df=classification_df,
            regression_df=regression_df,
            metadata=metadata,
            model_source=RETROSPECTIVE_MODEL_SOURCE,
            analysis_data_path=settings["processed_root"],
            analysis_dataset_date=settings["data_date"],
            logger=logger,
        )
        patient_tables.append(combined)
    return pd.concat(patient_tables, ignore_index=True)


def build_prospective_puth_patient_tables(settings_by_cohort, cohorts, output_dir, args, logger) -> pd.DataFrame:
    patient_tables = []
    log_shenzhen_subtype_skip(logger)
    for cohort in cohorts:
        settings = settings_by_cohort[cohort]
        if not check_prospective_puth_inputs(settings, args.prospective_data_date, logger):
            continue
        classification_df = build_prospective_final_patient_predictions(
            settings=settings,
            spec=settings["classification"],
            prospective_data_date=args.prospective_data_date,
            output_dir=output_dir,
            reuse_predictions=args.reuse_predictions,
            logger=logger,
        )
        if classification_df is None:
            continue
        regression_df = None
        if settings.get("regression") is not None:
            regression_df = build_prospective_final_patient_predictions(
                settings=settings,
                spec=settings["regression"],
                prospective_data_date=args.prospective_data_date,
                output_dir=output_dir,
                reuse_predictions=args.reuse_predictions,
                logger=logger,
            )
        metadata = load_puth_prospective_subtype_metadata(settings, logger)
        validate_prediction_metadata_coverage(
            classification_df,
            metadata,
            f"{settings['pregnancy_type']} PUTH prospective final-model",
            logger,
        )
        combined = build_combined_patient_table(
            cohort=PROSPECTIVE_PUTH_COHORT,
            settings=settings,
            classification_df=classification_df,
            regression_df=regression_df,
            metadata=metadata,
            model_source=PROSPECTIVE_MODEL_SOURCE,
            analysis_data_path=prospective_data_path(
                settings["classification"]["config"]["dataset"],
                PROSPECTIVE_PUTH_COHORT,
                args.prospective_data_date,
            ),
            analysis_dataset_date=args.prospective_data_date,
            logger=logger,
        )
        patient_tables.append(combined)
    if not patient_tables:
        return pd.DataFrame()
    return pd.concat(patient_tables, ignore_index=True)


def run(args):
    output_dir = Path(args.output_dir)
    logger = setup_logger(output_dir)
    settings_by_cohort = build_model_specs()
    cohorts = parse_cohorts(args.cohorts)
    folds = parse_folds(args.folds)

    if args.solo_data_path:
        settings_by_cohort["solo"]["data_path"] = resolve_final_data_path(Path(args.solo_data_path))
    if args.twin_data_path:
        settings_by_cohort["twin"]["data_path"] = resolve_final_data_path(Path(args.twin_data_path))

    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Cohorts: {cohorts}")
    logger.info(f"Retrospective OOF folds: {folds}")
    logger.info(f"Bootstrap iterations: {args.n_bootstrap}")
    logger.info(
        "Retrospective method: pooled out-of-fold predictions only. "
        "Each patient is predicted by the fold-specific held-out model, avoiding final-model inference on the full retrospective cohort."
    )
    logger.info(
        "Prospective method: PUTH prospective subtype analysis uses final checkpoints without prospective calibration. "
        "Shenzhen prospective subtype analysis is skipped because no spontaneous/medically indicated subtype field is available."
    )

    for cohort in cohorts:
        if not args.skip_retrospective:
            check_retrospective_inputs(settings_by_cohort[cohort], folds, logger)
        if not args.skip_prospective:
            check_prospective_puth_inputs(settings_by_cohort[cohort], args.prospective_data_date, logger)

    if args.dry_run:
        logger.info("Dry run complete. Required inputs were found.")
        return

    retrospective_patient_table = pd.DataFrame()
    if not args.skip_retrospective:
        retrospective_patient_table = build_retrospective_patient_tables(
            settings_by_cohort,
            cohorts,
            folds,
            output_dir,
            args,
            logger,
        )
        build_analysis_outputs(
            retrospective_patient_table,
            output_dir,
            "ptb_subtype_pooled_oof",
            n_bootstrap=args.n_bootstrap,
            random_state=args.random_state,
            logger=logger,
        )

    if not args.skip_prospective:
        prospective_patient_table = build_prospective_puth_patient_tables(
            settings_by_cohort,
            cohorts,
            output_dir,
            args,
            logger,
        )
        if prospective_patient_table.empty:
            logger.info("No PUTH prospective subtype predictions were generated.")
        else:
            build_analysis_outputs(
                prospective_patient_table,
                output_dir,
                "ptb_subtype_prospective_puth_final_model",
                n_bootstrap=args.n_bootstrap,
                random_state=args.random_state,
                logger=logger,
            )

    if not retrospective_patient_table.empty:
        build_feature_visualizations(
            patient_table=retrospective_patient_table,
            settings_by_cohort=settings_by_cohort,
            cohorts=cohorts,
            output_dir=output_dir,
            args=args,
            logger=logger,
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run spontaneous and medically indicated PTB analysis using retrospective pooled "
            "out-of-fold GestaCare predictions plus PUTH prospective final-model predictions."
        )
    )
    parser.add_argument(
        "--cohorts",
        default="all",
        help="Cohorts to analyze: all, solo, twin, or comma-separated values.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for spontaneous and medically indicated PTB analysis outputs.",
    )
    parser.add_argument(
        "--folds",
        default="0-9",
        help="Comma-separated retrospective folds or ranges, e.g. 0,1,2 or 0-9.",
    )
    parser.add_argument(
        "--prospective-data-date",
        default=PROSPECTIVE_DATA_DATE,
        help="PUTH prospective dataset date for final-model subtype analysis.",
    )
    parser.add_argument(
        "--solo-data-path",
        default=None,
        help="Override singleton final processed data path used only for prospective final-model compatibility checks.",
    )
    parser.add_argument(
        "--twin-data-path",
        default=None,
        help="Override twin final processed data path used only for prospective final-model compatibility checks.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Patient-level bootstrap iterations for CIs.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling.",
    )
    parser.add_argument(
        "--reuse-predictions",
        dest="reuse_predictions",
        action="store_true",
        default=True,
        help="Reuse existing prediction CSVs when present.",
    )
    parser.add_argument(
        "--no-reuse-predictions",
        dest="reuse_predictions",
        action="store_false",
        help="Rerun inference even if prediction CSVs already exist.",
    )
    parser.add_argument(
        "--skip-prospective",
        action="store_true",
        help="Skip PUTH prospective final-model subtype analysis.",
    )
    parser.add_argument(
        "--skip-retrospective",
        action="store_true",
        help="Skip retrospective pooled OOF subtype analysis.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate required input paths without running inference.",
    )
    parser.add_argument(
        "--skip-feature-trajectories",
        action="store_true",
        help="Skip observed dynamic feature trajectory CSVs and figures.",
    )
    parser.add_argument(
        "--trajectory-features",
        default=DEFAULT_TRAJECTORY_FEATURES,
        help="Comma-separated observed dynamic features to draw, or 'all' for all 50 dynamic features.",
    )
    parser.add_argument(
        "--trajectory-bootstrap",
        type=int,
        default=1000,
        help="Patient-level bootstrap iterations for observed feature trajectory CI bands.",
    )
    parser.add_argument(
        "--trajectory-span",
        type=float,
        default=0.75,
        help="LOESS span for observed feature trajectories.",
    )
    parser.add_argument(
        "--trajectory-grid-size",
        type=int,
        default=80,
        help="Number of gestational-age grid points for observed feature trajectories.",
    )
    parser.add_argument(
        "--trajectory-min-points",
        type=int,
        default=5,
        help="Minimum patients and observations required to fit a trajectory curve.",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
