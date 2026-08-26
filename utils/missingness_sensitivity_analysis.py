"""
Missingness-threshold sensitivity analysis for the rebuttal experiments.

This script only prepares missingness-threshold sensitivity datasets and
feature-selection manifests. It treats the current processed training datasets
as read-only inputs and writes derived processed datasets with features kept at
the selected missingness thresholds. Model training is handled only by
train.py, so there is a single source of training hyperparameters.

The primary retrospective performance tables were produced with the original
preprocessing rule that drops features with >90% missingness. Therefore this
sensitivity analysis only prepares stricter thresholds: 60%, 70%, and 80%.

Feature selection is based on training data only. For each CV fold, dynamic
missingness is computed from the fold's train_missing_mask.pkl and static
missingness is computed from the fold's training PIDs in the static checkpoint.
The script verifies that the selected feature set is identical across folds for
each threshold before writing a fixed-dimension sensitivity dataset.

Run from the repository root, for example:
    python -m utils.missingness_sensitivity_analysis
    python -m utils.missingness_sensitivity_analysis --cohorts solo --thresholds 0.7,0.8 --overwrite
    python train.py --config-set missingness_sensitivity_solo --thresholds 0.7,0.8
"""

from __future__ import annotations

import argparse
import logging
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.get_logger import get_logger


DEFAULT_THRESHOLDS = [0.6, 0.7, 0.8]
ALLOWED_THRESHOLDS = set(DEFAULT_THRESHOLDS)
DEFAULT_FOLDS = list(range(10))
DEFAULT_OUTPUT_DIR = Path("datasets") / "datasets" / "missingness_sensitivity" / "260513"
MISSINGNESS_SELECTION_SCOPE = "fold_train_only"
FORCE_KEEP_DYNAMIC_FEATURES = ["ALB", "CL"]
FORCE_KEEP_DYNAMIC_FEATURE_LABELS = {
    "ALB": "albumin",
    "CL": "cervical length",
}

COHORT_SETTINGS = {
    "solo": {
        "dataset": "Obstetrics_solo",
        "source_date": "260513_solo",
    },
    "twin": {
        "dataset": "Obstetrics_twin",
        "source_date": "260513_twin",
    },
}

SPLITS = ["train", "val", "test"]
DYNAMIC_PICKLE_SUFFIXES = ["x", "missing_mask", "time_interval"]
STATIC_PICKLE_SUFFIXES = ["x_static"]
DYNAMIC_NORM_KEYS = ["mean", "std", "median", "dynamic_mean", "dynamic_std", "dynamic_median"]
STATIC_NORM_KEYS = ["static_mean", "static_std", "static_median"]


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


def parse_thresholds(threshold_text: str) -> list[float]:
    thresholds = []
    for part in threshold_text.split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value <= 0 or value >= 1:
            raise ValueError(f"Missingness thresholds must be between 0 and 1, got {value}")
        if round(value, 2) not in ALLOWED_THRESHOLDS:
            raise ValueError(
                f"This sensitivity analysis only supports thresholds {sorted(ALLOWED_THRESHOLDS)}. "
                "The 0.9 threshold is the original baseline, not a sensitivity dataset."
            )
        thresholds.append(value)
    return sorted(set(thresholds))


def threshold_label(threshold: float) -> str:
    return f"{int(round(threshold * 100)):02d}"


def build_sensitivity_date(source_date: str, threshold: float) -> str:
    return f"{source_date}_missing_le{threshold_label(threshold)}"


def processed_dir(dataset: str, data_date: str) -> Path:
    return Path("datasets") / "datasets" / dataset / "processed" / data_date


def checkpoint_dir(dataset: str, data_date: str) -> Path:
    return Path("datasets") / "datasets" / dataset / "checkpoint" / data_date


def load_source_features(dataset: str, source_date: str) -> tuple[list[str], list[str]]:
    info_path = processed_dir(dataset, source_date) / "fold_0" / "feature_norm_info.pkl"
    if not info_path.exists():
        raise FileNotFoundError(f"Feature normalization file not found: {info_path}")

    feature_norm_info = pd.read_pickle(info_path)
    return (
        list(feature_norm_info["dynamic_features"]),
        list(feature_norm_info["static_features"]),
    )


def read_checkpoint_features(
    path: Path,
    features: list[str],
    extra_columns: list[str] | None = None,
) -> pd.DataFrame:
    extra_columns = extra_columns or []
    requested_columns = set(features) | set(extra_columns)
    df = pd.read_csv(path, usecols=lambda column: column in requested_columns)
    missing_features = [feature for feature in features if feature not in df.columns]
    if missing_features:
        raise ValueError(f"Checkpoint file {path} is missing features: {missing_features}")
    missing_extra_columns = [column for column in extra_columns if column not in df.columns]
    if missing_extra_columns:
        raise ValueError(f"Checkpoint file {path} is missing columns: {missing_extra_columns}")
    return df[extra_columns + features]


def compute_missing_rates(
    cohort: str,
    dataset: str,
    source_date: str,
    dynamic_features: list[str],
    static_features: list[str],
    folds: list[int],
) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
    source_checkpoint_dir = checkpoint_dir(dataset, source_date)
    static_path = source_checkpoint_dir / f"{cohort}_static_data_checkpoint.csv"

    if not static_path.exists():
        raise FileNotFoundError(f"Static checkpoint file not found: {static_path}")

    static_df = read_checkpoint_features(static_path, static_features, extra_columns=["PID"])
    fold_missing_rates = []
    for fold in folds:
        dynamic_missing_rates = compute_dynamic_missing_rates_from_missing_mask(
            dataset,
            source_date,
            dynamic_features,
            fold=fold,
            splits=["train"],
        )
        static_missing_rates = compute_static_missing_rates_from_training_split(
            dataset,
            source_date,
            static_features,
            static_df,
            fold,
        )
        fold_missing_rates.append(
            {
                "fold": fold,
                "dynamic_missing_rates": dynamic_missing_rates,
                "static_missing_rates": static_missing_rates,
            }
        )

    return (
        average_fold_missing_rates(fold_missing_rates, "dynamic_missing_rates"),
        average_fold_missing_rates(fold_missing_rates, "static_missing_rates"),
        fold_missing_rates,
    )


def average_fold_missing_rates(fold_missing_rates: list[dict[str, Any]], rate_key: str) -> pd.Series:
    rate_table = pd.concat(
        [fold_rates[rate_key] for fold_rates in fold_missing_rates],
        axis=1,
    )
    return rate_table.mean(axis=1)


def compute_static_missing_rates_from_training_split(
    dataset: str,
    source_date: str,
    static_features: list[str],
    static_df: pd.DataFrame,
    fold: int,
) -> pd.Series:
    fold_dir = processed_dir(dataset, source_date) / f"fold_{fold}"
    train_pid_path = fold_dir / "train_pid.pkl"
    if not train_pid_path.exists():
        raise FileNotFoundError(f"Training PID file not found: {train_pid_path}")

    train_pids = set(pd.read_pickle(train_pid_path))
    train_static_df = static_df[static_df["PID"].isin(train_pids)]
    if train_static_df.empty:
        raise ValueError(f"No static checkpoint rows matched training PIDs for {fold_dir}")
    return train_static_df[static_features].isna().mean()


def compute_dynamic_missing_rates_from_missing_mask(
    dataset: str,
    source_date: str,
    dynamic_features: list[str],
    fold: int = 0,
    splits: list[str] | None = None,
) -> pd.Series:
    """Compute model-aligned dynamic missingness from processed missing masks."""
    fold_dir = processed_dir(dataset, source_date) / f"fold_{fold}"
    if not fold_dir.exists():
        raise FileNotFoundError(f"Source fold directory not found: {fold_dir}")

    splits = splits or ["train"]
    missing_counts = np.zeros(len(dynamic_features), dtype=float)
    visit_count = 0
    for split in splits:
        missing_mask_path = fold_dir / f"{split}_missing_mask.pkl"
        if not missing_mask_path.exists():
            raise FileNotFoundError(f"Missing-mask file not found: {missing_mask_path}")

        patient_masks = pd.read_pickle(missing_mask_path)
        for patient_mask in patient_masks:
            mask_array = np.asarray(patient_mask, dtype=float)
            if mask_array.size == 0:
                continue
            if mask_array.ndim != 2 or mask_array.shape[1] != len(dynamic_features):
                raise ValueError(
                    f"Unexpected missing-mask shape {mask_array.shape} in {missing_mask_path}; "
                    f"expected second dimension {len(dynamic_features)}."
                )
            missing_counts += mask_array.sum(axis=0)
            visit_count += mask_array.shape[0]

    if visit_count == 0:
        raise ValueError(f"No visits found when reading missing masks from {fold_dir}")
    return pd.Series(missing_counts / visit_count, index=dynamic_features)


def assert_train_only_feature_selection_is_stable(
    fold_missing_rates: list[dict[str, Any]],
    threshold: float,
    selected_features: dict[str, Any],
) -> None:
    unstable_folds = []
    expected_dynamic = selected_features["kept_dynamic"]
    expected_static = selected_features["kept_static"]

    for fold_rates in fold_missing_rates:
        fold_selected_features = select_features(
            fold_rates["dynamic_missing_rates"],
            fold_rates["static_missing_rates"],
            threshold,
        )
        if (
            fold_selected_features["kept_dynamic"] != expected_dynamic
            or fold_selected_features["kept_static"] != expected_static
        ):
            unstable_folds.append(
                {
                    "fold": fold_rates["fold"],
                    "dynamic_dim": len(fold_selected_features["kept_dynamic"]),
                    "static_dim": len(fold_selected_features["kept_static"]),
                }
            )

    if unstable_folds:
        raise ValueError(
            "Train-only missingness selection is not stable across folds at "
            f"threshold {threshold}. Fold-specific selected feature sets would "
            f"require fold-specific configs. Unstable folds: {unstable_folds}"
        )


def select_features(
    dynamic_missing_rates: pd.Series,
    static_missing_rates: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    missing_force_keep_features = [
        feature for feature in FORCE_KEEP_DYNAMIC_FEATURES
        if feature not in dynamic_missing_rates.index
    ]
    if missing_force_keep_features:
        raise ValueError(
            "Force-keep dynamic features are missing from the source feature list: "
            f"{missing_force_keep_features}"
        )

    force_keep_dynamic = set(FORCE_KEEP_DYNAMIC_FEATURES)
    kept_dynamic = [
        feature for feature, missing_rate in dynamic_missing_rates.items()
        if missing_rate <= threshold or feature in force_keep_dynamic
    ]
    dropped_dynamic = [
        feature for feature, missing_rate in dynamic_missing_rates.items()
        if missing_rate > threshold and feature not in force_keep_dynamic
    ]
    kept_static = static_missing_rates[static_missing_rates <= threshold].index.tolist()
    dropped_static = static_missing_rates[static_missing_rates > threshold].index.tolist()
    force_kept_dynamic = [
        feature for feature in kept_dynamic
        if feature in force_keep_dynamic and dynamic_missing_rates[feature] > threshold
    ]

    if not kept_dynamic:
        raise ValueError(f"No dynamic features remain at missingness threshold {threshold}")
    if not kept_static:
        raise ValueError(f"No static features remain at missingness threshold {threshold}")

    return {
        "kept_dynamic": kept_dynamic,
        "dropped_dynamic": dropped_dynamic,
        "kept_static": kept_static,
        "dropped_static": dropped_static,
        "force_kept_dynamic": force_kept_dynamic,
    }


def subset_sequence_features(records: list, indices: list[int]) -> list:
    feature_indices = np.asarray(indices, dtype=int)
    subset_records = []
    for patient_records in records:
        patient_array = np.asarray(patient_records)
        if patient_array.size == 0:
            subset_records.append([])
        else:
            subset_records.append(patient_array[..., feature_indices].tolist())
    return subset_records


def subset_static_features(records: list, indices: list[int]) -> list:
    feature_indices = np.asarray(indices, dtype=int)
    subset_records = []
    for row in records:
        row_array = np.asarray(row)
        subset_records.append(row_array[feature_indices].tolist())
    return subset_records


def subset_mapping(mapping: dict, features: list[str]) -> dict:
    return {feature: mapping[feature] for feature in features if feature in mapping}


def subset_feature_norm_info(
    feature_norm_info: dict,
    kept_dynamic: list[str],
    kept_static: list[str],
) -> dict:
    updated_info = deepcopy(feature_norm_info)
    for key in DYNAMIC_NORM_KEYS:
        if key in updated_info:
            updated_info[key] = subset_mapping(updated_info[key], kept_dynamic)
    for key in STATIC_NORM_KEYS:
        if key in updated_info:
            updated_info[key] = subset_mapping(updated_info[key], kept_static)
    updated_info["dynamic_features"] = kept_dynamic
    updated_info["static_features"] = kept_static
    return updated_info


def copy_subset_checkpoint_file(
    source_path: Path,
    target_path: Path,
    source_features: list[str],
    kept_features: list[str],
) -> None:
    df = pd.read_csv(source_path)
    non_feature_columns = [column for column in df.columns if column not in source_features]
    selected_columns = non_feature_columns + [feature for feature in kept_features if feature in df.columns]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df[selected_columns].to_csv(target_path, index=False, encoding="utf-8-sig")


def write_feature_selection_table(
    output_dir: Path,
    cohort: str,
    source_date: str,
    sensitivity_date: str,
    threshold: float,
    folds: list[int],
    dynamic_missing_rates: pd.Series,
    static_missing_rates: pd.Series,
    kept_dynamic: list[str],
    kept_static: list[str],
    force_kept_dynamic: list[str],
) -> pd.DataFrame:
    rows = []
    kept_dynamic_set = set(kept_dynamic)
    kept_static_set = set(kept_static)
    force_kept_dynamic_set = set(force_kept_dynamic)

    for feature, missing_rate in dynamic_missing_rates.items():
        rows.append(
            {
                "cohort": cohort,
                "source_date": source_date,
                "sensitivity_date": sensitivity_date,
                "missingness_threshold": threshold,
                "missingness_selection_scope": MISSINGNESS_SELECTION_SCOPE,
                "folds_used_for_missingness": ",".join(str(fold) for fold in folds),
                "feature_type": "dynamic",
                "feature": feature,
                "missing_rate": missing_rate,
                "kept": feature in kept_dynamic_set,
                "force_kept": feature in force_kept_dynamic_set,
            }
        )

    for feature, missing_rate in static_missing_rates.items():
        rows.append(
            {
                "cohort": cohort,
                "source_date": source_date,
                "sensitivity_date": sensitivity_date,
                "missingness_threshold": threshold,
                "missingness_selection_scope": MISSINGNESS_SELECTION_SCOPE,
                "folds_used_for_missingness": ",".join(str(fold) for fold in folds),
                "feature_type": "static",
                "feature": feature,
                "missing_rate": missing_rate,
                "kept": feature in kept_static_set,
                "force_kept": False,
            }
        )

    table = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        output_dir / f"feature_selection_{cohort}_{sensitivity_date}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def series_to_float_dict(series: pd.Series) -> dict[str, float]:
    return {str(feature): float(value) for feature, value in series.items()}


def build_feature_name_info(
    cohort: str,
    dataset: str,
    source_date: str,
    sensitivity_date: str,
    threshold: float,
    dynamic_missing_rates: pd.Series,
    static_missing_rates: pd.Series,
    fold_missing_rates: list[dict[str, Any]],
    selected_features: dict[str, Any],
) -> dict[str, Any]:
    return {
        "cohort": cohort,
        "dataset": dataset,
        "source_date": source_date,
        "sensitivity_date": sensitivity_date,
        "missingness_threshold": threshold,
        "selection_rule": (
            "Features with missingness > threshold are dropped, except force-keep "
            "dynamic features that are retained regardless of missingness."
        ),
        "force_keep_dynamic_features": list(FORCE_KEEP_DYNAMIC_FEATURES),
        "force_keep_dynamic_feature_labels": dict(FORCE_KEEP_DYNAMIC_FEATURE_LABELS),
        "force_kept_dynamic_features": selected_features["force_kept_dynamic"],
        "missingness_selection_scope": MISSINGNESS_SELECTION_SCOPE,
        "folds_used_for_missingness": [fold_rates["fold"] for fold_rates in fold_missing_rates],
        "fold_selection_stability": "Selected feature sets were identical across train-only folds.",
        "dynamic_features": selected_features["kept_dynamic"],
        "static_features": selected_features["kept_static"],
        "dropped_dynamic_features": selected_features["dropped_dynamic"],
        "dropped_static_features": selected_features["dropped_static"],
        "dynamic_missing_rates": series_to_float_dict(dynamic_missing_rates),
        "static_missing_rates": series_to_float_dict(static_missing_rates),
        "fold_dynamic_missing_rates": {
            int(fold_rates["fold"]): series_to_float_dict(fold_rates["dynamic_missing_rates"])
            for fold_rates in fold_missing_rates
        },
        "fold_static_missing_rates": {
            int(fold_rates["fold"]): series_to_float_dict(fold_rates["static_missing_rates"])
            for fold_rates in fold_missing_rates
        },
    }


def write_feature_name_info(target_processed_dir: Path, feature_name_info: dict[str, Any]) -> None:
    target_processed_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(feature_name_info, target_processed_dir / "feature_name.pkl")


def prepare_checkpoint_outputs(
    cohort: str,
    dataset: str,
    source_date: str,
    sensitivity_date: str,
    source_dynamic_features: list[str],
    source_static_features: list[str],
    kept_dynamic: list[str],
    kept_static: list[str],
) -> None:
    source_checkpoint_dir = checkpoint_dir(dataset, source_date)
    target_checkpoint_dir = checkpoint_dir(dataset, sensitivity_date)
    target_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    copy_subset_checkpoint_file(
        source_checkpoint_dir / f"{cohort}_dynamic_data_checkpoint.csv",
        target_checkpoint_dir / f"{cohort}_dynamic_data_checkpoint.csv",
        source_dynamic_features,
        kept_dynamic,
    )
    copy_subset_checkpoint_file(
        source_checkpoint_dir / f"{cohort}_static_data_checkpoint.csv",
        target_checkpoint_dir / f"{cohort}_static_data_checkpoint.csv",
        source_static_features,
        kept_static,
    )

    label_path = source_checkpoint_dir / f"{cohort}_static_label_checkpoint.csv"
    if label_path.exists():
        shutil.copy2(label_path, target_checkpoint_dir / label_path.name)


def prepare_fold_outputs(
    source_fold_dir: Path,
    target_fold_dir: Path,
    kept_dynamic: list[str],
    kept_static: list[str],
) -> None:
    feature_norm_info = pd.read_pickle(source_fold_dir / "feature_norm_info.pkl")
    source_dynamic_features = list(feature_norm_info["dynamic_features"])
    source_static_features = list(feature_norm_info["static_features"])

    dynamic_indices = [source_dynamic_features.index(feature) for feature in kept_dynamic]
    static_indices = [source_static_features.index(feature) for feature in kept_static]
    target_fold_dir.mkdir(parents=True, exist_ok=True)

    handled_files = {"feature_norm_info.pkl"}
    for split in SPLITS:
        for suffix in DYNAMIC_PICKLE_SUFFIXES:
            handled_files.add(f"{split}_{suffix}.pkl")
        for suffix in STATIC_PICKLE_SUFFIXES:
            handled_files.add(f"{split}_{suffix}.pkl")

    for split in SPLITS:
        for suffix in DYNAMIC_PICKLE_SUFFIXES:
            filename = f"{split}_{suffix}.pkl"
            records = pd.read_pickle(source_fold_dir / filename)
            pd.to_pickle(
                subset_sequence_features(records, dynamic_indices),
                target_fold_dir / filename,
            )

        for suffix in STATIC_PICKLE_SUFFIXES:
            filename = f"{split}_{suffix}.pkl"
            records = pd.read_pickle(source_fold_dir / filename)
            pd.to_pickle(
                subset_static_features(records, static_indices),
                target_fold_dir / filename,
            )

    updated_info = subset_feature_norm_info(feature_norm_info, kept_dynamic, kept_static)
    pd.to_pickle(updated_info, target_fold_dir / "feature_norm_info.pkl")

    for source_file in source_fold_dir.iterdir():
        if source_file.is_file() and source_file.name not in handled_files:
            shutil.copy2(source_file, target_fold_dir / source_file.name)


def safe_remove_existing_target(path: Path, source_date: str) -> None:
    if not path.exists():
        return
    if source_date not in path.name or "missing_le" not in path.name:
        raise ValueError(f"Refusing to remove non-sensitivity path: {path}")
    shutil.rmtree(path)


def validate_existing_sensitivity_dataset(
    dataset: str,
    sensitivity_date: str,
    folds: list[int],
    kept_dynamic: list[str],
    kept_static: list[str],
) -> None:
    target_processed_dir = processed_dir(dataset, sensitivity_date)
    if not target_processed_dir.exists():
        raise FileNotFoundError(
            f"Sensitivity dataset not found: {target_processed_dir}. "
            "Remove --skip-prepare or create it before training with train.py."
        )

    for fold in folds:
        info_path = target_processed_dir / f"fold_{fold}" / "feature_norm_info.pkl"
        if not info_path.exists():
            raise FileNotFoundError(f"Existing sensitivity fold is missing feature info: {info_path}")
        feature_norm_info = pd.read_pickle(info_path)
        existing_dynamic = list(feature_norm_info["dynamic_features"])
        existing_static = list(feature_norm_info["static_features"])
        if existing_dynamic != kept_dynamic or existing_static != kept_static:
            raise ValueError(
                f"Existing sensitivity dataset {sensitivity_date} fold {fold} does not match "
                "the current missingness feature-selection rule. Rebuild it with --overwrite."
            )


def prepare_sensitivity_dataset(
    cohort: str,
    dataset: str,
    source_date: str,
    sensitivity_date: str,
    folds: list[int],
    source_dynamic_features: list[str],
    source_static_features: list[str],
    kept_dynamic: list[str],
    kept_static: list[str],
    feature_name_info: dict[str, Any],
    overwrite: bool,
    logger,
) -> str:
    source_processed_dir = processed_dir(dataset, source_date)
    target_processed_dir = processed_dir(dataset, sensitivity_date)
    target_checkpoint_dir = checkpoint_dir(dataset, sensitivity_date)

    if not source_processed_dir.exists():
        raise FileNotFoundError(f"Source processed dataset not found: {source_processed_dir}")

    if target_processed_dir.exists() or target_checkpoint_dir.exists():
        if not overwrite:
            validate_existing_sensitivity_dataset(
                dataset,
                sensitivity_date,
                folds,
                kept_dynamic,
                kept_static,
            )
            logger.info(
                f"Skipping existing sensitivity dataset {sensitivity_date}. "
                "Existing feature selection matches the current rule; use --overwrite to rebuild it."
            )
            return "skipped_existing"
        safe_remove_existing_target(target_processed_dir, source_date)
        safe_remove_existing_target(target_checkpoint_dir, source_date)

    logger.info(
        f"Preparing {cohort} sensitivity dataset {sensitivity_date}: "
        f"{len(kept_dynamic)} dynamic features, {len(kept_static)} static features."
    )
    logger.info(f"Kept dynamic features for {sensitivity_date}: {kept_dynamic}")
    logger.info(f"Kept static features for {sensitivity_date}: {kept_static}")
    logger.info(f"Dropped dynamic features for {sensitivity_date}: {feature_name_info['dropped_dynamic_features']}")
    logger.info(f"Dropped static features for {sensitivity_date}: {feature_name_info['dropped_static_features']}")

    write_feature_name_info(target_processed_dir, feature_name_info)
    prepare_checkpoint_outputs(
        cohort,
        dataset,
        source_date,
        sensitivity_date,
        source_dynamic_features,
        source_static_features,
        kept_dynamic,
        kept_static,
    )

    for fold in folds:
        source_fold_dir = source_processed_dir / f"fold_{fold}"
        target_fold_dir = target_processed_dir / f"fold_{fold}"
        if not source_fold_dir.exists():
            raise FileNotFoundError(f"Source fold directory not found: {source_fold_dir}")
        prepare_fold_outputs(source_fold_dir, target_fold_dir, kept_dynamic, kept_static)
        pd.to_pickle(feature_name_info, target_fold_dir / "feature_name.pkl")

    return "created"


def build_manifest_row(
    cohort: str,
    dataset: str,
    source_date: str,
    sensitivity_date: str,
    threshold: float,
    folds: list[int],
    selected_features: dict[str, Any],
    dataset_status: str,
) -> dict:
    return {
        "cohort": cohort,
        "dataset": dataset,
        "source_date": source_date,
        "sensitivity_date": sensitivity_date,
        "missingness_threshold": threshold,
        "missingness_selection_scope": MISSINGNESS_SELECTION_SCOPE,
        "folds": ",".join(str(fold) for fold in folds),
        "dynamic_features_kept": len(selected_features["kept_dynamic"]),
        "dynamic_features_dropped": len(selected_features["dropped_dynamic"]),
        "static_features_kept": len(selected_features["kept_static"]),
        "static_features_dropped": len(selected_features["dropped_static"]),
        "force_keep_dynamic_features": ";".join(FORCE_KEEP_DYNAMIC_FEATURES),
        "force_kept_dynamic_features": ";".join(selected_features["force_kept_dynamic"]),
        "kept_dynamic_features": ";".join(selected_features["kept_dynamic"]),
        "kept_static_features": ";".join(selected_features["kept_static"]),
        "dropped_dynamic_features": ";".join(selected_features["dropped_dynamic"]),
        "dropped_static_features": ";".join(selected_features["dropped_static"]),
        "source_processed_dir": str(processed_dir(dataset, source_date)),
        "target_processed_dir": str(processed_dir(dataset, sensitivity_date)),
        "source_checkpoint_dir": str(checkpoint_dir(dataset, source_date)),
        "target_checkpoint_dir": str(checkpoint_dir(dataset, sensitivity_date)),
        "dataset_status": dataset_status,
    }


def setup_logger(output_dir: Path, dry_run: bool = False):
    if dry_run:
        logger = logging.getLogger("missingness_sensitivity_analysis")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    return get_logger("missingness_sensitivity_analysis", log_dir / "missingness_sensitivity_analysis.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create missingness-threshold sensitivity datasets. "
            "Train models separately with train.py."
        )
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=sorted(COHORT_SETTINGS),
        default=sorted(COHORT_SETTINGS),
        help="Cohorts to process.",
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(str(threshold) for threshold in DEFAULT_THRESHOLDS),
        help=(
            "Comma-separated missingness thresholds. Features with missingness > threshold are dropped. "
            "The original 0.9 threshold is the baseline, so defaults are 0.6,0.7,0.8."
        ),
    )
    parser.add_argument(
        "--folds",
        default="0-9",
        help="Comma-separated fold list or ranges, for example 0-9 or 0,1,2.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for manifests and feature-selection tables.",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Do not create derived processed datasets; useful when they already exist.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing derived sensitivity datasets.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the planned sensitivity datasets without writing derived files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = parse_thresholds(args.thresholds)
    folds = parse_folds(args.folds)
    logger = setup_logger(args.output_dir, dry_run=args.dry_run)

    manifest_rows = []

    logger.info(f"Selected cohorts: {args.cohorts}")
    logger.info(f"Selected missingness thresholds: {thresholds}")
    logger.info(f"Selected folds: {folds}")
    logger.info(f"Missingness selection scope: {MISSINGNESS_SELECTION_SCOPE}")
    logger.info(
        "Force-keep dynamic features: "
        + ", ".join(
            f"{feature} ({FORCE_KEEP_DYNAMIC_FEATURE_LABELS.get(feature, feature)})"
            for feature in FORCE_KEEP_DYNAMIC_FEATURES
        )
    )

    for cohort in args.cohorts:
        settings = COHORT_SETTINGS[cohort]
        dataset = settings["dataset"]
        source_date = settings["source_date"]
        source_dynamic_features, source_static_features = load_source_features(dataset, source_date)
        dynamic_missing_rates, static_missing_rates, fold_missing_rates = compute_missing_rates(
            cohort,
            dataset,
            source_date,
            source_dynamic_features,
            source_static_features,
            folds,
        )

        for threshold in thresholds:
            sensitivity_date = build_sensitivity_date(source_date, threshold)
            selected_features = select_features(dynamic_missing_rates, static_missing_rates, threshold)
            assert_train_only_feature_selection_is_stable(
                fold_missing_rates,
                threshold,
                selected_features,
            )
            feature_name_info = build_feature_name_info(
                cohort,
                dataset,
                source_date,
                sensitivity_date,
                threshold,
                dynamic_missing_rates,
                static_missing_rates,
                fold_missing_rates,
                selected_features,
            )
            dataset_status = "dry_run"

            logger.info(
                f"Planned {cohort} threshold {threshold:.2f}: "
                f"keep {len(selected_features['kept_dynamic'])}/{len(source_dynamic_features)} dynamic, "
                f"{len(selected_features['kept_static'])}/{len(source_static_features)} static features; "
                f"force-kept dynamic={selected_features['force_kept_dynamic']}; "
                f"date={sensitivity_date}."
            )

            if not args.dry_run:
                write_feature_selection_table(
                    args.output_dir,
                    cohort,
                    source_date,
                    sensitivity_date,
                    threshold,
                    folds,
                    dynamic_missing_rates,
                    static_missing_rates,
                    selected_features["kept_dynamic"],
                    selected_features["kept_static"],
                    selected_features["force_kept_dynamic"],
                )

                if not args.skip_prepare:
                    dataset_status = prepare_sensitivity_dataset(
                        cohort,
                        dataset,
                        source_date,
                        sensitivity_date,
                        folds,
                        source_dynamic_features,
                        source_static_features,
                        selected_features["kept_dynamic"],
                        selected_features["kept_static"],
                        feature_name_info,
                        args.overwrite,
                        logger,
                    )
                else:
                    dataset_status = "skipped_prepare"
                    validate_existing_sensitivity_dataset(
                        dataset,
                        sensitivity_date,
                        folds,
                        selected_features["kept_dynamic"],
                        selected_features["kept_static"],
                    )

            manifest_rows.append(
                build_manifest_row(
                    cohort,
                    dataset,
                    source_date,
                    sensitivity_date,
                    threshold,
                    folds,
                    selected_features,
                    dataset_status,
                )
            )

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False, encoding="utf-8-sig")
        logger.info(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
