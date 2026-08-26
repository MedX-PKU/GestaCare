"""
Select patient trajectories for per-time-step PTB risk visualization.

This module does not run the model or draw the risk curve directly. Its job is
to prepare the ``selected_pid`` input files consumed by the batch case-study
workflow. Each output pickle stores one complete patient trajectory so later
analysis can replay antenatal visits and visualize the predicted preterm-birth
risk at every time step.
"""

import pickle
from pathlib import Path

import pandas as pd

from utils.case_study_logger import get_case_study_logger


DEFAULT_DATASET = 'Obstetrics_solo'
DEFAULT_DATASET_DATE = '251018_singleton_adjusted_to_50_features'
DEFAULT_DATASET_ROOT = Path('datasets/datasets')
DEFAULT_SELECTED_PID_ROOT = Path('selected_pid')


def build_risk_visualization_patient_dir(
    dataset_date=DEFAULT_DATASET_DATE,
    cohort_name='solo',
    target_outcome=1,
    selected_pid_root=DEFAULT_SELECTED_PID_ROOT,
):
    """Build the output folder used by the batch case-study risk visualizer."""
    return Path(selected_pid_root) / dataset_date / f'{cohort_name}_{target_outcome}'


def _fold_dir(dataset, dataset_date, fold, dataset_root):
    return Path(dataset_root) / dataset / 'processed' / dataset_date / f'fold_{fold}'


def _split_pickle_paths(fold_dir, split):
    return {
        'x': fold_dir / f'{split}_x.pkl',
        'time_stamp': fold_dir / f'{split}_time_stamp.pkl',
        'y': fold_dir / f'{split}_y.pkl',
        'pid': fold_dir / f'{split}_pid.pkl',
        'time_interval': fold_dir / f'{split}_time_interval.pkl',
    }


def _load_pickle(path):
    with open(path, 'rb') as file:
        return pickle.load(file)


def _load_fold_split_data(fold_dir, split, logger):
    """
    Load the longitudinal tensors and metadata needed for one fold.

    The risk visualization needs aligned arrays for dynamic features,
    timestamps, labels, patient IDs, and time intervals. If any required pickle
    is missing, the whole fold is skipped to avoid writing incomplete patient
    payloads that cannot be replayed by the downstream case-study runner.
    """
    paths = _split_pickle_paths(fold_dir, split)
    missing_paths = [str(path) for path in paths.values() if not path.exists()]
    if missing_paths:
        logger.info(f"Skipping {fold_dir}; missing files: {missing_paths}")
        return None

    return {
        'x': _load_pickle(paths['x']),
        'timestamps': _load_pickle(paths['time_stamp']),
        'y': _load_pickle(paths['y']),
        'pids': _load_pickle(paths['pid']),
        'time_intervals': _load_pickle(paths['time_interval']),
    }


def _has_minimum_final_year(timestamp, min_final_year):
    if min_final_year is None:
        return True

    if timestamp is None:
        return False

    timestamp_year = getattr(timestamp, 'year', None)
    if timestamp_year is None:
        parsed_timestamp = pd.to_datetime(timestamp, errors='coerce')
        if pd.isna(parsed_timestamp):
            return False
        timestamp_year = parsed_timestamp.year

    return timestamp_year >= min_final_year


def _format_timestamp(timestamp):
    if timestamp is None:
        return None
    if hasattr(timestamp, 'strftime'):
        return timestamp.strftime('%Y-%m-%d')
    return str(timestamp)


def _build_patient_summary(fold, pid, sequence, y_sequence, timestamp_sequence):
    """Create one row for the summary table logged after patient selection."""
    sequence_length = len(sequence)
    final_y = y_sequence[-1] if sequence_length > 0 else [None]
    final_timestamp = timestamp_sequence[-1] if sequence_length > 0 else None

    return {
        'Fold': fold,
        'PID': pid,
        'Sequence_Length': sequence_length,
        'Final_Outcome': final_y[0],
        'Final_Timestamp': _format_timestamp(final_timestamp),
        'Final_LOS_(weeks)': f'{final_y[1]:.2f}' if len(final_y) > 1 else 'N/A',
    }


def _build_patient_payload(sequence, timestamps, y_sequence, pid, time_intervals):
    """
    Package the raw patient trajectory for downstream risk visualization.

    The batch case-study pipeline replays this payload visit by visit:
    ``x`` holds the dynamic feature values for each antenatal visit,
    ``timestamp`` anchors every visit on the patient timeline, ``y`` keeps the
    outcome and LOS labels, and ``time_interval`` keeps the visit spacing used
    by time-aware models. Keeping these fields together avoids any index drift
    when later visualizing each patient's risk trajectory over time.
    """
    return {
        'x': sequence,
        'timestamp': timestamps,
        'y': y_sequence,
        'pid': pid,
        'time_interval': time_intervals,
    }


def select_patients_for_risk_visualization(
    dataset=DEFAULT_DATASET,
    dataset_date=DEFAULT_DATASET_DATE,
    split='test',
    folds=range(10),
    dataset_root=DEFAULT_DATASET_ROOT,
    output_dir=None,
    cohort_name='solo',
    max_selected_patients=90,
    min_sequence_length=10,
    target_outcome=1,
    min_final_year=2022,
    logger=None,
):
    """
    Select patients for per-time-step preterm-birth risk visualization.

    This utility prepares the input patient list for batch case-study analysis.
    Each selected patient is saved as a small pickle file under
    ``selected_pid/{dataset_date}/{cohort_name}_{target_outcome}`` by default.
    The saved file preserves the full longitudinal trajectory for one patient,
    so the downstream visualization code can replay visits sequentially and
    plot the model-predicted PTB risk at every available time step.

    Selection criteria mirror the original case-study filtering script:
    - keep patients with more than ``min_sequence_length`` visits;
    - keep patients whose final outcome label equals ``target_outcome``;
    - keep patients whose final visit timestamp is in or after
      ``min_final_year`` when that constraint is provided;
    - stop after ``max_selected_patients`` have been saved.
    """
    logger = logger or get_case_study_logger()
    output_dir = Path(output_dir) if output_dir else build_risk_visualization_patient_dir(
        dataset_date=dataset_date,
        cohort_name=cohort_name,
        target_outcome=target_outcome,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_patients_info = []
    logger.info(f"Start filtering patients from dataset '{dataset_date}'...")
    logger.info(f"Output directory: '{output_dir}/'")
    logger.info("-" * 50)

    try:
        for fold in folds:
            # Stop as soon as the requested number of visualization cases has
            # been collected; this keeps the downstream batch analysis bounded.
            if len(selected_patients_info) >= max_selected_patients:
                logger.info(f"Selected {max_selected_patients} patients. Stop searching.")
                break

            fold_dir = _fold_dir(dataset, dataset_date, fold, dataset_root)
            if not fold_dir.exists():
                logger.info(f"Warning: path {fold_dir} does not exist. Skip fold {fold}.")
                continue

            fold_data = _load_fold_split_data(fold_dir, split, logger)
            if fold_data is None:
                continue

            for patient_idx, patient_pid in enumerate(fold_data['pids']):
                sequence = fold_data['x'][patient_idx]
                y_sequence = fold_data['y'][patient_idx]
                timestamp_sequence = fold_data['timestamps'][patient_idx]
                time_interval_sequence = fold_data['time_intervals'][patient_idx]

                sequence_length = len(sequence)
                final_y = y_sequence[-1] if sequence_length > 0 else [None]
                final_timestamp = timestamp_sequence[-1] if sequence_length > 0 else None

                # Keep only sufficiently long PTB trajectories from recent data.
                # Long sequences provide enough time steps for an interpretable
                # risk curve, while the final-year filter keeps cases aligned
                # with the recent cohort used for visual case analysis.
                if sequence_length <= min_sequence_length:
                    continue
                if final_y[0] != target_outcome:
                    continue
                if not _has_minimum_final_year(final_timestamp, min_final_year):
                    continue

                selected_patients_info.append(
                    _build_patient_summary(
                        fold=fold,
                        pid=patient_pid,
                        sequence=sequence,
                        y_sequence=y_sequence,
                        timestamp_sequence=timestamp_sequence,
                    )
                )

                patient_payload = _build_patient_payload(
                    sequence=sequence,
                    timestamps=timestamp_sequence,
                    y_sequence=y_sequence,
                    pid=patient_pid,
                    time_intervals=time_interval_sequence,
                )
                output_file = output_dir / f'{patient_pid}.pkl'

                # Save one patient per file because run_batch_case_study reads
                # this directory as a case list and then generates figures and
                # JSON outputs for each patient independently.
                with open(output_file, 'wb') as out_file:
                    pickle.dump(patient_payload, out_file)

                if len(selected_patients_info) >= max_selected_patients:
                    break
    except Exception as exc:
        logger.info(f"\nUnexpected error during processing: {exc}")

    logger.info("\n" + "=" * 50)
    logger.info("                 Filtering Result Summary")
    logger.info("=" * 50)

    if not selected_patients_info:
        logger.info("No eligible patients found.")
        return pd.DataFrame()

    df_selected = pd.DataFrame(selected_patients_info)
    logger.info(f"Successfully filtered and saved data for {len(df_selected)} patients.")
    logger.info("Details:")

    with pd.option_context('display.max_rows', 100, 'display.width', 120, 'display.max_colwidth', 30):
        logger.info(df_selected)

    logger.info("\nScript execution completed.")
    return df_selected


if __name__ == '__main__':
    select_patients_for_risk_visualization()
