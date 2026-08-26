import pickle
from pathlib import Path

from utils.case_study_logger import get_case_study_logger


def _load_pickle(path):
    with open(path, 'rb') as file:
        return pickle.load(file)


def _fold_dir(dataset, dataset_date, fold, dataset_root):
    return Path(dataset_root) / dataset / 'processed' / dataset_date / f'fold_{fold}'


def inspect_patient_location(
    patient_id,
    dataset='Obstetrics_solo',
    dataset_date='250905_export_realtime_gestational_week',
    split='val',
    folds=range(10),
    dataset_root='datasets/datasets',
    logger=None,
):
    """Find a patient across folds and log basic sequence metadata."""
    logger = logger or get_case_study_logger()
    matches = []

    for fold in folds:
        fold_dir = _fold_dir(dataset, dataset_date, fold, dataset_root)
        paths = {
            'x': fold_dir / f'{split}_x.pkl',
            'time_stamp': fold_dir / f'{split}_time_stamp.pkl',
            'y': fold_dir / f'{split}_y.pkl',
            'pid': fold_dir / f'{split}_pid.pkl',
            'x_static': fold_dir / f'{split}_x_static.pkl',
        }
        missing_paths = [str(path) for path in paths.values() if not path.exists()]
        if missing_paths:
            logger.info(f"Skipping fold {fold}; missing files: {missing_paths}")
            continue

        x_data = _load_pickle(paths['x'])
        time_stamps = _load_pickle(paths['time_stamp'])
        y_data = _load_pickle(paths['y'])
        pids = _load_pickle(paths['pid'])
        x_static = _load_pickle(paths['x_static'])

        for idx, pid in enumerate(pids):
            if str(patient_id) != str(pid):
                continue

            record = {
                'fold': fold,
                'index': idx,
                'patient_id': pid,
                'x_count': len(x_data[idx]),
                'timestamp_count': len(time_stamps[idx]),
                'static_feature_count': len(x_static[idx]),
                'dynamic_feature_count': len(x_data[idx][0]) if len(x_data[idx]) > 0 else 0,
                'timestamps': time_stamps[idx],
                'y': y_data[idx],
                'outcome_timestamp': time_stamps[idx][-1] if len(time_stamps[idx]) > 0 else None,
            }
            matches.append(record)

            logger.info(f"fold: {fold}")
            logger.info(f"x count: {record['x_count']}")
            logger.info(f"timestamp count: {record['timestamp_count']}")
            logger.info(f"static feature count: {record['static_feature_count']}")
            logger.info(f"dynamic feature count: {record['dynamic_feature_count']}")
            logger.info(f"timestamps: {record['timestamps']}")
            logger.info(f"y: {record['y']}")
            logger.info(f"outcome timestamp: {record['outcome_timestamp']}")
            logger.info(f"PID: {record['patient_id']}")

    return matches


def find_longest_time_series_by_fold(
    dataset='Obstetrics_solo',
    dataset_date='250905_export_realtime_gestational_week',
    split='test',
    folds=range(10),
    dataset_root='datasets/datasets',
    logger=None,
):
    """Log the longest patient time series in each fold."""
    logger = logger or get_case_study_logger()
    longest_records = []

    for fold in folds:
        fold_dir = _fold_dir(dataset, dataset_date, fold, dataset_root)
        paths = {
            'x': fold_dir / f'{split}_x.pkl',
            'time_stamp': fold_dir / f'{split}_time_stamp.pkl',
            'y': fold_dir / f'{split}_y.pkl',
            'pid': fold_dir / f'{split}_pid.pkl',
            'time_interval': fold_dir / f'{split}_time_interval.pkl',
        }
        missing_paths = [str(path) for path in paths.values() if not path.exists()]
        if missing_paths:
            logger.info(f"Skipping fold {fold}; missing files: {missing_paths}")
            continue

        x_data = _load_pickle(paths['x'])
        time_stamps = _load_pickle(paths['time_stamp'])
        y_data = _load_pickle(paths['y'])
        pids = _load_pickle(paths['pid'])
        time_intervals = _load_pickle(paths['time_interval'])

        if not x_data:
            logger.info(f"fold: {fold} has no patient sequences.")
            continue

        max_idx = max(range(len(x_data)), key=lambda idx: len(x_data[idx]))
        record = {
            'fold': fold,
            'index': max_idx,
            'patient_id': pids[max_idx],
            'sequence_length': len(x_data[max_idx]),
            'timestamp_count': len(time_stamps[max_idx]),
            'outcome_timestamp': time_stamps[max_idx][-1] if len(time_stamps[max_idx]) > 0 else None,
            'y': y_data[max_idx],
            'time_interval': time_intervals[max_idx],
        }
        longest_records.append(record)
        logger.info(f"fold: {fold} longest time series length: {record['sequence_length']}")

    return longest_records


def find_typical_patients_by_fold(
    dataset='Obstetrics_solo',
    dataset_date='250905_export_realtime_gestational_week',
    split='test',
    min_sequence_length=10,
    outcome_value=1,
    folds=range(10),
    dataset_root='datasets/datasets',
    logger=None,
):
    """Find patients matching a minimum sequence length and final outcome."""
    logger = logger or get_case_study_logger()
    selected_records = []

    for fold in folds:
        fold_dir = _fold_dir(dataset, dataset_date, fold, dataset_root)
        paths = {
            'x': fold_dir / f'{split}_x.pkl',
            'time_stamp': fold_dir / f'{split}_time_stamp.pkl',
            'y': fold_dir / f'{split}_y.pkl',
            'pid': fold_dir / f'{split}_pid.pkl',
            'time_interval': fold_dir / f'{split}_time_interval.pkl',
        }
        missing_paths = [str(path) for path in paths.values() if not path.exists()]
        if missing_paths:
            logger.info(f"Skipping fold {fold}; missing files: {missing_paths}")
            continue

        x_data = _load_pickle(paths['x'])
        time_stamps = _load_pickle(paths['time_stamp'])
        y_data = _load_pickle(paths['y'])
        pids = _load_pickle(paths['pid'])
        time_intervals = _load_pickle(paths['time_interval'])

        for idx, sequence in enumerate(x_data):
            if len(sequence) <= min_sequence_length:
                continue
            final_outcome = y_data[idx][-1][0]
            if final_outcome != outcome_value:
                continue

            record = {
                'fold': fold,
                'index': idx,
                'patient_id': pids[idx],
                'x_count': len(sequence),
                'timestamp_count': len(time_stamps[idx]),
                'dynamic_feature_count': len(sequence[0]) if len(sequence) > 0 else 0,
                'timestamps': time_stamps[idx],
                'y': y_data[idx],
                'outcome_timestamp': time_stamps[idx][-1] if len(time_stamps[idx]) > 0 else None,
                'time_interval': time_intervals[idx],
            }
            selected_records.append(record)

            logger.info(f"fold: {fold}")
            logger.info(f"x count: {record['x_count']}")
            logger.info(f"dynamic feature count: {record['dynamic_feature_count']}")
            logger.info(f"timestamp count: {record['timestamp_count']}")
            logger.info(f"y: {record['y']}")
            logger.info(f"outcome timestamp: {record['outcome_timestamp']}")
            logger.info(f"PID: {record['patient_id']}")

    return selected_records
