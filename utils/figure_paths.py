from pathlib import Path
import re


def normalize_dataset_folder(dataset):
    dataset_text = str(dataset or "").strip().lower()

    if dataset_text in {"solo", "singleton", "single"}:
        return "solo"
    if dataset_text in {"twin", "twins"}:
        return "twin"

    return dataset_text or "unknown"


def build_figure_save_dir(log_path, figure_type):
    if log_path is None:
        return None

    save_dir = Path(log_path) / figure_type
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def sanitize_path_part(value):
    return re.sub(r'[^\w.\-]+', '_', str(value)).strip('_') or 'unknown'


def get_case_study_dataset_date(config, dataset_date=None):
    return dataset_date or (config.get('dataset_date') if config else None) or 'unknown_date'


def build_case_study_figure_dir(config, figure_name, dataset_date=None):
    log_path = config.get('log_path') if config else None
    if log_path:
        log_base_dir = Path(log_path)
    else:
        dataset = config.get('dataset', 'unknown_dataset') if config else 'unknown_dataset'
        log_base_dir = Path('datasets') / 'datasets' / dataset / 'log'

    return build_figure_save_dir(
        log_base_dir / get_case_study_dataset_date(config, dataset_date),
        figure_name,
    )
