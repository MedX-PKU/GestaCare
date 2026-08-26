import logging

from utils.figure_paths import (
    build_case_study_figure_dir,
    get_case_study_dataset_date,
    sanitize_path_part,
)
from utils.get_logger import get_logger


CASE_STUDY_LOGGER_CACHE = {}

logger = logging.getLogger('case_study_fallback')
if not logger.handlers:
    logger.addHandler(logging.NullHandler())


def get_case_study_logger(config=None, figure_name='case_study', dataset_date=None):
    if config is None:
        return logger

    log_dir = build_case_study_figure_dir(config, figure_name, dataset_date)
    safe_figure_name = sanitize_path_part(figure_name)
    log_file_path = log_dir / f'{safe_figure_name}.log'
    cache_key = str(log_file_path.resolve())

    if cache_key not in CASE_STUDY_LOGGER_CACHE:
        logger_name = (
            f"case_study.{sanitize_path_part(config.get('dataset', 'unknown_dataset'))}."
            f"{sanitize_path_part(get_case_study_dataset_date(config, dataset_date))}."
            f"{safe_figure_name}"
        )
        CASE_STUDY_LOGGER_CACHE[cache_key] = get_logger(name=logger_name, file_name=log_file_path)
    return CASE_STUDY_LOGGER_CACHE[cache_key]


def set_case_study_logger(config, figure_name='case_study', dataset_date=None):
    global logger
    logger = get_case_study_logger(config, figure_name, dataset_date)
    return logger
