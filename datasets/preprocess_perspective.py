'''
this file is designed for prospective data preprocessing (Task A & Task B).
./datasets/preprocess_perspective.py

Task A: PUTH Prospective Temporal Validation (same center, July 2024–June 2025)
Task B: Shenzhen Prospective External Multi-Center Validation (January 2020 - December 2024)

Both tasks use locked pre-trained models. The preferred primary analysis uses
the final full-cohort model view. Training statistics (feature medians,
mean/std, LOS info) are loaded from the matching locked training view; nothing
is re-computed from validation data.
'''

import logging
import os
import pickle
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from datasets.tools import forward_fill_pipeline_dynamic_static, normalize_df_with_statistics, normalize_y_reg
from utils.get_logger import get_logger
from utils.set_font import set_font
from utils.time_interval_features import create_time_interval_dataframe

set_font()

# =============================================================================
# Configuration
# =============================================================================

seed = 42

# Date string for this prospective preprocessing run
date = '20260511_prospective_validation'

# Paths to the source validation data (Dropbox, read-only)
PUTH_DROPBOX_BASE = Path(
    "/home/aicare/Dropbox/[2025 NPJDM] PretermBirthPrediction/datasets/"
    "前瞻性和时序验证数据/三院时间序列验证数据/excel"
)
SHENZHEN_DROPBOX_BASE = Path(
    "/home/aicare/Dropbox/[2025 NPJDM] PretermBirthPrediction/datasets/"
    "前瞻性和时序验证数据/深圳数据/excel"
)

# Paths to training statistics loaded from locked final training outputs
SOLO_TRAIN_DATE = "260513_solo"
TWIN_TRAIN_DATE = "260513_twin"
TWIN_STATIC_CHECKPOINT_PATH = Path(
    f"datasets/datasets/Obstetrics_twin/checkpoint/{TWIN_TRAIN_DATE}/"
    "twin_static_data_checkpoint.csv"
)

# =============================================================================
# Feature Lists (matching the original 50-dynamic / 25-solo / 28-twin setup)
# =============================================================================

DYNAMIC_FEATURE_LIST = [
    'PT', 'APTT', 'TT', 'Fib', 'Ddimer', 'PAPTT', 'PTT', 'ALT', 'AST',
    'ALP', 'TP', 'ALB', 'GLB', 'TB', 'DB', 'TBA', 'Urea', 'Cr', 'UA',
    'CO2', 'Na', 'K', 'Cl', 'Ca', 'P', 'FPG', 'TSH', 'T4', 'FT4', 'FT3',
    'WBC', 'NE', 'MO', 'BAS', 'EOS', 'NE_pctn', 'MO_pctn', 'BAS_pctn',
    'EOS_pctn', 'RBC', 'Hb', 'MCV', 'RDW_CV', 'RDW_SD', 'PLT', 'MPV',
    'PCT', 'PDW', 'CL', 'MRA',
]

STATIC_FEATURE_LIST_SOLO = [
    '孕妇身高', '孕妇孕前体重',
    '个人史_高血压史', '个人史_糖尿病史', '个人史_多囊卵巢综合征史',
    '个人史_妊娠期糖尿病史', '个人史_巨大儿史', '个人史_早产史',
    '个人史_胎膜早破史', '个人史_子宫肌瘤史', '个人史_剖宫产史',
    '家族史_高血压史', '家族史_糖尿病史',
    '妊娠期糖尿病', '孕前糖尿病', '妊娠期高血压', '妊娠合并高血压',
    '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病', '多囊卵巢综合征',
    '肾病综合征', '急性肾损伤', '肾盂肾炎', '系统性红斑狼疮',
    '孕妇年龄',
]

STATIC_FEATURE_LIST_TWIN = [
    '孕妇身高', '孕妇孕前体重',
    '个人史_高血压史', '个人史_糖尿病史', '个人史_妊娠期糖尿病史',
    '个人史_早产史', '个人史_胎膜早破史', '个人史_子宫肌瘤史', '个人史_剖宫产史',
    '家族史_高血压史', '家族史_糖尿病史',
    '妊娠期糖尿病', '孕前糖尿病', '妊娠期高血压', '妊娠合并高血压',
    '妊娠合并子宫肌瘤', '妊娠合并子宫腺肌病',
    '绒毛膜性', '多囊卵巢综合征', '肾病综合征', '急性肾损伤', '肾盂肾炎',
    '阻塞性睡眠呼吸暂停', '阻塞性睡眠呼吸障碍', '复发性流产史',
    '系统性红斑狼疮', '抗磷脂抗体综合征',
    '孕妇年龄',
]

# Columns to keep from the medical record along with the static features
STATIC_ANCILLARY_COLS_SOLO = [
    'PID', '分娩日期', '末次月经日期',
    '出生日期(隐私保护)',
    'sptb_1_1',
]

STATIC_ANCILLARY_COLS_TWIN = [
    'PID', '分娩日期', '末次月经日期',
    '出生日期(隐私保护)',
    'sptb_1_1',
]

# =============================================================================
# Column Renaming Maps
# =============================================================================

# PUTH Prospective medical record → standard names
PUTH_STATIC_RENAME_MAP = {
    'height': '孕妇身高',
    'pre_weight': '孕妇孕前体重',
    'gr_hypertension': '个人史_高血压史',
    'gr_dm': '个人史_糖尿病史',
    'gr_pcos': '个人史_多囊卵巢综合征史',
    'gr_gdm': '个人史_妊娠期糖尿病史',
    'gr_macrosomia': '个人史_巨大儿史',
    'gr_preterm': '个人史_早产史',
    'gr_prom': '个人史_胎膜早破史',
    'gr_fibroid': '个人史_子宫肌瘤史',
    'gr_cesarean': '个人史_剖宫产史',
    'jz_hypertension': '家族史_高血压史',
    'jz_dm': '家族史_糖尿病史',
    'GDM': '妊娠期糖尿病',
    'DM': '孕前糖尿病',
    'hdp': '妊娠期高血压',
    'ch': '妊娠合并高血压',
    'hysteromyoma': '妊娠合并子宫肌瘤',
    'adenomyosis': '妊娠合并子宫腺肌病',
    'PCOS': '多囊卵巢综合征',
    'Kidney_1': '肾病综合征',
    'Kidney_2': '急性肾损伤',
    'Kidney_3': '肾盂肾炎',
    'Autoimmune_1': '系统性红斑狼疮',
    'age': '孕妇年龄',
    'dc': '绒毛膜性',
    'Respiratory_1': '阻塞性睡眠呼吸暂停',
    'Respiratory_2': '阻塞性睡眠呼吸障碍',
    'H_miscarriage': '复发性流产史',
    'Autoimmune_2': '抗磷脂抗体综合征',
    'birthday': '出生日期(隐私保护)',
    'lmp_adjusted': '末次月经日期',
    'a1_birth_time3': '分娩日期',
    'Multiple_pregnancy': '单双多胎整合',
    # Exclusion-criteria columns
    'Cervical_Cerclage': '宫颈环扎',
    'anomaly': '胎儿畸形(不含TRAPs)',
    'neonatal_death_cyzj': '新生儿死亡_出院总结提取',
    'selective_reduction': '选择性减胎',
    'sIUGR': '选择性胎儿生长受限',
    'TTTS': '双胎输血综合征',
    'TRAPs': '双胎反向动脉灌注综合征',
    'TAPS': '双胎贫血-红细胞增多序列征',
    'sterilization': '胚胎停育',
    'stillbirth2': '死胎死产',
}

# Shenzhen lab → standard names
SHENZHEN_LAB_RENAME_MAP = {
    'FID': 'PID',
    'report_date': '报告时间',
    'Birth_date': '出生日期(隐私保护)',
    'GLU': 'FPG',
    'CO₂': 'CO2',
}

# Shenzhen basic → standard names
SHENZHEN_BASIC_RENAME_MAP = {
    'FID': 'PID',
    'LMP': '末次月经日期',
    'Age': '孕妇年龄',
    'Height': '孕妇身高',
    'Weight': '孕妇孕前体重',
    'HPTB': '个人史_早产史',
    'HCS': '个人史_剖宫产史',
    'GDM': '妊娠期糖尿病',
    'PGDM': '孕前糖尿病',
    'GH': '妊娠期高血压',
    'Fetuses': '单双多胎整合',
}


# =============================================================================
# Value Normalization Helpers
# =============================================================================

TRUE_VALUES = {
    '1', '1.0', 'yes', 'y', 'true', 't',
    '是', '有', '阳性',
}
FALSE_VALUES = {
    '0', '0.0', 'no', 'n', 'false', 'f',
    '否', '无', '阴性', 'none', 'nan', '',
}


def _normalize_chorionicity_key(value):
    if pd.isna(value):
        return None
    text = unicodedata.normalize('NFKC', str(value)).casefold().strip()
    return ''.join(ch for ch in text if ch.isalnum())


CHORIONICITY_CANONICAL_ALIASES = {
    '双绒毛膜双羊膜囊': (
        '双绒毛膜双羊膜囊', '双绒毛膜双羊膜', '双绒毛膜性双羊膜囊',
        '双绒双羊', '双绒双羊膜', 'DCDA', 'di-di', 'didi',
        'dichorionic diamniotic',
    ),
    '单绒毛膜双羊膜囊': (
        '单绒毛膜双羊膜囊', '单绒毛膜双羊膜', '单绒毛膜性双羊膜囊',
        '单绒双羊', '单绒双羊膜', 'MCDA', 'mo-di', 'modi',
        'monochorionic diamniotic',
    ),
    '单绒毛膜单羊膜囊': (
        '单绒毛膜单羊膜囊', '单绒毛膜单羊膜', '单绒毛膜性单羊膜囊',
        '单绒单羊', '单绒单羊膜', 'MCMA', 'mo-mo', 'momo',
        'monochorionic monoamniotic',
    ),
    '双绒毛膜三羊膜囊': (
        '双绒毛膜三羊膜囊', '双绒毛膜三羊膜', '双绒毛膜性三羊膜囊',
        '双绒三羊', '双绒三羊膜', 'DCTA', 'di-tri', 'ditri',
        'dichorionic triamniotic',
    ),
    '单绒毛膜三羊膜囊': (
        '单绒毛膜三羊膜囊', '单绒毛膜三羊膜', '单绒毛膜性三羊膜囊',
        '单绒三羊', '单绒三羊膜', 'MCTA', 'mo-tri', 'motri',
        'monochorionic triamniotic',
    ),
}

CHORIONICITY_ALIAS_TO_CANONICAL = {
    _normalize_chorionicity_key(alias): canonical
    for canonical, aliases in CHORIONICITY_CANONICAL_ALIASES.items()
    for alias in aliases
}


def _normalized_text(series):
    return series.astype('string').str.strip().str.lower()


def indicator_to_numeric(series):
    """Convert numeric and Yes/No-style indicators to float values."""
    numeric = pd.to_numeric(series, errors='coerce')
    text = _normalized_text(series)
    converted = numeric.astype(float)
    converted = converted.mask(text.isin(TRUE_VALUES), 1.0)
    converted = converted.mask(text.isin(FALSE_VALUES), 0.0)
    return converted


def positive_event_mask(series):
    """Return True for 1/Yes/non-empty event text, and False for 0/No/empty."""
    numeric = pd.to_numeric(series, errors='coerce')
    text = _normalized_text(series)
    positive = numeric.notna() & numeric.ne(0)
    positive |= text.isin(TRUE_VALUES)
    positive |= series.notna() & numeric.isna() & ~text.isin(FALSE_VALUES)
    return positive.fillna(False)


def log_pregnancy_type_patient_counts(df, dataset_label, pregnancy_column, logger):
    """Log source patient counts by singleton/twin status before exclusions."""
    logger.info(f"{dataset_label} source pregnancy-type patient counts:")
    if pregnancy_column not in df.columns:
        logger.info(f"  Skipping pregnancy-type counts: {pregnancy_column} not available")
        return

    patient_df = df.drop_duplicates(subset=['PID']) if 'PID' in df.columns else df.copy()
    text = patient_df[pregnancy_column].astype('string').str.strip()
    normalized = text.str.lower()

    solo_mask = (
        text.str.contains('单胎', na=False)
        | normalized.str.startswith('singleton', na=False)
        | normalized.isin(['single', '1', '1.0'])
    )
    twin_mask = (
        text.str.contains('双胎', na=False)
        | normalized.str.startswith('twin', na=False)
        | normalized.isin(['2', '2.0'])
    )
    classified_mask = solo_mask | twin_mask

    logger.info(f"  Total patients: {len(patient_df)}")
    logger.info(f"  Solo patients: {int(solo_mask.sum())}")
    logger.info(f"  Twin patients: {int(twin_mask.sum())}")
    logger.info(f"  Other/missing pregnancy type: {int((~classified_mask).sum())}")


@lru_cache(maxsize=1)
def load_training_chorionicity_encoding():
    """Reconstruct twin chorionicity factorization from the training checkpoint."""
    checkpoint_df = pd.read_csv(TWIN_STATIC_CHECKPOINT_PATH, usecols=['绒毛膜性'])
    _, unique_values = pd.factorize(checkpoint_df['绒毛膜性'])
    encoding = {}
    for code, value in enumerate(unique_values):
        key = canonicalize_chorionicity_value(value)
        if key is None:
            continue
        if key in encoding and encoding[key] != float(code):
            raise ValueError(
                f"Conflicting training chorionicity encoding for {key}: "
                f"{encoding[key]} vs {float(code)}"
            )
        encoding[key] = float(code)
    return encoding


def canonicalize_chorionicity_value(value):
    key = _normalize_chorionicity_key(value)
    if key is None:
        return None
    if key in CHORIONICITY_ALIAS_TO_CANONICAL:
        return CHORIONICITY_ALIAS_TO_CANONICAL[key]

    matches = {
        canonical
        for alias_key, canonical in CHORIONICITY_ALIAS_TO_CANONICAL.items()
        if alias_key and alias_key in key
    }
    if len(matches) == 1:
        return matches.pop()
    return key


def encode_static_feature_values(static_df, static_features, logger):
    """Encode prospective static features to match numeric training tensors."""
    encoded_df = static_df.copy()

    for feature in static_features:
        if feature not in encoded_df.columns:
            encoded_df[feature] = np.nan

        if feature == '绒毛膜性':
            raw_text = encoded_df[feature].astype('string').str.strip()
            canonical = raw_text.map(canonicalize_chorionicity_value)
            mapped = canonical.map(load_training_chorionicity_encoding())
            encoded_df[feature] = pd.to_numeric(encoded_df[feature], errors='coerce').fillna(mapped)
            unknown_mask = (
                encoded_df[feature].isna() &
                raw_text.notna() &
                ~raw_text.str.lower().isin(FALSE_VALUES)
            )
            if unknown_mask.any():
                logger.info(
                    f"  Unmapped chorionicity values set to training median: "
                    f"{sorted(raw_text[unknown_mask].dropna().unique().tolist())}"
                )
        else:
            encoded_df[feature] = indicator_to_numeric(encoded_df[feature])

    return encoded_df


def prepare_static_feature_table(static_df, patients, static_features, logger):
    """Align static rows to dynamic patient order and preserve PID for lookup."""
    static_table = (
        static_df.drop_duplicates(subset=['PID'])
        .set_index('PID')
        .reindex(patients)
        .reset_index()
    )
    return encode_static_feature_values(static_table[['PID'] + [
        f for f in static_features if f in static_table.columns
    ]].copy(), static_features, logger)


# =============================================================================
# Logger Setup
# =============================================================================

def setup_logger(task_name):
    """Create a logger for a specific task."""
    log_path = Path(f"datasets/datasets/prospective_validation/log/{date}")
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = log_path / f"{date}_prospective_{task_name}.log"
    logger = get_logger(f"prospective_{task_name}", log_file)
    return logger


# =============================================================================
# Training Statistics Loading
# =============================================================================

def load_training_statistics(task):
    """
    Load locked training statistics for a given task (solo/twin).

    Primary prospective validation uses the final full-cohort training view.

    Returns a dict with:
        - dynamic_median: pd.Series (feature -> median)
        - static_median:  pd.Series (feature -> median)
        - feature_norm_info: dict with dynamic/static mean/std/median
        - los_info: dict
    """
    if task == 'solo':
        train_date = SOLO_TRAIN_DATE
        dataset_type = 'solo'
    else:
        train_date = TWIN_TRAIN_DATE
        dataset_type = 'twin'

    processed_dir = Path(f"datasets/datasets/Obstetrics_{dataset_type}/processed/{train_date}")
    stats_dir = processed_dir / "final"

    # Load los_info and feature_norm_info from the training processed data
    with open(stats_dir / "los_info.pkl", "rb") as f:
        los_info = pickle.load(f)

    with open(stats_dir / "feature_norm_info.pkl", "rb") as f:
        feature_norm_info = pickle.load(f)

    required_keys = [
        'dynamic_median',
        'static_median',
        'dynamic_mean',
        'dynamic_std',
        'static_mean',
        'static_std',
    ]
    missing_keys = [key for key in required_keys if key not in feature_norm_info]
    if missing_keys:
        raise KeyError(
            f"{stats_dir / 'feature_norm_info.pkl'} is missing training statistics "
            f"{missing_keys}. Re-run datasets/preprocess.py to regenerate locked "
            "statistics with dynamic and static mean/std/median values."
        )

    dynamic_median = pd.Series(feature_norm_info['dynamic_median'])
    static_median = pd.Series(feature_norm_info['static_median'])

    return {
        'dynamic_median': dynamic_median,
        'static_median': static_median,
        'feature_norm_info': feature_norm_info,
        'los_info': los_info,
        'model_view': "final",
    }


# =============================================================================
# Per-visit Label Generation
# =============================================================================

def build_per_visit_labels(dynamic_df, label_df):
    """
    Build per-visit classification and regression labels.

    For each visit:
      - cls_label: 0=term, 1=preterm, NaN if invalid
      - reg_label: weeks remaining to delivery
      - nan_mask: 1 if GA < 14w or visit after delivery, 0 otherwise

    Args:
        dynamic_df: dynamic data with PID, 报告时间
        label_df: static label data indexed by PID, with columns:
                  分娩日期, 末次月经日期, label:sptb (0/1)

    Returns:
        cls_list, reg_list, nan_mask_list, pregnant_week_list, timestamp_list
        (per-patient lists of lists)
    """
    basetime = pd.Timestamp('1900-01-01')

    y_cls_list, y_reg_list, y_nan_mask_list = [], [], []
    y_pregnant_week, y_timestamp_list = [], []

    for pid, group in dynamic_df.groupby('PID'):
        if pid not in label_df.index:
            continue

        group = group.sort_values(by='报告时间')
        delivery_date = pd.to_datetime(label_df.loc[pid, '分娩日期'])
        lmp_date = pd.to_datetime(label_df.loc[pid, '末次月经日期'])
        is_preterm = label_df.loc[pid, 'label:sptb']

        tmp_cls, tmp_reg, tmp_nan = [], [], []
        tmp_pw, tmp_ts = [], []

        for _, row in group.iterrows():
            report_date = pd.to_datetime(row['报告时间'])
            delta_t = (delivery_date - report_date).days / 7  # weeks to delivery
            ga = (report_date - lmp_date).days / 7  # gestational age
            timestamp_days = (report_date - basetime).days

            if delta_t >= 0 and ga >= 14:
                tmp_cls.append(int(is_preterm))
                tmp_reg.append(delta_t)
                tmp_nan.append(0)
            else:
                tmp_cls.append(np.nan)
                tmp_reg.append(np.nan)
                tmp_nan.append(1)

            tmp_pw.append(ga)
            tmp_ts.append(timestamp_days)

        # Convert to relative timestamps (privacy protection)
        if tmp_ts:
            tmp_ts_rel = [t - tmp_ts[0] for t in tmp_ts]
        else:
            tmp_ts_rel = []

        y_cls_list.append(tmp_cls)
        y_reg_list.append(tmp_reg)
        y_nan_mask_list.append(tmp_nan)
        y_pregnant_week.append(tmp_pw)
        y_timestamp_list.append(tmp_ts_rel)

    return y_cls_list, y_reg_list, y_nan_mask_list, y_pregnant_week, y_timestamp_list


def build_ptb_label_from_perterm(series, ga_series):
    """Convert PUTH perterm_1 labels to 0/1, falling back to GA when needed."""
    ga_label = (ga_series < 37).astype(float)
    text_label = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            'term birth': 0.0,
            'preterm birth': 1.0,
        })
    )
    numeric_label = pd.to_numeric(series, errors='coerce')
    numeric_label = numeric_label.replace({
        1: 0.0,
        2: 1.0,
    })
    return text_label.fillna(numeric_label).fillna(ga_label)


def summarize_patient_labels(pid_list, label_df, eligible_patient_mask=None):
    """Count total, preterm, and term patients for a given patient subset."""
    if eligible_patient_mask is None:
        eligible_patient_mask = [True] * len(pid_list)

    selected_pids = [
        pid for pid, keep in zip(pid_list, eligible_patient_mask)
        if keep and pid in label_df.index
    ]
    labels = pd.to_numeric(label_df.loc[selected_pids, 'label:sptb'], errors='coerce')
    preterm = int(labels.eq(1).sum())
    term = int(labels.eq(0).sum())
    missing = int(labels.isna().sum())
    return {
        'total': len(selected_pids),
        'preterm': preterm,
        'term': term,
        'missing': missing,
    }


def summarize_prediction_mask(nan_mask_list, pregnant_week_list):
    """Summarize the final prediction mask in the same way test.py uses it."""
    summary = {
        'total_patients': len(nan_mask_list),
        'total_visits': 0,
        'valid_prediction_patients': 0,
        'valid_prediction_visits': 0,
        'patients_without_valid_predictions': 0,
        'masked_invalid_visits': 0,
        'masked_ga_lt_14_visits': 0,
        'masked_other_reason_visits': 0,
        'eligible_patient_mask': [],
    }

    for idx, mask_seq in enumerate(nan_mask_list):
        mask = np.asarray(mask_seq).reshape(-1)
        valid_mask = mask == 0
        invalid_mask = ~valid_mask

        summary['total_visits'] += int(len(mask))
        summary['valid_prediction_visits'] += int(valid_mask.sum())
        summary['masked_invalid_visits'] += int(invalid_mask.sum())

        if valid_mask.any():
            summary['valid_prediction_patients'] += 1
            summary['eligible_patient_mask'].append(True)
        else:
            summary['patients_without_valid_predictions'] += 1
            summary['eligible_patient_mask'].append(False)

        if idx < len(pregnant_week_list):
            ga = pd.to_numeric(pd.Series(pregnant_week_list[idx]), errors='coerce').to_numpy()
            ga = ga[:len(mask)]
            invalid_for_ga = invalid_mask[:len(ga)]
            ga_lt_14 = invalid_for_ga & np.isfinite(ga) & (ga < 14)
            summary['masked_ga_lt_14_visits'] += int(ga_lt_14.sum())
            summary['masked_other_reason_visits'] += int(invalid_mask.sum() - ga_lt_14.sum())
        else:
            summary['masked_other_reason_visits'] += int(invalid_mask.sum())

    return summary


# =============================================================================
# Save Validation Output
# =============================================================================

def save_validation_output(output_dir, pid_list, x_3d_list, x_static_list,
                     y_cls_list, y_reg_list, nan_mask_list,
                     pregnant_week_list, timestamp_list,
                     time_interval_list, missing_mask_list,
                     los_info, feature_norm_info, logger, label_df):
    """
    Save validation-view test data as pickle files.

    y format: [[[cls_label, reg_label], ...], ...] per patient
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Combine cls and reg into y format
    y_combined = [
        [[c, r] for c, r in zip(cls_seq, reg_seq)]
        for cls_seq, reg_seq in zip(y_cls_list, y_reg_list)
    ]
    y_combined = normalize_y_reg(
        y_combined,
        los_info.get('los_mean'),
        los_info.get('los_std'),
        los_info.get('large_los'),
    )

    pd.to_pickle(x_3d_list, output_dir / "test_x.pkl")
    pd.to_pickle(x_static_list, output_dir / "test_x_static.pkl")
    pd.to_pickle(y_combined, output_dir / "test_y.pkl")
    pd.to_pickle(nan_mask_list, output_dir / "test_y_nan_mask.pkl")
    pd.to_pickle(pid_list, output_dir / "test_pid.pkl")
    pd.to_pickle(timestamp_list, output_dir / "test_time_stamp.pkl")
    pd.to_pickle(pregnant_week_list, output_dir / "test_pregnant_week.pkl")
    pd.to_pickle(time_interval_list, output_dir / "test_time_interval.pkl")
    pd.to_pickle(missing_mask_list, output_dir / "test_missing_mask.pkl")
    pd.to_pickle(los_info, output_dir / "los_info.pkl")
    pd.to_pickle(feature_norm_info, output_dir / "feature_norm_info.pkl")

    mask_summary = summarize_prediction_mask(nan_mask_list, pregnant_week_list)
    all_label_counts = summarize_patient_labels(pid_list, label_df)
    eligible_label_counts = summarize_patient_labels(
        pid_list,
        label_df,
        mask_summary['eligible_patient_mask'],
    )
    logger.info(f"Validation output saved to: {output_dir}")
    logger.info("  Preprocessed validation output:")
    logger.info(f"    test_pid.pkl patients: {mask_summary['total_patients']}")
    logger.info(
        f"    Label distribution: total={all_label_counts['total']}, "
        f"preterm={all_label_counts['preterm']}, term={all_label_counts['term']}, "
        f"missing={all_label_counts['missing']}"
    )
    logger.info(f"    Total visit records: {mask_summary['total_visits']}")
    logger.info("  Final prediction-eligible counts used by test.py:")
    logger.info(
        f"    n_patients: {mask_summary['valid_prediction_patients']} "
        "(patients with >=1 valid prediction visit)"
    )
    logger.info(
        f"    Label distribution: total={eligible_label_counts['total']}, "
        f"preterm={eligible_label_counts['preterm']}, term={eligible_label_counts['term']}, "
        f"missing={eligible_label_counts['missing']}"
    )
    logger.info(f"    n_visits: {mask_summary['valid_prediction_visits']}")
    logger.info(
        f"    Patients excluded from n_patients because all visits are invalid: "
        f"{mask_summary['patients_without_valid_predictions']}"
    )
    logger.info(f"    Masked invalid visit records: {mask_summary['masked_invalid_visits']}")
    logger.info(f"      GA < 14 weeks: {mask_summary['masked_ga_lt_14_visits']}")
    logger.info(
        f"      Other mask reasons, such as post-delivery or invalid dates: "
        f"{mask_summary['masked_other_reason_visits']}"
    )


# =============================================================================
# Exclusion Criteria
# =============================================================================

def drop_positive_exclusion(df, column, logger, label):
    """Drop rows where an exclusion column is positive."""
    if column not in df.columns:
        logger.info(f"  Skipping {label}: column not available")
        return df

    before = len(df)
    df = df[~positive_event_mask(df[column])].copy()
    logger.info(f"  After dropping {label}: {len(df)} (removed {before - len(df)})")
    return df


def apply_solo_exclusions(df, logger=None):
    """
    Apply the shared baseline exclusion criteria.

    These are the complete singleton criteria. Twin processing calls this first
    and then applies the additional twin-specific criteria below.

    Logs before/after counts and returns the filtered DataFrame.
    """
    initial = len(df)
    logger = logger or logging.getLogger(__name__)

    # 1. Drop missing delivery date or LMP
    df = df.dropna(subset=['分娩日期', '末次月经日期']).copy()
    logger.info(f"  After dropping missing delivery date/LMP: {len(df)} (removed {initial - len(df)})")

    # 2. Drop LMP >= delivery date
    df['分娩日期'] = pd.to_datetime(df['分娩日期'], errors='coerce')
    df['末次月经日期'] = pd.to_datetime(df['末次月经日期'], errors='coerce')
    df = df[df['末次月经日期'] < df['分娩日期']].copy()
    logger.info(f"  After dropping LMP >= delivery date: {len(df)}")

    # 3. Compute delivery GA
    df['分娩孕周_cal'] = (df['分娩日期'] - df['末次月经日期']).dt.days / 7

    # 4. Drop GA < 0
    df = df[df['分娩孕周_cal'] >= 0].copy()
    logger.info(f"  After dropping GA < 0: {len(df)}")

    # 5. Keep only GA 28–42 weeks
    df = df[(df['分娩孕周_cal'] >= 28) & (df['分娩孕周_cal'] <= 42)].copy()
    logger.info(f"  After keeping GA 28–42: {len(df)}")

    df = drop_positive_exclusion(df, '宫颈环扎', logger, 'cervical cerclage')
    df = drop_positive_exclusion(df, '胎儿畸形(不含TRAPs)', logger, 'fetal malformations')
    df = drop_positive_exclusion(df, '死胎死产', logger, 'stillbirth')
    df = drop_positive_exclusion(df, '新生儿死亡_出院总结提取', logger, 'neonatal death')

    return df


def apply_twin_exclusions(df, logger=None):
    """
    Apply twin exclusion criteria (shared baseline plus twin-specific steps).

    Logs before/after counts and returns the filtered DataFrame.
    """
    logger = logger or logging.getLogger(__name__)

    # Apply the shared baseline exclusions first.
    df = apply_solo_exclusions(df, logger)

    df = drop_positive_exclusion(df, '选择性减胎', logger, 'selective feticide')
    df = drop_positive_exclusion(df, '选择性胎儿生长受限', logger, 'sIUGR')
    df = drop_positive_exclusion(df, '双胎输血综合征', logger, 'TTTS')
    df = drop_positive_exclusion(df, '双胎反向动脉灌注综合征', logger, 'TRAPs')
    df = drop_positive_exclusion(df, '双胎贫血-红细胞增多序列征', logger, 'TAPS')
    df = drop_positive_exclusion(df, '胚胎停育', logger, 'embryonic arrest')

    return df


def apply_shenzhen_exclusions(df, logger=None):
    """
    Apply simplified exclusion criteria for Shenzhen data.

    Only GA range (28–42) and LMP-missing filters are applicable.
    """
    logger = logger or logging.getLogger(__name__)
    initial = len(df)

    # 1. GA range: 28–42 weeks
    df = df[(df['分娩孕周_cal'] >= 28) & (df['分娩孕周_cal'] <= 42)].copy()
    logger.info(f"  After keeping GA 28–42: {len(df)} (removed {initial - len(df)})")

    # 2. Drop missing LMP
    df = df.dropna(subset=['末次月经日期']).copy()
    logger.info(f"  After dropping missing LMP: {len(df)}")

    logger.info("  NOTE: Other exclusions (cerclage, fetal anomalies, stillbirth, "
                "TTTS/TAPS/TRAPs/sIUGR) not available in Shenzhen data — skipped.")

    return df


# =============================================================================
# Real-Time Age Computation
# =============================================================================

def compute_real_time_age(dynamic_df, static_df):
    """
    Compute maternal real-time age at each visit.

    For PUTH data: uses report date minus 出生日期(隐私保护).
    For Shenzhen data: MRA is already provided as MRA.

    Returns the dynamic_df with MRA column added.
    """
    if 'MRA' in dynamic_df.columns and not dynamic_df['MRA'].isna().all():
        # Shenzhen data: MRA already mapped to MRA
        return dynamic_df

    # PUTH data: compute directly from report date and protected birth date.
    static_info = static_df[['PID', '出生日期(隐私保护)']].drop_duplicates(subset=['PID'])
    dynamic_df = dynamic_df.merge(static_info, on='PID', how='left')

    dynamic_df['MRA'] = (
        pd.to_datetime(dynamic_df['报告时间']) -
        pd.to_datetime(dynamic_df['出生日期(隐私保护)'])
    ).dt.days / 365

    # Drop records with negative age
    dynamic_df = dynamic_df[dynamic_df['MRA'] >= 0]

    return dynamic_df


# =============================================================================
# Dynamic-Static Merge
# =============================================================================

def merge_dynamic_data(lab_df, cl_df):
    """
    Merge lab test data with cervical length data on [PID, report_date].

    Both DataFrames must already have columns: PID, 报告时间
    """
    # Ensure both have the PID and 报告时间 columns
    dynamic_df = pd.merge(
        lab_df[['PID', '报告时间'] + [c for c in lab_df.columns if c not in ['PID', '报告时间']]],
        cl_df[['PID', '报告时间', 'CL']],
        on=['PID', '报告时间'],
        how='outer',
    )

    # Aggregate same-day measurements by mean
    non_agg_cols = ['PID', '报告时间']
    agg_cols = [c for c in dynamic_df.columns if c not in non_agg_cols]
    dynamic_df = dynamic_df.groupby(non_agg_cols, as_index=False)[agg_cols].mean()

    return dynamic_df


# =============================================================================
# Trim Records After Delivery
# =============================================================================

def trim_after_delivery(dynamic_df, static_df):
    """
    Remove dynamic records dated after the delivery date.

    Returns the filtered dynamic_df.
    """
    delivery_info = static_df[['PID', '分娩日期']].drop_duplicates(subset=['PID'])
    dynamic_df = dynamic_df.merge(delivery_info, on='PID', how='left')
    dynamic_df = dynamic_df[
        pd.to_datetime(dynamic_df['报告时间']) <= pd.to_datetime(dynamic_df['分娩日期'])
    ]
    dynamic_df.drop(columns=['分娩日期'], inplace=True)
    return dynamic_df


# =============================================================================
# Validation View Processing
# =============================================================================

def process_validation_view(dynamic_df, static_df, label_df,
                            task, model_view, output_dir, logger):
    """
    Process one locked validation view: forward-fill, normalize, build
    time-interval features and missing masks, then save pickles.

    Args:
        dynamic_df: clean dynamic DataFrame (all patients, post-merge/pre-norm)
        static_df: clean static DataFrame (all patients, pre-norm)
        label_df: per-patient labels indexed by PID
        task: 'solo' or 'twin'
        model_view: must be 'final' for primary analysis
        output_dir: base output directory
        logger: logger instance
    """
    if task == 'solo':
        static_features = STATIC_FEATURE_LIST_SOLO
    else:
        static_features = STATIC_FEATURE_LIST_TWIN

    if model_view != "final":
        raise ValueError("Prospective validation preprocessing only supports the final model view.")

    # Load training statistics for this locked model view.
    logger.info(f"Loading training statistics from model view: {model_view}...")
    train_stats = load_training_statistics(task)
    dynamic_median = train_stats['dynamic_median']
    static_median = train_stats['static_median']
    feature_norm_info = train_stats['feature_norm_info']
    los_info = train_stats['los_info']
    static_features = list(feature_norm_info.get('static_features', static_features))

    los_mean_val = los_info.get('los_mean', float('nan'))
    logger.info(f"  dynamic_median features: {len(dynamic_median)}")
    logger.info(f"  static_median features: {len(static_median)}")
    logger.info(f"  LOS mean: {los_mean_val:.2f}" if not np.isnan(los_mean_val) else "  LOS mean: N/A")

    # Ensure all dynamic features are present
    dynamic_expected = [f for f in DYNAMIC_FEATURE_LIST if f in dynamic_df.columns]

    # Sort dynamic_df by [PID, 报告时间] so sequential row order is consistent
    # across time_interval, missing_mask, and groupby iteration.
    dynamic_df = dynamic_df.sort_values(['PID', '报告时间']).reset_index(drop=True)
    patients = list(dynamic_df['PID'].unique())
    static_prepared = prepare_static_feature_table(static_df, patients, static_features, logger)

    # --- Build time-interval on raw (pre-fill) data before imputation ---
    # This is critical: time-interval detection relies on NaN vs. non-NaN.
    # create_time_interval_dataframe sorts internally, so its output matches
    # the sorted dynamic_df row order.
    time_interval_df = create_time_interval_dataframe(
        dynamic_df, feature_columns=dynamic_expected,
        patient_id_col='PID', report_time_col='报告时间',
    )

    # Build missing mask on raw data (pre-norm, pre-fill)
    # Row order matches sorted dynamic_df.
    missing_mask_df = dynamic_df[dynamic_expected].isna().astype('uint8')

    # --- Forward-fill dynamic, fill static with training medians ---
    dynamic_filled, static_filled = forward_fill_pipeline_dynamic_static(
        dynamic_df, static_prepared,
        dynamic_median, static_median,
        demographic_features=static_features,
        require_impute_features=DYNAMIC_FEATURE_LIST,
    )
    static_filled = static_filled.reset_index(drop=True)
    static_filled.insert(0, 'PID', static_prepared['PID'].values)

    # --- Z-score normalize using training mean/std ---
    dynamic_mean = pd.Series(feature_norm_info['dynamic_mean'])
    dynamic_std = pd.Series(feature_norm_info['dynamic_std'])
    static_mean = pd.Series(feature_norm_info['static_mean'])
    static_std = pd.Series(feature_norm_info['static_std'])

    dynamic_norm = normalize_df_with_statistics(
        dynamic_filled, dynamic_expected, dynamic_mean, dynamic_std
    )
    static_norm = normalize_df_with_statistics(
        static_filled, static_features, static_mean, static_std
    )

    # --- Build per-visit labels (uses raw dynamic_df for GA computation) ---
    y_cls, y_reg, y_nan_mask, y_pw, y_ts = build_per_visit_labels(
        dynamic_df, label_df
    )

    # --- Build patient-level 3D lists ---
    x_3d_list = []
    x_static_list = []
    time_interval_list = []
    missing_mask_list = []
    pid_list = []
    pw_list = []
    ts_list = []
    cls_list = []
    reg_list = []
    nan_list = []

    # Cumulative row offsets for time_interval and missing_mask
    cum_offset = 0
    for idx, pid in enumerate(patients):
        group = dynamic_df[dynamic_df['PID'] == pid]
        group_len = len(group)

        # Dynamic features (normalized)
        group_norm = dynamic_norm[dynamic_norm['PID'] == pid]
        x_seq = group_norm[dynamic_expected].values.tolist()
        x_3d_list.append(x_seq)

        # Static features (normalized)
        static_row = static_norm[static_norm['PID'] == pid]
        if len(static_row) > 0:
            x_static_list.append(static_row[static_features].values.tolist()[0])
        else:
            x_static_list.append([0.0] * len(static_features))

        # Time interval (pre-computed, sequential)
        ti_slice = time_interval_df.iloc[cum_offset:cum_offset + group_len]
        time_interval_list.append(ti_slice.values.tolist())

        # Missing mask (pre-computed, sequential)
        mm_slice = missing_mask_df.iloc[cum_offset:cum_offset + group_len]
        missing_mask_list.append(mm_slice.values.tolist())

        cum_offset += group_len

        pid_list.append(pid)
        cls_list.append(y_cls[idx] if idx < len(y_cls) else [])
        reg_list.append(y_reg[idx] if idx < len(y_reg) else [])
        nan_list.append(y_nan_mask[idx] if idx < len(y_nan_mask) else [])
        pw_list.append(y_pw[idx] if idx < len(y_pw) else [])
        ts_list.append(y_ts[idx] if idx < len(y_ts) else [])

    # --- Save output ---
    view_output_dir = Path(output_dir) / "final"
    save_validation_output(
        view_output_dir, pid_list, x_3d_list, x_static_list,
        cls_list, reg_list, nan_list,
        pw_list, ts_list, time_interval_list, missing_mask_list,
        los_info, feature_norm_info, logger, label_df,
    )


# Task A: PUTH Prospective Temporal Validation

def process_puth_prospective():
    """
    Preprocess PUTH prospective temporal validation data (Task A).

    Data sources (PUTH, July 2024 – June 2025):
      - 实验室数据202407-202506.xlsx  (longitudinal lab tests)
      - 宫颈长度数据202407-202506.xlsx  (longitudinal cervical length)
      - 病历数据202407-202506.xlsx    (static patient data)
    """
    logger = setup_logger("puth")

    # --- Load data ---
    logger.info("=" * 60)
    logger.info("Task A: PUTH Prospective Temporal Validation")
    logger.info("=" * 60)

    lab_path = PUTH_DROPBOX_BASE / "实验室数据202407-202506.xlsx"
    cl_path = PUTH_DROPBOX_BASE / "宫颈长度数据202407-202506.xlsx"
    mr_path = PUTH_DROPBOX_BASE / "病历数据202407-202506.xlsx"

    logger.info(f"Loading lab data: {lab_path}")
    lab_df = pd.read_excel(lab_path)  # 79,949 × 94

    logger.info(f"Loading cervical length data: {cl_path}")
    cl_df = pd.read_excel(cl_path)    # 24,432 × 5

    logger.info(f"Loading medical record data: {mr_path}")
    mr_df = pd.read_excel(mr_path)    # 6,994 × 295

    # --- Create PID ---
    lab_df['PID'] = lab_df['pid'].astype(str) + '_' + lab_df['cs'].astype(str)
    cl_df['PID'] = cl_df['pid'].astype(str) + '_' + cl_df['cs'].astype(str)
    mr_df['PID'] = mr_df['pid'].astype(str) + '_' + mr_df['cs'].astype(str)

    # --- Rename columns ---
    lab_df.rename(columns={'rd': '报告时间', 'CL': 'Cl', 'GLU': 'FPG'}, inplace=True)
    cl_df.rename(columns={
        '宫颈长度': 'CL',
        '测量日期': '报告时间',
    }, inplace=True)
    mr_df.rename(columns=PUTH_STATIC_RENAME_MAP, inplace=True)

    # Parse dates
    lab_df['报告时间'] = pd.to_datetime(lab_df['报告时间'], errors='coerce')
    cl_df['报告时间'] = pd.to_datetime(cl_df['报告时间'], errors='coerce')
    mr_df['分娩日期'] = pd.to_datetime(mr_df['分娩日期'], errors='coerce')
    mr_df['末次月经日期'] = pd.to_datetime(mr_df['末次月经日期'], errors='coerce')

    logger.info(f"Lab data: {len(lab_df)} records, {lab_df['PID'].nunique()} patients")
    logger.info(f"CL data: {len(cl_df)} records, {cl_df['PID'].nunique()} patients")
    logger.info(f"MR data: {len(mr_df)} records, {mr_df['PID'].nunique()} patients")
    log_pregnancy_type_patient_counts(mr_df, "PUTH", "单双多胎整合", logger)

    # --- Dynamic feature subsetting ---
    # Keep only the 50 original dynamic features (drop 43 extra lab features)
    lab_cols_to_keep = ['PID', '报告时间'] + [
        f for f in DYNAMIC_FEATURE_LIST
        if f in lab_df.columns and f not in ('CL', 'MRA')
    ]
    lab_df = lab_df[lab_cols_to_keep]
    logger.info(f"Lab features after subsetting: {len(lab_cols_to_keep) - 2}")

    # --- Singleton/Twin Split ---
    mr_df['单双多胎整合'] = mr_df['单双多胎整合'].astype(str)
    solo_mr = mr_df[mr_df['单双多胎整合'].str.contains('单胎', na=False)].copy()
    twin_mr = mr_df[mr_df['单双多胎整合'].str.contains('双胎', na=False)].copy()

    logger.info(f"Solo patients in MR: {solo_mr['PID'].nunique()}")
    logger.info(f"Twin patients in MR: {twin_mr['PID'].nunique()}")

    # Process both Singleton and Twin
    for task, df_static in [('solo', solo_mr), ('twin', twin_mr)]:
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Processing {task} prospective data...")
        logger.info(f"{'=' * 40}")

        # --- Apply exclusion criteria ---
        logger.info(f"Initial {task} patients: {df_static['PID'].nunique()}")

        if task == 'solo':
            df_static = apply_solo_exclusions(df_static, logger)
            static_features = STATIC_FEATURE_LIST_SOLO
            ancillary_cols = STATIC_ANCILLARY_COLS_SOLO
        else:
            df_static = apply_twin_exclusions(df_static, logger)
            static_features = STATIC_FEATURE_LIST_TWIN
            ancillary_cols = STATIC_ANCILLARY_COLS_TWIN

        logger.info(f"After exclusions - {task}: {df_static['PID'].nunique()} patients")

        # --- Label generation ---
        # Use perterm_1 for PTB label when available, with GA-based fallback.
        # In the PUTH xlsx, perterm_1 is exported as Term birth/Preterm birth.
        # Also derive GA from LMP if 分娩孕周_cal not available
        if '分娩孕周_cal' not in df_static.columns:
            df_static['分娩孕周_cal'] = (
                df_static['分娩日期'] - df_static['末次月经日期']
            ).dt.days / 7

        if 'perterm_1' in df_static.columns:
            df_static['label:sptb'] = build_ptb_label_from_perterm(
                df_static['perterm_1'],
                df_static['分娩孕周_cal'],
            )
        else:
            df_static['label:sptb'] = (df_static['分娩孕周_cal'] < 37).astype(float)

        n_ptb = df_static['label:sptb'].sum()
        n_term = len(df_static) - n_ptb
        logger.info(f"  PTB: {int(n_ptb)} ({n_ptb/len(df_static)*100:.1f}%)")
        logger.info(f"  Term: {int(n_term)} ({n_term/len(df_static)*100:.1f}%)")

        # --- Build label DataFrame ---
        label_cols = ['PID', '分娩日期', '末次月经日期', 'label:sptb']
        label_df = df_static[label_cols].drop_duplicates(subset=['PID'])
        label_df.set_index('PID', inplace=True)

        # --- Merge dynamic data ---
        # Filter lab/CL data to patients in the static table
        static_pids = set(df_static['PID'])

        lab_sub = lab_df[lab_df['PID'].isin(static_pids)]
        cl_sub = cl_df[cl_df['PID'].isin(static_pids)]

        dynamic_df = merge_dynamic_data(lab_sub, cl_sub)

        # Compute real-time age
        dynamic_df = compute_real_time_age(dynamic_df, df_static)

        # Trim records after delivery date
        dynamic_df = trim_after_delivery(dynamic_df, df_static)

        logger.info(f"Merged dynamic data: {len(dynamic_df)} records, "
                    f"{dynamic_df['PID'].nunique()} patients")
        logger.info(f"Dynamic features present: {[f for f in DYNAMIC_FEATURE_LIST if f in dynamic_df.columns]}")

        # --- Add missing features (if any) ---
        for f in DYNAMIC_FEATURE_LIST:
            if f not in dynamic_df.columns:
                dynamic_df[f] = np.nan
                logger.info(f"  Added missing dynamic feature: {f}")

        # Filter static data to dynamic patients
        dynamic_pids = set(dynamic_df['PID'])
        df_static = df_static[df_static['PID'].isin(dynamic_pids)]
        label_df = label_df[label_df.index.isin(dynamic_pids)]

        logger.info(f"Final {task} cohort: {len(dynamic_pids)} patients, "
                    f"{len(dynamic_df)} dynamic records")

        # --- Final model-view processing ---
        output_base = Path(f"datasets/datasets/Obstetrics_{task}/test_prospective_puth/{date}")
        output_base.mkdir(parents=True, exist_ok=True)

        logger.info("\n--- Final model view ---")
        process_validation_view(
            dynamic_df, df_static, label_df,
            task, "final", output_base, logger,
        )

        logger.info(f"\nTask A ({task}) complete. Output: {output_base}")


# =============================================================================
# Task B: Shenzhen Prospective External Multi-Center Validation
# =============================================================================

def process_shenzhen_prospective():
    """
    Preprocess Shenzhen prospective external validation data (Task B).

    Data sources (Shenzhen Maternity & Child Healthcare Hospital):
      - labtest_filtered_20260506.xlsx  (longitudinal lab tests)
      - basic_filtered_20260506.xlsx   (static patient data)
    """
    logger = setup_logger("shenzhen")

    # --- Load data ---
    logger.info("=" * 60)
    logger.info("Task B: Shenzhen Prospective External Multi-Center Validation")
    logger.info("=" * 60)

    lab_path = SHENZHEN_DROPBOX_BASE / "labtest_filtered_20260506.xlsx"
    basic_path = SHENZHEN_DROPBOX_BASE / "basic_filtered_20260506.xlsx"

    logger.info(f"Loading lab data: {lab_path}")
    lab_df = pd.read_excel(lab_path)      # 264,378 × 52

    logger.info(f"Loading basic data: {basic_path}")
    basic_df = pd.read_excel(basic_path)  # 27,360 × 16

    # --- Rename columns ---
    lab_df.rename(columns=SHENZHEN_LAB_RENAME_MAP, inplace=True)
    basic_df.rename(columns=SHENZHEN_BASIC_RENAME_MAP, inplace=True)

    # --- Date parsing ---
    lab_df['报告时间'] = pd.to_datetime(lab_df['报告时间'], errors='coerce')
    lab_df['出生日期(隐私保护)'] = pd.to_datetime(lab_df['出生日期(隐私保护)'], errors='coerce')
    basic_df['末次月经日期'] = pd.to_datetime(basic_df['末次月经日期'], errors='coerce')

    logger.info(f"Lab data: {len(lab_df)} records, {lab_df['PID'].nunique()} patients")
    logger.info(f"Basic data: {len(basic_df)} records, {basic_df['PID'].nunique()} patients")
    log_pregnancy_type_patient_counts(basic_df, "Shenzhen", "单双多胎整合", logger)

    # --- Compute delivery date from LMP + GA ---
    # GA is in weeks (float), e.g., 39.0
    basic_df['分娩孕周_cal'] = basic_df['GA'].astype(float)
    basic_df['分娩日期'] = basic_df['末次月经日期'] + pd.to_timedelta(
        basic_df['分娩孕周_cal'] * 7, unit='d'
    )

    # --- Label generation ---
    # PTB column: 'YES'/'NO' → 0/1
    basic_df['label:sptb'] = (basic_df['PTB'].str.upper() == 'YES').astype(int)

    n_ptb = basic_df['label:sptb'].sum()
    n_term = len(basic_df) - n_ptb
    logger.info(f"PTB: {int(n_ptb)} ({n_ptb/len(basic_df)*100:.1f}%)")
    logger.info(f"Term: {int(n_term)} ({n_term/len(basic_df)*100:.1f}%)")

    # --- Singleton/Twin split ---
    basic_df['单双多胎整合'] = basic_df['单双多胎整合'].astype(str)
    solo_basic = basic_df[
        basic_df['单双多胎整合'].str.lower().str.startswith('singleton')
    ].copy()
    twin_basic = basic_df[~basic_df.index.isin(solo_basic.index)].copy()

    logger.info(f"Solo patients in basic: {solo_basic['PID'].nunique()}")
    logger.info(f"Twin patients in basic: {twin_basic['PID'].nunique()}")

    # --- Add missing PAPTT column (all NaN → forward-filled with training median) ---
    lab_df['PAPTT'] = np.nan

    # Ensure all 50 dynamic features are present
    for f in DYNAMIC_FEATURE_LIST:
        if f not in lab_df.columns:
            lab_df[f] = np.nan

    # Process both Singleton and Twin
    for task, df_static in [('solo', solo_basic), ('twin', twin_basic)]:
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Processing Shenzhen {task} prospective data...")
        logger.info(f"{'=' * 40}")

        if task == 'solo':
            static_features = STATIC_FEATURE_LIST_SOLO
            ancillary_cols = STATIC_ANCILLARY_COLS_SOLO
        else:
            static_features = STATIC_FEATURE_LIST_TWIN
            ancillary_cols = STATIC_ANCILLARY_COLS_TWIN

        # --- Apply simplified exclusion criteria ---
        logger.info(f"Initial {task} patients: {df_static['PID'].nunique()}")
        df_static = apply_shenzhen_exclusions(df_static, logger)
        logger.info(f"After exclusions - {task}: {df_static['PID'].nunique()} patients")

        # --- Build label DataFrame ---
        label_cols = ['PID', '分娩日期', '末次月经日期', 'label:sptb']
        label_df = df_static[label_cols].drop_duplicates(subset=['PID'])
        label_df.set_index('PID', inplace=True)

        # --- Merge dynamic data ---
        static_pids = set(df_static['PID'])
        lab_sub = lab_df[lab_df['PID'].isin(static_pids)]

        # Shenzhen has no separate cervical length file; CL is in lab data
        dynamic_df = lab_sub.copy()

        # Aggregate same-day measurements
        non_agg_cols = ['PID', '报告时间']
        agg_cols = [c for c in dynamic_df.columns if c not in non_agg_cols]
        dynamic_df = dynamic_df.groupby(non_agg_cols, as_index=False)[agg_cols].mean()

        # Real-time age is already provided as MRA in the Shenzhen lab data
        # Filter out records with negative age
        if 'MRA' in dynamic_df.columns:
            dynamic_df = dynamic_df[dynamic_df['MRA'] >= 0]

        # Trim records after delivery date
        dynamic_df = trim_after_delivery(dynamic_df, df_static)

        logger.info(f"Merged dynamic data: {len(dynamic_df)} records, "
                    f"{dynamic_df['PID'].nunique()} patients")
        logger.info(f"Dynamic features present: {[f for f in DYNAMIC_FEATURE_LIST if f in dynamic_df.columns]}")

        # Filter to patients with both dynamic and static data
        dynamic_pids = set(dynamic_df['PID'])
        df_static = df_static[df_static['PID'].isin(dynamic_pids)]
        label_df = label_df[label_df.index.isin(dynamic_pids)]

        logger.info(f"Final Shenzhen {task} cohort: {len(dynamic_pids)} patients, "
                    f"{len(dynamic_df)} dynamic records")

        # --- Final model-view processing ---
        output_base = Path(f"datasets/datasets/Obstetrics_{task}/test_prospective_shenzhen/{date}")
        output_base.mkdir(parents=True, exist_ok=True)

        logger.info("\n--- Final model view ---")
        process_validation_view(
            dynamic_df, df_static, label_df,
            task, "final", output_base, logger,
        )

        logger.info(f"\nTask B ({task}) complete. Output: {output_base}")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Preprocess prospective validation data (Task A & B)"
    )
    parser.add_argument(
        "--task", type=str, choices=["A", "B", "all"], default="all",
        help="Which task to run: A (PUTH), B (Shenzhen), or all (default)"
    )

    args = parser.parse_args()

    if args.task in ("A", "all"):
        process_puth_prospective()

    if args.task in ("B", "all"):
        process_shenzhen_prospective()

    print("\nProspective preprocessing complete.")
