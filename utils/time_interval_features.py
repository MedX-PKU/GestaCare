"""Utilities for generating elapsed-time features for dynamic records."""

import pandas as pd


MISSING_TIME_INTERVAL = 1e9


def create_time_interval_dataframe(
    df_dynamic,
    feature_columns=None,
    patient_id_col="PID",
    report_time_col="报告时间",
    missing_interval=MISSING_TIME_INTERVAL,
):
    """
    Create per-feature elapsed-time intervals for longitudinal dynamic records.

    For each patient, this builds a T by D table where T is the number of
    follow-up records and D is the number of dynamic features. For each feature:
    if the current follow-up has an observed value, append 0. If the current
    value is missing at the first follow-up, append missing_interval. If a
    previous value is still missing, keep missing_interval. Otherwise, add the
    day interval from the previous follow-up to the previous interval value.
    """
    required_columns = [patient_id_col, report_time_col]
    missing_columns = [col for col in required_columns if col not in df_dynamic.columns]
    if missing_columns:
        raise ValueError(f"df_dynamic is missing required columns: {missing_columns}")

    if feature_columns is None:
        feature_columns = [
            col for col in df_dynamic.columns
            if col not in {patient_id_col, report_time_col, "LOS"}
        ]
    else:
        feature_columns = list(feature_columns)

    missing_feature_columns = [col for col in feature_columns if col not in df_dynamic.columns]
    if missing_feature_columns:
        raise ValueError(f"df_dynamic is missing feature columns: {missing_feature_columns}")

    df = df_dynamic[[patient_id_col, report_time_col, *feature_columns]].copy()
    df[report_time_col] = pd.to_datetime(df[report_time_col], errors="coerce")
    df = df.sort_values([patient_id_col, report_time_col]).reset_index(drop=True)

    time_interval_columns = [[] for _ in range(len(feature_columns))]
    for _, patient_df in df.groupby(by=patient_id_col):
        # Build a T by D interval table for each patient.
        patient_df = patient_df.reset_index(drop=True)

        for row_idx in range(len(patient_df)):
            for col_idx, feature_col in enumerate(feature_columns):
                # Observed feature values reset the elapsed interval to 0.
                if not pd.isna(patient_df.iloc[row_idx][feature_col]):
                    time_interval_columns[col_idx].append(0)
                    continue

                # First-record missing values, or features never observed so far,
                # use a large sentinel value to mark persistent missingness.
                if row_idx == 0 or time_interval_columns[col_idx][-1] == missing_interval:
                    time_interval_columns[col_idx].append(missing_interval)
                    continue

                # Otherwise, -1 points to the latest interval already appended
                # for this same feature, so it corresponds to the previous
                # chronological follow-up record after sorting above.
                current_time = patient_df.iloc[row_idx][report_time_col]
                previous_time = patient_df.iloc[row_idx - 1][report_time_col]
                delta_days = (current_time - previous_time).days
                time_interval_columns[col_idx].append(delta_days + time_interval_columns[col_idx][-1])

    return pd.DataFrame(dict(zip(feature_columns, time_interval_columns)))
