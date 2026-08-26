import logging

import matplotlib.pyplot as plt
import matplotlib.table
import numpy as np
import pandas as pd
from scipy import stats

from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.set_font import DEFAULT_FONT_SIZE, FONT_NAME, FONT_STYLE, FONT_WEIGHT, set_font


def create_dynamic_visit_stats_table_fixed(df_input, label_df=None, logger=None, dataset=None, log_path=None):
    """
    Calculate statistics for dynamic visit records and render a summary table.

    Args:
        df_input (pd.DataFrame): Patient data. Required columns are 'PID',
            '实时年龄', and '报告时间'. The '报告时间' column should be datetime-like.
        label_df (pd.DataFrame, optional): Label data containing 'PID' and
            'sptb_1_1'.
        logger (logging.Logger, optional): Logger used for analysis output.
        dataset (str, optional): Dataset label used for figure titles and paths.
        log_path (str or Path, optional): Base log path used to save generated figures.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    if dataset is None:
        dataset = "twin" if "twin" in str(df_input).lower() else "solo"
    dataset_folder = normalize_dataset_folder(dataset)

    df = df_input.copy()  # Work on a copy.

    # --- Step 1: Preprocess and sort the data. ---
    # Ensure that '报告时间' is datetime-like.
    if '报告时间' in df.columns:
        df['报告时间'] = pd.to_datetime(df['报告时间'])
    else:
        logger.info("Warning: '报告时间' was not found; searching for another time column...")
        time_cols = [col for col in df.columns if '时间' in col or '日期' in col]
        if time_cols:
            logger.info(f"Found time-related columns: {time_cols}")
            df['报告时间'] = pd.to_datetime(df[time_cols[0]])
        else:
            logger.info("Error: no time-related column was found.")
            return

    df = df.sort_values(by=['PID', '报告时间']).reset_index(drop=True)

    # --- Step 2: Calculate patient-level metrics. ---
    patient_level_metrics = []
    all_visit_intervals_months = []  # Collect all visit intervals across patients.

    for pid, group in df.groupby('PID'):
        # Use the age recorded at the first visit for each patient.
        age_at_first_record = group['MRA'].iloc[0] if not group.empty else np.nan

        num_visits = len(group)

        # Follow-up duration in years.
        first_report_time = group['报告时间'].min()
        last_report_time = group['报告时间'].max()
        follow_up_duration_years = (last_report_time - first_report_time).days / 365.25 if num_visits > 1 else 0.0

        # Visit intervals in months.
        if num_visits > 1:
            visit_intervals_for_patient = (group['报告时间'].diff().dropna().dt.days / (365.25 / 12)).tolist()
            all_visit_intervals_months.extend(visit_intervals_for_patient)

        patient_level_metrics.append({
            'PID': pid,
            'age_for_stats': age_at_first_record,
            'visit_count': num_visits,
            'follow_up_years': follow_up_duration_years
        })

    df_patient_summary = pd.DataFrame(patient_level_metrics)
    s_all_visit_intervals = pd.Series(all_visit_intervals_months, dtype=float) if all_visit_intervals_months else pd.Series(dtype=float)

    # Add delivery outcomes for P value calculation.
    preterm_group = None
    term_group = None

    if label_df is not None:
        logger.info("=== Dynamic follow-up statistics with P values ===\n")
        # Add one delivery outcome for each patient.
        label_info = label_df.groupby('PID')['sptb_1_1'].first().reset_index()
        label_info['delivery_outcome'] = label_info['sptb_1_1'].astype(str).str.contains('早产').apply(
            lambda x: 'Preterm birth' if x else 'Term delivery'
        )
        df_patient_summary = pd.merge(df_patient_summary, label_info[['PID', 'delivery_outcome']], on='PID', how='left')

        # Split patients into groups for P value calculation.
        preterm_group = df_patient_summary[df_patient_summary['delivery_outcome'] == 'Preterm birth']
        term_group = df_patient_summary[df_patient_summary['delivery_outcome'] == 'Term delivery']

        logger.info(f"Total patients: {len(df_patient_summary)}")
        logger.info(f"Preterm birth patients: {len(preterm_group)} ({len(preterm_group)/len(df_patient_summary)*100:.2f}%)")
        logger.info(f"Term delivery patients: {len(term_group)} ({len(term_group)/len(df_patient_summary)*100:.2f}%)")
        logger.info("-" * 50)
    else:
        logger.info("=== Dynamic follow-up descriptive statistics ===\n")
        logger.info(f"Total patients: {len(df_patient_summary)}")
        logger.info("-" * 50)

    # --- Step 3: Summarize statistics. ---
    stats_results_list = []

    # Define the metrics, source series, and display formats.
    metrics_to_calculate = [
        {'key': 'age', 'name': 'Age (years)', 'series': df_patient_summary['age_for_stats'].dropna(), 'fmt': "{:.2f}", 'std_fmt': "{:.2f}"},
        {'key': 'visit_count', 'name': 'Number of visits', 'series': df_patient_summary['visit_count'].dropna(), 'fmt': "{:.0f}", 'std_fmt': "{:.2f}"},
        {'key': 'follow_up_years', 'name': 'Follow-up duration (years)', 'series': df_patient_summary['follow_up_years'].dropna(), 'fmt': "{:.2f}", 'std_fmt': "{:.2f}"},
        {'key': 'visit_interval_months', 'name': 'Visit interval (months)', 'series': s_all_visit_intervals.dropna(), 'fmt': "{:.2f}", 'std_fmt': "{:.2f}"}
    ]

    for metric_info in metrics_to_calculate:
        metric_key = metric_info['key']
        s = metric_info['series']
        name = metric_info['name']
        fmt = metric_info['fmt']
        std_fmt = metric_info['std_fmt']

        if not s.empty:
            # Keep visit-count means with two decimals while keeping medians and extrema as integers.
            if metric_key == 'visit_count':
                mean_val = f"{s.mean():.2f}"
                median_val = fmt.format(s.median())
                max_val = fmt.format(s.max())
                min_val = fmt.format(s.min())
                std_val = std_fmt.format(s.std())
            else:
                mean_val = fmt.format(s.mean())
                median_val = fmt.format(s.median())
                max_val = fmt.format(s.max())
                min_val = fmt.format(s.min())
                std_val = std_fmt.format(s.std())

            # Calculate the P value when labels are available.
            p_value = np.nan
            if label_df is not None and preterm_group is not None and term_group is not None and len(preterm_group) > 0 and len(term_group) > 0:
                try:
                    # Select the appropriate group-level data for each metric.
                    preterm_data = pd.Series(dtype=float)
                    term_data = pd.Series(dtype=float)

                    if metric_key == 'age':
                        preterm_data = preterm_group['age_for_stats'].dropna()
                        term_data = term_group['age_for_stats'].dropna()
                    elif metric_key == 'visit_count':
                        preterm_data = preterm_group['visit_count'].dropna()
                        term_data = term_group['visit_count'].dropna()
                    elif metric_key == 'follow_up_years':
                        preterm_data = preterm_group['follow_up_years'].dropna()
                        term_data = term_group['follow_up_years'].dropna()
                    elif metric_key == 'visit_interval_months':
                        # Visit intervals must be recalculated separately for each outcome group.
                        preterm_pids = preterm_group['PID'].tolist()
                        term_pids = term_group['PID'].tolist()

                        preterm_intervals = []
                        term_intervals = []

                        for pid, group in df.groupby('PID'):
                            if len(group) > 1:
                                intervals = (group['报告时间'].diff().dropna().dt.days / (365.25 / 12)).tolist()
                                if pid in preterm_pids:
                                    preterm_intervals.extend(intervals)
                                elif pid in term_pids:
                                    term_intervals.extend(intervals)

                        preterm_data = pd.Series(preterm_intervals, dtype=float)
                        term_data = pd.Series(term_intervals, dtype=float)

                    if len(preterm_data) > 0 and len(term_data) > 0:
                        # Use an independent-samples t-test.
                        t_stat, p_value = stats.ttest_ind(preterm_data, term_data)

                        logger.info(f"{name}:")
                        logger.info(f"  Preterm birth group: mean={preterm_data.mean():.3f}, SD={preterm_data.std():.3f}, n={len(preterm_data)}")
                        logger.info(f"  Term delivery group: mean={term_data.mean():.3f}, SD={term_data.std():.3f}, n={len(term_data)}")
                        logger.info(f"  t-test: t={t_stat:.4f}, p={p_value:.4f}")
                        logger.info(f"  Difference is {'significant' if p_value < 0.05 else 'not significant'} (p{'<0.05' if p_value < 0.05 else '>=0.05'})")
                        logger.info("-" * 30)

                except Exception as p_value_error:
                    logger.info(f"Error calculating the P value for {name}: {p_value_error}")
                    p_value = np.nan

            # Add the P value to the result table.
            p_str = f"{p_value:.4f}" if not np.isnan(p_value) else "-"

            stats_results_list.append({
                'metric': name,
                'mean': mean_val,
                'median': median_val,
                'maximum': max_val,
                'minimum': min_val,
                'standard_deviation': std_val,
                'p_value': p_str
            })
        else:
            stats_results_list.append({
                'metric': name, 'mean': "N/A", 'median': "N/A", 'maximum': "N/A",
                'minimum': "N/A", 'standard_deviation': "N/A", 'p_value': "-"
            })

    # --- Step 4: Render the table. ---
    table_cell_text_data = []
    row_labels_for_table = []
    for res_dict in stats_results_list:
        row_labels_for_table.append(res_dict['metric'])
        table_cell_text_data.append([res_dict['mean'], res_dict['median'], res_dict['maximum'],
                                    res_dict['minimum'], res_dict['standard_deviation'], res_dict['p_value']])

    column_labels_for_table = ["Mean", "Median", "Maximum", "Minimum", "SD", "P value"]

    set_font()
    fig_height = 2.0 + len(row_labels_for_table) * 0.5
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis('off')

    # Adjust the title according to the dataset type.
    if dataset_folder == "twin":
        dataset_label = "PUTH obstetrics twin dataset"
    else:
        dataset_label = "PUTH obstetrics singleton dataset"

    analysis_label = "with P value analysis" if label_df is not None else "descriptive statistics"
    title_str = f"Dynamic visit statistics for the {dataset_label} ({analysis_label})"

    fig.text(
        0.5,
        0.95,
        title_str,
        ha='center',
        va='center',
        fontsize=DEFAULT_FONT_SIZE,
        fontfamily=FONT_NAME,
        fontstyle=FONT_STYLE,
        fontweight=FONT_WEIGHT,
    )

    table_object = ax.table(cellText=table_cell_text_data,
                            colLabels=column_labels_for_table,
                            rowLabels=row_labels_for_table,
                            loc='center',
                            cellLoc='center',
                            colWidths=[0.15, 0.15, 0.15, 0.15, 0.15, 0.15])

    table_object.auto_set_font_size(False)
    table_object.set_fontsize(DEFAULT_FONT_SIZE)
    table_object.scale(1, 1.8)

    # Adjust table styles.
    all_cells = table_object.get_celld()
    line_thickness_uniform = 1.5

    for (r_idx_cell, c_idx_cell), current_cell in all_cells.items():
        if not isinstance(current_cell, matplotlib.table.Cell):
            continue

        current_cell.set_edgecolor('black')
        current_cell.set_linewidth(line_thickness_uniform)
        current_cell.set_text_props(
            ha='center',
            va='center',
            fontfamily=FONT_NAME,
            fontstyle=FONT_STYLE,
            fontweight=FONT_WEIGHT,
            fontsize=DEFAULT_FONT_SIZE,
        )

        if r_idx_cell == 0:
            current_cell.set_facecolor('#f0f0f0')

        # Highlight significant and non-significant P value cells.
        data_row_idx = r_idx_cell - 1
        if c_idx_cell == 5 and 0 <= data_row_idx < len(table_cell_text_data):
            cell_p_str = table_cell_text_data[data_row_idx][5]
            if cell_p_str != "-":
                try:
                    p_val = float(cell_p_str)
                    if p_val < 0.05:
                        current_cell.set_facecolor('#ffcccc')
                    else:
                        current_cell.set_facecolor('#f0f8ff')
                except ValueError:
                    pass

    plt.subplots_adjust(left=0.05, bottom=0.05, right=0.95, top=0.85)

    figure_save_dir = build_figure_save_dir(log_path, "dynamic_visit_stats_table")
    if figure_save_dir is not None:
        figure_path = figure_save_dir / f"{dataset_folder}_dynamic_visit_stats_table.pdf"
        fig.savefig(figure_path, bbox_inches="tight")
        logger.info(f"Dynamic visit statistics table figure saved to: {figure_path}")

    plt.close(fig)

    # Print a statistical summary.
    if label_df is not None:
        logger.info("\n=== Statistical summary ===")
        significant_factors = []
        for res_dict in stats_results_list:
            p_str = res_dict['p_value']
            if p_str != "-":
                try:
                    p_val = float(p_str)
                    if p_val < 0.05:
                        significant_factors.append(res_dict['metric'])
                except ValueError:
                    pass

        if significant_factors:
            logger.info(f"Metrics with significant differences: {', '.join(significant_factors)}")
        else:
            logger.info("No metrics showed significant differences.")
