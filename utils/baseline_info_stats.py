import logging

import matplotlib.pyplot as plt
import matplotlib.table
import numpy as np
import pandas as pd
from scipy import stats

from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.set_font import DEFAULT_FONT_SIZE, FONT_NAME, FONT_STYLE, FONT_WEIGHT, set_font


def create_delivery_baseline_table(df_input, dataset, logger=None, log_path=None):
    """
    根据输入的DataFrame创建分娩相关的静态基线信息表。
    增加了妊娠期糖尿病和妊娠期高血压分析指标。

    参数:
    df_input (pd.DataFrame): 包含患者数据的DataFrame，
                             必需列: 'PID', '个人史_早产史', '个人史_剖宫产史',
                                     '孕前糖尿病', '妊娠期糖尿病', '妊娠期高血压', 'sptb_1_1'
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    dataset_folder = normalize_dataset_folder(dataset)
    dataset_label = "twin" if dataset_folder == "twin" else "singleton"

    df = df_input.copy()  # work on a copy

    # --- Step 1: Data preprocessing - define one status for each PID ---
    # 1.1 Create the delivery outcome column
    df['分娩结局'] = df['sptb_1_1'].astype(str).str.contains('早产').apply(lambda x: '早产' if x else '正常分娩')

    # 1.2 Aggregate information for each PID
    df_unique_patients = df.groupby('PID').agg(
        个人史_早产史_agg=('个人史_早产史', 'first'),
        个人史_剖宫产史_agg=('个人史_剖宫产史', 'first'),
        孕前糖尿病_agg=('孕前糖尿病', 'first'),
        妊娠期糖尿病_agg=('妊娠期糖尿病', 'first'),
        妊娠期高血压_agg=('妊娠期高血压', 'first'),
        分娩结局_agg=('分娩结局', 'first'),
    ).reset_index()

    # --- Step 2: Calculate and populate table metrics ---
    table_rows_definition = [
        {'name': '患者', 'filter_condition': None},
        {'name': '早产史', 'filter_condition': (df_unique_patients['个人史_早产史_agg'] == 1)},
        {'name': '剖宫产史', 'filter_condition': (df_unique_patients['个人史_剖宫产史_agg'] == 1)},
        {'name': '糖尿病', 'filter_condition': (df_unique_patients['孕前糖尿病_agg'] == 1)},
        {'name': '妊娠期糖尿病', 'filter_condition': (df_unique_patients['妊娠期糖尿病_agg'] == 1)},
        {'name': '妊娠期高血压', 'filter_condition': (df_unique_patients['妊娠期高血压_agg'] == 1)},
    ]

    final_table_data = []
    row_labels_text = []
    table_row_label_map = {
        '患者': 'Patients',
        '早产史': 'History of preterm birth',
        '剖宫产史': 'History of cesarean delivery',
        '糖尿病': 'Pregestational diabetes',
        '妊娠期糖尿病': 'Gestational diabetes mellitus',
        '妊娠期高血压': 'Gestational hypertension',
    }
    p_values = []  # store p-values

    # Calculate overall preterm and term birth groups
    preterm_group = df_unique_patients[df_unique_patients['分娩结局_agg'] == '早产']
    normal_group = df_unique_patients[df_unique_patients['分娩结局_agg'] == '正常分娩']

    logger.info(f"=== {dataset_label}基线信息统计分析 ===\n")

    for row_def in table_rows_definition:
        category_name = row_def['name']
        row_labels_text.append(table_row_label_map.get(category_name, category_name))

        if row_def['filter_condition'] is not None:
            df_category = df_unique_patients[row_def['filter_condition']]
        else:  # the patient row includes all unique patients
            df_category = df_unique_patients

        total_count = len(df_category)

        if total_count == 0:
            preterm_birth_str = "0(0.00%)"
            normal_birth_str = "0(0.00%)"
            p_value = np.nan
        else:
            preterm_birth_count = len(df_category[df_category['分娩结局_agg'] == '早产'])
            normal_birth_count = total_count - preterm_birth_count  # term births = total - preterm births

            preterm_percent = (preterm_birth_count / total_count) * 100
            normal_percent = (normal_birth_count / total_count) * 100

            preterm_birth_str = f"{preterm_birth_count}({preterm_percent:.2f}%)"
            normal_birth_str = f"{normal_birth_count}({normal_percent:.2f}%)"

            # Calculate p-values except for the patient row
            if category_name != '患者':
                # Get the feature column name
                feature_mapping = {
                    '早产史': '个人史_早产史_agg',
                    '剖宫产史': '个人史_剖宫产史_agg',
                    '糖尿病': '孕前糖尿病_agg',
                    '妊娠期糖尿病': '妊娠期糖尿病_agg',
                    '妊娠期高血压': '妊娠期高血压_agg'
                }

                feature_col = feature_mapping.get(category_name)

                if feature_col:
                    # Build the contingency table
                    contingency_table = pd.crosstab(
                        df_unique_patients[feature_col], 
                        df_unique_patients['分娩结局_agg'],
                        margins=False
                    )

                    # Run the chi-square test
                    try:
                        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

                        # Use Fisher's exact test when expected frequencies are too small
                        if (expected < 5).any():
                            odds_ratio, p_value = stats.fisher_exact(contingency_table)
                            test_method = "Fisher精确检验"
                        else:
                            test_method = "卡方检验"

                        logger.info(f"{category_name} - {test_method}: p = {p_value:.4f}")

                        # Print the contingency table
                        logger.info(f"{category_name}列联表:")
                        logger.info(contingency_table)
                        logger.info(f"{category_name}差异{'显著' if p_value < 0.05 else '不显著'} (p{'<0.05' if p_value < 0.05 else '≥0.05'})")
                        logger.info("-" * 40)

                    except Exception as e:
                        logger.info(f"计算{category_name}的p值时出错: {e}")
                        p_value = np.nan
                else:
                    p_value = np.nan
            else:
                p_value = np.nan

        p_values.append(p_value)

        # Add the p-value to the table data
        if not np.isnan(p_value):
            p_str = f"p={p_value:.4f}"
        else:
            p_str = "-"

        # Show only counts in the total column, without percentages
        final_table_data.append([str(total_count), preterm_birth_str, normal_birth_str, p_str])

    # --- Step 3: Generate the Matplotlib table ---
    set_font()
    column_labels_text = ["Total", "Preterm birth", "Term delivery", "P value"]
    fig_height = 2.5 + len(row_labels_text) * 0.5  # adjust figure height for additional rows
    fig, ax = plt.subplots(figsize=(12, fig_height))  # increase width slightly for more content
    ax.axis('off')

    # Table title
    title_text = f"Static baseline information of {dataset_label} pregnancies in the Department of Obstetrics, Peking University Third Hospital, including analysis of gestational diseases"
    fig.text(
        0.5,
        0.95,
        title_text,
        ha='center',
        va='center',
        fontsize=DEFAULT_FONT_SIZE,
        fontfamily=FONT_NAME,
        fontstyle=FONT_STYLE,
        fontweight=FONT_WEIGHT,
    )

    table = ax.table(cellText=final_table_data,
                     colLabels=column_labels_text,
                     rowLabels=row_labels_text,
                     loc='center',
                     cellLoc='center',
                     colWidths=[0.15, 0.25, 0.25, 0.2])

    table.auto_set_font_size(False)
    table.set_fontsize(DEFAULT_FONT_SIZE)
    table.scale(1, 1.8)  # adjust row height

    # --- Table styling ---
    cells_dict = table.get_celld()
    num_cols = len(column_labels_text)
    num_rows_data = len(row_labels_text)

    uniform_line_thickness = 1.5

    for r_idx in range(-1, num_rows_data): # -1 for header
        for c_idx in range(-1, num_cols): # -1 for row label
            cell_key = (r_idx, c_idx)
            cell = cells_dict.get(cell_key)

            if not cell: continue
            if not isinstance(cell, matplotlib.table.Cell):
                continue

            cell.set_edgecolor('black')
            cell.set_text_props(
                ha='center',
                va='center',
                fontfamily=FONT_NAME,
                fontstyle=FONT_STYLE,
                fontweight=FONT_WEIGHT,
                fontsize=DEFAULT_FONT_SIZE,
            )

            if hasattr(cell, '_edges') and isinstance(cell._edges, dict):
                try:
                    for edge_key in ['T', 'B', 'L', 'R']:
                        edge = cell._edges.get(edge_key)
                        if edge and hasattr(edge, 'set_linewidth'):
                            edge.set_linewidth(uniform_line_thickness)

                    if r_idx == -1:  # column headers
                        cell.set_text_props(fontweight=FONT_WEIGHT)
                        cell.set_facecolor('#f0f0f0')  # light gray background

                    # Apply special formatting to the p-value column
                    if c_idx == 3 and r_idx >= 0:  # p-value column
                        p_val = p_values[r_idx]
                        if not np.isnan(p_val) and p_val < 0.05:
                            cell.set_facecolor('#ffcccc')  # light red background for significant results
                        elif not np.isnan(p_val):
                            cell.set_facecolor('#f0f8ff')  # light blue background for non-significant results

                except Exception as e_style:
                    pass

    plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.85)

    figure_save_dir = build_figure_save_dir(log_path, "baseline_info_stats")
    if figure_save_dir is not None:
        figure_path = figure_save_dir / f"{dataset_folder}_baseline_info_stats.pdf"
        fig.savefig(figure_path, bbox_inches="tight")
        logger.info(f"Baseline information statistics figure saved to: {figure_path}")

    plt.close(fig)

    # --- Print statistical summary ---
    logger.info("\n=== 统计摘要 ===")
    logger.info(f"总患者数: {len(df_unique_patients)}")
    logger.info(f"早产患者数: {len(preterm_group)} ({len(preterm_group)/len(df_unique_patients)*100:.2f}%)")
    logger.info(f"正常分娩患者数: {len(normal_group)} ({len(normal_group)/len(df_unique_patients)*100:.2f}%)")

    # Analyze the distribution of each factor
    logger.info("\n=== 各因素分布情况 ===")
    factor_stats = []
    for i, row_def in enumerate(table_rows_definition[1:], 1):  # skip the patient row
        category_name = row_def['name']
        if row_def['filter_condition'] is not None:
            positive_count = len(df_unique_patients[row_def['filter_condition']])
            total_count = len(df_unique_patients)
            percentage = positive_count / total_count * 100
            p_val = p_values[i]

            factor_stats.append({
                '因素': category_name,
                '阳性例数': positive_count,
                '总例数': total_count,
                '阳性率(%)': f"{percentage:.2f}",
                'P值': f"{p_val:.4f}" if not np.isnan(p_val) else "N/A",
                '统计学意义': "显著" if not np.isnan(p_val) and p_val < 0.05 else "不显著"
            })

            p_value_str = f"{p_val:.4f}" if not np.isnan(p_val) else "N/A"
            logger.info(f"{category_name}: {positive_count}/{total_count} ({percentage:.2f}%) - p={p_value_str}")

    # Identify significantly associated factors
    significant_factors = []
    for i, (row_def, p_val) in enumerate(zip(table_rows_definition[1:], p_values[1:])):
        if not np.isnan(p_val) and p_val < 0.05:
            significant_factors.append(row_def['name'])

    logger.info(f"\n=== 结论 ===")
    if significant_factors:
        logger.info(f"与{dataset_label}早产显著相关的因素: {', '.join(significant_factors)}")
    else:
        logger.info(f"暂无与{dataset_label}早产显著相关的因素")

    return pd.DataFrame(factor_stats) if factor_stats else None
