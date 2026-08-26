import math

import matplotlib.pyplot as plt
import pandas as pd

from utils.case_study_logger import get_case_study_logger
from utils.figure_paths import build_case_study_figure_dir, sanitize_path_part
from utils.set_font import AXIS_LABEL_FONT_SIZE, DEFAULT_FONT_SIZE, TICK_LABEL_FONT_SIZE, set_font


FIGURE_DPI = 300
SINGLE_PATIENT_FONT_OFFSET = 2
SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE = AXIS_LABEL_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET
SINGLE_PATIENT_TICK_LABEL_FONT_SIZE = TICK_LABEL_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET
SINGLE_PATIENT_LEGEND_FONT_SIZE = DEFAULT_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET


def plot_combined_case_study(
    patient_id_str,
    patient_outcome_label,
    config,
    time_identifiers,
    classification_predictions,
    regression_predictions,
    actual_event_time_identifier,
    final_risk_threshold_to_use,
    clf_calib_display,
    reg_calib_display,
    output_dir=None,
    actual_event_week_val=None,
):
    """
    专门用于从缓存数据生成最终组合图的函数。
    """
    set_font()
    logger = get_case_study_logger(config, 'combined_case_study')
    logger.info("--- 开始绘制组合图 ---")

    AXIS_TITLE_FONTSIZE = SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE
    TICK_LABEL_FONTSIZE = SINGLE_PATIENT_TICK_LABEL_FONT_SIZE
    LEGEND_FONTSIZE = SINGLE_PATIENT_LEGEND_FONT_SIZE

    # Decide whether to draw the corresponding part based on whether there is valid data
    plot_classification = any(p is not None and not math.isnan(p) for p in classification_predictions)
    plot_regression = any(v is not None and not math.isnan(v) for v in regression_predictions)

    if not plot_classification and not plot_regression:
        logger.info(f"没有足够的有效预测数据为患者 {patient_id_str} 生成图表。")
        return

    # Create a plot and main axis ax1
    fig, ax1 = plt.subplots(figsize=(16, 8))

    # --- Chart title ---
    title_parts = [
        f'患者 {patient_id_str} ({patient_outcome_label}) 组合任务预测',
        f'模型: {config.get("model", "N/A")}',
        f"分类任务 {clf_calib_display}, 回归任务 {reg_calib_display}".strip(),
        f'数据集: {config.get("dataset", "N/A")}, Fold: {config.get("fold", "N")}, Seed: {config.get("seed", "N")}'
    ]
    # fig.suptitle("\n".join(filter(None, title_parts)), fontsize=14)

    # Store legend handles and labels
    lines, labels = [], []

    # --- Plot classification probabilities ---
    if plot_classification:
        valid_clf_indices = [i for i, p in enumerate(classification_predictions) if p is not None and not math.isnan(p)]
        if valid_clf_indices:
            clf_times_to_plot = [time_identifiers[i] for i in valid_clf_indices]
            clf_probs_to_plot = [classification_predictions[i] for i in valid_clf_indices]
            clf_task_label = "Preterm Birth Risk"

            ax1.plot(clf_times_to_plot, clf_probs_to_plot, marker='o', linestyle='-', color='#0379ab', label=f'{clf_task_label} (Left Axis)')
            ax1.axhline(y=final_risk_threshold_to_use, color='darkorange', linestyle=':', linewidth=2, label=f'Risk Threshold ({final_risk_threshold_to_use*100:.0f}%)')

        # Modification: Increase y-axis title and scale font
        ax1.set_ylabel("Preterm Birth Prediction Probability", fontsize=AXIS_TITLE_FONTSIZE, color='#0379ab')
        ax1.tick_params(axis='y', labelcolor='#0379ab', labelsize=TICK_LABEL_FONTSIZE)
        ax1.set_ylim(-0.05, 1.05)

    # --- Plot regression values ​​---
    if plot_regression:
        ax2 = ax1.twinx() if plot_classification else ax1

        valid_reg_indices = [i for i, v in enumerate(regression_predictions) if v is not None and not math.isnan(v)]
        if valid_reg_indices:
            reg_times_to_plot = [time_identifiers[i] for i in valid_reg_indices]
            reg_values_to_plot = [regression_predictions[i] for i in valid_reg_indices]
            reg_task_label_base = "Remaining Gestational Weeks" if config['dataset'] in ["Obstetrics_solo", "Obstetrics_twin"] else "Time to Outcome"
            reg_label_suffix = '(Right Axis)' if plot_classification else '(Left Axis)'

            ax2.plot(reg_times_to_plot, reg_values_to_plot, marker='s', linestyle='--', color='#f09d20', label=f'{reg_task_label_base} {reg_label_suffix}')

        reg_unit = "(weeks)" if config['dataset'] in ['Obstetrics_solo', 'Obstetrics_twin'] else "(Days)"
        # Modification: Increase y-axis title and scale font
        ax2.set_ylabel(f"Time to Delivery {reg_unit}", fontsize=AXIS_TITLE_FONTSIZE, color='#f09d20')
        ax2.tick_params(axis='y', labelcolor='#f09d20', labelsize=TICK_LABEL_FONTSIZE)

    # --- Unified settings ---
    # Modification: Increase x-axis title and scale font
    ax1.set_xlabel("Gestational Week(weeks)", fontsize=AXIS_TITLE_FONTSIZE)
    ax1.tick_params(axis='x', labelsize=TICK_LABEL_FONTSIZE) # Uniformly set x-axis scale font
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 1. Get the legend handles and labels of all existing plots
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = [], []
    if 'ax2' in locals() and ax2 is not ax1:
        h2, l2 = ax2.get_legend_handles_labels()

    # 2. Draw the actual event time stamp and manually obtain its handle
    if actual_event_time_identifier:
        # axvline returns a list of Line2D objects, we take the first one
        event_line = ax1.axvline(
            x=actual_event_time_identifier,
            color='black',
            linestyle='--',
            linewidth=1.5,
            label=f'Gestational Week at Delivery:({f'{actual_event_time_identifier:.1f}'})'
        )
        # Add the event line's handle and label to our list
        h1.append(event_line)
        l1.append(event_line.get_label())

    # 3. Create a legend using the combined complete list
    # Modification: Adjust legend font size
    ax1.legend(handles=h1 + h2, labels=l1 + l2, loc='upper left', fontsize=LEGEND_FONTSIZE)

    # X-axis scale formatting
    if any(isinstance(ti, pd.Timestamp) for ti in time_identifiers):
        fig.autofmt_xdate(rotation=30, ha='right')
    else:
        # Modification: Unify settings in tick_params, but keep plt.xticks for fine control (like rotation here)
        plt.xticks(rotation=45, ha='right')

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plots_dir = build_case_study_figure_dir(config, 'combined_case_study')

    plot_filename = plots_dir / f'patient_{sanitize_path_part(patient_id_str)}_task_COMBINED_fold{config.get("fold", "N")}_seed{config.get("seed", "N")}.pdf'
    try:
        fig.savefig(plot_filename, dpi=FIGURE_DPI, bbox_inches='tight'); logger.info(f"组合图已保存至: {plot_filename}")
    except Exception as e_save: logger.info(f"保存组合图失败: {e_save}")
    plt.close(fig)
