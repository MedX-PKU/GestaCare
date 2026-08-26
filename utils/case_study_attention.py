import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from utils.case_study_logger import get_case_study_logger
from utils.figure_paths import build_case_study_figure_dir, sanitize_path_part
from utils.set_font import AXIS_LABEL_FONT_SIZE, DEFAULT_FONT_SIZE, TICK_LABEL_FONT_SIZE, set_font


FIGURE_DPI = 300
SINGLE_PATIENT_FONT_OFFSET = 2
SINGLE_PATIENT_DEFAULT_FONT_SIZE = DEFAULT_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET
SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE = AXIS_LABEL_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET
SINGLE_PATIENT_TICK_LABEL_FONT_SIZE = TICK_LABEL_FONT_SIZE + SINGLE_PATIENT_FONT_OFFSET


def _enlarge_heatmap_colorbar(ax):
    if not ax.collections:
        return
    colorbar = ax.collections[0].colorbar
    if colorbar is None:
        return
    colorbar.ax.yaxis.label.set_size(SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE)
    colorbar.ax.tick_params(labelsize=SINGLE_PATIENT_TICK_LABEL_FONT_SIZE)


def plot_feature_attention_heatmap(
    attention_matrix, # Shape: (time step, number of features)
    time_labels,
    feature_names,    # [New]: Requires feature name list
    patient_id_str,
    current_time_step_id,
    config,
    output_dir=None
):
    """
    【新函数】: 绘制并保存在单个时间点计算出的特征注意力热力图 (Time vs Feature)。
    """
    set_font()
    logger = get_case_study_logger(config, 'feature_attention')
    if not isinstance(attention_matrix, torch.Tensor) or attention_matrix.ndim != 2:
        logger.info(f"警告: 无效的特征注意力矩阵 (时间点: {current_time_step_id})。跳过绘图。")
        return

    seq_len, num_features = attention_matrix.shape

    # Format time label
    time_tick_labels = [label.strftime('%Y-%m-%d') if isinstance(label, pd.Timestamp) else str(label) for label in time_labels]

    fig, ax = plt.subplots(figsize=(16, 10)) # Dimensions may need to be adjusted based on number of features

    sns.heatmap(
        attention_matrix.T.cpu().numpy(), # Transpose the matrix so that features are on the Y axis and time is on the X axis
        xticklabels=time_tick_labels,
        yticklabels=feature_names,
        cmap='viridis',
        cbar_kws={'label': 'Attention Weight'},
        ax=ax
    )
    _enlarge_heatmap_colorbar(ax)

    ax.set_title(
        f'Feature Attention for Patient {patient_id_str} at "{current_time_step_id}"\n'
        f'Model: {config.get("model")}, Fold: {config.get("fold")}, Task: {config["task"]}',
        fontsize=SINGLE_PATIENT_DEFAULT_FONT_SIZE,
    )
    ax.set_xlabel('Follow-up Time Step', fontsize=SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel('Input Feature', fontsize=SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE)
    ax.tick_params(axis='both', which='major', labelsize=SINGLE_PATIENT_TICK_LABEL_FONT_SIZE)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(fontsize=SINGLE_PATIENT_DEFAULT_FONT_SIZE)
    plt.tight_layout()

    plots_dir = build_case_study_figure_dir(config, 'feature_attention')
    safe_time_step_id = str(current_time_step_id).replace(":", "-").replace(" ", "_")
    plot_filename = plots_dir / f'patient_{sanitize_path_part(patient_id_str)}_FEATURE_attention_at_{sanitize_path_part(safe_time_step_id)}.pdf'

    fig.savefig(plot_filename, dpi=FIGURE_DPI, bbox_inches='tight')
    logger.info(f"【特征注意力图】已保存至: {plot_filename}")
    plt.close(fig)


def plot_temporal_attention_heatmap(
    attention_matrix, # Shape: (timestep, timestep)
    time_labels,
    patient_id_str,
    current_time_step_id,
    config,
    output_dir=None
):
    """
    【重命名后的函数】: 绘制并保存在单个时间点计算出的时间自注意力热力图 (Time vs Time)。
    """
    set_font()
    logger = get_case_study_logger(config, 'temporal_attention')
    # (This function logic is exactly the same as the previous version of plot_attention_heatmap)
    if not isinstance(attention_matrix, torch.Tensor) or attention_matrix.ndim != 2:
        logger.info(f"警告: 无效的时间注意力矩阵 (时间点: {current_time_step_id})。跳过绘图。")
        return

    seq_len = attention_matrix.size(0)
    # Make sure the time tag list length matches the matrix dimensions
    if len(time_labels) != seq_len:
        logger.info(f"警告: 时间标签数量 ({len(time_labels)}) 与注意力矩阵维度 ({seq_len}) 不匹配。使用索引作为标签。")
        tick_labels = list(range(seq_len))
    else:
        # If it is a Timestamp object, format it into a more readable string
        tick_labels = [label.strftime('%Y-%m-%d') if isinstance(label, pd.Timestamp) else str(label) for label in time_labels]

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        attention_matrix.cpu().numpy(),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cmap='plasma', # Use different color palettes to differentiate
        annot=False, # If the sequence is very long, it is not recommended to turn on labeling
        cbar_kws={'label': 'Attention Weight'},
        ax=ax
    )
    _enlarge_heatmap_colorbar(ax)

    ax.set_title(
        f'Temporal Self-Attention for Patient {patient_id_str} at "{current_time_step_id}"\n'
        f'Model: {config.get("model")}, Fold: {config.get("fold")}',
        fontsize=SINGLE_PATIENT_DEFAULT_FONT_SIZE,
    )
    ax.set_xlabel('Key (Past Time Step)', fontsize=SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel('Query (Current Representation)', fontsize=SINGLE_PATIENT_AXIS_LABEL_FONT_SIZE)
    ax.tick_params(axis='both', which='major', labelsize=SINGLE_PATIENT_TICK_LABEL_FONT_SIZE)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    plots_dir = build_case_study_figure_dir(config, 'temporal_attention')
    safe_time_step_id = str(current_time_step_id).replace(":", "-").replace(" ", "_")
    plot_filename = plots_dir / f'patient_{sanitize_path_part(patient_id_str)}_TEMPORAL_attention_at_{sanitize_path_part(safe_time_step_id)}.pdf'

    fig.savefig(plot_filename, dpi=FIGURE_DPI, bbox_inches='tight')
    logger.info(f"【时间注意力图】已保存至: {plot_filename}")
    plt.close(fig)
