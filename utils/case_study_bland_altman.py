import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from datasets.loader.unpad import unpad_y
from metrics import reverse_los
from utils.case_study_logger import get_case_study_logger
from utils.figure_paths import build_case_study_figure_dir, sanitize_path_part
from utils.set_font import AXIS_LABEL_FONT_SIZE, DEFAULT_FONT_SIZE, TICK_LABEL_FONT_SIZE, set_font


FIGURE_DPI = 300
BLAND_ALTMAN_DEFAULT_FONT_SIZE = DEFAULT_FONT_SIZE + 2
BLAND_ALTMAN_TICK_LABEL_FONT_SIZE = TICK_LABEL_FONT_SIZE + 2
BLAND_ALTMAN_AXIS_LABEL_FONT_SIZE = AXIS_LABEL_FONT_SIZE + 2


@torch.no_grad()
def collect_regression_data_for_bland_altman(pipeline, dataloader, device, logger=None):
    """遍历数据加载器，为所有患者的所有时间点收集真实的和预测的回归值及对应的孕周。"""
    logger = logger or get_case_study_logger()
    logger.info("--- 开始为Bland-Altman图收集回归数据 ---")
    pipeline.eval()
    pipeline.to(device)

    all_true_los, all_pred_los, all_preg_weeks = [], [], []

    for batch_idx, batch in enumerate(dataloader):
        # [Bug] Fix unpacking to include 8th element a`pregnant_week_dl`
        x_dl, x_static_dl, y_dl, lens_dl, _, mask_nan_dl, time_interval_dl, pregnant_week_dl = batch

        if x_dl.numel() == 0: continue # Skip empty batches

        x_dl, x_static_dl, y_dl, lens_dl, mask_nan_dl, time_interval_dl, pregnant_week_dl = \
            x_dl.to(device), x_static_dl.to(device), y_dl.to(device), lens_dl.to(device), \
            mask_nan_dl.to(device), time_interval_dl.to(device), pregnant_week_dl.to(device)

        # 1. Obtain the original regression output of the model
        raw_los_padded = pipeline._get_raw_regression_output_for_calibration(x_dl, x_static_dl, lens_dl, time_interval_dl)

        # 2. Apply calibration
        if getattr(pipeline, 'regression_calibrated', False):
            calibrated_los_padded = pipeline.regression_calibrator(raw_los_padded)
        else:
            calibrated_los_padded = raw_los_padded

        # 3. Unpad data
        # The true LOS value is in the second channel of y_dl
        true_los_padded = y_dl[..., 1].unsqueeze(-1)

        unpadded_pred_los, _, _ = unpad_y(calibrated_los_padded, y_dl, lens_dl, mask_nan_dl)
        unpadded_true_los, _, _ = unpad_y(true_los_padded, y_dl, lens_dl, mask_nan_dl)
        unpadded_preg_weeks, _, mask_unpadded = unpad_y(pregnant_week_dl.unsqueeze(-1), y_dl, lens_dl, mask_nan_dl)

        # 4. Filter valid data points (mask_unpadded == 0 means non-padded and non-nan)
        valid_mask = (mask_unpadded == 0)
        if valid_mask.sum() > 0:
            valid_pred_los = unpadded_pred_los[valid_mask]
            valid_true_los = unpadded_true_los[valid_mask]
            valid_preg_weeks = unpadded_preg_weeks[valid_mask]

            # 5. Denormalization
            los_info_cfg = pipeline.los_info
            if los_info_cfg:
                reversed_pred_los = reverse_los(valid_pred_los, los_info_cfg)
                reversed_true_los = reverse_los(valid_true_los, los_info_cfg)

                all_pred_los.append(reversed_pred_los.cpu())
                all_true_los.append(reversed_true_los.cpu())
                all_preg_weeks.append(valid_preg_weeks.cpu())

        if (batch_idx + 1) % 5 == 0:
            logger.info(f"  ...已处理 {batch_idx + 1}/{len(dataloader)} 个批次")

    if not all_pred_los:
        logger.info("❌ 未能收集到任何有效数据。")
        return None

    # 6. Summarize and create DataFrame
    final_df = pd.DataFrame({
        'true_los': torch.cat(all_true_los).numpy(),
        'pred_los': torch.cat(all_pred_los).numpy(),
        'week': torch.cat(all_preg_weeks).numpy()
    })
    logger.info(f"✅ 数据收集完成，共获得 {len(final_df)} 个有效数据点。")
    return final_df


def plot_bland_altman_and_scatter(true_values, predicted_values, analysis_description, config, logger=None):
    """
    Generates a scatter plot and a Bland-Altman plot for a given dataset,
    and logs detailed information using the provided logger.
    """
    set_font()
    logger = logger or get_case_study_logger(config, 'bland_altman_analysis')
    logger.info(f"开始为 '{analysis_description}' 生成图表...")
    logger.info(f"接收到 {len(true_values)} 个数据点进行分析。")

    # Calculate differences and means for Bland-Altman
    differences = predicted_values - true_values
    means = (true_values + predicted_values) / 2
    mean_diff = np.mean(differences)
    std_diff = np.std(differences)
    upper_loa = mean_diff + 1.96 * std_diff  # Upper Limit of Agreement (LoA)
    lower_loa = mean_diff - 1.96 * std_diff  # Lower Limit of Agreement (LoA)

    logger.info("Bland-Altman统计数据计算完成:")
    logger.info(f"  - 差值均值 (Mean Difference): {mean_diff:.4f}")
    logger.info(f"  - 差值标准差 (Std Dev of Differences): {std_diff:.4f}")
    logger.info(f"  - 95%一致性上限 (Upper LoA): {upper_loa:.4f}")
    logger.info(f"  - 95%一致性下限 (Lower LoA): {lower_loa:.4f}")

    # Create the combined plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    logger.info("图表画布已创建。")

    # --- Plot 1: Scatter Plot ---
    ax1_scatter = ax1.scatter(true_values, predicted_values, alpha=0.6, edgecolors='k', c='skyblue')
    ax1_scatter.set_rasterized(True)
    lims = [min(ax1.get_xlim()[0], ax1.get_ylim()[0]), max(ax1.get_xlim()[1], ax1.get_ylim()[1])]
    ax1.plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='y=x (Perfect Agreement)')
    ax1.set_xlabel('True Remaining Gestational Weeks', fontsize=BLAND_ALTMAN_AXIS_LABEL_FONT_SIZE)
    ax1.set_ylabel('Model Predicted Remaining Gestational Weeks', fontsize=BLAND_ALTMAN_AXIS_LABEL_FONT_SIZE)
    ax1.set_title('Consistency Scatter Plot', fontsize=BLAND_ALTMAN_DEFAULT_FONT_SIZE)
    ax1.tick_params(axis='both', which='major', labelsize=BLAND_ALTMAN_TICK_LABEL_FONT_SIZE)
    ax1.grid(True)
    ax1.legend(fontsize=BLAND_ALTMAN_DEFAULT_FONT_SIZE)
    ax1.set_aspect('equal', 'box')
    logger.info("散点图 (Scatter Plot) 绘制完成。")

    # --- Plot 2: Bland-Altman Plot ---
    ax2_scatter = ax2.scatter(means, differences, alpha=0.6, edgecolors='k', c='lightcoral')
    ax2_scatter.set_rasterized(True)
    ax2.axhline(mean_diff, color='black', linestyle='-', label=f'Mean Difference: {mean_diff:.2f}')
    ax2.axhline(upper_loa, color='blue', linestyle='--', label=f'Upper 95% LoA: {upper_loa:.2f}')
    ax2.axhline(lower_loa, color='blue', linestyle='--', label=f'Lower 95% LoA: {lower_loa:.2f}')
    ax2.set_xlabel('Mean of Predicted and True Values (Weeks)', fontsize=BLAND_ALTMAN_AXIS_LABEL_FONT_SIZE)
    ax2.set_ylabel('Difference (Predicted - True) (Weeks)', fontsize=BLAND_ALTMAN_AXIS_LABEL_FONT_SIZE)
    ax2.set_title('Bland-Altman Agreement Plot', fontsize=BLAND_ALTMAN_DEFAULT_FONT_SIZE)
    ax2.tick_params(axis='both', which='major', labelsize=BLAND_ALTMAN_TICK_LABEL_FONT_SIZE)
    ax2.grid(True)
    ax2.legend(fontsize=BLAND_ALTMAN_DEFAULT_FONT_SIZE)
    logger.info("Bland-Altman 图绘制完成。")

    fig.subplots_adjust(wspace=0.25 / 3) # Adjust sub-picture spacing

    plots_dir = build_case_study_figure_dir(config, 'bland_altman_analysis')
    safe_description = sanitize_path_part(analysis_description)
    plot_filename = plots_dir / f'{safe_description}_analysis.pdf'

    try:
        fig.savefig(plot_filename, dpi=FIGURE_DPI, bbox_inches='tight')
        logger.info(f"分析图表已成功保存至: {plot_filename}")
    except Exception as e:
        logger.error(f"保存图表失败: {e}")

    plt.close(fig)
