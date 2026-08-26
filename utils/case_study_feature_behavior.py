import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import torch
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from scipy.ndimage import label

from datasets.loader.unpad import unpad_y
from models.utils import generate_mask
from utils.case_study_logger import get_case_study_logger
from utils.figure_paths import build_case_study_figure_dir, sanitize_path_part
from utils.set_font import set_font


FIGURE_DPI = 300
FEATURE_BEHAVIOR_AXIS_LABEL_FONTSIZE = 20
FEATURE_BEHAVIOR_TICK_LABEL_FONTSIZE = 18
FEATURE_BEHAVIOR_COMBO_LEGEND_FONTSIZE = 12
SCATTER_FIGURE_SIZE = (12, 8)
COMBO_FIGURE_ASPECT_RATIO = 2
COMBO_FIGURE_SIZE = (
    SCATTER_FIGURE_SIZE[1] * COMBO_FIGURE_ASPECT_RATIO,
    SCATTER_FIGURE_SIZE[1],
)
AXES_VERTICAL_LAYOUT = {"bottom": 0.16, "top": 0.92}
SCATTER_SUBPLOT_LAYOUT = {"left": 0.14, "right": 0.96, **AXES_VERTICAL_LAYOUT}
COMBO_SUBPLOT_LAYOUT = {"left": 0.10, "right": 0.88, **AXES_VERTICAL_LAYOUT}


def find_materiality_range_v7(  # The function name remains the same and you don't need to modify the code that calls it
    df,
    decision_threshold,
    bins,
    min_samples_per_bin=50,
    smoothing_window=5,
    safety_proportion_threshold=0.90,
    core_quantile_range=(0.05, 0.95),
    logger=None
):
    """
    “取交集”逻辑，结合趋势判断与风险数据。
    - L/J/V形：安全范围 = (拐点决定的单边范围) ∩ (安全大陆范围)
    - U形/平坦形：安全范围 = 安全大陆范围
    """
    logger = logger or get_case_study_logger()
    logger.info("\\n--- 🔍 开始计算特征重要性拐点区域 (v10 趋势与风险交集算法) ---")

    # Step 1 & 2: Prepare data and define core areas
    df['value_bin'] = pd.cut(df['value'], bins=bins, right=False)
    stats = df.groupby('value_bin', observed=False).agg(
        mean_importance=('importance', 'mean'),
        count=('value', 'count'),
        safety_proportion=('risk', lambda x: (x < decision_threshold).mean())
    )
    reliable_stats = stats[stats['count'] >= min_samples_per_bin].copy()
    if reliable_stats.empty:
        logger.info("⚠️ 警告: 过滤后没有足够样本的bin来计算阈值。")
        return {"left": None, "right": None, "shape": "Unknown"}

    if ptypes.is_categorical_dtype(reliable_stats.index.dtype):
        reliable_stats.index = pd.IntervalIndex(reliable_stats.index.remove_unused_categories().categories)

    q_lower, q_upper = core_quantile_range
    core_min_val = df['value'].quantile(q_lower)
    core_max_val = df['value'].quantile(q_upper)

    core_stats_mask = (reliable_stats.index.right > core_min_val) & (reliable_stats.index.left < core_max_val)
    core_stats = reliable_stats[core_stats_mask]

    if not core_stats.empty:
        logger.info(f"已根据数据的 {q_lower*100:.0f}%-{q_upper*100:.0f}% 分位数定义核心区域: [{core_min_val:.2f}, {core_max_val:.2f}]。")
        logger.info(f"成功筛选出 {len(core_stats)} 个统计分箱用于趋势判断。")
    else:
        logger.info("⚠️ 警告: 核心数据区域内没有足够可靠的bin，将退回使用全部可靠数据。")
        core_stats = reliable_stats

    # Step 3: Determine the shape in the core area
    smoothed_importance = core_stats['mean_importance'].rolling(
        window=smoothing_window, center=True, min_periods=1
    ).mean()

    shape = "Unknown"
    turning_points = []

    if not smoothed_importance.empty:
        min_importance_pos_in_core = smoothed_importance.idxmin()
        min_importance_idx_in_core = core_stats.index.get_loc(min_importance_pos_in_core)

        is_at_start = min_importance_idx_in_core <= 1
        is_at_end = min_importance_idx_in_core >= len(core_stats) - 2

        if is_at_start and len(core_stats) > 2: shape = "J-Shape"
        elif is_at_end and len(core_stats) > 2: shape = "L-Shape"
        else:
            is_safe_at_valley = reliable_stats.loc[min_importance_pos_in_core]['safety_proportion'] >= safety_proportion_threshold
            shape = "U-Shape" if is_safe_at_valley else "V-Shape"

        turning_points.append(min_importance_pos_in_core.mid)
        logger.info(f"注意力趋势: 识别为 {shape}。")

    # Step 4: Find the “Risk-based Interval”
    longest_safe_region = None
    final_thresholds = {"left": None, "right": None, "shape": shape}
    try:
        is_safe = reliable_stats['safety_proportion'] >= safety_proportion_threshold
        labeled_regions, num_regions = label(is_safe)
        if num_regions > 0:
            safe_regions_info = [
                {"left": reliable_stats.index[np.where(labeled_regions == i)[0].min()].left,
                 "right": reliable_stats.index[np.where(labeled_regions == i)[0].max()].right,
                 "length": len(np.where(labeled_regions == i)[0])}
                for i in range(1, num_regions + 1) if np.where(labeled_regions == i)[0].size > 0
            ]
            if safe_regions_info:
                longest_safe_region = max(safe_regions_info, key=lambda x: x["length"])
                logger.info(f"风险置信度: 找到最长的'安全大陆'区间为 [{longest_safe_region['left']:.3f}, {longest_safe_region['right']:.3f}]")
    except Exception as e:
        logger.info(f"计算风险阈值时出错: {e}")

    if not longest_safe_region:
        logger.info("未能找到安全大陆，无法确定安全区域。")
        return final_thresholds

    # Step 5: Take intersection
    risk_implied_left = longest_safe_region['left']
    risk_implied_right = longest_safe_region['right']

    shape_implied_left, shape_implied_right = -np.inf, np.inf

    if shape in ["V-Shape", "J-Shape", "L-Shape"] and turning_points:
        tp = turning_points[0]
        mid_safe = (risk_implied_left + risk_implied_right) / 2
        if tp < mid_safe:
            shape_implied_left = tp # Theoretical safe zone: [tp, +inf)
            logger.info(f"ℹ趋势逻辑判定安全方向为 > {tp:.3f}")
        else:
            shape_implied_right = tp # Theoretical safe area: (-inf, tp]
            logger.info(f"ℹ趋势逻辑判定安全方向为 < {tp:.3f}")
    else: # For U-Shape or Flat, the theoretical safe area is the risk safe area
        shape_implied_left = risk_implied_left
        shape_implied_right = risk_implied_right
        logger.info(f"ℹ{shape} 趋势，理论安全区采纳风险安全区。")

    # Calculate intersection
    final_left = max(shape_implied_left, risk_implied_left)
    final_right = min(shape_implied_right, risk_implied_right)

    if final_left >= final_right:
        logger.info(f"警告: 趋势逻辑与风险逻辑的交集为空！将退回使用最原始的安全大陆范围。")
        final_thresholds["left"] = risk_implied_left
        final_thresholds["right"] = risk_implied_right
    else:
        final_thresholds["left"] = final_left
        final_thresholds["right"] = final_right

    logger.info(f"✓✓✓ 最终判定: 形状'{shape}'，安全范围为趋势与风险的交集 [{final_left:.3f}, {final_right:.3f}]")

    return final_thresholds


def collect_global_feature_data(
    pipeline,          # DlPipeline instance
    dataloader,        # Data loader for analysis
    target_feature_idx,  # index of target feature
    target_feature_name, # The name of the target feature (used to find statistical parameters)
    normalization_stats, # Loaded normalized statistics
    device,            # Run the device
    logger=None
):
    """
    遍历数据加载器，为指定的单个特征收集其在所有患者、所有时间步的
    (真实值, 特征重要性, 预测风险) 数据，并进行反归一化。
    """
    logger = logger or get_case_study_logger()
    logger.info(f"\n--- 开始全局数据收集，目标特征: '{target_feature_name}' (索引: {target_feature_idx}) ---")
    pipeline.eval()
    pipeline.to(device)

    all_values, all_importances, all_risks = [], [], []

    for batch_idx, batch in enumerate(dataloader):
        x_dl, x_static_dl, y_dl, lens_dl, _, mask_nan_dl, time_interval_dl,_= batch
        x_dl, x_static_dl, y_dl, lens_dl, mask_nan_dl, time_interval_dl = \
            x_dl.to(device), x_static_dl.to(device), y_dl.to(device), \
            lens_dl.to(device), mask_nan_dl.to(device), time_interval_dl.to(device)

        with torch.no_grad():
            input_mask = generate_mask(lens_dl).to(device)
            encoder_outputs = pipeline.ehr_encoder(
                x_dl, x_static_dl, input_mask, time_interval_dl, return_attention=True
            )
            if not (isinstance(encoder_outputs, tuple) and len(encoder_outputs) >= 4):
                 logger.info(f"批次 {batch_idx} 中断：模型返回结构不符。")
                 continue
            feature_attention_weights = encoder_outputs[3]

            logits_padded = pipeline._get_logits_for_calibration(x_dl, x_static_dl, lens_dl, time_interval_dl)
            if pipeline.calibrated:
                logits_padded = pipeline.calibration_scaler(logits_padded)
            risk_probs_padded = torch.sigmoid(logits_padded)

            unpadded_vals, _, _ = unpad_y(x_dl, y_dl, lens_dl, mask_nan_dl)
            unpadded_imps, _, _ = unpad_y(feature_attention_weights, y_dl, lens_dl, mask_nan_dl)
            unpadded_risks, _, mask_unpadded = unpad_y(risk_probs_padded, y_dl, lens_dl, mask_nan_dl)

            valid_mask = (mask_unpadded == 0)
            valid_vals = unpadded_vals[valid_mask]
            valid_imps = unpadded_imps[valid_mask]
            valid_risks = unpadded_risks[valid_mask]
            if valid_vals.numel() > 0:
                all_values.append(valid_vals[:, target_feature_idx].cpu())
                all_importances.append(valid_imps[:, target_feature_idx].cpu())
                all_risks.append(valid_risks.cpu())


        if (batch_idx + 1) % 10 == 0:
            logger.info(f"  ...已处理 {batch_idx + 1}/{len(dataloader)} 个批次")

    if not all_values:
        logger.info("数据收集失败，未收集到任何有效数据点。")
        return None

    final_values = torch.cat(all_values).numpy()
    final_importances = torch.cat(all_importances).numpy()
    final_risks = torch.cat(all_risks).numpy()

    # =================== Perform denormalization ===================
    # Assume Z-score normalization is used: original = normalized * std + mean
    if normalization_stats:
        try:
            # Assume normalization_stats is a dictionary with the structure {'mean': {...}, 'std': {...}}
            # The dictionary key inside is the feature name
            mean = normalization_stats['mean'][target_feature_name]
            std = normalization_stats['std'][target_feature_name]
            final_values = (final_values * std) + mean
            logger.info(f"已对特征 '{target_feature_name}' 应用反归一化 (mean={mean:.3f}, std={std:.3f})。")
        except (KeyError, TypeError) as e:
            logger.info(f"错误: 在 normalization_stats 中找不到特征 '{target_feature_name}' 的均值/标准差。错误: {e}")
            logger.info("将使用归一化值进行绘图。")
    else:
        logger.info("警告: 未提供反归一化参数，X轴将显示归一化后的值。")

    df = pd.DataFrame({
        'value': final_values,
        'importance': final_importances,
        'risk': final_risks
    })

    logger.info(f"全局数据收集完成，共获得 {len(df)} 个有效数据点。")
    return df


def plot_global_feature_behavior(df, feature_name, config, decision_threshold, dataset_date, logger, medical_range=None):
    set_font()
    scatter_logger = get_case_study_logger(config, 'feature_importance_learned_by_GestaCare_Scatter', dataset_date)
    combo_logger = get_case_study_logger(config, 'feature_importance_combo', dataset_date)
    logger = logger or combo_logger
    # 0. Data validity check
    if df is None or df.empty or df['value'].isna().all():
        logger.error(f"特征 '{feature_name}' 的DataFrame为空或不含有效数值，无法绘图。")
        return

    logger.info(f"--- 开始为特征 '{feature_name}' 绘制最终分析图 (决策阈值: {decision_threshold:.4f}) ---")

    # ======================== [1/3: Intelligent identification and filtering of outlier data clusters] ========================
    logger.info("开始智能识别核心数据簇...")
    values = df['value'].dropna()

    hist_counts, bin_edges = np.histogram(values, bins=250)
    non_empty_bins_mask = hist_counts > 0
    labeled_islands, num_islands = label(non_empty_bins_mask)

    if num_islands > 0:
        island_masses = [np.sum(hist_counts[labeled_islands == i]) for i in range(1, num_islands + 1)]
        main_island_label = np.argmax(island_masses) + 1
        main_island_indices = np.where(labeled_islands == main_island_label)[0]
        core_min_val = bin_edges[main_island_indices.min()]
        core_max_val = bin_edges[main_island_indices.max() + 1]

        df_main_cluster = df[(df['value'] >= core_min_val) & (df['value'] <= core_max_val)].copy()
        logger.info(f"智能识别完成。核心数据范围为: [{core_min_val:.2f}, {core_max_val:.2f}]。已过滤掉 {len(df) - len(df_main_cluster)} 个离群点。")
    else:
        logger.warning("未能识别出数据簇，将使用原始数据。")
        df_main_cluster = df.copy()

    if df_main_cluster.empty:
        logger.error(f"核心数据簇为空，无法继续绘图。")
        return
    # ======================== End of smart filtering ========================

    logger.info(f"围绕决策阈值 {decision_threshold:.4f} 进行六色动态风险分箱...")
    t = np.clip(decision_threshold, 0.01, 0.99)
    risk_bins = sorted(list(set([0.0, t/3, t*2/3, t, t+(1-t)/3, t+2*(1-t)/3, 1.0])))
    if len(risk_bins) < 3: risk_bins = [0.0, t, 1.0]
    risk_labels = [f'Risk {risk_bins[i]:.0%}-{risk_bins[i+1]:.0%}' for i in range(len(risk_bins) - 1)]
    palette_colors = sns.color_palette("RdYlGn", n_colors=len(risk_labels))
    df_main_cluster['risk_category'] = pd.cut(
        df_main_cluster['risk'], bins=risk_bins, labels=risk_labels,
        right=True, include_lowest=True, ordered=True
    )
    logger.info(f"动态风险分箱已设置，共 {len(risk_labels)} 个颜色等级。")

    padding = (df_main_cluster['value'].max() - df_main_cluster['value'].min()) * 0.05
    x_view_min = df_main_cluster['value'].min() - padding
    x_view_max = df_main_cluster['value'].max() + padding
    logger.info(f"图表显示X轴范围已设定: [{x_view_min:.2f}, {x_view_max:.2f}]")

    AXIS_LABEL_FONTSIZE = FEATURE_BEHAVIOR_AXIS_LABEL_FONTSIZE
    TICK_LABEL_FONTSIZE = FEATURE_BEHAVIOR_TICK_LABEL_FONTSIZE
    COMBO_LEGEND_FONTSIZE = FEATURE_BEHAVIOR_COMBO_LEGEND_FONTSIZE
    # ==============================================================================

    translation_map = {
        '宫颈实时长度': 'CL',
        '实时年龄': 'MRA',
    }
    display_name = translation_map.get(feature_name, feature_name)
    unit_map = {
        # coagulation function
        'PT': 's',
        'APTT': 's',
        'TT': 's',
        'Fib': 'g/L',
        'Ddimer': 'mg/L',
        'PAPTT': 'ratio',
        'PTT': 'ratio',

        # liver function
        'ALT': 'U/L',
        'AST': 'U/L',
        'ALP': 'U/L',
        'TP': 'g/L',
        'ALB': 'g/L',
        'GLB': 'g/L',
        'TB': 'μmol/L',
        'DB': 'μmol/L',
        'TBA': 'μmol/L',

        # kidney function
        'Urea': 'mmol/L',
        'Cr': 'μmol/L',
        'UA': 'μmol/L',

        # Electrolytes and Metabolism
        'CO2': 'mmol/L',
        'Na': 'mmol/L',
        'K': 'mmol/L',
        'Cl': 'mmol/L',
        'Ca': 'mmol/L',
        'P': 'mmol/L',
        'FPG': 'mmol/L',

        # thyroid function
        'TSH': 'mIU/L',
        'T4': 'µg/dL',
        'FT4': 'ng/dL',
        'FT3': 'pmol/L',

        # Blood routine
        'WBC': r'$10^9$/L',
        'NE': r'$10^9$/L',
        'MO': r'$10^9$/L',
        'BAS': r'$10^9$/L',
        'EOS': r'$10^9$/L',
        'NE_pctn': '%',
        'MO_pctn': '%',
        'BAS_pctn': '%',
        'EOS_pctn': '%',
        'RBC': r'$10^{12}$/L',
        'Hb': 'g/L',
        'MCV': 'fL',
        'RDW_CV': '%',
        'RDW_SD': 'fL',
        'PLT': r'$10^9$/L',
        'MPV': 'fL',
        'PCT': '%',
        'PDW': 'fL',

        # other
        'CL': 'cm',
        'MRA': 'year',
        'Cervical Length': 'cm',
        'Age': 'year',
        'Maternal Real-time Age': 'year',
    }
    unit = unit_map.get(display_name, '')
    xlabel_text = f'{display_name} ({unit})' if unit else display_name
    # ==============================================================================

    def draw_medical_range(ax):
        if medical_range and isinstance(medical_range, (list, tuple)) and len(medical_range) == 2:
            lower, upper = medical_range
            plot_lower = x_view_min if lower is None or lower == float('-inf') else lower
            plot_upper = x_view_max if upper is None or upper == float('inf') else upper
            ax.axvspan(plot_lower, plot_upper, color='lightblue', alpha=0.3, zorder=0, label='Reference Range')
            if lower is not None and lower != float('-inf'):
                ax.axvline(x=lower, color='gray', linestyle='--', linewidth=1.5)
            if upper is not None and upper != float('inf'):
                ax.axvline(x=upper, color='gray', linestyle='--', linewidth=1.5)

    # --- Figure 1: Scatter plot ---
    fig_scatter, ax_scatter = plt.subplots(figsize=SCATTER_FIGURE_SIZE)
    fig_scatter.subplots_adjust(**SCATTER_SUBPLOT_LAYOUT)
    scatter_collection_start = len(ax_scatter.collections)
    sns.scatterplot(
        data=df_main_cluster, x='value', y='importance',
        hue='risk_category', # use discrete classification
        palette=palette_colors, # use a unified color palette
        hue_order=risk_labels[::-1], # Make sure the legend order is correct
        s=15, alpha=0.8, edgecolor=None,
        ax=ax_scatter, legend=False # Open legend
    )
    for collection in ax_scatter.collections[scatter_collection_start:]:
        collection.set_rasterized(True)
    ax_scatter.set_xlabel(xlabel_text, fontsize=AXIS_LABEL_FONTSIZE, color='black')
    ax_scatter.set_ylabel('Adaptive Feature Importance', fontsize=AXIS_LABEL_FONTSIZE, color='black')
    ax_scatter.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE, labelcolor='black')
    ax_scatter.grid(True, linestyle='--', alpha=0.5)
    ax_scatter.set_xlim(x_view_min, x_view_max)
    ax_scatter.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    draw_medical_range(ax_scatter)
    scatter_dir = build_case_study_figure_dir(config, 'feature_importance_learned_by_GestaCare_Scatter', dataset_date)
    safe_feature_name = sanitize_path_part(feature_name)
    plot_filename_scatter = scatter_dir / f'{safe_feature_name}_scatter.pdf'
    fig_scatter.savefig(plot_filename_scatter, dpi=FIGURE_DPI, bbox_inches='tight')
    scatter_logger.info(f"Feature importance scatter figure saved to: {plot_filename_scatter}")
    plt.close(fig_scatter)

    # --- Figure 2: Combination chart ---
    plt.style.use('seaborn-v0_8-whitegrid')
    set_font()
    fig_combo, ax1 = plt.subplots(figsize=COMBO_FIGURE_SIZE)
    fig_combo.subplots_adjust(**COMBO_SUBPLOT_LAYOUT)

    MIN_BINS, MAX_BINS = 15, 50
    n_unique_in_core = df_main_cluster['value'].nunique()
    dynamic_bins = int(np.clip(n_unique_in_core, MIN_BINS, MAX_BINS))
    hist_bins = np.histogram_bin_edges(df_main_cluster['value'], bins=dynamic_bins)
    logger.info(f"核心区域数据唯一值数量: {n_unique_in_core}。动态设定Bins为: {dynamic_bins}")

    materiality_info = find_materiality_range_v7(
        df=df_main_cluster,
        decision_threshold=decision_threshold,
        bins=hist_bins,
        min_samples_per_bin=50,
        smoothing_window=5,
        safety_proportion_threshold=0.7,
        logger=combo_logger
    )

    sns.histplot(
        data=df_main_cluster, x='value', hue='risk_category',
        multiple='stack', palette=sns.color_palette("RdYlGn", n_colors=len(risk_labels)),
        hue_order=risk_labels[::-1], ax=ax1, bins=hist_bins,
        edgecolor='white', linewidth=0.5, legend=False
    )
    draw_medical_range(ax1)
    ax1.set_xlabel(xlabel_text, fontsize=AXIS_LABEL_FONTSIZE, color='black', weight='normal')
    ax1.set_ylabel('Visit Frequency', fontsize=AXIS_LABEL_FONTSIZE, color='black', weight='normal')
    ax1.tick_params(axis='both', which='major', labelsize=TICK_LABEL_FONTSIZE, labelcolor='black')
    ax1.set_xlim(x_view_min, x_view_max)

    final_handles = []
    if medical_range:
        medical_range_handle = mpatches.Patch(color='lightblue', alpha=0.5, label='Reference Range')
        final_handles = [medical_range_handle]

    shape = materiality_info.get("shape")
    left = materiality_info.get("left")
    right = materiality_info.get("right")

    logger.info(f"识别出的特征重要性形状: '{shape}'")

    if left is not None and right is not None:
        logger.info(f"识别出的安全区域范围: [{left:.4f}, {right:.4f}]")

        label_text = ""
        ax1.axvspan(left, right, color='lightgreen', alpha=0.4, zorder=0)

        is_right_open = abs(right - df_main_cluster['value'].max()) < (x_view_max - x_view_min) * 0.01
        is_left_open = abs(left - df_main_cluster['value'].min()) < (x_view_max - x_view_min) * 0.01

        if is_right_open and not is_left_open:
            ax1.axvline(x=left, color='green', linestyle='--', linewidth=2.5, zorder=5)
            label_text = f'Safe Range ≈ (>{left:.2f})'
        elif is_left_open and not is_right_open:
            ax1.axvline(x=right, color='green', linestyle='--', linewidth=2.5, zorder=5)
            label_text = f'Safe Range ≈ (<{right:.2f})'
        else:
            ax1.axvline(x=left, color='green', linestyle='--', linewidth=2.5, zorder=5)
            ax1.axvline(x=right, color='green', linestyle='--', linewidth=2.5, zorder=5)
            label_text = f'Safe Range ≈ [{left:.2f}, {right:.2f}]'

        if label_text:
             handle = mpatches.Patch(color='lightgreen', alpha=0.5, label=label_text)
             final_handles.append(handle)

    else:
        logger.info(f"ℹ形状为 '{shape}'，根据算法未标注安全区域。")

    ax1.legend(handles=final_handles, fontsize=COMBO_LEGEND_FONTSIZE, loc='upper left')
    legend = ax1.get_legend()
    if legend: plt.setp(legend.get_title(), fontsize=COMBO_LEGEND_FONTSIZE, weight='normal')

    ax2 = ax1.twinx()
    # Use `observed=False` to ensure all bins are included even if they have no samples in the current data
    value_bins = pd.cut(df_main_cluster['value'], bins=hist_bins)
    importance_stats = df_main_cluster.groupby(value_bins, observed=False)['importance'].agg(['mean', 'count'])
    MIN_SAMPLES_PER_BIN = 50
    reliable_stats_plot = importance_stats[importance_stats['count'] >= MIN_SAMPLES_PER_BIN]
    importance_trend_reliable = reliable_stats_plot['mean']

    if len(importance_trend_reliable) >= 2:
        ax2.plot(importance_trend_reliable.index.map(lambda x: x.mid), importance_trend_reliable.values,
                 color='black', marker='o', markersize=5, linestyle='--', label='Avg. Feature Importance')
        ax2.set_ylabel('Adaptive Feature Importance', fontsize=AXIS_LABEL_FONTSIZE, color='black', weight='normal')
        ax2.tick_params(axis='y', labelcolor='black', labelsize=TICK_LABEL_FONTSIZE)
        ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        if not importance_trend_reliable.empty: ax2.set_ylim(bottom=0, top=importance_trend_reliable.max() * 1.15)
    else:
        ax2.set_ylabel('')
        ax2.set_yticks([])
    ax2.grid(False)

    combo_dir = build_case_study_figure_dir(config, 'feature_importance_variation_learned_by_GestaCare', dataset_date)
    plot_filename_combo = combo_dir / f'{safe_feature_name}_feature_importance_variation.pdf'
    fig_combo.savefig(plot_filename_combo, dpi=FIGURE_DPI, bbox_inches='tight')
    logger.info(f"聚焦核心区域的组合图已保存至: {plot_filename_combo}")
    combo_logger.info(f"Feature importance combo figure saved to: {plot_filename_combo}")
    plt.close(fig_combo)

    plt.style.use('default')
    set_font()
