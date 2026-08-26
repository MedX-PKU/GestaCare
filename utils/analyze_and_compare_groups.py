import logging
import os

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder


def analyze_and_compare_groups(
    df_dynamic_all,
    df_demographic,
    df_static_label,
    group_name,
    checkpoint_path=None,
    logger=None,
    log_path=None,
):
    """
    Compare dynamic and static features between preterm and term delivery groups.

    Args:
        df_dynamic_all (pd.DataFrame): Dynamic feature data.
        df_demographic (pd.DataFrame): Demographic feature data.
        df_static_label (pd.DataFrame): Static label data, including preterm birth labels.
        group_name (str): Dataset label used for file names, e.g. 'solo' or 'twin'.
        checkpoint_path (str or Path, optional): Fallback output path retained for compatibility.
        logger (logging.Logger, optional): Logger used for analysis output.
        log_path (str or Path, optional): Base log path used to save generated files.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    dataset_folder = normalize_dataset_folder(group_name)

    # 1. Merge dynamic, demographic, and label data.
    df_sum = pd.merge(df_dynamic_all, df_demographic[['PID', '孕妇年龄', '孕妇身高', '孕妇孕前体重', '孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']], on='PID', how='left')
    df_static_label = df_static_label.reset_index(drop=False)
    df_sum = pd.merge(df_sum, df_static_label[['PID', 'label:sptb']], on='PID', how='left')

    # Define feature columns.
    dynamic_features = [col for col in df_dynamic_all.columns if col not in ['PID', '报告时间', 'LOS']]
    static_features_continuous = ['孕妇年龄', '孕妇身高', '孕妇孕前体重']
    static_features_categorical = ['孕前糖尿病', '个人史_早产史', '个人史_剖宫产史']
    all_static_features = static_features_continuous + static_features_categorical

    # 2. Split records into preterm and term delivery groups.
    preterm_group = df_sum[df_sum['label:sptb'].str.contains('早产', na=False)]
    normal_group = df_sum[~df_sum['label:sptb'].str.contains('早产', na=False)]

    # 3. Define the descriptive statistics helper.
    def get_stats(df, features):
        stats_result = {}
        for col in features:
            if df[col].dtype == 'object' or df[col].nunique() < 3:
                # Calculate counts and percentages for categorical features.
                counts = df[col].value_counts()
                percentages = df[col].value_counts(normalize=True).apply(lambda x: f"{x:.2%}")
                # Report the positive-category proportion, usually encoded as 1.
                positive_count = counts.get(1, 0)
                positive_percent = percentages.get(1, "0.00%")
                stats_result[col] = f"{positive_count} ({positive_percent})"
            else:
                mean = df[col].mean()
                std = df[col].std()
                stats_result[col] = f"{mean:.2f} ± {std:.2f}"

        missing_rates = df[features].isnull().mean().apply(lambda x: f"{x:.2%}")
        return pd.DataFrame({'统计值': stats_result, '缺失率': missing_rates})

    # 4. Calculate descriptive statistics for both groups.
    stats_preterm = get_stats(preterm_group, dynamic_features + all_static_features)
    stats_normal = get_stats(normal_group, dynamic_features + all_static_features)

    # 5. Combine group-level results into one table.
    df_combined = pd.DataFrame(index=dynamic_features + all_static_features)
    df_combined[f'早产组 (N={len(preterm_group)})'] = stats_preterm['统计值']
    df_combined[f'早产组缺失率'] = stats_preterm['缺失率']
    df_combined[f'正常分娩组 (N={len(normal_group)})'] = stats_normal['统计值']
    df_combined[f'正常分娩组缺失率'] = stats_normal['缺失率']

    # 6. Calculate P values.
    p_values = {}
    for col in dynamic_features + static_features_continuous:
        # Use Welch's t-test for continuous features.
        stat, p = ttest_ind(preterm_group[col].dropna(), normal_group[col].dropna(), equal_var=False)
        p_values[col] = f"{p:.3f}" if p >= 0.001 else "<0.001"

    for col in static_features_categorical:
        # Use the chi-squared test for categorical features.
        contingency_table = pd.crosstab(df_sum[col], df_sum['label:sptb'].str.contains('早产', na=False))
        if contingency_table.shape[0] > 1 and contingency_table.shape[1] > 1:
             chi2, p, dof, expected = chi2_contingency(contingency_table)
             p_values[col] = f"{p:.3f}" if p >= 0.001 else "<0.001"
        else:
            p_values[col] = "N/A"

    df_combined['P值'] = pd.Series(p_values)

    # 7. Format and export the comparison table.
    df_combined = df_combined.reset_index().rename(columns={'index': '特征'})

    if log_path is not None:
        output_dir = build_figure_save_dir(log_path, "comparison_stats")
    elif checkpoint_path is not None:
        output_dir = checkpoint_path
    else:
        output_dir = "."

    output_path = os.path.join(output_dir, f'comparison_stats_{dataset_folder}.csv')
    df_combined.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"Comparison statistics saved to: {output_path}")

    return df_combined
