import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.set_font import set_font


def analyze_parity_statistics(df_input, datasets=None, logger=None, log_path=None, dataset=None):
    """
    Analyze parity information and summarize preterm and term delivery counts
    among primiparous and multiparous patients.

    Args:
        df_input (pd.DataFrame): Patient-level data containing the required
            columns 'PID' and 'sptb_1_1'.
        datasets: Dataset label retained for compatibility with existing callers.
        logger: Logger used for analysis output.
        log_path (str or Path, optional): Base log path used to save generated figures.
        dataset (str, optional): Dataset label retained for compatibility with
            callers that use a singular keyword.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    dataset_value = dataset if dataset is not None else datasets
    dataset_folder = normalize_dataset_folder(dataset_value)
    dataset_label = "twin" if dataset_folder == "twin" else "singleton"

    df = df_input.copy()

    # 1. Extract the PID suffix as the delivery count.
    # PID usually follows the PTID_CS format, where CS is the delivery count.
    df['分娩次数'] = df['PID'].str.split('_').str[-1].astype(int)

    # 2. Define primiparous and multiparous groups.
    df['胎次分类'] = df['分娩次数'].apply(lambda x: '初产' if x == 1 else '经产')

    # 3. Create the delivery outcome column.
    df['分娩结局'] = df['sptb_1_1'].astype(str).str.contains('早产').apply(lambda x: '早产' if x else '正常分娩')

    # 4. Keep one record per PID.
    df_unique = df.groupby('PID').agg({
        '胎次分类': 'first',
        '分娩结局': 'first',
        '分娩次数': 'first'
    }).reset_index()

    logger.info(f"=== {dataset_label} parity information statistics ===\n")

    # 5. Basic descriptive statistics.
    logger.info("5.1 胎次分布：")
    parity_counts = df_unique['胎次分类'].value_counts()
    total_patients = len(df_unique)

    for parity, count in parity_counts.items():
        percentage = count / total_patients * 100
        logger.info(f"  {parity}孕妇：{count}人 ({percentage:.2f}%)")

    logger.info(f"\n总计：{total_patients}人\n")

    # 6. Summarize delivery outcomes by parity group.
    logger.info("5.2 各胎次分娩结局统计：")

    results_data = []

    for parity in ['初产', '经产']:
        parity_data = df_unique[df_unique['胎次分类'] == parity]

        if len(parity_data) == 0:
            continue

        # Count and calculate proportions for each delivery outcome.
        delivery_outcomes = parity_data['分娩结局'].value_counts()

        preterm_count = delivery_outcomes.get('早产', 0)
        normal_count = delivery_outcomes.get('正常分娩', 0)
        total_count = len(parity_data)

        preterm_rate = preterm_count / total_count * 100 if total_count > 0 else 0
        normal_rate = normal_count / total_count * 100 if total_count > 0 else 0

        logger.info(f"\n{parity}孕妇 (n={total_count}):")
        logger.info(f"  早产：{preterm_count}人 ({preterm_rate:.2f}%)")
        logger.info(f"  正常分娩：{normal_count}人 ({normal_rate:.2f}%)")

        # Store data for p-value calculation.
        results_data.append({
            '胎次': parity,
            '总数': total_count,
            '早产人数': preterm_count,
            '早产率(%)': preterm_rate,
            '正常分娩人数': normal_count,
            '正常分娩率(%)': normal_rate
        })

    # 7. Statistical testing: compare preterm birth rates between parity groups.
    logger.info("\n5.3 统计学检验：")
    p_value = np.nan

    # Create the contingency table.
    parity_outcome_crosstab = pd.crosstab(df_unique['胎次分类'], df_unique['分娩结局'])
    logger.info("\n列联表：")
    logger.info(parity_outcome_crosstab)

    # Get preterm and term delivery counts for primiparous and multiparous patients.
    if '初产' in parity_outcome_crosstab.index and '经产' in parity_outcome_crosstab.index:
        primiparous_preterm = parity_outcome_crosstab.loc['初产', '早产'] if '早产' in parity_outcome_crosstab.columns else 0
        primiparous_normal = parity_outcome_crosstab.loc['初产', '正常分娩'] if '正常分娩' in parity_outcome_crosstab.columns else 0
        multiparous_preterm = parity_outcome_crosstab.loc['经产', '早产'] if '早产' in parity_outcome_crosstab.columns else 0
        multiparous_normal = parity_outcome_crosstab.loc['经产', '正常分娩'] if '正常分娩' in parity_outcome_crosstab.columns else 0

        # Build a 2x2 contingency table for statistical testing.
        contingency_table = np.array([
            [primiparous_preterm, primiparous_normal],
            [multiparous_preterm, multiparous_normal]
        ])

        logger.info(f"\n2×2列联表（用于统计检验）：")
        logger.info(f"{'胎次':<8} {'早产':<8} {'正常分娩':<10}")
        logger.info(f"{'初产':<8} {primiparous_preterm:<8} {primiparous_normal:<10}")
        logger.info(f"{'经产':<8} {multiparous_preterm:<8} {multiparous_normal:<10}")

        # Select the statistical test.
        total_n = contingency_table.sum()
        min_expected = 5

        # Calculate expected frequencies.
        row_totals = contingency_table.sum(axis=1)
        col_totals = contingency_table.sum(axis=0)
        expected = np.outer(row_totals, col_totals) / total_n

        if np.all(expected >= min_expected) and total_n >= 40:
            # Use the chi-square test.
            chi2, p_value, dof, expected_freq = chi2_contingency(contingency_table)
            test_method = "卡方检验"
            logger.info(f"\n统计方法：{test_method}")
            logger.info(f"卡方值：{chi2:.4f}")
            logger.info(f"自由度：{dof}")
        else:
            # Use Fisher's exact test.
            if contingency_table.shape == (2, 2):
                odds_ratio, p_value = fisher_exact(contingency_table)
                test_method = "Fisher精确检验"
                logger.info(f"\n统计方法：{test_method}")
                logger.info(f"优势比（OR）：{odds_ratio:.4f}")
            else:
                logger.info("\n警告：样本量不足，统计检验结果可能不可靠")
                p_value = np.nan
                test_method = "样本量不足"

        logger.info(f"P值：{p_value:.4f}")

        # Interpret the p-value.
        if not np.isnan(p_value):
            if p_value < 0.001:
                significance = "极其显著 (P < 0.001)"
            elif p_value < 0.01:
                significance = "非常显著 (P < 0.01)"
            elif p_value < 0.05:
                significance = "显著 (P < 0.05)"
            else:
                significance = "不显著 (P ≥ 0.05)"

            logger.info(f"统计学意义：{significance}")

        # Calculate preterm birth rates for primiparous and multiparous patients.
        primiparous_total = primiparous_preterm + primiparous_normal
        multiparous_total = multiparous_preterm + multiparous_normal

        if primiparous_total > 0 and multiparous_total > 0:
            primiparous_rate = primiparous_preterm / primiparous_total * 100
            multiparous_rate = multiparous_preterm / multiparous_total * 100

            logger.info(f"\n早产率比较：")
            logger.info(f"初产孕妇早产率：{primiparous_rate:.2f}% ({primiparous_preterm}/{primiparous_total})")
            logger.info(f"经产孕妇早产率：{multiparous_rate:.2f}% ({multiparous_preterm}/{multiparous_total})")

            if primiparous_rate > multiparous_rate:
                logger.info(f"初产孕妇早产率比经产孕妇高{primiparous_rate - multiparous_rate:.2f}个百分点")
            else:
                logger.info(f"经产孕妇早产率比初产孕妇高{multiparous_rate - primiparous_rate:.2f}个百分点")

    # 8. Create the summary table.
    logger.info("\n5.4 结果汇总表：")
    results_df = pd.DataFrame(results_data)

    if not results_df.empty:
        # Add the p-value column.
        if not np.isnan(p_value):
            results_df['P值'] = [p_value if i == 0 else '' for i in range(len(results_df))]
        else:
            results_df['P值'] = ['N/A' if i == 0 else '' for i in range(len(results_df))]

        logger.info(results_df.to_string(index=False))

    # 9. Visualization.
    if len(results_data) >= 2:
        set_font()
        fig = plt.figure(figsize=(10, 6))

        # Subplot 1: preterm birth rate comparison.
        plt.subplot(1, 2, 1)
        parity_label_map = {
            '初产': 'Primiparous',
            '经产': 'Multiparous',
        }
        parity_types = [parity_label_map.get(item['胎次'], item['胎次']) for item in results_data]
        preterm_rates = [item['早产率(%)'] for item in results_data]

        bars = plt.bar(parity_types, preterm_rates, color=['lightblue', 'lightcoral'])
        plt.ylabel('Preterm birth rate (%)')
        plt.title(f'Preterm birth rate by parity ({dataset_label})')
        plt.ylim(0, max(preterm_rates) * 1.2)

        # Add value labels to the bars.
        for bar, rate in zip(bars, preterm_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{rate:.1f}%', ha='center', va='bottom')

        # Subplot 2: sample size comparison.
        plt.subplot(1, 2, 2)
        sample_sizes = [item['总数'] for item in results_data]

        bars = plt.bar(parity_types, sample_sizes, color=['lightgreen', 'lightyellow'])
        plt.ylabel('Sample size')
        plt.title(f'Sample size by parity ({dataset_label})')

        # Add value labels to the bars.
        for bar, size in zip(bars, sample_sizes):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(sample_sizes)*0.01, 
                    f'{size}', ha='center', va='bottom')

        plt.tight_layout()

        figure_save_dir = build_figure_save_dir(log_path, "parity_stats")
        if figure_save_dir is not None:
            figure_path = figure_save_dir / f"{dataset_folder}_parity_stats.pdf"
            fig.savefig(figure_path, bbox_inches="tight")
            logger.info(f"Parity statistics figure saved to: {figure_path}")

        plt.close(fig)

    logger.info("\n=== 分析完成 ===")

    return results_df, p_value
