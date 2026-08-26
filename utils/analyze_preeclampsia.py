import logging

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.set_font import DEFAULT_FONT_SIZE, set_font


def _delivery_outcome_label(value):
    """Translate delivery outcome labels for figure text."""
    label_map = {
        '足月分娩': 'Term delivery',
        '自发性早产': 'Spontaneous preterm birth',
        '医源性早产': 'Provider-initiated preterm birth',
    }
    return label_map.get(value, str(value))


def analyze_preeclampsia(demographic_data, dataset, logger=None, log_path=None):
    """
    Analyze the association between preeclampsia status and preterm birth.

    Args:
        demographic_data (pd.DataFrame): Demographic table with preeclampsia
            indicators and delivery outcome labels.
        dataset (str): Dataset label, e.g. 'solo' or 'twin'.
        logger: Logger used for analysis output.
        log_path (str or Path, optional): Base log path used for saved figures.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    dataset_folder = normalize_dataset_folder(dataset)
    dataset_label = "Twin" if dataset_folder == "twin" else "Singleton"

    logger.info("=" * 60)
    logger.info(f"{dataset_label} preeclampsia analysis")
    logger.info("=" * 60)

    # Check the required source columns.
    required_cols = ['子痫前期', '慢性高血压伴发子痫前期', 'sptb_1_1']
    missing_cols = [col for col in required_cols if col not in demographic_data.columns]
    if missing_cols:
        logger.info(f"Missing required columns: {missing_cols}")
        return None

    # Build the composite preeclampsia indicator.
    df = demographic_data.copy()
    df['子痫前期'] = df['子痫前期'].fillna(0)
    df['慢性高血压伴发子痫前期'] = df['慢性高血压伴发子痫前期'].fillna(0)
    df['先兆子痫'] = ((df['子痫前期'] == 1) | (df['慢性高血压伴发子痫前期'] == 1)).astype(int)

    # Convert delivery outcome text into a binary preterm birth indicator.
    df['早产_binary'] = df['sptb_1_1'].apply(lambda x: 1 if '早产' in str(x) else 0)

    logger.info(f"Total records: {len(df)}")
    logger.info(f"Preeclampsia cases: {df['先兆子痫'].sum()}")
    logger.info(f"Preeclampsia rate: {df['先兆子痫'].mean() * 100:.2f}%")
    logger.info(f"Preterm birth cases: {df['早产_binary'].sum()}")
    logger.info(f"Preterm birth rate: {df['早产_binary'].mean() * 100:.2f}%")
    logger.info("Delivery outcome distribution:")
    logger.info(df['sptb_1_1'].value_counts())

    # Keep patients with preeclampsia for outcome summaries.
    preeclampsia_patients = df[df['先兆子痫'] == 1].copy()
    if len(preeclampsia_patients) == 0:
        logger.info("No preeclampsia cases found.")
        return None

    logger.info(f"Preeclampsia patient count: {len(preeclampsia_patients)}")

    preterm_with_preeclampsia = preeclampsia_patients[preeclampsia_patients['早产_binary'] == 1]
    normal_with_preeclampsia = preeclampsia_patients[preeclampsia_patients['早产_binary'] == 0]

    preterm_count = len(preterm_with_preeclampsia)
    normal_count = len(normal_with_preeclampsia)
    total_preeclampsia = len(preeclampsia_patients)

    preterm_percentage = (preterm_count / total_preeclampsia) * 100 if total_preeclampsia > 0 else 0
    normal_percentage = (normal_count / total_preeclampsia) * 100 if total_preeclampsia > 0 else 0

    logger.info("Delivery outcome statistics among preeclampsia patients:")
    logger.info(f"  Preterm birth count: {preterm_count}")
    logger.info(f"  Preterm birth percentage: {preterm_percentage:.2f}%")
    logger.info(f"  Term delivery count: {normal_count}")
    logger.info(f"  Term delivery percentage: {normal_percentage:.2f}%")

    preeclampsia_delivery_counts = preeclampsia_patients['sptb_1_1'].value_counts()
    logger.info("Detailed delivery outcome distribution among preeclampsia patients:")
    logger.info(preeclampsia_delivery_counts)

    # Compare preterm birth rates by preeclampsia status.
    contingency_table = pd.crosstab(df['先兆子痫'], df['早产_binary'], margins=True)
    contingency_table_display = contingency_table.copy()

    row_label_map = {
        0: 'No preeclampsia',
        1: 'Preeclampsia',
        'All': 'Total',
    }
    col_label_map = {
        0: 'Term delivery',
        1: 'Preterm birth',
        'All': 'Total',
    }
    contingency_table_display.index = [row_label_map.get(idx, str(idx)) for idx in contingency_table_display.index]
    contingency_table_display.columns = [col_label_map.get(col, str(col)) for col in contingency_table_display.columns]
    logger.info("Contingency table (preeclampsia vs. preterm birth):")
    logger.info(contingency_table_display)

    no_preeclampsia_group = df[df['先兆子痫'] == 0]
    preeclampsia_group = df[df['先兆子痫'] == 1]

    no_preeclampsia_preterm_rate = no_preeclampsia_group['早产_binary'].mean() * 100
    preeclampsia_preterm_rate = preeclampsia_group['早产_binary'].mean() * 100

    logger.info("Preterm birth rate comparison:")
    logger.info(f"  No preeclampsia group: {no_preeclampsia_preterm_rate:.2f}%")
    logger.info(f"  Preeclampsia group: {preeclampsia_preterm_rate:.2f}%")
    logger.info(f"  Rate difference: {preeclampsia_preterm_rate - no_preeclampsia_preterm_rate:.2f}%")

    contingency_2x2 = contingency_table.iloc[:-1, :-1].values
    if contingency_2x2.shape[0] < 2 or contingency_2x2.shape[1] < 2:
        logger.info("Insufficient data for statistical testing.")
        final_p_value = None
        significance = 'N/A'
    else:
        try:
            chi2, p_chi2, dof, expected = chi2_contingency(contingency_2x2)
            logger.info("Chi-square test:")
            logger.info(f"  Chi-square statistic: {chi2:.4f}")
            logger.info(f"  Degrees of freedom: {dof}")
            logger.info(f"  P value: {p_chi2:.4f}")

            if contingency_2x2.min() < 5:
                odds_ratio, p_fisher = fisher_exact(contingency_2x2)
                logger.info("Fisher exact test:")
                logger.info(f"  Odds ratio: {odds_ratio:.4f}")
                logger.info(f"  P value: {p_fisher:.4f}")
                final_p_value = p_fisher
            else:
                final_p_value = p_chi2

        except Exception as e:
            logger.info(f"Statistical test failed: {e}")
            final_p_value = None

        if final_p_value is not None:
            if final_p_value < 0.001:
                significance = "Highly significant (p < 0.001)"
            elif final_p_value < 0.01:
                significance = "Very significant (p < 0.01)"
            elif final_p_value < 0.05:
                significance = "Significant (p < 0.05)"
            else:
                significance = "Not significant (p >= 0.05)"

            logger.info(f"Statistical significance: {significance}")
        else:
            significance = 'N/A'

    # Plot preeclampsia delivery outcomes and preterm birth rate comparison.
    set_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Pie chart of delivery outcomes among patients with preeclampsia.
    if preterm_count + normal_count > 0:
        delivery_counts = preeclampsia_patients['sptb_1_1'].value_counts()
        delivery_labels = [_delivery_outcome_label(label) for label in delivery_counts.index]
        colors = ['#8ecae6', '#fb8500', '#ffb703', '#219ebc', '#d55e00']

        if len(delivery_counts) > 0:
            ax1.pie(
                delivery_counts.values,
                labels=delivery_labels,
                autopct='%1.1f%%',
                colors=colors[:len(delivery_counts)],
                startangle=90,
                textprops={'fontsize': DEFAULT_FONT_SIZE},
            )

        ax1.set_title(f'{dataset_label} preeclampsia delivery outcomes\n(n={total_preeclampsia})')
    else:
        ax1.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title(f'{dataset_label} preeclampsia delivery outcomes')

    groups = ['No preeclampsia', 'Preeclampsia']
    preterm_rates = [no_preeclampsia_preterm_rate, preeclampsia_preterm_rate]

    bars = ax2.bar(groups, preterm_rates, color=['skyblue', 'salmon'])
    ax2.set_ylabel('Preterm birth rate (%)')
    ax2.set_title('Preterm birth rate by preeclampsia status')
    ax2.set_ylim(0, max(preterm_rates) * 1.2 if max(preterm_rates) > 0 else 1)

    for bar, rate in zip(bars, preterm_rates):
        height = bar.get_height()
        y_offset = (max(preterm_rates) if max(preterm_rates) > 0 else 1) * 0.01
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            f'{rate:.2f}%',
            ha='center',
            va='bottom',
            fontsize=DEFAULT_FONT_SIZE,
        )

    if final_p_value is not None:
        max_rate = max(preterm_rates) if max(preterm_rates) > 0 else 1
        ax2.text(
            0.5,
            max_rate * 0.85,
            f'P = {final_p_value:.4f}',
            ha='center',
            va='center',
            fontsize=DEFAULT_FONT_SIZE,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
        )

    fig.tight_layout()
    figure_save_dir = build_figure_save_dir(log_path, "preeclampsia_stats")
    if figure_save_dir is not None:
        figure_path = figure_save_dir / f"{dataset_folder}_preeclampsia_stats.pdf"
        fig.savefig(figure_path, bbox_inches="tight")
        logger.info(f"Preeclampsia statistics figure saved to: {figure_path}")
    plt.close(fig)

    results = {
        'total_preeclampsia_cases': total_preeclampsia,
        'preterm_with_preeclampsia': preterm_count,
        'normal_with_preeclampsia': normal_count,
        'preterm_percentage_in_preeclampsia': preterm_percentage,
        'normal_percentage_in_preeclampsia': normal_percentage,
        'preeclampsia_preterm_rate': preeclampsia_preterm_rate,
        'no_preeclampsia_preterm_rate': no_preeclampsia_preterm_rate,
        'rate_difference': preeclampsia_preterm_rate - no_preeclampsia_preterm_rate,
        'p_value': final_p_value,
        'significance': significance,
        'delivery_distribution': preeclampsia_delivery_counts.to_dict(),
    }

    return results
