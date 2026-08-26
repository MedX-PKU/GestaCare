"""
Dynamic feature trend plotting.

This Python implementation follows the original R workflow: reshape dynamic
features to long format, split records into Term and Preterm groups, and draw
LOESS-smoothed trends with span=0.75 for each feature. Gestational age is
calculated from report date and last menstrual period. The plotting style is
kept close to the original ggplot2 facet figure while using the repository-wide
Arial font settings.
"""

import logging
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

from utils.figure_paths import build_figure_save_dir, normalize_dataset_folder
from utils.set_font import (
    AXIS_LABEL_FONT_SIZE,
    DEFAULT_FONT_SIZE,
    FONT_NAME,
    FONT_STYLE,
    FONT_WEIGHT,
    TICK_LABEL_FONT_SIZE,
    set_font,
)

FEATURE_DISPLAY_NAMES = {
    "PT": "PT (s)",
    "APTT": "APTT (s)",
    "TT": "TT (s)",
    "Fib": "Fib (g/L)",
    "Ddimer": "Ddimer (mg/L)",
    "PAPTT": "PAPTT (ratio)",
    "PTT": "PTT (ratio)",
    "ALT": "ALT (U/L)",
    "AST": "AST (U/L)",
    "ALP": "ALP (U/L)",
    "TP": "TP (g/L)",
    "ALB": "ALB (g/L)",
    "GLB": "GLB (g/L)",
    "TB": "TB (μmol/L)",
    "DB": "DB (μmol/L)",
    "TBA": "TBA (μmol/L)",
    "Urea": "Urea (mmol/L)",
    "Cr": "Cr (μmol/L)",
    "UA": "UA (μmol/L)",
    "CO2": "CO2 (mmol/L)",
    "Na": "Na (mmol/L)",
    "K": "K (mmol/L)",
    "Cl": "Cl (mmol/L)",
    "Ca": "Ca (mmol/L)",
    "P": "P (mmol/L)",
    "FPG": "FPG (mmol/L)",
    "TSH": "TSH (mIU/L)",
    "T4": "T4 (μg/dL)",
    "FT4": "FT4 (ng/dL)",
    "FT3": "FT3 (pmol/L)",
    "WBC": "WBC (10^9/L)",
    "NE": "NE (10^9/L)",
    "MO": "MO (10^9/L)",
    "BAS": "BAS (10^9/L)",
    "EOS": "EOS (10^9/L)",
    "NE_pctn": "NE_pctn (%)",
    "MO_pctn": "MO_pctn (%)",
    "BAS_pctn": "BAS_pctn (%)",
    "EOS_pctn": "EOS_pctn (%)",
    "RBC": "RBC (10^12/L)",
    "Hb": "Hb (g/L)",
    "MCV": "MCV (fL)",
    "RDW_CV": "RDW_CV (%)",
    "RDW_SD": "RDW_SD (fL)",
    "PLT": "PLT (10^9/L)",
    "MPV": "MPV (fL)",
    "PCT": "PCT (%)",
    "PDW": "PDW (fL)",
    "CL": "Cervical length (cm)",
    "MRA": "Real-time age (years)",
}

GROUP_COLORS = {
    "Term": "#0379ab",
    "Preterm": "#f09d20",
}


def _validate_required_columns(df, required_columns, table_name):
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"{table_name} is missing required columns: {missing_columns}")


def _prepare_dynamic_feature_data(df_dynamic, df_demographic, logger):
    _validate_required_columns(df_dynamic, ["PID", "报告时间"], "df_dynamic")
    _validate_required_columns(df_demographic, ["PID", "sptb_1_1", "末次月经日期"], "df_demographic")

    feature_columns = [col for col in FEATURE_DISPLAY_NAMES if col in df_dynamic.columns]
    missing_feature_columns = [col for col in FEATURE_DISPLAY_NAMES if col not in df_dynamic.columns]
    if missing_feature_columns:
        logger.info(f"Skipped missing dynamic feature columns: {missing_feature_columns}")
    if not feature_columns:
        raise ValueError("No supported dynamic feature columns were found.")

    df = pd.merge(
        df_dynamic[["PID", "报告时间", *feature_columns]].copy(),
        df_demographic[["PID", "sptb_1_1", "末次月经日期"]].copy(),
        on="PID",
        how="left",
    )
    df["报告时间"] = pd.to_datetime(df["报告时间"], errors="coerce")
    df["末次月经日期"] = pd.to_datetime(df["末次月经日期"], errors="coerce")
    df["gestational_age_weeks"] = (df["报告时间"] - df["末次月经日期"]).dt.days / 7
    df["group"] = np.where(df["sptb_1_1"].astype(str).str.contains("早产", na=False), "Preterm", "Term")

    long_df = df.melt(
        id_vars=["PID", "gestational_age_weeks", "group"],
        value_vars=feature_columns,
        var_name="feature",
        value_name="value",
    )
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    long_df["variable"] = long_df["feature"].map(FEATURE_DISPLAY_NAMES)
    long_df = long_df.replace([np.inf, -np.inf], np.nan)
    long_df = long_df.dropna(subset=["gestational_age_weeks", "group", "value", "variable"])
    long_df = long_df[(long_df["gestational_age_weeks"] >= 0) & (long_df["gestational_age_weeks"] <= 40)]
    return long_df


def _fit_local_quadratic(x, y, x_point, neighbor_count, min_points):
    distances = np.abs(x - x_point)
    neighbor_idx = np.argpartition(distances, neighbor_count - 1)[:neighbor_count]
    local_x = x[neighbor_idx]
    local_y = y[neighbor_idx]
    local_distances = distances[neighbor_idx]

    bandwidth = np.nanmax(local_distances)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        duplicate_mask = distances == 0
        if duplicate_mask.sum() >= min_points:
            local_x = x[duplicate_mask]
            local_y = y[duplicate_mask]
            centered_x = local_x - x_point
            weights = np.ones_like(local_y, dtype=float)
        else:
            return None
    else:
        scaled_distance = np.clip(local_distances / bandwidth, 0, 1)
        weights = (1 - scaled_distance**3) ** 3
        centered_x = local_x - x_point

    finite_mask = np.isfinite(centered_x) & np.isfinite(local_y) & np.isfinite(weights) & (weights > 0)
    centered_x = centered_x[finite_mask]
    local_y = local_y[finite_mask]
    weights = weights[finite_mask]
    if len(local_y) < min_points:
        return None

    degree = min(2, max(0, len(np.unique(centered_x)) - 1), len(local_y) - 1)
    design = np.column_stack([centered_x**power for power in range(degree + 1)])
    sqrt_weights = np.sqrt(weights)
    weighted_design = design * sqrt_weights[:, None]
    weighted_y = local_y * sqrt_weights

    try:
        beta, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
    except np.linalg.LinAlgError:
        return None

    fitted = design @ beta
    residuals = local_y - fitted
    weight_sum = weights.sum()
    if weight_sum <= 0:
        return None

    effective_n = weight_sum**2 / np.sum(weights**2)
    denominator = max(effective_n - (degree + 1), 1)
    sigma_squared = np.sum(weights * residuals**2) / denominator
    xtwx = (design.T * weights) @ design
    try:
        covariance = np.linalg.pinv(xtwx)
    except np.linalg.LinAlgError:
        covariance = np.zeros((degree + 1, degree + 1), dtype=float)

    standard_error = np.sqrt(max(float(sigma_squared * covariance[0, 0]), 0.0))
    y_hat = float(beta[0])
    ci_width = 1.96 * standard_error
    return y_hat, y_hat - ci_width, y_hat + ci_width


def _loess_with_ci(x_values, y_values, x_limits, span=0.75, grid_size=80, min_points=5):
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    valid_mask = np.isfinite(x) & np.isfinite(y)
    x = x[valid_mask]
    y = y[valid_mask]

    if len(x) < min_points or np.nanstd(x) == 0:
        return None

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x_grid_min = max(x_limits[0], np.nanmin(x))
    x_grid_max = min(x_limits[1], np.nanmax(x))
    if x_grid_max <= x_grid_min:
        return None

    x_grid = np.linspace(x_grid_min, x_grid_max, grid_size)
    neighbor_count = min(len(x), max(min_points, int(ceil(span * len(x)))))
    y_grid = []
    lower_ci = []
    upper_ci = []
    for x_point in x_grid:
        fitted = _fit_local_quadratic(x, y, x_point, neighbor_count, min_points)
        if fitted is None:
            y_grid.append(np.nan)
            lower_ci.append(np.nan)
            upper_ci.append(np.nan)
        else:
            y_hat, lower, upper = fitted
            y_grid.append(y_hat)
            lower_ci.append(lower)
            upper_ci.append(upper)

    y_grid = np.asarray(y_grid, dtype=float)
    lower_ci = np.asarray(lower_ci, dtype=float)
    upper_ci = np.asarray(upper_ci, dtype=float)
    valid_grid_mask = np.isfinite(y_grid) & np.isfinite(lower_ci) & np.isfinite(upper_ci)
    if valid_grid_mask.sum() < 2:
        return None

    return x_grid[valid_grid_mask], y_grid[valid_grid_mask], lower_ci[valid_grid_mask], upper_ci[valid_grid_mask]


def _apply_axes_style(ax, show_x_tick_labels=True):
    ax.set_facecolor("white")
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", color="#dfdfe1", linewidth=0.3)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE, length=3, width=0.3, colors="black")
    if not show_x_tick_labels:
        ax.tick_params(axis="x", labelbottom=False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.5)

    ax.title.set_fontfamily(FONT_NAME)
    ax.title.set_fontstyle(FONT_STYLE)
    ax.title.set_fontweight(FONT_WEIGHT)
    ax.title.set_fontsize(DEFAULT_FONT_SIZE)


def create_dynamic_feature_statistics_plot(
    df_dynamic,
    df_demographic,
    dataset,
    logger=None,
    log_path=None,
    span=0.75,
    ncols=5,
    show=False,
):
    """
    Plot LOESS-smoothed longitudinal dynamic feature trends by delivery group.

    Args:
        df_dynamic (pd.DataFrame): Dynamic feature records with PID and report time.
        df_demographic (pd.DataFrame): Demographic records with delivery outcome
            and last menstrual period columns.
        dataset (str): Dataset label, e.g. 'solo' or 'twin'.
        logger: Logger used for analysis output.
        log_path (str or Path, optional): Base log path used to save the figure.
        span (float): LOESS smoothing span, matching the R loess span parameter.
        ncols (int): Number of facet columns.
        show (bool): Retained for compatibility; figures are not displayed.

    Returns:
        tuple: (fig, figure_path). figure_path is None when log_path is not provided.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    set_font()
    dataset_folder = normalize_dataset_folder(dataset)
    long_df = _prepare_dynamic_feature_data(df_dynamic, df_demographic, logger)

    if long_df.empty:
        raise ValueError("No valid dynamic feature records are available for plotting.")

    variables = sorted(long_df["variable"].dropna().unique().tolist())
    nrows = ceil(len(variables) / ncols)
    fig_width = 12
    fig_height = 16
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height), squeeze=False)
    fig.patch.set_facecolor("white")

    for idx, (ax, variable) in enumerate(zip(axes.ravel(), variables)):
        row_idx = idx // ncols
        feature_df = long_df[long_df["variable"] == variable]

        for group_name in ["Term", "Preterm"]:
            group_df = feature_df[feature_df["group"] == group_name]
            smoothed = _loess_with_ci(
                group_df["gestational_age_weeks"].to_numpy(),
                group_df["value"].to_numpy(),
                x_limits=(0, 40),
                span=span,
            )
            if smoothed is None:
                continue

            x_grid, y_grid, lower_ci, upper_ci = smoothed
            color = GROUP_COLORS[group_name]
            ax.plot(x_grid, y_grid, color=color, linewidth=0.8)
            ax.fill_between(x_grid, lower_ci, upper_ci, color=color, alpha=0.25, linewidth=0)

        ax.set_title(variable, pad=3)
        ax.set_xlabel("")
        ax.set_ylabel("")
        _apply_axes_style(ax, show_x_tick_labels=row_idx == nrows - 1)

    for ax in axes.ravel()[len(variables):]:
        ax.axis("off")

    legend_handles = [
        Line2D([], [], linestyle="none", alpha=0),
        (
            Patch(facecolor=GROUP_COLORS["Term"], alpha=0.25, edgecolor="none"),
            Line2D([0], [0], color=GROUP_COLORS["Term"], lw=0.8),
        ),
        (
            Patch(facecolor=GROUP_COLORS["Preterm"], alpha=0.25, edgecolor="none"),
            Line2D([0], [0], color=GROUP_COLORS["Preterm"], lw=0.8),
        ),
    ]
    legend = fig.legend(
        handles=legend_handles,
        labels=["Group", "Term", "Preterm"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.017),
        ncol=3,
        frameon=False,
        fontsize=TICK_LABEL_FONT_SIZE,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
        borderaxespad=0.0,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )
    legend_texts = legend.get_texts()
    if legend_texts:
        legend_texts[0].set_fontsize(TICK_LABEL_FONT_SIZE + 2)
    fig.text(
        0.5,
        0.045,
        "Gestational age (weeks)",
        ha="center",
        va="center",
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontfamily=FONT_NAME,
        fontstyle=FONT_STYLE,
        fontweight=FONT_WEIGHT,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.985,
        bottom=0.075,
        wspace=0.35,
        hspace=0.43,
    )

    figure_path = None
    figure_save_dir = build_figure_save_dir(log_path, "dynamic_feature_statistics")
    if figure_save_dir is not None:
        figure_path = figure_save_dir / f"{dataset_folder}_dynamic_feature_statistics.pdf"
        fig.savefig(figure_path)
        logger.info(f"Dynamic feature statistics figure saved to: {figure_path}")

    plt.close(fig)

    return fig, figure_path
