import itertools

import numpy as np
import pandas as pd

from datasets.tools import (
    forward_fill_pipeline_dynamic_static,
    normalize_df_with_statistics,
    normalize_y_reg,
)


def build_los_info(y_reg_list):
    los_info_list = list(itertools.chain.from_iterable(y_reg_list))
    los_info_np_array = np.array(los_info_list, dtype=float)
    los_info = {
        'los_mean': np.nanmean(los_info_np_array),
        'los_std': np.nanstd(los_info_np_array, ddof=1),
        'los_median': np.nanmedian(los_info_np_array),
    }
    los_array = np.array([np.nanmax(np.array(i, dtype=float)) for i in y_reg_list], dtype=float)
    los_p95 = np.nanpercentile(los_array, 95)
    los_p5 = np.nanpercentile(los_array, 5)
    filtered_los = np.array(los_array[(los_array >= los_p5) & (los_array <= los_p95)])
    los_info.update({"large_los": los_p95.item(), "threshold": np.nanmean(filtered_los) * 0.5})
    return los_info


def build_feature_norm_info(
    dynamic_mean,
    dynamic_std,
    dynamic_median,
    static_mean,
    static_std,
    static_median,
    dynamic_features,
    static_features,
):
    mean_dict = dynamic_mean.to_dict()
    std_dict = dynamic_std.to_dict()
    median_dict = dynamic_median.to_dict()
    static_mean_dict = static_mean.to_dict()
    static_std_dict = static_std.to_dict()
    static_median_dict = static_median.to_dict()
    return {
        'mean': mean_dict,
        'std': std_dict,
        'median': median_dict,
        'dynamic_mean': mean_dict,
        'dynamic_std': std_dict,
        'dynamic_median': median_dict,
        'static_mean': static_mean_dict,
        'static_std': static_std_dict,
        'static_median': static_median_dict,
        'dynamic_features': dynamic_features,
        'static_features': static_features,
    }


def save_split_pickles(
    output_dir,
    split_name,
    x_dynamic,
    x_static,
    y,
    y_nan_mask,
    pid,
    time_stamp,
    pregnant_week,
    time_interval,
    missing_mask,
    analysis_label_mask=None,
):
    pd.to_pickle(x_dynamic, output_dir / f"{split_name}_x.pkl")
    pd.to_pickle(x_static, output_dir / f"{split_name}_x_static.pkl")
    pd.to_pickle(y, output_dir / f"{split_name}_y.pkl")
    pd.to_pickle(y_nan_mask, output_dir / f"{split_name}_y_nan_mask.pkl")
    pd.to_pickle(pid, output_dir / f"{split_name}_pid.pkl")
    pd.to_pickle(time_stamp, output_dir / f"{split_name}_time_stamp.pkl")
    pd.to_pickle(pregnant_week, output_dir / f"{split_name}_pregnant_week.pkl")
    pd.to_pickle(time_interval, output_dir / f"{split_name}_time_interval.pkl")
    pd.to_pickle(missing_mask, output_dir / f"{split_name}_missing_mask.pkl")
    if analysis_label_mask is not None and split_name == "test":
        pd.to_pickle(analysis_label_mask, output_dir / "test_analysis_label_mask.pkl")


def export_final_training_dataset(
    output_dir,
    df_dynamic,
    df_static,
    dynamic_feature_list,
    y_cls_list,
    y_reg_list,
    pid_list,
    y_nan_mask_list,
    time_stamp_list,
    pregnant_week_list,
    time_interval_list,
    missing_mask_list,
    logger,
    cohort_name,
    analysis_label_mask_list=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    final_y = [[[i, j] for i, j in zip(k, l)] for k, l in zip(y_cls_list, y_reg_list)]
    final_x = df_dynamic.copy()
    final_x_static = df_static.copy()
    final_x.sort_values(by=["PID", "报告时间"], inplace=True)
    final_x_static = final_x_static.set_index("PID").loc[pid_list].reset_index()

    dynamic_median = final_x[dynamic_feature_list].agg('median', skipna=True)
    static_feature_list = [col for col in final_x_static.columns if col not in ['PID', 'sptb_1_1']]
    static_median = final_x_static[static_feature_list].agg('median', skipna=True)

    final_x, final_x_static = forward_fill_pipeline_dynamic_static(
        final_x,
        final_x_static,
        dynamic_median,
        static_median,
        static_feature_list,
        dynamic_feature_list,
    )

    dynamic_mean = final_x[dynamic_feature_list].mean(skipna=True)
    dynamic_std = final_x[dynamic_feature_list].std(skipna=True, ddof=1)
    static_mean = final_x_static[static_feature_list].mean(skipna=True)
    static_std = final_x_static[static_feature_list].std(skipna=True, ddof=1)

    final_x = normalize_df_with_statistics(final_x, dynamic_feature_list, dynamic_mean, dynamic_std)
    final_x_static = normalize_df_with_statistics(final_x_static, static_feature_list, static_mean, static_std)

    final_x_3d_list = []
    for _, group_df in final_x.groupby('PID'):
        sequence_data = group_df[dynamic_feature_list].values.tolist()
        final_x_3d_list.append(sequence_data)
    final_x_static_3d_list = [i for i in final_x_static[static_feature_list].values.tolist()]

    los_info = build_los_info(y_reg_list)
    feature_norm_info = build_feature_norm_info(
        dynamic_mean,
        dynamic_std,
        dynamic_median,
        static_mean,
        static_std,
        static_median,
        dynamic_feature_list,
        static_feature_list,
    )
    final_y_normalized = normalize_y_reg(
        final_y,
        los_info['los_mean'],
        los_info['los_std'],
        los_info.get('large_los'),
    )

    pd.to_pickle(los_info, output_dir / "los_info.pkl")
    pd.to_pickle(feature_norm_info, output_dir / "feature_norm_info.pkl")
    for split_name in ["train", "val", "test"]:
        save_split_pickles(
            output_dir,
            split_name,
            final_x_3d_list,
            final_x_static_3d_list,
            final_y_normalized,
            y_nan_mask_list,
            pid_list,
            time_stamp_list,
            pregnant_week_list,
            time_interval_list,
            missing_mask_list,
            analysis_label_mask_list,
        )

    logger.info(f"{cohort_name} final full-cohort training view saved to: {output_dir}")
    logger.info(f"{cohort_name} final patient count: {len(pid_list)}")
    logger.info(f"{cohort_name} final dynamic features: {dynamic_feature_list}")
    logger.info(f"{cohort_name} final static features: {static_feature_list}")
    logger.info(f"{cohort_name} final largest sequence length: {max(len(i) for i in final_x_3d_list)}")
    logger.info(f"{cohort_name} final labdim: {len(final_x_3d_list[0][0])}")
    logger.info(f"{cohort_name} final demodim: {len(final_x_static_3d_list[0])}")
    logger.info(
        f"{cohort_name} final train/val/test files are full-cohort aliases for loader compatibility, "
        "not independent data splits."
    )
