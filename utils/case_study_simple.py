import math
import os
import traceback

import numpy as np
import torch

from metrics import reverse_los
from pipelines import DlPipeline, MlPipeline
from utils.case_study_combined_plot import plot_combined_case_study
from utils.case_study_data import get_preprocessed_patient_data
from utils.case_study_logger import get_case_study_logger


def run_simple_patient_case_study(
    pipeline_instance_for_study, # Directly pass the loaded and processed pipeline instance
    config,
    patient_id_str,
    feature_names,
    actual_event_time_identifier=None,
    dataset_path=None,
    output_dir=None
):
    """
    简化版的案例研究函数，直接使用每个时刻的数据进行预测，
    而不进行n-to-1的注意力压缩。这种方法适合网站使用的简单场景。
    """
    logger = get_case_study_logger(config, 'combined_case_study')

    logger.info(f"\n--- 运行简化版案例研究（无注意力压缩）: {patient_id_str} ---")
    logger.info(f"配置: {config}")

    # Make sure the model is in evaluation mode
    if hasattr(pipeline_instance_for_study, 'eval'):
        pipeline_instance_for_study.eval()
        model_type_str = "深度学习模型" if (isinstance(pipeline_instance_for_study, DlPipeline)) else "机器学习模型"
        logger.info(f"{model_type_str} {config['model']} 已设置为评估模式。")

    # Equipment handling
    target_device_obj = torch.device("cpu")

    # Get risk threshold
    final_risk_threshold_to_use = 0.5
    if 'risk_threshold' in config and isinstance(config['risk_threshold'], (float, int)):
        final_risk_threshold_to_use = config['risk_threshold']
    elif hasattr(pipeline_instance_for_study, 'optimal_decision_threshold') and \
       pipeline_instance_for_study.optimal_decision_threshold is not None:
        final_risk_threshold_to_use = pipeline_instance_for_study.optimal_decision_threshold

    logger.info(f"使用决策阈值: {final_risk_threshold_to_use:.4f}")

    # Get the raw data - here you need to get the raw data at each moment, not the cumulative sequence
    patient_sequential_data_inputs, patient_y, actual_event_time_from_data,pregnant_weeks_from_data, actual_event_week_from_data = get_preprocessed_patient_data(
        dataset_path,
        patient_id_str,
        config,
        dataset_mode='val' if config['dataset'] not in ['Obstetrics_solo', 'Obstetrics_multi'] else 'test',
    )

    if not patient_sequential_data_inputs:
        logger.info(f"无法为患者 {patient_id_str} 加载数据。")
        return

    # Store prediction results at each moment
    time_identifiers = []
    classification_predictions = []
    regression_predictions = []

    logger.info(f"为患者 {patient_id_str} 的每个时间点生成简化预测...")

    context_manager = torch.no_grad() if (isinstance(pipeline_instance_for_study, DlPipeline)) else open(os.devnull, 'w')

    with context_manager:
        for i, (time_id, model_input_dict_for_step) in enumerate(patient_sequential_data_inputs):
            current_clf_prob = float('nan')
            current_reg_value = float('nan')

            if isinstance(pipeline_instance_for_study, DlPipeline):
                # Deep Learning Model - Simplified Version
                try:
                    # Prepare batch data
                    batch_on_device_dl = {}
                    for key, tensor_val in model_input_dict_for_step.items():
                        if isinstance(tensor_val, torch.Tensor):
                            batch_on_device_dl[key] = tensor_val.to(target_device_obj)
                        else:
                            batch_on_device_dl[key] = tensor_val

                    x_dl = batch_on_device_dl["x"]          # (1, seq_len, features)
                    x_static_dl = batch_on_device_dl["x_static"]  # (1, static_features)
                    lens_dl = batch_on_device_dl["lens"]    # (1,)
                    time_interval_dl = batch_on_device_dl["time_interval"]  # (1, seq_len)

                    # Simplified method: directly use the characteristics of the current moment, without using the cumulative sequence
                    # We only take the features of the current moment (the last moment)
                    current_step = lens_dl.item() - 1  # Index of the current valid moment

                    # Extract dynamic features at the current moment
                    current_dynamic_features = x_dl[0, current_step, :]  # (features,)
                    current_static_features = x_static_dl[0, :]          # (static_features,)

                    # Merge Features - Simple feature splicing
                    combined_features = torch.cat([current_dynamic_features, current_static_features], dim=0)

                    # Create a simple input: using only the current moment, length 1
                    simple_x = current_dynamic_features.unsqueeze(0).unsqueeze(0)  # (1, 1, features)
                    simple_lens = torch.tensor([1], device=x_dl.device)           # (1,)
                    simple_time_interval = torch.zeros(1, 1, device=x_dl.device)  # (1, 1)

                    task_type = config.get("task")

                    if task_type == "multitask":
                        # Multi-task prediction
                        raw_outcome_logits = pipeline_instance_for_study._get_logits_for_calibration(
                            simple_x, x_static_dl, simple_lens, simple_time_interval
                        )
                        # Because simple_x only has 1 time step, we directly take the 0th position.
                        outcome_logit = raw_outcome_logits[0, 0, :]  # Fix: take 0th position instead of last

                        if hasattr(pipeline_instance_for_study, 'calibrated') and pipeline_instance_for_study.calibrated:
                            scaler = pipeline_instance_for_study.calibration_scaler.to(outcome_logit.device)
                            calibrated_logit = scaler(outcome_logit)
                            current_clf_prob = torch.sigmoid(calibrated_logit).item()
                        else:
                            current_clf_prob = torch.sigmoid(outcome_logit).item()

                        raw_los_output = pipeline_instance_for_study._get_raw_regression_output_for_calibration(
                            simple_x, x_static_dl, simple_lens, simple_time_interval
                        )
                        # Similarly, directly take the 0th position
                        los_output = raw_los_output[0, 0, :]  # Fix: take 0th position instead of last

                        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
                            reg_scaler = pipeline_instance_for_study.regression_calibrator.to(los_output.device)
                            calibrated_los = reg_scaler(los_output)
                        else:
                            calibrated_los = los_output

                        if calibrated_los.numel() == 1:
                            los_info_cfg = pipeline_instance_for_study.los_info
                            if los_info_cfg:
                                current_reg_value = reverse_los(calibrated_los.squeeze(), los_info_cfg).item()
                            else:
                                current_reg_value = calibrated_los.item()

                    elif task_type == "outcome":
                        # Classification tasks
                        raw_logits = pipeline_instance_for_study._get_logits_for_calibration(
                            simple_x, x_static_dl, simple_lens, simple_time_interval
                        )
                        # Take the 0th position directly
                        logit = raw_logits[0, 0, :]  # Fix: take 0th position instead of last

                        if hasattr(pipeline_instance_for_study, 'calibrated') and pipeline_instance_for_study.calibrated:
                            scaler = pipeline_instance_for_study.calibration_scaler.to(logit.device)
                            calibrated_logit = scaler(logit)
                            current_clf_prob = torch.sigmoid(calibrated_logit).item()
                        else:
                            current_clf_prob = torch.sigmoid(logit).item()

                    elif task_type == "los":
                        # return mission
                        raw_los_output = pipeline_instance_for_study._get_raw_regression_output_for_calibration(
                            simple_x, x_static_dl, simple_lens, simple_time_interval
                        )
                        # Take the 0th position directly
                        los_output = raw_los_output[0, 0, :]  # Fix: take 0th position instead of last

                        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
                            reg_scaler = pipeline_instance_for_study.regression_calibrator.to(los_output.device)
                            calibrated_los = reg_scaler(los_output)
                        else:
                            calibrated_los = los_output

                        if calibrated_los.numel() == 1:
                            los_info_cfg = pipeline_instance_for_study.los_info
                            if los_info_cfg:
                                current_reg_value = reverse_los(calibrated_los.squeeze(), los_info_cfg).item()
                            else:
                                current_reg_value = calibrated_los.item()

                except Exception as e:
                    logger.info(f"简化DL预测出错 (时间点 {time_id}): {e}")
                    logger.info(traceback.format_exc())

            elif isinstance(pipeline_instance_for_study, MlPipeline):
                # Machine Learning Model - Simplified Version
                try:
                    # Get the characteristics of the current moment
                    x_dyn_tensor = model_input_dict_for_step["x"]    # (1, seq_len, features)
                    x_stat_tensor = model_input_dict_for_step["x_static"]  # (1, static_features)

                    # Only use dynamic features at the last moment
                    x_dyn_np = x_dyn_tensor.cpu().numpy().squeeze(0)  # (seq_len, features)
                    x_stat_np = x_stat_tensor.cpu().numpy().squeeze(0)  # (static_features,)

                    # Get the dynamic characteristics of the last moment
                    current_dynamic = x_dyn_np[-1, :]  # (features,)

                    # Merge dynamic features and static features at the current moment
                    combined_input = np.concatenate([current_dynamic, x_stat_np]).reshape(1, -1)  # (1, features)

                    # Use ML models for predictions
                    predictions = pipeline_instance_for_study.predict_calibrated(combined_input)

                    if predictions is not None and len(predictions) > 0:
                        prediction = predictions[0]

                        ml_task_type = pipeline_instance_for_study.task
                        if ml_task_type == "outcome":
                            current_clf_prob = float(prediction)
                        elif ml_task_type == "los":
                            los_info_cfg = pipeline_instance_for_study.los_info
                            if los_info_cfg:
                                current_reg_value = reverse_los(prediction, los_info_cfg).item()
                            else:
                                current_reg_value = float(prediction)

                except Exception as e:
                    logger.info(f"简化ML预测出错 (时间点 {time_id}): {e}")
                    logger.info(traceback.format_exc())

            # Store results
            time_identifiers.append(time_id)
            classification_predictions.append(current_clf_prob)
            regression_predictions.append(current_reg_value)

            logger.info(f"  时间点 {time_id}: "
                  f"分类概率: {f'{current_clf_prob:.4f}' if not math.isnan(current_clf_prob) else 'N/A'}, "
                  f"回归值: {f'{current_reg_value:.4f}' if not math.isnan(current_reg_value) else 'N/A'}")

    if not time_identifiers:
        logger.info(f"患者 {patient_id_str} 没有成功处理的时间点数据。")
        return

    # Determine final patient outcome label
    patient_outcome_label = '未知结局'
    if patient_y is not None and len(patient_y) > 0:
        final_outcome_val = np.array(patient_y[-1])[0]
        if config['dataset'] in ['Obstetrics_solo', 'Obstetrics_multi']:
            patient_outcome_label = '早产' if final_outcome_val == 1 else '正常分娩'
        else:
            patient_outcome_label = '死亡' if final_outcome_val == 1 else '存活'

    # Get calibration status display
    clf_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'calibrated', False) or getattr(pipeline_instance_for_study, 'classification_calibrated', False) else "(Uncalibrated)"
    reg_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'regression_calibrated', False) else "(Uncalibrated)"

    # Plot the results
    logger.info("\n生成简化版案例研究图表...")
    plot_combined_case_study(
        patient_id_str=f"{patient_id_str}_简化版",  # Add identifier after patient ID to differentiate
        patient_outcome_label=patient_outcome_label,
        config=config,
        time_identifiers=time_identifiers,
        classification_predictions=classification_predictions,
        regression_predictions=regression_predictions,
        actual_event_time_identifier=actual_event_time_from_data,
        actual_event_week_val=actual_event_week_from_data,
        final_risk_threshold_to_use=final_risk_threshold_to_use,
        clf_calib_display=clf_calib,
        reg_calib_display=reg_calib,
        output_dir=output_dir
    )

    logger.info(f"简化版案例研究完成: {patient_id_str}")

    return time_identifiers, classification_predictions, regression_predictions
