import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metrics import reverse_los
from pipelines import DlPipeline, MlPipeline
from utils.case_study_attention import plot_feature_attention_heatmap
from utils.case_study_combined_plot import plot_combined_case_study
from utils.case_study_data import get_preprocessed_patient_data
from utils.case_study_json import save_analysis_to_json
from utils.case_study_logger import get_case_study_logger


def run_single_patient_case_study(
                                pipeline_instance_for_study,
                                config,
                                patient_id_str,
                                feature_names,
                                actual_event_time_identifier=None,
                                dataset_path=None,
                                clear_cache_for_patient=False,
                                analyze_attention=False,
                                output_dir=None
                                ):
    logger = get_case_study_logger(config, 'combined_case_study')
    # --- DEBUG: Log the received config at the function entry ---
    logger.info(f"[DEBUG in run_single_patient_case_study] 函数启动, 接收到的 config['fold'] = {config.get('fold')}")
    # ------------------------------------------------------------------

    # --- Cache file path definition ---
    cache_dir = Path(f'./case_study_cache/{config["dataset"]}')
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_filename = cache_dir / f'patient_{patient_id_str}_model_{config["model"]}_fold{config["fold"]}_seed_{config["seed"]}.pkl'

    if clear_cache_for_patient:
        if cache_filename.exists():
            os.remove(cache_filename)
            logger.info(f"已为患者 {patient_id_str} 清除缓存文件: {cache_filename}")
        else:
            logger.info(f"无需清除，患者 {patient_id_str} 的缓存文件不存在。")
        return
    logger.info(f"\n--- 正在为患者运行案例研究: {patient_id_str} ---")
    logger.info(f"用于案例研究的最终配置 (含推断维度): {config}")

    logger.info(f"\n--- 正在为患者运行案例研究: {patient_id_str} (任务: {config['task']}) ---")

    if hasattr(pipeline_instance_for_study, 'eval'):
        pipeline_instance_for_study.eval()

    # Device processing (mainly for DL models, ML models usually run on CPU)
    target_device_obj = torch.device("cpu")
    if isinstance(pipeline_instance_for_study, DlPipeline):
        try:
            target_device_obj = next(pipeline_instance_for_study.parameters()).device
        except StopIteration:
            target_device_obj = getattr(pipeline_instance_for_study, "device", torch.device("cpu"))
            if not isinstance(target_device_obj, torch.device):
                target_device_obj = torch.device(target_device_obj)
        pipeline_instance_for_study.to(target_device_obj)
        logger.info(f"Deep learning model will run inference on device: {target_device_obj}")
        # Log calibration status
    if isinstance(pipeline_instance_for_study, DlPipeline):
        if hasattr(pipeline_instance_for_study, 'calibrated') and pipeline_instance_for_study.calibrated:
            logger.info(f"  加载的DL分类模型已校准，温度 T = {pipeline_instance_for_study.calibration_scaler.temperature.item():.4f}")
        else:
            logger.info("  警告: 加载的DL分类模型未标记为已校准/无校准模块。")
        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
            logger.info(f"  加载的DL回归模型已校准，Scale = {pipeline_instance_for_study.regression_calibrator.scale.item():.4f}, Bias = {pipeline_instance_for_study.regression_calibrator.bias.item():.4f}")
        else:
            logger.info("  警告: 加载的DL回归模型未标记为已校准/无校准模块。")
    elif isinstance(pipeline_instance_for_study, MlPipeline):
        if hasattr(pipeline_instance_for_study, 'classification_calibrated') and pipeline_instance_for_study.classification_calibrated:
            logger.info(f"  加载的ML分类模型已校准 (例如通过Platt Scaling)。")
        else:
            logger.info("  警告: 加载的ML分类模型未标记为已校准/无校准模块。")
        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
            logger.info(f"  加载的ML回归模型已校准 (例如通过线性缩放)。Scale={pipeline_instance_for_study.regression_cal_scale:.4f}, Bias={pipeline_instance_for_study.regression_cal_bias:.4f}")
        else:
            logger.info("  警告: 加载的ML回归模型未标记为已校准/无校准模块。")
    # Get the risk threshold for final use
    final_risk_threshold_to_use = 0.5 # First set an external default value or a default value within the script.
    if 'risk_threshold' in config and isinstance(config['risk_threshold'], (float, int)): # If defined in config
        final_risk_threshold_to_use = config['risk_threshold']
        logger.info(f"案例研究将优先使用config中定义的决策阈值: {final_risk_threshold_to_use:.4f}")
    elif hasattr(pipeline_instance_for_study, 'optimal_decision_threshold') and \
       pipeline_instance_for_study.optimal_decision_threshold is not None and \
       0 < pipeline_instance_for_study.optimal_decision_threshold < 1:
        final_risk_threshold_to_use = pipeline_instance_for_study.optimal_decision_threshold
        logger.info(f"案例研究将使用从模型加载的优化决策阈值: {final_risk_threshold_to_use:.4f}")
    else:
        logger.info(f"案例研究将使用默认的决策阈值: {final_risk_threshold_to_use:.4f} (config中未指定，模型内部阈值也未找到或无效)")

    patient_sequential_data_inputs, patient_y, actual_event_time_from_data, pregnant_weeks_from_data = get_preprocessed_patient_data(
        dataset_path,
        patient_id_str,
        config,
        dataset_mode='test',
    )

    if not patient_sequential_data_inputs:
        logger.info(f"未能加载或处理数据，跳过患者 {patient_id_str} 的案例分析。")
        return
    # Check if gestational age data is available
    if pregnant_weeks_from_data is None or len(pregnant_weeks_from_data) != len(patient_sequential_data_inputs):
        logger.info("Error: Gestational week data is missing or does not match the number of time steps. Aborting plot generation.")
        return

    # Initialize a list for plotting
    time_identifiers = []
    classification_predictions = []
    regression_predictions = []
    attention_data_by_timestep = {} # Used to store attention at each time step
    logger.info(f"正在为患者 {patient_id_str} 的每个时间点生成预测...")
    logger.info(f"正在为患者 {patient_id_str} 的每个时间点生成预测和注意力...")
    context_manager = torch.no_grad() if isinstance(pipeline_instance_for_study, DlPipeline) else open(os.devnull, 'w')

    with context_manager:
        for i, (_, model_input_dict_for_step) in enumerate(patient_sequential_data_inputs):
            time_id = pregnant_weeks_from_data[i] if pregnant_weeks_from_data and i < len(pregnant_weeks_from_data) else patient_sequential_data_inputs[i][0]
            time_id = round(time_id, 1)
            # Initialize prediction value to NaN
            current_clf_prob = float('nan')
            current_reg_value = float('nan')

            if isinstance(pipeline_instance_for_study, DlPipeline):
                batch_on_device_dl = {}
                try:
                    for key, tensor_val in model_input_dict_for_step.items():
                        if isinstance(tensor_val, torch.Tensor): batch_on_device_dl[key] = tensor_val.to(target_device_obj) # target_device_obj is defined in the DL branch
                        else: batch_on_device_dl[key] = tensor_val
                except Exception as e_device_dl:
                    logger.info(f"错误：将DL输入数据移至设备 {target_device_obj} 时失败 (时间点 {time_id}): {e_device_dl}")
                    continue
                try:
                    x_dl, x_static_dl, lens_dl ,time_interval_dl= batch_on_device_dl["x"], batch_on_device_dl["x_static"], batch_on_device_dl["lens"],batch_on_device_dl["time_interval"]
                    task_type = config.get("task")

                    # Get the attention value at each time step
                    if config["model"] in ["GestaCare"] and analyze_attention:
                            padding_idx_mask = torch.arange(x_dl.size(1), device=x_dl.device)[None, :] >= lens_dl.to(x_dl.device)[:, None]
                            input_mask = ~padding_idx_mask

                            # Call ehr_encoder directly (i.e. AICare instance)
                            encoder_outputs = pipeline_instance_for_study.ehr_encoder(
                                x_dl,
                                x_static_dl,
                                input_mask,
                                time_interval_dl,
                                return_attention=True
                            )
                            _, _, temporal_attn, feature_attn = encoder_outputs

                            if feature_attn is not None:
                                feature_attn_to_plot = feature_attn.squeeze(0)
                                cumulative_time_labels = [rec[0] for rec in patient_sequential_data_inputs[:lens_dl.item()]]
                                plot_feature_attention_heatmap(
                                    feature_attn_to_plot,
                                    cumulative_time_labels,
                                    feature_names, # Use the passed feature name
                                    patient_id_str,
                                    time_id,
                                    config,
                                    output_dir=output_dir
                                )
                                # Extract the attention weight of the current step (i.e. the last step of the sequence)
                                attention_scores = feature_attn.squeeze(0)[-1, :].cpu().tolist()
                                # Correspond feature names to weights and store them in the dictionary
                                attention_dict = dict(zip(feature_names, attention_scores))
                                attention_data_by_timestep[time_id] = attention_dict # Store attention at the current time step


                    if task_type == "multitask":
                        raw_outcome_logits_padded = pipeline_instance_for_study._get_logits_for_calibration(x_dl,x_static_dl,lens_dl,time_interval_dl)
                        last_time_step_raw_outcome_logit = raw_outcome_logits_padded[0, -1, :]
                        if hasattr(pipeline_instance_for_study, 'calibrated') and pipeline_instance_for_study.calibrated:
                            scaler = pipeline_instance_for_study.calibration_scaler.to(last_time_step_raw_outcome_logit.device)
                            calibrated_logit = scaler(last_time_step_raw_outcome_logit)
                            current_clf_prob_tensor = torch.sigmoid(calibrated_logit)
                        else:
                            current_clf_prob_tensor = torch.sigmoid(last_time_step_raw_outcome_logit)
                        current_clf_prob = current_clf_prob_tensor.item()

                        raw_los_output_padded = pipeline_instance_for_study._get_raw_regression_output_for_calibration(x_dl, x_static_dl, lens_dl,time_interval_dl)
                        last_time_step_raw_los_output = raw_los_output_padded[0, -1, :]
                        calibrated_los_output = last_time_step_raw_los_output
                        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
                            reg_scaler = pipeline_instance_for_study.regression_calibrator.to(last_time_step_raw_los_output.device)
                            calibrated_los_output = reg_scaler(last_time_step_raw_los_output)
                        if calibrated_los_output.numel() == 1:
                            los_info_cfg = pipeline_instance_for_study.los_info # Get from pipeline
                            if los_info_cfg:
                                current_reg_value_reversed = reverse_los(calibrated_los_output.squeeze(), los_info_cfg)
                                current_reg_value = current_reg_value_reversed.item()
                            else: current_reg_value = calibrated_los_output.item() # Unable to reverse conversion
                        else: logger.info(f"警告: DL多任务的LOS输出非标量 at {time_id}.")

                    elif task_type == "outcome":
                        raw_logits_padded = pipeline_instance_for_study._get_logits_for_calibration(x_dl,x_static_dl,lens_dl,time_interval_dl)
                        last_time_step_raw_logit = raw_logits_padded[0, -1, :]
                        if hasattr(pipeline_instance_for_study, 'calibrated') and pipeline_instance_for_study.calibrated:
                            scaler = pipeline_instance_for_study.calibration_scaler.to(last_time_step_raw_logit.device)
                            calibrated_logit = scaler(last_time_step_raw_logit)
                            current_clf_prob_tensor = torch.sigmoid(calibrated_logit)
                        else:
                            current_clf_prob_tensor = torch.sigmoid(last_time_step_raw_logit)
                        current_clf_prob = current_clf_prob_tensor.item()

                    elif task_type == "los":
                        raw_los_output_padded = pipeline_instance_for_study._get_raw_regression_output_for_calibration(x_dl, x_static_dl, lens_dl,time_interval_dl)
                        last_time_step_raw_los_output = raw_los_output_padded[0, -1, :]
                        calibrated_los_output = last_time_step_raw_los_output
                        if hasattr(pipeline_instance_for_study, 'regression_calibrated') and pipeline_instance_for_study.regression_calibrated:
                            reg_scaler = pipeline_instance_for_study.regression_calibrator.to(last_time_step_raw_los_output.device)
                            calibrated_los_output = reg_scaler(last_time_step_raw_los_output)
                        if calibrated_los_output.numel() == 1:
                            los_info_cfg = pipeline_instance_for_study.los_info
                            if los_info_cfg:
                                current_reg_value_reversed = reverse_los(calibrated_los_output.squeeze(), los_info_cfg)
                                current_reg_value = current_reg_value_reversed.item()
                            else: current_reg_value = calibrated_los_output.item()
                        else: logger.info(f"警告: DL LOS任务的输出非标量 at {time_id}.")

                except Exception as e_pred_dl:
                    logger.info(f"DL模型 ({config['model']}) 预测或解析输出时出错 (时间点 {time_id}): {e_pred_dl}")
                    # import traceback; logger.info(traceback.format_exc()) # keep for debugging

            elif isinstance(pipeline_instance_for_study, MlPipeline):
                # --- Machine learning model prediction logic ---
                try:
                    # Prepare Numpy input from model_input_dict_for_step (containing PyTorch tensors)
                    x_dyn_tensor = model_input_dict_for_step["x"]
                    x_stat_tensor = model_input_dict_for_step["x_static"]

                    # Convert to NumPy, which is part of what _extract_data_from_batch_for_ml does
                    # But here we are processing time series by time series, not the entire batch
                    # model_input_dict_for_step["x"] returned by get_preprocessed_patient_data
                    # Already the cumulative sequence (1, k+1, lab_dim) at a specific time point k
                    x_dyn_np_cumulative = x_dyn_tensor.cpu().numpy().squeeze(0)  # (k+1, lab_dim)
                    x_stat_np_single = x_stat_tensor.cpu().numpy().squeeze(0) # (demo_dim)

                    num_time_points_in_cumulative_seq = x_dyn_np_cumulative.shape[0]
                    if num_time_points_in_cumulative_seq == 0:
                        # This branch should not be easily entered while get_preprocessed_patient_data is working properly
                        time_identifiers.append(time_id); classification_predictions.append(float('nan')); regression_predictions.append(float('nan'))
                        logger.info(f"  ML 时间点: {time_id}, 空累积序列")
                        continue

                    # Prepare input for XGBoost: merge static features at each time point, expand dimensions
                    expanded_stat_np = np.tile(x_stat_np_single, (num_time_points_in_cumulative_seq, 1))
                    # The shape of final_input_np_for_ml is (k+1, lab_dim + demo_dim)
                    final_input_np_for_ml = np.hstack((x_dyn_np_cumulative, expanded_stat_np))

                    # Use the predict_calibrated method of MlPipeline
                    # It handles the internal call to self.model and the application of calibration
                    # predict_calibrated expects input to be flattened (N_samples, N_features)
                    # In this case of accumulating time points one by one, N_samples is num_time_points_in_cumulative_seq
                    predictions_at_all_steps_in_cumulative_seq = pipeline_instance_for_study.predict_calibrated(final_input_np_for_ml)

                    # What we need is a prediction based on the last time point of the current complete cumulative sequence
                    if predictions_at_all_steps_in_cumulative_seq is not None and len(predictions_at_all_steps_in_cumulative_seq) > 0:
                        final_prediction_for_this_time_id = predictions_at_all_steps_in_cumulative_seq[-1]

                        ml_task_type = pipeline_instance_for_study.task # MlPipeline's own tasks
                        if ml_task_type == "outcome":
                            current_clf_prob = float(final_prediction_for_this_time_id)
                        elif ml_task_type == "los":
                            # denormalization
                            los_info_cfg = pipeline_instance_for_study.los_info
                            if los_info_cfg:
                                current_reg_value_reversed = reverse_los(final_prediction_for_this_time_id, los_info_cfg)
                                current_reg_value = current_reg_value_reversed.item()
                                logger.info(f"  ML LOS预测反归一化: {current_reg_value:.4f} (原始预测: {final_prediction_for_this_time_id:.4f})")
                            current_reg_value = float(current_reg_value)
                    else:
                        logger.info(f"警告: ML模型在时间点 {time_id} 未返回有效预测。")

                except Exception as e_pred_ml:
                    logger.info(f"ML模型 ({config['model']}) 案例研究预测时出错 (时间点 {time_id}): {e_pred_ml}")
                    # import traceback; logger.info(traceback.format_exc()) # Uncomment when debugging

            time_identifiers.append(time_id)
            classification_predictions.append(current_clf_prob)
            regression_predictions.append(current_reg_value)
            logger.info(f"  时间点: {time_id}, "
                  f"分类概率: {f'{current_clf_prob:.4f}' if not math.isnan(current_clf_prob) else 'N/A'}, "
                  f"回归值: {f'{current_reg_value:.4f}' if not math.isnan(current_reg_value) else 'N/A'}")
    if not time_identifiers:
        logger.info(f"患者 {patient_id_str} 没有成功处理的时间点数据用于绘图。")
        return None, [], [] # Return None to indicate that drawing is not applicable

    # --- Cache processing and drawing decision logic ---
    cached_data = {}
    if cache_filename.exists():
        logger.info(f"找到现有缓存文件: {cache_filename}")
        try:
            cached_data = pd.read_pickle(cache_filename)
        except Exception as e:
            logger.info(f"读取缓存文件失败: {e}。将创建新缓存。")
            cached_data = {}

    # 2. Prepare and store data for the current task
    task_type = config['task']
    current_task_data = {
        'time_identifiers': time_identifiers,
        'patient_y': patient_y,
        'actual_event_time_identifier': actual_event_time_from_data,
        'config': config,
    }

    # Get calibration and threshold information
    final_risk_threshold = getattr(pipeline_instance_for_study, 'optimal_decision_threshold', 0.5)
    if task_type == 'outcome':
        current_task_data['predictions'] = classification_predictions
        clf_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'calibrated', False) or getattr(pipeline_instance_for_study, 'classification_calibrated', False) else "(Uncalibrated)"
        current_task_data['calibration_display'] = clf_calib
        current_task_data['risk_threshold'] = final_risk_threshold
        current_task_data['attention_data'] = attention_data_by_timestep # Save attention data
        cached_data['outcome'] = current_task_data

    elif task_type == 'los':
        current_task_data['predictions'] = regression_predictions
        reg_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'regression_calibrated', False) else "(Uncalibrated)"
        current_task_data['calibration_display'] = reg_calib
        cached_data['los'] = current_task_data

    elif task_type == 'multitask':
        logger.info("多任务模式，将直接绘图并保存JSON。")
        # Build the final JSON object for the multitask task
        final_patient_analysis_for_json = {
            'patient_id': patient_id_str,
            'final_outcome': '早产' if np.array(patient_y[-1])[0] == 1 else '正常分娩',
            'time_steps': []
        }
        for i, time_id in enumerate(time_identifiers):
            final_patient_analysis_for_json['time_steps'].append({
                'time_identifier': time_id,
                'classification_prediction': round(classification_predictions[i], 6) if not math.isnan(classification_predictions[i]) else None,
                'regression_prediction': round(regression_predictions[i], 6) if not math.isnan(regression_predictions[i]) else None,
                'feature_attention': attention_data_by_timestep.get(time_id)
            })

        # Save the aligned JSON file
        if config.get('is_batch_analysis', False):
            save_analysis_to_json(patient_id_str, final_patient_analysis_for_json, config, dataset_date=config.get('dataset_date',''), dataset_abbr=config.get('dataset_abbr',''), PTB_or_TB=config.get('PTB_or_TB',''))
            logger.info(f"已为患者 {patient_id_str} 保存Multitask JSON分析数据。")
        logger.info("多任务模式，将直接绘图，不使用缓存机制。")

        # Information needed to prepare the drawing
        patient_outcome_label = '未知结局'
        if patient_y is not None and len(patient_y) > 0:
            final_outcome_val = np.array(patient_y[-1])[0]
            if config['dataset'] in ['Obstetrics_solo', 'Obstetrics_multi']:
                patient_outcome_label = '早产' if final_outcome_val == 1 else '正常分娩'
            else:
                patient_outcome_label = '死亡' if final_outcome_val == 1 else '存活'

        clf_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'calibrated', False) or getattr(pipeline_instance_for_study, 'classification_calibrated', False) else "(Uncalibrated)"
        reg_calib = "(Calibrated)" if getattr(pipeline_instance_for_study, 'regression_calibrated', False) else "(Uncalibrated)"
        risk_thresh = getattr(pipeline_instance_for_study, 'optimal_decision_threshold', 0.5)

        # Call general drawing functions directly
        plot_combined_case_study(
            patient_id_str=patient_id_str,
            patient_outcome_label=patient_outcome_label,
            config=config,
            time_identifiers=time_identifiers,
            classification_predictions=classification_predictions,
            regression_predictions=regression_predictions,
            actual_event_time_identifier=actual_event_time_from_data,
            final_risk_threshold_to_use=risk_thresh,
            clf_calib_display=clf_calib,
            reg_calib_display=reg_calib,
            output_dir=output_dir
        )
        return # When the task is completed, exit the function directly

    # --- For standalone LOS/Outcome tasks ---
    # 3. Decision: now is it time to draw/save, or just update the cache?
    if 'outcome' in cached_data and 'los' in cached_data:
        logger.info("\n检测到'outcome'和'los'任务的结果均已就绪。开始合并数据、保存JSON并生成组合图...")

        outcome_data = cached_data['outcome']
        los_data = cached_data['los']

        # ==================== JSON save logical alignment ====================
        # Now that we have all the data we need, let’s build a JSON object consistent with multitask here
        final_patient_analysis_for_json = {
            'patient_id': patient_id_str,
            'final_outcome': '早产' if np.array(outcome_data['patient_y'][-1])[0] == 1 else '正常分娩',
            'time_steps': []
        }

        # Use the outcome task's time identifier as a baseline
        for i, time_id in enumerate(outcome_data['time_identifiers']):
            # Note: It is assumed here that the time steps of loss and outcome are completely aligned.
            final_patient_analysis_for_json['time_steps'].append({
                'time_identifier': time_id,
                'classification_prediction': round(outcome_data['predictions'][i], 6) if not math.isnan(outcome_data['predictions'][i]) else None,
                'regression_prediction': round(los_data['predictions'][i], 6) if not math.isnan(los_data['predictions'][i]) else None,
                'feature_attention': outcome_data['attention_data'].get(time_id) # Get attention from outcome data
            })

        # call save function
        if config.get('is_batch_analysis', False):
            save_analysis_to_json(patient_id_str, final_patient_analysis_for_json, config, dataset_date=config.get('dataset_date',''), dataset_abbr=config.get('dataset_abbr',''), PTB_or_TB=config.get('PTB_or_TB',''))
            logger.info(f"已为患者 {patient_id_str} 保存合并后的JSON分析数据。")
        # ==========================================================

        # --- Drawing logic ---
        final_y = outcome_data.get('patient_y', [])[-1] if outcome_data.get('patient_y') else [0]
        final_outcome_val = np.array(final_y)[0]
        dataset_name = outcome_data['config']['dataset']
        if dataset_name in ['Obstetrics_solo', 'Obstetrics_twin']:
            p_outcome_label = '早产' if final_outcome_val == 1 else '正常分娩'
        else:
            p_outcome_label = '死亡' if final_outcome_val == 1 else '存活'
        final_actual_event_time = outcome_data.get('actual_event_time_identifier', actual_event_time_from_data)

        plot_combined_case_study(
            patient_id_str=patient_id_str,
            patient_outcome_label=p_outcome_label,
            config=outcome_data['config'], # Just use either config as most of the information is the same
            time_identifiers=outcome_data['time_identifiers'],
            classification_predictions=outcome_data['predictions'],
            regression_predictions=los_data['predictions'],
            actual_event_time_identifier=final_actual_event_time,
            final_risk_threshold_to_use=outcome_data.get('risk_threshold', 0.5),
            clf_calib_display=outcome_data.get('calibration_display', ''),
            reg_calib_display=los_data.get('calibration_display', ''),
            output_dir=output_dir
        )

        # Task completed, delete cache
        os.remove(cache_filename)
        logger.info(f"组合图生成完毕，JSON已保存，已删除缓存文件: {cache_filename}")

    else:
        # If the data for another task is not ready yet, only the currently updated cache is saved.
        pd.to_pickle(cached_data, cache_filename)
        logger.info(f"任务 '{task_type}' 的结果已缓存至: {cache_filename}")
        if 'outcome' not in cached_data:
            logger.info("下一步: 等待 'outcome' 任务运行以完成分析。")
        elif 'los' not in cached_data:
            logger.info("下一步: 等待 'los' 任务运行以完成分析。")
