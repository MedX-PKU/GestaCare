import os

import lightning as L
import torch

from pipelines import DlPipeline
from utils.case_study_data import EhrDataModule
from utils.case_study_logger import get_case_study_logger
from utils.case_study_single import run_single_patient_case_study
from utils.find_optimal_threshold import find_optimal_threshold


def _process_task_for_patient(config, patient_id, feature_names, output_dir):
    """
    为单个患者处理单个任务（los 或 outcome）的辅助函数。
    封装了模型加载、校准和调用单体分析的逻辑。
    """
    logger = get_case_study_logger(config, 'combined_case_study')
    task = config['task']
    data_fold = config['fold'] # This is the fold where the patient data is
    base_model_fold = data_fold # The base model comes from the fold where the patient data is
    dataset = config['dataset']
    model_date = config['model_date']
    dataset_date = config['dataset_date']
    model_name = config['model']
    seed = config['seed']

    logger.info(f"\n{'='*20} 开始处理 任务: {task} | 患者: {patient_id} | 数据折数: {data_fold} {'='*20}")
    logger.info(f"将使用 Fold-{base_model_fold} 的基础模型进行校准和预测。")

    # --- Model loading and calibration logic (same as your original __main__ block logic) ---
    target_device = torch.device('cpu')

    original_checkpoint_path_base = f'logs/{model_date}/train/{dataset}/{task}/{model_name}-fold{base_model_fold}-seed{seed}'
    if "time_aware" in config and config.get("time_aware", False):
        original_best_ckpt_path = f'{original_checkpoint_path_base}-ta/checkpoints/best.ckpt'
    else:
        original_best_ckpt_path = f'{original_checkpoint_path_base}/checkpoints/best.ckpt'

    # 2. The path to save the calibrated model. The file name should include the fold used for the calibration data (data_fold).
    calibrated_checkpoint_dir = os.path.join(os.path.dirname(original_best_ckpt_path), f"calibrated_on_fold_{data_fold}")
    os.makedirs(calibrated_checkpoint_dir, exist_ok=True)
    final_model_path_for_study = os.path.join(
        calibrated_checkpoint_dir,
        f"model_base{base_model_fold}_calib{data_fold}_seed{seed}_cal_thresh.ckpt"
    )

    pipeline_for_case_study = None

    if os.path.exists(final_model_path_for_study):
        logger.info(f"找到已校准模型: {final_model_path_for_study}")
        try:
            pipeline_for_case_study = DlPipeline.load_from_checkpoint(
                final_model_path_for_study, config=config, strict=False
            )
            logger.info("已校准模型加载成功。")
        except Exception as e:
            logger.info(f"加载已存在的校准模型失败: {e}。将重新校准。")
            pipeline_for_case_study = None

    if pipeline_for_case_study is None:
        logger.info(f"未找到或无法加载已校准模型，开始校准流程...")
        if not os.path.exists(original_best_ckpt_path):
            logger.info(f"错误: 原始预训练模型检查点不存在于 {original_best_ckpt_path}")
            return

        # --- DataModule uses data_fold ---
        logger.info(f"为校准创建 DataModule，使用来自 Fold-{data_fold} 的验证数据。")
        dm_for_calibration = EhrDataModule(
            data_path=f'datasets/datasets/{dataset}/processed/{dataset_date}/fold_{data_fold}',
            batch_size=config.get("batch_size_for_calib", 64),
            config=config
        )
        dm_for_calibration.setup()
        val_loader = dm_for_calibration.val_dataloader()

        # --- Load base model, which comes from base_model_fold (0) ---
        pipeline_to_calibrate = DlPipeline.load_from_checkpoint(
            original_best_ckpt_path, config=config, strict=False
        )
        if hasattr(pipeline_to_calibrate.ehr_encoder, 'PositionalEncoding'):
            logger.info("检测到PositionalEncoding层。正在进行动态扩容...")
            # Get d_model and dropout rate from configuration
            d_model = pipeline_to_calibrate.ehr_encoder.d_model
            dropout_rate = pipeline_to_calibrate.ehr_encoder.PositionalEncoding.dropout_layer.p

            # Define a new max_len that is large enough. 500 is usually safe enough.
            new_max_len = 500

            # Create a new PositionalEncoding instance
            from models.GestaCare import PositionalEncoding # Make sure this class can be imported
            new_pe_layer = PositionalEncoding(d_model=d_model, dropout=dropout_rate, max_len=new_max_len)

            # Replace old, smaller capacity layers in the model
            pipeline_to_calibrate.ehr_encoder.PositionalEncoding = new_pe_layer
            logger.info(f"PositionalEncoding层已成功替换，新最大长度为: {new_max_len}")

        pipeline_to_calibrate.to(target_device)

        if pipeline_to_calibrate.task in ["outcome", "multitask"]:
            logger.info("\n--- 开始温度校准 (分类) ---")
            pipeline_to_calibrate.fit_calibration_temperature(val_loader)
            calibrated_probs, true_labels = pipeline_to_calibrate.get_calibrated_probs_and_labels_for_threshold_tuning(val_loader)
            if calibrated_probs.numel() > 0 and true_labels.numel() > 0:
                best_threshold, best_score = find_optimal_threshold(true_labels.cpu().numpy(), calibrated_probs.cpu().numpy())
                pipeline_to_calibrate.optimal_decision_threshold = best_threshold
                logger.info(f"找到最优阈值: {best_threshold:.4f} (F1: {best_score:.4f})")

        if pipeline_to_calibrate.task in ["los", "multitask"]:
            logger.info("\n--- 开始线性校准 (回归) ---")
            pipeline_to_calibrate.fit_regression_calibration(val_loader)

        trainer = L.Trainer(
            default_root_dir=calibrated_checkpoint_dir,
            accelerator='cpu', # No GPU required for calibration and saving
            devices=1,
            logger=False, # Turn off logging to keep things tidy
            enable_checkpointing=False # Turn off automatic checkpoints
        )
        trainer.strategy.connect(pipeline_to_calibrate) # Attach model to trainer

        try:
            # It is now safe to call save_checkpoint
            trainer.save_checkpoint(final_model_path_for_study, weights_only=False)
            logger.info(f"已校准并优化阈值后的模型状态已保存至: {final_model_path_for_study}")
        except Exception as e:
            logger.info(f"保存检查点时出错: {e}")
            return # Abort if save fails

        pipeline_for_case_study = pipeline_to_calibrate

    # --- Call the single analysis function ---
    # --- Log config before calling run_single_patient_case_study ---
    logger.info(f"[DEBUG in _process_task_for_patient] 准备调用 run_single_patient_case_study, 传入的 config['fold'] = {config.get('fold')}")
    if pipeline_for_case_study:
        pipeline_for_case_study.to(target_device).eval()
        dataset_path_for_single_patient = f'datasets/datasets/{dataset}/processed/{dataset_date}/fold_{data_fold}'
        run_single_patient_case_study(
            pipeline_instance_for_study=pipeline_for_case_study,
            config=config,
            patient_id_str=patient_id,
            feature_names=feature_names,
            dataset_path=dataset_path_for_single_patient,
            clear_cache_for_patient=False, # Clear the cache every time it runs to ensure that the loss and outcome tasks are paired correctly
            analyze_attention=config["model"] == "GestaCare",
            output_dir=output_dir # Pass a unique output directory created for this patient
        )
    logger.info(f"{'='*20} 完成处理 任务: {config['task']} | 患者: {patient_id} {'='*20}\n")
