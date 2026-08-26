import os
import lightning as L
import numpy as np
import pandas as pd
import torch
from utils.find_optimal_threshold import find_optimal_threshold
from metrics import reverse_los_x # Import custom indicator calculation functions
import re
from configs.ml_best_hyparams_Obstetrics_solo import ml_best_hparams as ml_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as dl_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as dl_best_hparams_twin
from configs.ml_best_hyparams_Obstetrics_twin import ml_best_hparams as ml_best_hparams_twin

from datasets.loader.load_los_info import get_los_info # Probably not needed unless the model also uses this information in the deep learning case study
from pipelines import DlPipeline, MlPipeline
from pathlib import Path
from utils.case_study_batch import run_batch_case_study
from utils.case_study_bland_altman import collect_regression_data_for_bland_altman, plot_bland_altman_and_scatter
from utils.case_study_data import EhrDataModule, EhrDataset
from utils.case_study_feature_behavior import collect_global_feature_data, plot_global_feature_behavior
from utils.case_study_logger import get_case_study_logger, set_case_study_logger
from utils.case_study_simple import run_simple_patient_case_study
from utils.case_study_single import run_single_patient_case_study
from utils.figure_paths import build_case_study_figure_dir
from utils.set_font import set_font


set_font()
logger = get_case_study_logger()


def select_case_study_logger_name(
    run_global_feature_behavior_analysis,
    run_global_importance_analysis,
    run_single_patient_analysis,
    run_batch_patient_analysis,
    run_bland_altman_analysis,
):
    """Select the logger output group from the enabled case-study switch."""
    if run_global_feature_behavior_analysis:
        return 'feature_importance_variation_learned_by_GestaCare'
    if run_global_importance_analysis:
        return 'mean_feature_importance'
    if run_single_patient_analysis or run_batch_patient_analysis:
        return 'combined_case_study'
    if run_bland_altman_analysis:
        return 'bland_altman_analysis'
    return 'case_study'


## 14.Run

if __name__ == "__main__":
    logger.info("\n--- 开始单个患者案例研究 ---")
    dataset_to_analyze = "twin" # "solo" or "twin"
    TARGET_MODEL_TYPE = "GestaCare"
    USE_REG = True
    RUN_GLOBAL_FEATURE_BEHAVIOR_ANALYSIS = False # Run a new global analysis
    RUN_GLOBAL_IMPORTANCE_ANALYSIS = False
    RUN_SINGLE_PATIENT_ANALYSIS = True
    RUN_BATCH_PATIENT_ANALYSIS = False   # <--- Add a new switch to control batch running
    RUN_BLAND_ALTMAN_ANALYSIS = False 
    case_study_logger_name = select_case_study_logger_name(
        RUN_GLOBAL_FEATURE_BEHAVIOR_ANALYSIS,
        RUN_GLOBAL_IMPORTANCE_ANALYSIS,
        RUN_SINGLE_PATIENT_ANALYSIS,
        RUN_BATCH_PATIENT_ANALYSIS,
        RUN_BLAND_ALTMAN_ANALYSIS,
    )

    # Define the list of features used for feature attention analysis
    Obstetrics_feature_names=['PT', 'APTT', 'TT', 'Fib', 'Ddimer', 'PAPTT', 'PTT', 'ALT', 'AST', 'ALP', 'TP', 'ALB', 'GLB', 'TB', 'DB', 'TBA', 'Urea', 'Cr',
                                     'UA', 'CO2', 'Na', 'K', 'Cl', 'Ca', 'P', 'FPG', 'TSH', 'T4', 'FT4', 'FT3', 'WBC', 'NE', 'MO', 'BAS', 'EOS', 'NE_pctn', 'MO_pctn', 'BAS_pctn', 
                                     'EOS_pctn', 'RBC', 'Hb', 'MCV', 'RDW_CV', 'RDW_SD', 'PLT', 'MPV', 'PCT', 'PDW', 'CL', 'MRA']
    
    if TARGET_MODEL_TYPE == "XGBoost": # ml
        if dataset_to_analyze == "solo":
            ml_best_hparams = ml_best_hparams_solo
        else: # twin
            ml_best_hparams = ml_best_hparams_twin
        case_study_config_template = ml_best_hparams[1].copy() # To select the corresponding model, you need to manually look at the py file.
        case_study_config = case_study_config_template
        case_study_config["dataset"] = "Obstetrics_solo"
        case_study_config["task"] = "outcome"  # Must be "outcome" or "los"
        case_study_config["model"] = "XGBoost"
        case_study_config["fold"] = 1
        case_study_config["seed"] = 42

        logger = set_case_study_logger(case_study_config, case_study_logger_name)
        logger.info(f"处理预训练的机器学习模型: {case_study_config['model']}")

        # 1. Define the path to the pre-trained model wrapper file
        # This path points to your MlPipeline in its own training process (e.g. run via test.py)
        # File saved via pd.to_pickle(self.model, self.checkpoint_path) in validation_step.
        # self.checkpoint_path is defined in MlPipeline.__init__ as '.../best.ckpt' (the content is pickle)
        pretrained_model_wrapper_folder = Path('logs') / 'train' / case_study_config["dataset"] / case_study_config["task"] / f'{case_study_config["model"]}-fold{case_study_config["fold"]}-seed{case_study_config["seed"]}' / 'checkpoints'
        native_model_filename = "best_xgb_native.json" # Same as when saved
        path_to_pretrained_ml_model_wrapper = Path(os.path.join(pretrained_model_wrapper_folder, native_model_filename))

        # 2. Define the saving path of the complete MlPipeline instance after calibration and threshold optimization of this script.
        # This file will contain pretrained model wrapper + calibration status + optimal threshold
        processed_pipeline_save_dir = pretrained_model_wrapper_folder.parent / "fully_processed_case_study_ml_pipeline"
        processed_pipeline_save_dir.mkdir(parents=True, exist_ok=True)
        final_model_path_for_study = processed_pipeline_save_dir / f"ml_pipeline_fold{case_study_config['fold']}_seed{case_study_config['seed']}_processed.ckpt"

        load_existing_processed = case_study_config.get("load_existing_processed_pipeline_if_available", True)

        if load_existing_processed and final_model_path_for_study.exists():
            logger.info(f"加载已存在的、完整处理的 MlPipeline 实例从: {final_model_path_for_study}")
            pipeline_for_case_study = pd.read_pickle(final_model_path_for_study)
            # Optional: Update the config of the loaded instance, if the currently running config has case study-specific overrides
            # pipeline_for_case_study.config = case_study_config
            # pipeline_for_case_study.los_info = case_study_config.get("los_info", pipeline_for_case_study.los_info)

        else:
            if load_existing_processed: # Tried to load but failed
                 logger.info(f"未找到已存在的已处理 MlPipeline 文件于 {final_model_path_for_study}。将重新处理。")
            else: # Configured to not load existing files and always reprocess
                 logger.info(f"配置为不加载现有已处理 MlPipeline，将重新处理。")

            if not path_to_pretrained_ml_model_wrapper.exists():
                logger.info(f"错误: 预训练的ML模型包装器文件不存在于 {path_to_pretrained_ml_model_wrapper}")
                logger.info("       请确保ML模型已独立训练，并且其最佳模型包装器已保存到此路径。")
                exit()

            logger.info(f"将加载预训练的ML模型包装器从: {path_to_pretrained_ml_model_wrapper}")
            try:
                pipeline_for_processing = MlPipeline(case_study_config)
                pipeline_for_processing.model.load_model_internal(pretrained_model_wrapper_folder, filename=native_model_filename)
            except Exception as e:
                logger.info(f"加载预训练模型包装器失败: {e}")
                exit()

            # Ensure that the pipeline's task is consistent with the internal task of loading the model (if it exists)
            if hasattr(pipeline_for_processing.model, 'task') and \
               pipeline_for_processing.model.task != pipeline_for_processing.task:
                logger.info(f"警告: Pipeline task '{pipeline_for_processing.task}' 与加载的模型包装器内部task '{pipeline_for_processing.model.task}' 不一致。")
                # You may need to decide whether to use the pipeline's tasks or the internal ones of the model, or report an error.
                # It is assumed that the task in config is the authoritative setting for this case analysis.

            # Prepare validation data loader for calibration and threshold optimization
            if "lab_dim" not in case_study_config or "demo_dim" not in case_study_config:
                logger.info("警告: 'lab_dim'/'demo_dim' 未在配置中。尝试从数据推断...")
                try:
                    temp_dm = EhrDataModule(data_path=f'datasets/datasets/{case_study_config["dataset"]}/processed/fold_{case_study_config["fold"]}', batch_size=1, config=case_study_config)
                except Exception as e_dim: logger.info(f"从数据推断维度失败: {e_dim}")
            val_dm = EhrDataModule(
                data_path=f'datasets/datasets/{case_study_config["dataset"]}/processed/fold_{case_study_config["fold"]}',
                batch_size=case_study_config.get("batch_size_for_calib_optim", 256), # Batch size for calibration and optimization
                config=case_study_config
            )
            val_dm.setup()
            val_loader = val_dm.val_dataloader()

            # Perform calibration on this pipeline_for_processing instance
            logger.info(f"\n--- 开始为预训练的ML模型 ({pipeline_for_processing.task}任务) 进行校准 ---")
            if pipeline_for_processing.task == "outcome":
                pipeline_for_processing.fit_classification_calibration(val_loader)
            elif pipeline_for_processing.task == "los":
                pipeline_for_processing.fit_regression_calibration(val_loader)

            # Optimize decision thresholds (if applicable)
            if pipeline_for_processing.task == "outcome":
                logger.info("  优化决策阈值...")
                probs_for_thresh, true_labels_for_thresh = np.array([]), np.array([])
                if pipeline_for_processing.classification_calibrated:
                    probs_for_thresh, true_labels_for_thresh = pipeline_for_processing._get_calibrated_preds_and_true_labels_for_outcome(val_loader)
                else:
                    probs_for_thresh, true_labels_for_thresh = pipeline_for_processing._get_raw_preds_and_true_labels(val_loader, target_label_column_idx=0)

                if probs_for_thresh.size > 0 and true_labels_for_thresh.size > 0 : # Make sure there is data
                    best_thresh, best_score = find_optimal_threshold(true_labels_for_thresh, probs_for_thresh, metric='fbeta')
                    pipeline_for_processing.optimal_decision_threshold = best_thresh
                    logger.info(f"  ML模型最优决策阈值: {best_thresh:.4f} (F1分数: {best_score:.4f})")
                else:
                    logger.info("  警告: 未能收集到足够的预测或标签用于阈值优化。使用默认阈值。")
                    pipeline_for_processing.optimal_decision_threshold = 0.5
            else: # For los or other tasks, make sure the attribute exists
                 pipeline_for_processing.optimal_decision_threshold = 0.5

            # Save this fully processed MlPipeline instance
            try:
                logger.info(f"此时分类模型是否已校准？ {pipeline_for_processing.classification_calibrated}")
                logger.info(f"此时回归模型是否已校准？ {pipeline_for_processing.regression_calibrated}")
                pd.to_pickle(pipeline_for_processing, final_model_path_for_study)
                logger.info(f"最终处理好的 MlPipeline 实例 (包含预训练模型、校准和阈值) 保存至: {final_model_path_for_study}")
            except Exception as e_save_processed:
                logger.info(f"错误：保存处理后的 MlPipeline 实例失败: {e_save_processed}")


            pipeline_for_case_study = pipeline_for_processing

    else: # dl
        if dataset_to_analyze == "solo":
            dl_best_hparams = dl_best_hparams_solo
        else: # twin
            dl_best_hparams = dl_best_hparams_twin
        if dataset_to_analyze == "solo":
            case_study_config_template = dl_best_hparams[0].copy()
        else:
            if RUN_BLAND_ALTMAN_ANALYSIS or USE_REG:
                case_study_config_template = dl_best_hparams[3].copy() # solo = 0 , twin = 3
            else:
                case_study_config_template = dl_best_hparams[2].copy() # solo = 0 , twin = 2
        case_study_config = case_study_config_template
        case_study_config["dataset"] = "Obstetrics_solo" if dataset_to_analyze == "solo" else "Obstetrics_twin"
        case_study_config["model"] = TARGET_MODEL_TYPE
        case_study_config["fold"] = 7 if dataset_to_analyze == "solo" else 0 # solo = 7, twin = 0
        case_study_config["seed"] = 42
        # case_study_config['model_date'] = '250808_twin_concare_lab50_mr0.9' if case_study_config["task"] == 'outcome' else '250807_train_twin_los_noresampling_lab27_mr0.9'# Twin ConCare model
        if dataset_to_analyze == "solo":
            case_study_config['model_date'] = '251018_puth_obstetrics_solo' # Singleton GestaCare calibration model
            case_study_config['dataset_date'] = '251018_单胎调整为50个特征'  # Obstetrics singleton dataset date
        else:
            case_study_config['model_date'] = '250807_train_twin_outcome_noresampling_lab50_mr0.9' if case_study_config["task"] == 'outcome' else '250807_train_twin_los_noresampling_lab50_mr0.9'# Twin GestaCare calibration model
            case_study_config['dataset_date'] = '250905_导出实时孕周' # Twin dataset date

        data_path = f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}'

        los_config = get_los_info(data_path)
        case_study_config.update({"los_info": los_config})

        logger = set_case_study_logger(case_study_config, case_study_logger_name)
        target_device = torch.device('cuda')
        logger.info(f"将使用的设备: {target_device}")

        # 1. Load the pre-trained model (uncalibrated)
        original_checkpoint_path_base = f'logs/{case_study_config["model_date"]}/train/{case_study_config["dataset"]}/{case_study_config["task"]}/{case_study_config["model"]}-fold{case_study_config["fold"]}-seed{case_study_config["seed"]}'
        if "time_aware" in case_study_config and case_study_config.get("time_aware", False):
            original_best_ckpt_path = f'{original_checkpoint_path_base}-ta/checkpoints/best.ckpt'
        else:
            # original_best_ckpt_path = f'{original_checkpoint_path_base}/target_model_{case_study_config["model"]}_Obstetrics_solo_transfer.ckpt'
            original_best_ckpt_path = f'{original_checkpoint_path_base}/checkpoints/best.ckpt'

        if not os.path.exists(original_best_ckpt_path):
            logger.info(f"错误: 预训练模型的检查点文件不存在于 {original_best_ckpt_path}")
            exit()

        # Predefine model checkpoint paths after final calibration and optimization thresholds
        calibrated_checkpoint_dir = os.path.join(os.path.dirname(original_best_ckpt_path), "calibrated_with_threshold")
        os.makedirs(calibrated_checkpoint_dir, exist_ok=True) # Make sure the directory exists
        final_model_path_for_study = os.path.join(
            calibrated_checkpoint_dir,
            f"model_fold{case_study_config['fold']}_seed{case_study_config['seed']}_cal_thresh.ckpt"
        )

        pipeline_for_case_study = None # initialization

        # --- Check if calibrated model exists ---
        if os.path.exists(final_model_path_for_study):
            logger.info(f"找到已校准并优化阈值后的模型: {final_model_path_for_study}")

            # Debugging: Check the temperature value in the saved checkpoint
            logger.info("调试：检查已保存checkpoint的内容...")
            try:
                saved_checkpoint = torch.load(final_model_path_for_study, map_location='cpu', weights_only=False)
                saved_state_dict = saved_checkpoint.get('state_dict', {})
                calibration_keys = [k for k in saved_state_dict.keys() if 'calibration' in k.lower() or 'temperature' in k.lower()]
                logger.info(f"已保存checkpoint中的校准相关键: {calibration_keys}")
                for key in calibration_keys:
                    logger.info(f"  {key}: {saved_state_dict[key]}")
                logger.info(f"已保存checkpoint中的校准标志: {saved_checkpoint.get('model_calibrated_flag', 'Not found')}")
            except Exception as debug_e:
                logger.info(f"调试检查checkpoint失败: {debug_e}")

            logger.info("直接加载此模型...")
            try:
                pipeline_for_case_study = DlPipeline.load_from_checkpoint(
                    final_model_path_for_study,
                    config=case_study_config,
                    strict=False
                )
                pipeline_for_case_study.to(target_device)
                pipeline_for_case_study.eval()
                logger.info("已校准模型加载成功。")
            except Exception as e:
                logger.info(f"加载已存在的校准模型失败: {e}。将尝试重新校准。")
                pipeline_for_case_study = None # Reset for subsequent recalibration

        else:
            logger.info(f"未找到已校准并优化阈值后的模型于: {final_model_path_for_study}")
            logger.info("将执行校准和阈值优化流程...")

        # --- If loading is not successful, perform calibration and optimization ---
        if pipeline_for_case_study is None:
            if not os.path.exists(original_best_ckpt_path):
                logger.info(f"错误: 原始预训练模型的检查点文件不存在于 {original_best_ckpt_path}")
                exit()
            logger.info(f"加载原始预训练模型 (用于校准) 从: {original_best_ckpt_path}")
            dm_for_calibration_and_thresh = EhrDataModule(
                data_path=f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}',
                batch_size=case_study_config.get("batch_size_for_calib", 64),
                config=case_study_config
            )
            logger.info(f"DataModule 初始化完成。更新后的 config: {case_study_config}")
            dm_for_calibration_and_thresh.setup()

            val_loader = dm_for_calibration_and_thresh.val_dataloader()

            # General lightning model loading
            pipeline_to_calibrate = DlPipeline.load_from_checkpoint(
                original_best_ckpt_path,
                config=case_study_config,
                strict=False
            ) 
            pipeline_to_calibrate.to(target_device)
            logger.info(f"原始预训练模型已加载到 DlPipeline 实例并移至设备: {target_device}")

            if not hasattr(pipeline_to_calibrate, 'calibration_scaler'):
                logger.info("错误: DlPipeline 实例中未找到 calibration_scaler。请检查 __init__ 方法。")
                exit()
            logger.info(f"校准模块存在，初始温度: {pipeline_to_calibrate.calibration_scaler.temperature.item():.4f}")

            # Classification calibration (temperature calibration)
            if pipeline_to_calibrate.task in ["outcome", "multitask"]: # Only these tasks have a classification part
                logger.info("\n--- 开始温度校准 (分类) ---")
                pipeline_to_calibrate.fit_calibration_temperature(val_loader)
            else:
                logger.info(f"任务类型 {pipeline_to_calibrate.task}，跳过分类温度校准。")


            # regression calibration
            if pipeline_to_calibrate.task in ["los", "multitask"]: # Only these tasks have a regression component
                logger.info("\n--- 开始线性校准 (回归) ---")
                pipeline_to_calibrate.fit_regression_calibration(val_loader)
            else:
                logger.info(f"任务类型 {pipeline_to_calibrate.task}，跳过回归线性校准。")

            # Optimize decision threshold
            logger.info("\n--- 开始优化决策阈值 ---")
            if pipeline_to_calibrate.task in ["outcome", "multitask"]:
                calibrated_probs_val, true_labels_val = pipeline_to_calibrate.get_calibrated_probs_and_labels_for_threshold_tuning(val_loader)
                if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
                    calibrated_probs_val_np = calibrated_probs_val.cpu().numpy()
                    true_labels_val_np = true_labels_val.cpu().numpy()
                    chosen_metric_for_threshold = 'fbeta'
                    best_threshold, best_metric_score = find_optimal_threshold(
                        true_labels_val_np,
                        calibrated_probs_val_np,
                        metric=chosen_metric_for_threshold
                    )
                    pipeline_to_calibrate.optimal_decision_threshold = best_threshold
                    logger.info(f"在验证集上找到的最优决策阈值 (基于 {chosen_metric_for_threshold}): {best_threshold:.4f} (得分为: {best_metric_score:.4f})")
                else:
                    logger.info("警告: 未能获取用于阈值调整的校准概率或标签。将使用默认阈值。")
            else:
                logger.info(f"任务类型为 '{pipeline_to_calibrate.task}'，跳过决策阈值优化。")

            # Save calibrated model with optimal thresholds
            # Before saving, verify the current temperature value
            logger.info(f"保存前验证 - 当前校准温度: {pipeline_to_calibrate.calibration_scaler.temperature.item():.4f}")
            logger.info(f"保存前验证 - 校准状态: {pipeline_to_calibrate.calibrated}")

            checkpoint_to_save = {
                "epoch": pipeline_to_calibrate.current_epoch if hasattr(pipeline_to_calibrate, 'current_epoch') else 0,
                "global_step": pipeline_to_calibrate.global_step if hasattr(pipeline_to_calibrate, 'global_step') else 0,
                "pytorch-lightning_version": L.__version__, 
               "state_dict": pipeline_to_calibrate.state_dict(),
                "hyper_parameters": pipeline_to_calibrate.hparams,
                "model_calibrated_flag": pipeline_to_calibrate.calibrated,
                "optimal_decision_threshold": pipeline_to_calibrate.optimal_decision_threshold,
                "model_regression_calibrated_flag": pipeline_to_calibrate.regression_calibrated,
            }

            # Check if the state_dict contains the temperature of the calibrator
            state_dict = pipeline_to_calibrate.state_dict()
            calibration_keys = [k for k in state_dict.keys() if 'calibration' in k.lower() or 'temperature' in k.lower()]
            logger.info(f"保存前验证 - state_dict中的校准相关键: {calibration_keys}")
            for key in calibration_keys:
                logger.info(f"  {key}: {state_dict[key]}")

            torch.save(checkpoint_to_save, final_model_path_for_study)
            logger.info(f"已校准并优化阈值后的模型状态已保存至: {final_model_path_for_study}")

            pipeline_for_case_study = pipeline_to_calibrate # Use the freshly calibrated model for a case study

    if RUN_GLOBAL_IMPORTANCE_ANALYSIS and 'pipeline_for_case_study' in locals():
        logger.info("\n" + "="*50)
        logger.info("触发全局特征重要性分析...")
        # 1. Prepare data loader (using validation set data)
        data_path_for_analysis = f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}'
        dm_for_analysis = EhrDataModule(
            data_path=data_path_for_analysis,
            batch_size=case_study_config.get("batch_size", 64),
            config=case_study_config
        )
        dm_for_analysis.setup()
        analysis_loader = dm_for_analysis.test_dataloader()

        # 2. Prepare feature names and ending tags
        outcome_labels_for_analysis = ['TB', 'PTB']
        
        # 3. Call the built-in method of the pipeline instance
        pipeline_for_case_study.generate_global_feature_importance_heatmap(
            dataloader=analysis_loader,
            feature_names=Obstetrics_feature_names,
            dataset_date = case_study_config.get('dataset_date', 'unknown_date'),
            outcome_labels=outcome_labels_for_analysis,
            save_dir=f'/home/aicare/Dropbox/[2025 NPJDM] PretermBirthPrediction/figure/mean_feature_importance/{case_study_config["dataset"]}/{case_study_config["dataset_date"]}' # Specify the save directory
        )
        logger.info("="*50 + "\n")

    # Batch feature analysis
    if RUN_GLOBAL_FEATURE_BEHAVIOR_ANALYSIS and 'pipeline_for_case_study' in locals():
        log_dir = build_case_study_figure_dir(case_study_config, 'feature_importance_variation_learned_by_GestaCare')
        log_file_path = log_dir / 'feature_importance_variation_learned_by_GestaCare.log'
        logger = set_case_study_logger(case_study_config, 'feature_importance_variation_learned_by_GestaCare')
        logger.info("Logger initialized successfully.")
        logger.info(f"Log file will be saved to: {log_file_path}")
        # ===================================================================

        features_to_analyze = {
            # Coagulation Function
            'PT': (8.1, 13.2),              # Prothrombin time (s)
            'APTT': (23.9, 44.7),           # Activated partial thromboplastin time (s)
            'TT': (10.8, 18.0),             # Thrombin time (s)
            'Fib': (1.98, 5.75),            # Fibrinogen (g/L)
            'Ddimer': (0.0, 27.08),         # D-dimer (mg/L)
            'PAPTT': (0.8, 1.2),            # APTT ratio (ratio)
            'PTT': (0.8, 1.2),              # PT ratio (ratio)

            # Liver Function
            'ALT': (0.0, 40.0),             # Alanine aminotransferase (U/L)
            'AST': (0.0, 40.0),             # Aspartate aminotransferase (U/L)
            'ALP': (23.0, 158.0),           # Alkaline phosphatase (U/L)
            'TP': (56.0, 76.0),             # Total protein (g/L)
            'ALB': (23.0, 53.0),            # Albumin (g/L)
            'GLB': (20, 40),                # Globulin (g/L)
            'TB': (1.7, 18.8),              # Total bilirubin (μmol/L)
            'DB': (0.0, 6.8),               # Direct bilirubin (μmol/L)
            'TBA': (0.0, 11.3),             # Total bile acids (μmol/L)

            # Kidney Function
            'Urea': (1.1, 4.6),             # Urea (mmol/L)
            'Cr': (35.0, 80.0),             # Creatinine (μmol/L)
            'UA': (119.0, 375.0),           # Uric acid (μmol/L)

            # Electrolytes & Metabolism
            'CO2': (20.0, 24.0),            # Carbon dioxide binding capacity (mmol/L)
            'Na': (129.0, 148.0),           # Sodium (mmol/L)
            'K': (3.3, 5.0),                # Potassium (mmol/L)
            'Cl': (97.0, 109.0),            # Chloride (mmol/L)
            'Ca': (2.0, 2.6),               # Calcium (mmol/L)
            'P': (0.81, 1.49),              # Phosphorus (mmol/L)
            'FPG': (5.1, 6.9),              # Fasting plasma glucose (mmol/L)

            # Thyroid Function - Recommended to determine the period of pregnancy
            'TSH': (0.37, 4.04),            # Thyroid-stimulating hormone (mIU/L)
            'T4': (6.3, 10.3),              # Total thyroxine
            'FT4': (0.5, 1.2),              # Free thyroxine
            'FT3': (4.0, 4.4),              # Free triiodothyronine (pmol/L)

            # Complete Blood Count
            'WBC': (4.68, 19.56),           # White blood cell count (10^9/L)
            'NE': (2.72, 17.24),            # Absolute neutrophil count (10^9/L)
            'MO': (0.1, 1.4),               # Monocyte absolute value (10^9/L)
            'BAS': (0.0, 0.1),              # Absolute basophil count (10^9/L)
            'EOS': (0.0, 0.6),              # Absolute eosinophil count (10^9/L)
            'NE_pctn': (52.8, 91.9),        # Neutrophil percentage (%)
            'MO_pctn': (2.4, 9.7),          # Monocyte percentage (%)
            'BAS_pctn': (0.0, 0.6),         # Basophil percentage (%)
            'EOS_pctn': (0.0, 4.1),         # Eosinophil percentage (%)
            'RBC': (2.75, 5.07),            # Red blood cell count (10^12/L)
            'Hb': (84.0, 147.0),            # Hemoglobin (g/L)
            'MCV': (76.8, 101.7),           # Mean corpuscular volume (fL)
            'RDW_CV': (11.9, 19.8),         # Red blood cell distribution width - coefficient of variation (%)
            'RDW_SD': (33.2, 60.6),         # Red blood cell distribution width - standard deviation (fL)
            'PLT': (80.0, 352.0),           # Platelet count (10^9/L)
            'MPV': (7.0, 12.9),             # Mean platelet volume (fL)
            'PCT': (0.15, 0.35),            # Plateletcrit (%)
            'PDW': (9.0, 19.1),             # Platelet distribution width (fL)
            # Others
            'CL': (2.5, float('inf')),      # Cervical length (cm)
            'MRA': (float('-inf'), 35.0),   # Maternal real-time age (years)
        }
        logger.info(f"\n{'='*20} 开始批量全局特征行为分析 {'='*20}")
        if case_study_config["dataset"] == "Obstetrics_solo":
            logger.info(f"计划分析 {len(features_to_analyze)} 个特征: {list(features_to_analyze.keys())}")
        else:
            logger.info(f"计划分析 {len(features_to_analyze)} 个特征: {list(features_to_analyze.keys())}")

        # 2. Determine the feature list used by the current model
        feature_names_to_use = None
        feature_names_to_use = Obstetrics_feature_names
        feature_source_aliases = {}

        if not feature_names_to_use:
            logger.error("❌ 错误: 未能为当前数据集找到对应的特征列表，无法继续分析。")
        else:
            # Prepare all data loaders and general information required for analysis at one time
            # These are common to all features and don't need to be loaded repeatedly in the loop.
            logger.info("\n--- 正在准备通用数据 (仅执行一次)... ---")
            target_device = pipeline_for_case_study.device
            feature_norm_info_path = f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}/feature_norm_info.pkl'
            feature_norm_info = pd.read_pickle(feature_norm_info_path)
            feature_names_to_use = list(feature_norm_info.get('mean', {}).keys())
            if not feature_names_to_use:
                logger.error(f"❌ 错误: 未能从 {feature_norm_info_path} 读取特征顺序，无法继续分析。")
                exit()

            dm = EhrDataModule(
                data_path=f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}',
                batch_size=case_study_config['batch_size'],
                config=case_study_config
            )
            dm.setup()

            # If you want to evaluate the behavior of your model on unseen data, consider switching to val_dataloader() or test_dataloader().
            analysis_loader = dm.train_dataloader() 
            logger.info("--- 通用数据准备完毕。---\n")

            # 4. Loop through each feature in the dictionary for analysis
            for current_feature, medical_range in features_to_analyze.items():

                logger.info(f"\n{'='*25} 正在分析特征: [ {current_feature} ] {'='*25}")
                source_feature = feature_source_aliases.get(current_feature, current_feature)

                if source_feature in feature_names_to_use:
                    # Get the index of the current feature
                    target_idx = feature_names_to_use.index(source_feature)
                    if source_feature != current_feature:
                        logger.info(
                            f"特征 '{current_feature}' 使用原始数据列 '{source_feature}' "
                            f"进行取值和反归一化。"
                        )

                    # a. Collect global data of current features
                    global_df = collect_global_feature_data(
                        pipeline=pipeline_for_case_study,
                        dataloader=analysis_loader,  # Use the created loader
                        target_feature_idx=target_idx,
                        target_feature_name=source_feature,
                        normalization_stats=feature_norm_info,
                        device=target_device,
                        logger=logger
                    )

                    # b. If data is successfully collected, plot
                    if global_df is not None:
                        logger.info(f'decision_threshold 属性值: {pipeline_for_case_study.optimal_decision_threshold}')
                        decision_threshold = pipeline_for_case_study.optimal_decision_threshold
                        logger.info(f"将使用决策阈值 {decision_threshold:.4f} 为特征 '{current_feature}' 进行绘图。")

                        # Pass in logger
                        plot_global_feature_behavior(
                            df=global_df,
                            feature_name=current_feature,
                            config=case_study_config,
                            decision_threshold=decision_threshold,
                            dataset_date=case_study_config["dataset_date"],
                            medical_range=medical_range,  # Get the corresponding medical scope from the dictionary
                            logger=logger # Pass the logger instance to the plotting function
                        )
                        # ====================================================
                    else:
                        logger.warning(f"❌ 未能收集到特征 '{current_feature}' 的有效数据，跳过绘图。")
                else:
                    logger.warning(
                        f"⚠️ 警告: 目标特征 '{current_feature}' 的原始数据列 "
                        f"'{source_feature}' 不在当前模型使用的特征列表中，已跳过。"
                    )

            logger.info(f"\n{'='*25} 所有特征分析完毕 {'='*25}")

    # The following is a timing analysis of a single patient
    #  replace with your real patient ID and event time identifier
    if RUN_SINGLE_PATIENT_ANALYSIS and 'pipeline_for_case_study' in locals():
        logger.info("触发单个患者案例分析...")

        # Case study method selector switch
        USE_SIMPLIFIED_METHOD = False  # True: use the simplified version (no attention compression), False: use the full version (attention compression)

        patient_to_study = 'xxx'
        try:
            event_time_for_patient = pd.Timestamp("2023-08-30 00:00:00")
            logger.info(f"用于案例研究的事件时间戳: {event_time_for_patient}, 类型: {type(event_time_for_patient)}")
        except Exception as e_ts:
            logger.info(f"创建事件时间戳时出错: {e_ts}。将事件时间设为None。")
            event_time_for_patient = None



        # replace with the real patient ID and event time identifier
        custom_risk_threshold = 0.5
        mode_to_find_patient_in = 'test'

        try:
            if TARGET_MODEL_TYPE == "XGBoost": # Or the judgment conditions of other machine learning models (will be filled in later)
                logger.info(f"\n加载最终处理好的 MlPipeline 实例进行案例研究: {final_model_path_for_study}")
                # Use pd.read_pickle to load objects saved with pd.to_pickle
                pipeline_for_case_study = pd.read_pickle(final_model_path_for_study)
                logger.info(f"成功加载 MlPipeline 实例，类型: {type(pipeline_for_case_study)}")

            else: # dl
                logger.info(f"\n重新加载校准并优化阈值后的模型进行案例研究: {final_model_path_for_study}")
                pipeline_for_case_study = DlPipeline.load_from_checkpoint(
                    final_model_path_for_study,
                    config=case_study_config, # config should be the same as when saved
                    map_location=target_device, # Make sure device mapping is correct
                    strict=False # Usually set to False to allow some flexibility, but can be True if you are sure the checkpoint is complete
                )
                pipeline_for_case_study.to(target_device)
                pipeline_for_case_study.eval()

                # Verify temperature value after loading
                logger.info(f"加载后验证 - 当前校准温度: {pipeline_for_case_study.calibration_scaler.temperature.item():.4f}")
                logger.info(f"加载后验证 - 校准状态: {pipeline_for_case_study.calibrated}")

            logger.info(f"案例研究模型加载成功。")
            if hasattr(pipeline_for_case_study, 'classification_calibrated') and pipeline_for_case_study.classification_calibrated:
                calibrator_info = ""
                if pipeline_for_case_study.classification_calibrator is not None:
                    calibrator_type = type(pipeline_for_case_study.classification_calibrator).__name__
                    calibrator_info = f" (校准器类型: {calibrator_type})"
                logger.info(f"  ML分类校准状态: CALIBRATED{calibrator_info}")
            else:
                logger.info("  ML分类校准状态: UNCALIBRATED 或校准模块不存在")
            if isinstance(pipeline_for_case_study, MlPipeline) :
                if hasattr(pipeline_for_case_study, 'regression_calibrated') and pipeline_for_case_study.regression_calibrated:
                    logger.info(f"  回归校准状态: CALIBRATED, Scale: {pipeline_for_case_study.regression_cal_scale.item():.4f}, Bias: {pipeline_for_case_study.regression_cal_bias.item():.4f}")
                else:
                    logger.info(f"  回归校准状态: UNCALIBRATED")

            else:
                if hasattr(pipeline_for_case_study, 'regression_calibrated') and pipeline_for_case_study.regression_calibrated:
                    logger.info(f"  回归校准状态: CALIBRATED, Scale: {pipeline_for_case_study.regression_calibrator.scale.item():.4f}, Bias: {pipeline_for_case_study.regression_calibrator.bias.item():.4f}")
                else:
                    logger.info(f"  回归校准状态: UNCALIBRATED")

            logger.info(f"  决策阈值: {pipeline_for_case_study.optimal_decision_threshold:.4f}")

            if USE_SIMPLIFIED_METHOD:
                logger.info("\n使用简化版案例研究方法...")
                run_simple_patient_case_study(
                    pipeline_instance_for_study=pipeline_for_case_study,
                    config=case_study_config,
                    patient_id_str=patient_to_study,
                    feature_names=Obstetrics_feature_names,
                    actual_event_time_identifier=event_time_for_patient,
                    dataset_path=f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}',
                    output_dir=None
                )
            else:
                logger.info("\n使用完整版案例研究方法...")
                run_single_patient_case_study(
                    pipeline_instance_for_study=pipeline_for_case_study,
                    config=case_study_config, # Pass original configuration
                    patient_id_str=patient_to_study,
                    feature_names=Obstetrics_feature_names, # Pass a list of feature names
                    actual_event_time_identifier=event_time_for_patient,
                    dataset_path = f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_2',
                    clear_cache_for_patient=False,# Set to True to clear cache
                    analyze_attention=TARGET_MODEL_TYPE in ["GestaCare"],
                    output_dir=None
                )
            # =====================================
        except Exception as e_case_study_load:
            logger.info(f"加载校准后模型或运行案例研究时出错: {e_case_study_load}")
            import traceback       
            logger.info(traceback.format_exc())

    if RUN_BATCH_PATIENT_ANALYSIS:
        # # Batch task configuration
        # # --- outcome task configuration ---
        # outcome_config = dl_best_hparams[6].copy() 
        # outcome_config.update({
        #     "dataset": "Obstetrics_twin",
        #     "task": "outcome",
        #     "model": TARGET_MODEL_TYPE,
        #     "fold": -1, # Placeholder, replaced dynamically in the loop
        #     "seed": 42,
        #     'model_date': '250807_train_twin_outcome_noresampling_lab50_mr0.9',
        #     'dataset_date': '250905_export_realtime_gestational_week'
        # })
        # # --- los task configuration ---
        # los_config = dl_best_hparams[7].copy() 
        # los_config.update({
        #     "dataset": "Obstetrics_twin",
        #     "task": "los",
        #     "model": TARGET_MODEL_TYPE,
        #     "fold": -1, # Placeholder, replaced dynamically in the loop
        #     "seed": 42,
        #     'model_date': '250807_train_twin_los_noresampling_lab50_mr0.9',
        #     'dataset_date': '250905_export_realtime_gestational_week'
        # })

        # --- Multitask task configuration ---
        multitask_config = case_study_config

        run_batch_case_study(
            los_config=multitask_config,
            outcome_config=multitask_config,
            feature_names=Obstetrics_feature_names,
            dataset_date = case_study_config["dataset_date"],
            dataset = 'solo' if case_study_config["dataset"] == "Obstetrics_solo" else 'twin',
            PTB_or_TB= 'TB'
        )
    if RUN_BLAND_ALTMAN_ANALYSIS:
        # ==================== Code modification begins ====================

        # 1. Define the output directory and log file path
        # Logs and charts will be saved in the same directory
        output_dir = build_case_study_figure_dir(case_study_config, 'bland_altman_analysis', dataset_date=case_study_config.get('dataset_date', 'unknown_date'))

        # 2. Call the method in get_logger.py to set and get the logger instance
        log_file_path = output_dir / 'bland_altman_analysis.log'
        logger = set_case_study_logger(case_study_config, 'bland_altman_analysis')

        logger.info("\n" + "="*50)
        logger.info("触发回归值 Bland-Altman 及散点图分析...")
        logger.info(f"日志文件将保存至: {log_file_path}")
        logger.info("="*50 + "\n")

        if 'pipeline_for_case_study' in locals() and pipeline_for_case_study is not None:
            logger.info("案例研究流程已成功加载，准备开始数据收集。")

            # 3. Prepare data loader (use test set for final evaluation)
            data_path_for_analysis = f'datasets/datasets/{case_study_config["dataset"]}/processed/{case_study_config["dataset_date"]}/fold_{case_study_config["fold"]}'
            logger.info(f"从以下路径加载数据: {data_path_for_analysis}")

            # Use the corrected EhrDataModule
            dm_for_analysis = EhrDataModule(
                data_path=data_path_for_analysis,
                batch_size=case_study_config.get("batch_size", 64),
                config=case_study_config
            )
            dm_for_analysis.setup()
            analysis_loader = dm_for_analysis.test_dataloader()
            logger.info("测试数据加载器 (test_dataloader) 已准备就绪。")

            # 4. Collect all regression-related data
            logger.info("开始从测试集收集回归预测数据...")
            analysis_df = collect_regression_data_for_bland_altman(
                pipeline=pipeline_for_case_study,
                dataloader=analysis_loader,
                device=target_device,  # The 'target_device' variable should already be defined in the main run block
                logger=logger
            )
            logger.info("数据收集完成。")

            # 5. Filter by gestational age range and conduct unified drawing
            if analysis_df is not None and not analysis_df.empty:
                logger.info(f"成功收集到 {len(analysis_df)} 条回归数据。")

                # Screen data for 28-40 gestational weeks
                week_min, week_max = 28, 40
                logger.info(f"正在筛选孕周在 [{week_min}, {week_max}] 范围内的数据...")
                df_filtered = analysis_df[(analysis_df['week'] >= week_min) & (analysis_df['week'] <= week_max)].copy()
                logger.info(f"筛选后剩余 {len(df_filtered)} 条数据。")

                if df_filtered.empty or len(df_filtered) < 2:
                    logger.warning(f"❌ 在 {week_min}-{week_max} 孕周范围内找到的数据点不足 (仅 {len(df_filtered)} 个)，无法生成组合图。")
                else:
                    logger.info(f"即将为 {week_min}-{week_max} 孕周的所有 {len(df_filtered)} 个数据点生成一张组合分析图。")

                    # Pass a logger instance to the plotting function
                    plot_bland_altman_and_scatter(
                        true_values=df_filtered['true_los'].values,
                        predicted_values=df_filtered['pred_los'].values,
                        analysis_description=f"All Patients (Weeks {week_min}-{week_max})",
                        config=case_study_config,
                        logger=logger  # <--- pass logger
                    )
            else:
                logger.error("❌ 未能收集到任何用于Bland-Altman分析的数据。")
        else:
            logger.error("❌ 'pipeline_for_case_study' 未定义或为空，跳过Bland-Altman分析。请确保模型已成功加载。")

        logger.info("\nBland-Altman分析流程执行完毕。")
        # ==================== End of code modification ====================

    logger.info("案例研究处理完成。")
