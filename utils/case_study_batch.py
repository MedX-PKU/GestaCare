import os
import pickle
from pathlib import Path

from datasets.loader.load_los_info import get_los_info
from utils.case_study_batch_task import _process_task_for_patient
from utils.case_study_logger import get_case_study_logger


def run_batch_case_study(los_config, outcome_config, feature_names, dataset_date, dataset, PTB_or_TB):
    """
    批量运行案例研究的主函数。
    此函数逻辑基本正确，无需修改，它按顺序为每个患者执行los和outcome任务。
    """
    logger = get_case_study_logger(los_config, 'combined_case_study')
    select_pid_dir = Path(f'./selected_pid/{dataset_date}/{dataset}_{"1" if PTB_or_TB=="PTB" else "0"}')
    output_base_dir = Path(f'./case_study/{dataset_date}/{dataset}_{"PTB" if PTB_or_TB=="PTB" else "TB"}')
    output_base_dir.mkdir(parents=True, exist_ok=True)
    dataset_abbr = dataset

    cache_base_dir = Path(f'./case_study_cache/{los_config["dataset"]}')
    cache_base_dir.mkdir(parents=True, exist_ok=True)

    # Determine whether it is multitask mode or independent loss/outcome mode
    # los_config["task"] will be set to "multitask" in multitask mode
    is_multitask_mode = los_config.get("task") == "multitask"

    dataset_path_prefix = los_config["dataset"]
    dataset_date_for_map = los_config["dataset_date"]
    map_file_path = Path(f'./datasets/datasets/{dataset_path_prefix}/processed/{dataset_date_for_map}/patient_to_fold_map.pkl')

    if not map_file_path.exists():
        logger.info(f"错误: 找不到患者-折数映射文件: {map_file_path}")
        return

    with open(map_file_path, 'rb') as f:
        patient_to_fold_map = pickle.load(f)
    logger.info(f"成功加载 {len(patient_to_fold_map)} 条患者-折数映射。")

    patient_ids = [f.stem for f in select_pid_dir.glob('*.pkl')]
    if not patient_ids:
        logger.info("警告: 'select_pid' 文件夹中没有找到任何 .pkl 文件。")
        return

    logger.info(f"找到 {len(patient_ids)} 个患者进行批量分析: {patient_ids}")

    for patient_id in patient_ids:
        patient_fold = patient_to_fold_map.get(str(patient_id))

        if patient_fold is None:
            logger.info(f"\n警告: 在映射文件中找不到患者 {patient_id} 的折数信息，将跳过此患者。")
            continue

        logger.info(f"\n{'#'*30} 开始处理患者: {patient_id} (位于 Fold {patient_fold}) {'#'*30}")

        patient_output_dir = output_base_dir / f"fold_{patient_fold}" / patient_id
        patient_output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"结果将保存到: {patient_output_dir}")

        # Clear old caches for current patient and fold, making sure to start from scratch
        cache_filename = cache_base_dir / f'patient_{patient_id}_model_{los_config["model"]}_fold{patient_fold}_seed_{los_config["seed"]}.pkl'
        if cache_filename.exists():
            logger.info(f"为新一轮分析清理患者 {patient_id} 的旧缓存...")
            os.remove(cache_filename)

        if is_multitask_mode:
            logger.info(f"检测到任务类型为 'multitask'，将单次运行并直接绘图和保存JSON。")

            current_multitask_config = los_config.copy()
            current_multitask_config['fold'] = patient_fold
            current_multitask_config['is_batch_analysis'] = True
            current_multitask_config['PTB_or_TB'] = PTB_or_TB
            current_multitask_config['dataset_abbr'] = dataset_abbr

            _process_task_for_patient(
                config=current_multitask_config,
                patient_id=patient_id,
                feature_names=feature_names,
                output_dir=patient_output_dir
            )
        else:
            # Build cache filename for los task
            los_cache_filename = cache_base_dir / f'patient_{patient_id}_model_{los_config["model"]}_fold{patient_fold}_seed{los_config["seed"]}.pkl'
            if los_cache_filename.exists():
                logger.info(f"为患者 {patient_id} 清理旧的 LOS 任务缓存...")
                os.remove(los_cache_filename)

            # Build a cache file name for the outcome task (usually the same as the file name of the los task, but written separately for rigor)
            outcome_cache_filename = cache_base_dir / f'patient_{patient_id}_model_{outcome_config["model"]}_fold{patient_fold}_seed{outcome_config["seed"]}.pkl'
            if outcome_cache_filename.exists() and outcome_cache_filename != los_cache_filename:
                logger.info(f"为患者 {patient_id} 清理旧的 Outcome 任务缓存...")
                os.remove(outcome_cache_filename)
            logger.info("检测到任务类型为独立的 LOS 和 Outcome，将分两步执行。")
            # --- 1. Run LOS task ---
            logger.info("\n--- 步骤 1: 执行 LOS 任务 ---")
            current_los_config = los_config.copy()
            current_los_config['fold'] = patient_fold
            current_los_config['is_batch_analysis'] = True

            los_info = get_los_info(f'datasets/datasets/{current_los_config["dataset"]}/processed/{dataset_date}/fold_{patient_fold}')
            current_los_config.update({"los_info": los_info})

            _process_task_for_patient(
                config=current_los_config,
                patient_id=patient_id,
                feature_names=feature_names,
                output_dir=patient_output_dir
            )

            # --- 2. Run the Outcome task ---
            logger.info("\n--- 步骤 2: 执行 Outcome 任务 ---")
            current_outcome_config = outcome_config.copy()
            current_outcome_config['fold'] = patient_fold
            current_outcome_config['is_batch_analysis'] = True
            current_outcome_config['PTB_or_TB'] = PTB_or_TB
            current_outcome_config['dataset_abbr'] = dataset_abbr

            los_info = get_los_info(f'datasets/datasets/{current_outcome_config["dataset"]}/processed/{dataset_date}/fold_{patient_fold}')
            current_outcome_config.update({"los_info": los_info})
            _process_task_for_patient(
                config=current_outcome_config,
                patient_id=patient_id,
                feature_names=feature_names,
                output_dir=patient_output_dir
            )
