import json
from pathlib import Path

from utils.case_study_logger import get_case_study_logger


def save_analysis_to_json(patient_id, data_to_save, config, dataset_date, dataset_abbr, PTB_or_TB):
    """
    将单个患者的完整时序分析数据（包括预测和注意力）保存到结构化的JSON文件中。
    每次调用都会覆盖该患者在该fold和seed下的数据，以确保数据最新。

    Args:
        patient_id (str): 患者ID。
        data_to_save (dict): 包含该患者所有时间步数据的字典。
        config (dict): 包含模型和数据集信息的配置字典。
    """
    logger = get_case_study_logger(config, 'case_study_json')
    logger.info(f"--- 准备为患者 {patient_id} 保存分析数据到JSON ---")

    # Define output directory and file name
    output_dir = Path(f'./case_study/{dataset_date}/{dataset_abbr}_{"PTB" if PTB_or_TB=="PTB" else "TB"}')
    output_dir.mkdir(parents=True, exist_ok=True)

    # The file name is bound to the model, fold, and seed
    json_filename = output_dir / f'batch_analysis_data_fold{config.get("fold")}_seed{config.get("seed")}.json'

    # Read the existing JSON file (if it exists) so that it is updated rather than completely overwritten
    all_patients_data = {}
    if json_filename.exists():
        with open(json_filename, 'r', encoding='utf-8') as f:
            try:
                all_patients_data = json.load(f)
            except json.JSONDecodeError:
                logger.info(f"警告: JSON文件 {json_filename} 解析失败，将创建新文件。")
                all_patients_data = {}

    # Update current patient data
    all_patients_data[patient_id] = data_to_save

    # Write the updated complete data back to the JSON file
    try:
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(all_patients_data, f, ensure_ascii=False, indent=4)
        logger.info(f"分析数据已成功保存/更新至: {json_filename}")
    except Exception as e:
        logger.info(f"错误: 保存JSON文件失败: {e}")
