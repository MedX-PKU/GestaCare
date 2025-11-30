import lightning as L
import pandas as pd
import numpy as np 
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, accuracy_score, f1_score 
import torch 
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams
from configs.ml_best_hyparams_Obstetrics_solo import ml_best_hparams
# from configs.dl_best_hyparams_Obstetrics_multi import dl_best_hparams
# from configs.ml_best_hyparams_Obstetrics_multi import ml_best_hparams

from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline, MlPipeline
from metrics import get_all_metrics,find_optimal_threshold 
import os
from datetime import datetime
from utils.get_logger import get_logger
torch.set_float32_matmul_precision('medium')

project_name = "ur_project_name"
date = 'ur_model_logging_date'
dataset_date = 'ur_dataset_date'
def run_ml_experiment(config):
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}')
    current_run_config = config.copy()
    current_run_config.update({"los_info": los_config})

    ml_model_wrapper_path_folder = f'logs/{date}/train/{current_run_config["dataset"]}/{current_run_config["task"]}/{current_run_config["model"]}-fold{current_run_config["fold"]}-seed{current_run_config["seed"]}/checkpoints/'
    json_file = {
        "XGBoost": "best.json",
        "CatBoost": "best.json",
        "RF": "best.pkl",
        "DT": "best.pkl",
        "LR": "best.pkl",
    }
    native_model_filename = json_file.get(current_run_config["model"], "best.json")

    if not os.path.exists(ml_model_wrapper_path_folder):
        print( f"Error: Pre-trained ML model wrapper file not found at the following path: {ml_model_wrapper_path_folder}.Skipping this configuration.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}

    print(f"Loading pre-trained ML model wrapper from the following path: {ml_model_wrapper_path_folder}")
    try:
        pipeline = MlPipeline(current_run_config)
        pipeline.model.load_model_internal(ml_model_wrapper_path_folder, filename=native_model_filename)
        print(f"ML model (native XGBoost) successfully loaded into pipeline instance from {os.path.join(ml_model_wrapper_path_folder, native_model_filename)}.")


    except FileNotFoundError:
        print(f"Error: ML model wrapper checkpoint file not found at {ml_model_wrapper_path_folder}. Skipping.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}
    except Exception as e:
        print(f"Error occurred while loading ML model wrapper: {e}. Skipping.")
        import traceback
        traceback.print_exc()
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # train/val/test
    val_loader = dm.val_dataloader() 

    # === 校准 ===
    if pipeline.task == "outcome":
        print("Fitting ML classification calibration...")
        pipeline.fit_classification_calibration(val_loader)
    elif pipeline.task == "los":
        print("Fitting ML regression calibration...")
        pipeline.fit_regression_calibration(val_loader)
    elif pipeline.task == "multitask":
        if hasattr(pipeline, 'fit_classification_calibration'):
            print("Performing classification calibration on the loaded ML model (multitask-outcome part)...")
            pipeline.fit_classification_calibration(val_loader)
        if hasattr(pipeline, 'fit_regression_calibration'):
            print( "Performing regression calibration on the loaded ML model (multitask-los part)...")
            pipeline.fit_regression_calibration(val_loader)

    if pipeline.task == "outcome" or (pipeline.task == "multitask" and hasattr(pipeline, '_get_calibrated_preds_and_true_labels_for_outcome')):
        print("Optimizing decision threshold for ML model...")
        try:
            probs_val_np, true_labels_val_np = pipeline._get_calibrated_preds_and_true_labels_for_outcome(val_loader)

            if probs_val_np.size > 0 and true_labels_val_np.size > 0:
                best_threshold, best_f1_score = find_optimal_threshold(true_labels_val_np, probs_val_np, metric='f1')
                pipeline.optimal_decision_threshold = best_threshold
                print(f"ML Optimal threshold: {best_threshold:.4f} (F1: {best_f1_score:.4f})")
            else:
                print("Warning: Not enough data for ML threshold optimization. Using default 0.5.")
                pipeline.optimal_decision_threshold = 0.5
        except AttributeError:
             print("Warning: `_get_calibrated_preds_and_true_labels_for_outcome` not found in MlPipeline1. Skipping threshold optimization.")
             pipeline.optimal_decision_threshold = 0.5
        except Exception as e:
            print(f"Error during ML threshold optimization: {e}. Using default 0.5.")
            pipeline.optimal_decision_threshold = 0.5

    trainer = L.Trainer(accelerator="cuda", max_epochs=1, logger=False, num_sanity_val_steps=0)
    trainer.test(pipeline, dm)
    perf = pipeline.test_performance
    return perf

def run_dl_experiment(config):
    print('The current model is:', config['model'], 'Task is:', config['task'], 'Hidden layer dimension is:',config['hidden_dim'])
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}')
    config.update({"los_info": los_config})
    if config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 52
    elif config['dataset'] == "Obstetrics_multi":
        config['largest_seq_len'] = 72

    accelerator = "cuda"
    target_device = torch.device("cuda")
    print(f"Using device: {target_device} with accelerator: {accelerator}")

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # checkpoint
    checkpoint_path = f'logs/{date}/train/{config["dataset"]}/{config["task"]}/{config["model"]}-fold{config["fold"]}-seed{config["seed"]}/checkpoints/best.ckpt'
    if "time_aware" in config and config["time_aware"] == True:
        checkpoint_path = f'logs/{date}/train/{config["dataset"]}/{config["task"]}/{config["model"]}-fold{config["fold"]}-seed{config["seed"]}-ta/checkpoints/best.ckpt' # time-aware loss applied

    if not pd.io.common.file_exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found at {checkpoint_path}. Skipping.")
        return {k: None for k in ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']}
    config['freeze_backbone'] = False 
    pipeline = DlPipeline.load_from_checkpoint(
        checkpoint_path, 
        config=config, 
        strict=False, 
        map_location=target_device 
    )
    pipeline.to(target_device) 
    pipeline.eval() 
    val_loader = dm.val_dataloader()

    if pipeline.task == "outcome" or pipeline.task == "multitask":
        print("Fitting DL classification calibration (temperature scaling)...")
        pipeline.fit_calibration_temperature(val_loader) 
    
    if pipeline.task == "los" or pipeline.task == "multitask":
        print("Fitting DL regression calibration (linear scaling)...")
        pipeline.fit_regression_calibration(val_loader) 

    if pipeline.task == "outcome" or pipeline.task == "multitask":
        print("Optimizing decision threshold for DL model...")
        calibrated_probs_val, true_labels_val = pipeline.get_calibrated_probs_and_labels_for_threshold_tuning(val_loader)
        
        if calibrated_probs_val.numel() > 0 and true_labels_val.numel() > 0:
            calibrated_probs_val_np = calibrated_probs_val.cpu().numpy()
            true_labels_val_np = true_labels_val.cpu().numpy()
            
            best_threshold, best_f1_score = find_optimal_threshold(true_labels_val_np, calibrated_probs_val_np)
            pipeline.optimal_decision_threshold = best_threshold 
            print(f"DL Optimal threshold: {best_threshold:.4f} (best score: {best_f1_score:.4f})")
        else:
            print("Warning: Not enough data for DL threshold optimization. Using default 0.5.")
            pipeline.optimal_decision_threshold = getattr(pipeline, 'optimal_decision_threshold', 0.5) 

    trainer = L.Trainer(accelerator='cuda', max_epochs=1, logger=False, num_sanity_val_steps=0, enable_checkpointing=False)
    print("Running final test for DL model...")
    trainer.test(model=pipeline, datamodule=dm) 
    
    perf = pipeline.test_performance
    print(f"--- DL Experiment DONE for model: {config['model']}, fold: {config['fold']} ---")
    return perf

if __name__ == "__main__":
    best_hparams = ml_best_hparams[8:] # [TO-SPECIFY]
    performance_table = {'dataset':[], 'task': [], 'model': [], 'fold': [], 'seed': [], 'accuracy': [], 'auroc': [], 'auprc': [], 'es': [], 'mae': [], 'mse': [], 'rmse': [], 'r2': [], 'osmae': []}
    for i in range(0, len(best_hparams)):

        test_log_path= f'./test_results/{date}'
        os.makedirs(test_log_path, exist_ok=True)
        config = best_hparams[i]
        print(f"Testing... {i}/{len(best_hparams)}")
        run_func = run_ml_experiment if config["model"] in ["RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"] else run_dl_experiment
        model_mode='ml'if config["model"] in ["RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"] else 'dl'
        seeds = [42]
        folds = list(range(10))
        for fold in folds:
            config["fold"] = fold
            for seed in seeds:
                config["seed"] = seed
                perf = run_func(config)
                print(f"{config}, Test Performance: {perf}")

                if "time_aware" in config and config["time_aware"] == True:
                    model_name = config['model']+"-ta"
                else:
                    model_name = config['model']

                performance_table['dataset'].append(config['dataset'])
                performance_table['task'].append(config['task'])
                performance_table['model'].append(model_name)
                performance_table['fold'].append(config['fold'])
                performance_table['seed'].append(config['seed'])
                if config['task'] == 'outcome':
                    performance_table['accuracy'].append(perf['accuracy'])
                    performance_table['auroc'].append(perf['auroc'])
                    performance_table['auprc'].append(perf['auprc'])
                    performance_table['es'].append(perf['es'])
                    performance_table['mae'].append(None)
                    performance_table['mse'].append(None)
                    performance_table['rmse'].append(None)
                    performance_table['r2'].append(None)
                    performance_table['osmae'].append(None)
                elif config['task'] == 'los':
                    performance_table['accuracy'].append(None)
                    performance_table['auroc'].append(None)
                    performance_table['auprc'].append(None)
                    performance_table['es'].append(None)
                    performance_table['mae'].append(perf['mae'])
                    performance_table['mse'].append(perf['mse'])
                    performance_table['rmse'].append(perf['rmse'])
                    performance_table['r2'].append(perf['r2'])
                    performance_table['osmae'].append(None)
                else:
                    performance_table['accuracy'].append(perf['accuracy'])
                    performance_table['auroc'].append(perf['auroc'])
                    performance_table['auprc'].append(perf['auprc'])
                    performance_table['es'].append(perf['es'])
                    performance_table['mae'].append(perf['mae'])
                    performance_table['mse'].append(perf['mse'])
                    performance_table['rmse'].append(perf['rmse'])
                    performance_table['r2'].append(perf['r2'])
                    performance_table['osmae'].append(perf['osmae'])
    os.makedirs(f'./test_results/{date}', exist_ok=True) 
    pd.DataFrame(performance_table).to_csv(f'./test_results/{date}/perf_experiments_{config['model']}_{config['dataset']}.csv', index=False) # [TO-SPECIFY]
