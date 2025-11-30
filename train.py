import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import shutil
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams
from configs.ml_best_hyparams_Obstetrics_solo import ml_best_hparams
# from configs.dl_best_hyparams_Obstetrics_multi import dl_best_hparams
# from configs.ml_best_hyparams_Obstetrics_multi import ml_best_hparams
from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline, MlPipeline
import os
from datetime import datetime
from utils.get_logger import get_logger
import torch
torch.set_float32_matmul_precision('medium')

from utils.utils import transfer_gru_dict

date = 'ur_logging_model_date'
dataset_date = 'ur_dataset_date'

def run_ml_experiment(config):
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}')
    config.update({"los_info": los_config})

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # logger
    checkpoint_filename = f'{config["model"]}-fold{config["fold"]}-seed{config["seed"]}'
    logger = CSVLogger(save_dir="logs", name=f'{date}/train/{config["dataset"]}/{config["task"]}', version=checkpoint_filename)
    L.seed_everything(config["seed"]) # seed for reproducibility
    log_dir = logger.log_dir
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)

    # train/val/test
    pipeline = MlPipeline(config)
    trainer = L.Trainer(accelerator="cuda", max_epochs=1, logger=logger, num_sanity_val_steps=0)
    trainer.fit(pipeline, dm)
    perf = pipeline.cur_best_performance
    return perf

def run_dl_experiment(config):
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}')
    config.update({"los_info": los_config})

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/{dataset_date}/fold_{config["fold"]}', batch_size=config["batch_size"])
    # logger
    checkpoint_filename = f'{config["model"]}-fold{config["fold"]}-seed{config["seed"]}'
    if "time_aware" in config and config["time_aware"] == True:
        checkpoint_filename+="-ta" # time-aware loss applied
    logger = CSVLogger(save_dir="logs", name=f'{date}/train/{config["dataset"]}/{config["task"]}', version=checkpoint_filename)

    log_dir = logger.log_dir

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)

    # EarlyStop and checkpoint callback
    if config["task"] in ["outcome", "multitask"]:
        early_stopping_callback = EarlyStopping(monitor="auprc", patience=config["patience"], mode="max",)
        checkpoint_callback = ModelCheckpoint(filename="best", monitor="auprc", mode="max",save_top_k=1)
    elif config["task"] == "los" :
        early_stopping_callback = EarlyStopping(monitor="mae", patience=config["patience"], mode="min",)
        checkpoint_callback = ModelCheckpoint(filename="best", monitor="mae", mode="min",save_top_k=1)

    L.seed_everything(config["seed"]) # seed for reproducibility
    if config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 52
    elif config['dataset'] == "Obstetrics_multi":
        config['largest_seq_len'] = 72
    # train/val/test

    pipeline = DlPipeline(config)
    trainer = L.Trainer(accelerator="cuda",max_epochs=config["epochs"], logger=logger, callbacks=[early_stopping_callback, checkpoint_callback],gradient_clip_val=1.0)
    trainer.fit(pipeline, dm)
    perf = pipeline.cur_best_performance
    return perf

if __name__ == "__main__":
    best_hparams = ml_best_hparams[8:] # [TO-SPECIFY]
    for i in range(len(best_hparams)):
        config = best_hparams[i]
        run_func = run_ml_experiment if config["model"] in ["RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"] else run_dl_experiment
        seeds = [42]
        folds = list(range(10))
        for fold in folds:
            config["fold"] = fold
            for seed in seeds:
                config["seed"] = seed
                perf = run_func(config)
                print(f"{config}, Val Performance: {perf}")
