import hydra
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf

import wandb
from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline

# import os
# os.environ['WANDB_MODE'] = 'offline'
# os.environ['WANDB_LOG_LEVEL'] = 'debug'

project_name = "xiaoya_doc"

hydra.initialize(config_path="configs", version_base=None)
cfg = OmegaConf.to_container(hydra.compose(config_name="config"))

dataset_config = {
    'Xuyi': {'demo_dim': 3, 'lab_dim': 31},
    'Beiyi': {'demo_dim': 31, 'lab_dim': 59},
    'Obstetrics_solo': {'demo_dim': 25, 'lab_dim': 32},
    'Obstetrics_multi': {'demo_dim': 29, 'lab_dim': 32},
}

sweep_configuration = { 
    'method': 'grid',
    'name': 'sweep_outcome',
    'metric': {'goal': 'minimize', 'name': 'val_loss'},
    'parameters': 
    {
        'task': {'values': ['outcome','los']},
        'dataset': {'values': ['ur_dataset_name']},
        'model': {'values': ['GRU','MCGRU','GestaCare']},
        'batch_size': {'values': [64]}, 
        'hidden_dim': {'values': [32, 64, 128]},
        'learning_rate': {'values': [1e-2, 1e-3, 1e-4]},
        'fold': {'values': [0]},
        'seed': {'values': [42]},
    }
}

sweep_id = wandb.sweep(sweep_configuration, project=project_name)

def run_experiment():
    run = wandb.init(project=project_name,config=cfg)
    wandb_logger = WandbLogger(project=project_name, log_model=True) # log only the last (best) checkpoint
    config = wandb.config
    config.update(dataset_config[config['dataset']], allow_val_change=True)
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}')
    main_metric = "mae" if config["task"] == "los" else "auroc"
    config.update({"los_info": los_config, "main_metric": main_metric})

    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}', batch_size=config["batch_size"])

    # EarlyStop and checkpoint callback
    if config["task"] in ["outcome", "multitask"]:
        early_stopping_callback = EarlyStopping(monitor="auroc", patience=config["patience"], mode="max",)
        checkpoint_callback = ModelCheckpoint(monitor="auroc", mode="max")
    elif config["task"] == "los":
        early_stopping_callback = EarlyStopping(monitor="mae", patience=config["patience"], mode="min",)
        checkpoint_callback = ModelCheckpoint(monitor="mae", mode="min")

    L.seed_everything(config["seed"]) # seed for reproducibility
    if config['dataset'] == "Xuyi":
        config['largest_seq_len'] = 49
    elif config['dataset'] == "Beiyi":
        config['largest_seq_len'] = 166
    elif config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 48
    elif config['dataset'] == "Obstetrics_multi":
        config['largest_seq_len'] = 66
    # train/val/test
    pipeline = DlPipeline(config.as_dict())
    trainer = L.Trainer(accelerator="cpu", max_epochs=config["epochs" ], logger=wandb_logger, callbacks=[early_stopping_callback, checkpoint_callback])
    trainer.fit(pipeline, dm)
    print("Best Score", checkpoint_callback.best_model_score)

if __name__ == "__main__":
    wandb.agent(sweep_id, function=run_experiment, project=project_name)