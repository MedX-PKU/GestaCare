import hydra
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf
import itertools # 新增：用于生成超参数网格

import wandb
from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline
from datetime import datetime

import os
from copy import deepcopy

# os.environ['WANDB_MODE'] = 'offline'
# os.environ['WANDB_LOG_LEVEL'] = 'debug'

project_name = "xiaoya_doc"
date = datetime.now().strftime('%y%m%d')
hydra.initialize(config_path="configs", version_base=None)
cfg = OmegaConf.to_container(hydra.compose(config_name="config"))

dataset_config = {
    'Xuyi': {'demo_dim': 3, 'lab_dim': 31},
    'Beiyi': {'demo_dim': 31, 'lab_dim': 59},
    'Obstetrics_solo': {'demo_dim': 25, 'lab_dim': 32},
    'Obstetrics_multi': {'demo_dim': 29, 'lab_dim': 32},
}

sweep_configuration = { #超参数搜索！
    'method': 'grid',
    'name': 'sweep_outcome',
    'metric': {'goal': 'minimize', 'name': 'val_loss'},
    'parameters': 
    {
        'task': {'values': ['multitask']},
        'dataset': {'values': ['Obstetrics_solo']},
        'model': {'values': ['AICare']},
        'batch_size': {'values': [16,32.64]}, 
        'hidden_dim': {'values': [32,64,128]},
        'learning_rate': {'values': [1e-2, 1e-3, 1e-4]},
        'fold': {'values': [0]},
        'seed': {'values': [42]},
    }
}


def run_experiment(config:dict,run_id:int):
    if config['time_aware'] and config['task']=='outcome':
        csv_logger = CSVLogger(f"./hyparam_sweep/dl/{date}/{config['dataset']}/{config['task']}/{config['model']}_ta_local_logs", name=f"run_{run_id}")
    else:
        csv_logger = CSVLogger(f"./hyparam_sweep/dl/{date}/{config['dataset']}/{config['task']}/{config['model']}_local_logs", name=f"run_{run_id}")
    # 从配置中动态获取数据集和任务信息
    dataset_name = config["dataset"]
    task_name = config["task"]
    # 更新特定于数据集的配置
    config.update(dataset_config[dataset_name])
    config.update(dataset_config[config['dataset']], allow_val_change=True)
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}')
    main_metric = "mae" if config["task"] == "los" else "auprc"
    config.update({"los_info": los_config, "main_metric": main_metric})
    # 打印当前运行的配置，方便跟踪
    print(f"Run {run_id} config: {config}")
    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}', batch_size=config["batch_size"])

    # EarlyStop and checkpoint callback
    if config["task"] in ["outcome", "multitask"]:
        early_stopping_callback = EarlyStopping(monitor="auprc", patience=config["patience"], mode="max",)
        checkpoint_callback = ModelCheckpoint(monitor="auprc", mode="max")
    elif config["task"] == "los":
        early_stopping_callback = EarlyStopping(monitor="mae", patience=config["patience"], mode="min",)
        checkpoint_callback = ModelCheckpoint(monitor="mae", mode="min")

    L.seed_everything(config["seed"]) # seed for reproducibility
    if config['dataset'] == "Xuyi":
        config['largest_seq_len'] = 49
    elif config['dataset'] == "Beiyi":
        config['largest_seq_len'] = 166
    elif config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 125
    elif config['dataset'] == "Obstetrics_multi":
        config['largest_seq_len'] = 66
    # train/val/test
    pipeline = DlPipeline(config)
    trainer = L.Trainer(accelerator="cpu",max_epochs=config["epochs" ], logger=csv_logger, callbacks=[early_stopping_callback, checkpoint_callback])
    trainer.fit(pipeline, dm)
    print(f"--- Run {run_id} Finished ---")
    print(f"Best Score ({checkpoint_callback.monitor}): {checkpoint_callback.best_model_score}")
    print("-" * 30)

if __name__ == "__main__":
    # 从sweep_configuration中提取参数
    params_for_grid = sweep_configuration['parameters']
    
    # 获取参数名和对应的值列表
    param_keys = list(params_for_grid.keys())
    param_values = [v['values'] for v in params_for_grid.values()]
    
    # 使用itertools.product生成所有参数组合
    parameter_grid = list(itertools.product(*param_values))
    total_runs = len(parameter_grid)
    
    print(f"Starting local grid search with {total_runs} combinations...")

    # 遍历所有参数组合
    for i, param_combination in enumerate(parameter_grid):
        # 创建一个字典来存储当前运行的超参数
        run_params = dict(zip(param_keys, param_combination))
        
        print(f"\n===== Starting Run {i+1}/{total_runs} =====>")
        
        # 深度拷贝基础配置，避免不同运行间互相干扰
        current_run_config = deepcopy(cfg)
        # 将当前网格搜索的参数更新到配置中
        current_run_config.update(run_params)
        
        # 执行单次实验
        run_experiment(config=current_run_config, run_id=i)