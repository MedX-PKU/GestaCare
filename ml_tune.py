import hydra
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf
import itertools # 新增：用于生成超参数网格
from copy import deepcopy

import wandb
from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline, MlPipeline
from datetime import datetime

import os
# os.environ['WANDB_MODE'] = 'offline'
# os.environ['WANDB_LOG_LEVEL'] = 'debug'

project_name = "xiaoya_doc"
date = datetime.now().strftime('%y%m%d')

hydra.initialize(config_path="configs", version_base=None)
cfg = OmegaConf.to_container(hydra.compose(config_name="config"))

sweep_configuration = {
    'method': 'grid',
    'name': 'sweep_ml',
    'parameters': 
    {
        'task': {'values': ["outcome","los"]},
        'dataset': {'values': ['Obstetrics_solo', 'Obstetrics_multi','Xuyi']},
        'model': {'values': ['XGBoost']},
        'learning_rate': {'values': [0.01, 0.1, 1.0]},
        'n_estimators': {'values': [10, 50, 100]},
        'max_depth': {'values': [5, 10, 20]},
        'fold': {'values': [0]},
        'seed': {'values': [42]},
    }
    
}


def run_experiment(config:dict,run_id:int):
    log_save_path = f"./hyparam_sweep/ml/{date}/{config['dataset']}_local_logs"
    csv_logger = CSVLogger(save_dir=log_save_path, name=f"run_{run_id}")
    # 从配置中动态获取信息
    dataset_name = config["dataset"]
    task_name = config["task"]
    los_config = get_los_info(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}')
    main_metric = "mae" if config["task"] == "los" else "auroc"
    config.update({"los_info": los_config, "main_metric": main_metric})
    # 打印当前运行的配置
    print(f"Run {run_id} config: { {k: v for k, v in config.items() if k in sweep_configuration['parameters']} }")
    # data
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}', batch_size=config["batch_size"])

    # checkpoint callback
    if task_name == "outcome":
        monitor_metric = "best_auroc" 
        mode = "max"
    else: # task == "los"
        monitor_metric = "best_mae"
        mode = "min"
    checkpoint_dir = os.path.join(log_save_path, f"run_{run_id}", "checkpoints")
    checkpoint_callback = ModelCheckpoint(
        monitor=monitor_metric, 
        mode=mode, 
        dirpath=checkpoint_dir,
        filename='best-model'
    )

    L.seed_everything(config["seed"]) # seed for reproducibility
    
    # train/val/test
    pipeline = MlPipeline(config)
    trainer = L.Trainer(accelerator="cpu",max_epochs=1, logger=csv_logger, callbacks=[checkpoint_callback], num_sanity_val_steps=0)
    trainer.fit(pipeline, dm)
    print(f"--- Run {run_id} Finished ---")
    # 检查checkpoint_callback.best_model_score是否存在
    if checkpoint_callback.best_model_score:
        print(f"Best Score ({checkpoint_callback.monitor}): {checkpoint_callback.best_model_score}")
    else:
        print(f"No score was saved for monitor '{checkpoint_callback.monitor}'. Check if the pipeline logs this metric.")
    print("-" * 40)
if __name__ == "__main__":
    # 从sweep_configuration中提取参数
    params_for_grid = sweep_configuration['parameters']
    
    # 获取参数名和对应的值列表
    param_keys = list(params_for_grid.keys())
    param_values = [v['values'] for v in params_for_grid.values()]
    
    # 使用itertools.product生成所有参数组合
    parameter_grid = list(itertools.product(*param_values))
    total_runs = len(parameter_grid)
    
    print(f"Starting local ML grid search with {total_runs} combinations...")

    # 遍历所有参数组合
    for i, param_combination in enumerate(parameter_grid):
        # 创建一个字典来存储当前运行的超参数
        run_params = dict(zip(param_keys, param_combination))
        
        print(f"\n===== Starting ML Run {i+1}/{total_runs} =====>")
        
        # 深度拷贝基础配置，避免不同运行间互相干扰
        current_run_config = deepcopy(cfg)
        # 将当前网格搜索的参数更新到配置中
        current_run_config.update(run_params)
        
        # 执行单次实验
        run_experiment(config=current_run_config, run_id=i)
