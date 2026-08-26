import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path
import shutil
from statistics import mean, median
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams as dl_best_hparams_solo
from configs.dl_missingness_sensitivity_hyparams_Obstetrics_solo import (
    dl_missingness_sensitivity_hparams as dl_missingness_sensitivity_hparams_solo,
)
from configs.ml_best_hyparams_Obstetrics_solo import ml_best_hparams as ml_best_hparams_solo
from configs.dl_best_hyparams_Obstetrics_twin import dl_best_hparams as dl_best_hparams_twin
from configs.dl_missingness_sensitivity_hyparams_Obstetrics_twin import (
    dl_missingness_sensitivity_hparams as dl_missingness_sensitivity_hparams_twin,
)
from configs.ml_best_hyparams_Obstetrics_twin import ml_best_hparams as ml_best_hparams_twin
from datasets.loader.datamodule import EhrDataModule
from datasets.loader.load_los_info import get_los_info
from pipelines import DlPipeline, MlPipeline
import os
from datetime import datetime
from utils.get_logger import get_logger
import torch
torch.set_float32_matmul_precision('medium')


DATASET_DEFAULTS = {
    "Obstetrics_solo": {
        "dataset_date": "260513_solo",
        "log_date": "260513_solo",
    },
    "Obstetrics_twin": {
        "dataset_date": "260513_twin",
        "log_date": "260513_twin",
    },
}
SELECTED_FINAL_BASELINE_MODELS = ("XGBoost", "MLP", "GRU", "MCGRU")
FINAL_BASELINE_CONFIG_SETS = {
    "final_baselines": ("solo", "twin"),
    "final_baselines_solo": ("solo",),
    "final_baselines_twin": ("twin",),
}
FINAL_BASELINE_CV_LOG_DEFAULTS = {
    "Obstetrics_solo": "251018_puth_obstetrics_solo",
    "Obstetrics_twin": "251102_puth_obstetrics_twin",
}
ML_MODELS = {"RF", "DT", "GBDT", "XGBoost", "CatBoost", "LR"}

date = DATASET_DEFAULTS["Obstetrics_solo"]["log_date"]
dataset_date = DATASET_DEFAULTS["Obstetrics_solo"]["dataset_date"]
dataset_to_process = "solo"

if dataset_to_process == "solo":
    dl_best_hparams = dl_best_hparams_solo
    ml_best_hparams = ml_best_hparams_solo
elif dataset_to_process == "twin":
    dl_best_hparams = dl_best_hparams_twin
    ml_best_hparams = ml_best_hparams_twin


def get_config_dataset_date(config):
    dataset_defaults = DATASET_DEFAULTS.get(config["dataset"], {})
    return config.get("dataset_date", dataset_defaults.get("dataset_date", dataset_date))


def get_config_log_date(config):
    dataset_defaults = DATASET_DEFAULTS.get(config["dataset"], {})
    return config.get("log_date", dataset_defaults.get("log_date", date))


def get_config_cv_log_date(config):
    return config.get("cv_log_date", get_config_log_date(config))


def get_config_data_view(config):
    return config.get("data_view", "fold")


def get_fold_count(config):
    return 3 if config["model"] == "ConCare" else 10


def is_ml_model(config):
    return config["model"] in ML_MODELS


def stamp_config_with_dataset_defaults(config):
    stamped_config = deepcopy(config)
    dataset_defaults = DATASET_DEFAULTS.get(stamped_config["dataset"], {})
    if dataset_defaults:
        stamped_config.setdefault("dataset_date", dataset_defaults["dataset_date"])
        stamped_config.setdefault("log_date", dataset_defaults["log_date"])
    return stamped_config


def get_hparams_for_pregnancy_type(pregnancy_type):
    if pregnancy_type == "solo":
        return dl_best_hparams_solo, ml_best_hparams_solo
    if pregnancy_type == "twin":
        return dl_best_hparams_twin, ml_best_hparams_twin
    raise ValueError(f"Unsupported pregnancy type: {pregnancy_type}")


def get_final_baseline_configs(pregnancy_types, model_names=None):
    selected_model_names = tuple(model_names or SELECTED_FINAL_BASELINE_MODELS)
    selected_configs = []
    task_order = {"outcome": 0, "los": 1, "multitask": 2}

    for pregnancy_type in pregnancy_types:
        dl_hparams, ml_hparams = get_hparams_for_pregnancy_type(pregnancy_type)
        all_configs = list(ml_hparams) + list(dl_hparams)
        for model_name in selected_model_names:
            matching_configs = [
                config for config in all_configs
                if config["model"] == model_name
            ]
            matching_configs.sort(key=lambda config: task_order.get(config["task"], 99))
            selected_configs.extend(
                stamp_config_with_dataset_defaults(config)
                for config in matching_configs
            )

    for config in selected_configs:
        config.setdefault("cv_log_date", FINAL_BASELINE_CV_LOG_DEFAULTS.get(config["dataset"]))

    missing_models = set(selected_model_names) - {config["model"] for config in selected_configs}
    if missing_models:
        raise ValueError(f"No training configs found for selected baseline models: {sorted(missing_models)}")

    return selected_configs


def build_processed_data_path(config):
    target_dataset_date = get_config_dataset_date(config)
    if get_config_data_view(config) == "final":
        return f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/final'
    return f'datasets/datasets/{config["dataset"]}/processed/{target_dataset_date}/fold_{config["fold"]}'


def build_checkpoint_filename(config):
    if get_config_data_view(config) == "final":
        checkpoint_filename = f'{config["model"]}-final-seed{config["seed"]}'
    else:
        checkpoint_filename = f'{config["model"]}-fold{config["fold"]}-seed{config["seed"]}'
    if config.get("time_aware", False):
        checkpoint_filename += "-ta"
    return checkpoint_filename


def get_monitor_metric(config):
    if config["task"] in ["outcome", "multitask"]:
        return "auprc", "max"
    if config["task"] == "los":
        return "mae", "min"
    raise ValueError(f"Unsupported task for DL training: {config['task']}")


def build_log_dir(config, log_date=None):
    return (
        Path("logs") / (log_date or get_config_log_date(config)) / "train" /
        config["dataset"] / config["task"] / build_checkpoint_filename(config)
    )


def build_fold_metrics_path(config, fold):
    fold_config = deepcopy(config)
    fold_config["data_view"] = "fold"
    fold_config["fold"] = fold
    return build_log_dir(fold_config, log_date=get_config_cv_log_date(config)) / "metrics.csv"


def parse_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def find_best_epoch_from_metrics(metrics_path, monitor, mode):
    best_epoch = None
    best_score = None
    with open(metrics_path, newline="") as metrics_file:
        reader = csv.DictReader(metrics_file)
        for row in reader:
            score = parse_float(row.get(monitor))
            epoch = parse_float(row.get("epoch"))
            if score is None or epoch is None:
                continue
            is_better = (
                best_score is None
                or (mode == "max" and score > best_score)
                or (mode == "min" and score < best_score)
            )
            if is_better:
                best_score = score
                best_epoch = int(epoch)
    return best_epoch


def infer_final_epochs_from_cv_logs(config):
    monitor, mode = get_monitor_metric(config)
    best_training_epochs = []
    missing_folds = []
    for fold in range(get_fold_count(config)):
        metrics_path = build_fold_metrics_path(config, fold)
        if not metrics_path.exists():
            missing_folds.append(fold)
            continue
        best_epoch = find_best_epoch_from_metrics(metrics_path, monitor, mode)
        if best_epoch is None:
            missing_folds.append(fold)
            continue
        best_training_epochs.append(best_epoch + 1)

    if not best_training_epochs:
        return None, {
            "monitor": monitor,
            "mode": mode,
            "cv_log_date": get_config_cv_log_date(config),
            "folds_used": 0,
            "missing_folds": missing_folds,
            "best_training_epochs": [],
        }

    summary_method = config.get("final_epoch_summary", "median")
    if summary_method == "mean":
        final_epochs = int(round(mean(best_training_epochs)))
    else:
        final_epochs = int(math.ceil(median(best_training_epochs)))

    return max(1, final_epochs), {
        "monitor": monitor,
        "mode": mode,
        "cv_log_date": get_config_cv_log_date(config),
        "folds_used": len(best_training_epochs),
        "missing_folds": missing_folds,
        "best_training_epochs": best_training_epochs,
        "summary_method": summary_method,
    }


def resolve_final_epochs(config):
    if config.get("final_epochs") is not None:
        final_epochs = int(config["final_epochs"])
        if final_epochs < 1:
            raise ValueError("final_epochs must be a positive integer.")
        config["final_epoch_source"] = config.get("final_epoch_source", "manual")
        return final_epochs

    final_epochs, epoch_info = infer_final_epochs_from_cv_logs(config)
    config["final_epoch_cv_log_date"] = epoch_info["cv_log_date"]
    config["final_epoch_cv_monitor"] = epoch_info["monitor"]
    config["final_epoch_cv_folds_used"] = epoch_info["folds_used"]
    config["final_epoch_missing_cv_folds"] = epoch_info["missing_folds"]
    if final_epochs is None:
        final_epochs = int(config["epochs"])
        config["final_epoch_source"] = "config_epochs_fallback"
        print(
            "WARNING: Could not infer final epochs from CV metrics; "
            f"falling back to config epochs={final_epochs}."
        )
        return final_epochs

    config["final_epochs"] = final_epochs
    config["final_epoch_source"] = f'{epoch_info["summary_method"]}_cv_best_epoch'
    config["final_epoch_cv_best_training_epochs"] = epoch_info["best_training_epochs"]
    return final_epochs


def save_final_checkpoint(trainer, log_dir):
    checkpoint_dir = Path(log_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_checkpoint_path = checkpoint_dir / "final.ckpt"
    trainer.save_checkpoint(final_checkpoint_path)
    return final_checkpoint_path


def set_default_largest_seq_len(config):
    if "largest_seq_len" in config:
        return
    if config['dataset'] == "Obstetrics_solo":
        config['largest_seq_len'] = 65
    elif config['dataset'] == "Obstetrics_twin":
        config['largest_seq_len'] = 72


def parse_thresholds(thresholds_text):
    if thresholds_text == "all":
        return None
    return {round(float(item.strip()), 2) for item in thresholds_text.split(",") if item.strip()}


def filter_configs(configs, thresholds=None, tasks=None, models=None):
    selected_configs = []
    model_filter = set(models) if models is not None else None
    for config in configs:
        if thresholds is not None:
            threshold = config.get("missingness_threshold")
            if threshold is None or round(float(threshold), 2) not in thresholds:
                continue
        if tasks is not None and config.get("task") not in tasks:
            continue
        if model_filter is not None and config.get("model") not in model_filter:
            continue
        selected_configs.append(config)
    if not selected_configs:
        raise ValueError("No training configs matched the selected filters.")
    return selected_configs


def select_training_configs(config_set, thresholds_text, tasks, models=None):
    if config_set == "default":
        configs = [stamp_config_with_dataset_defaults(dl_best_hparams[0])]
        return filter_configs(configs, tasks=tasks, models=models)

    if config_set in FINAL_BASELINE_CONFIG_SETS:
        configs = get_final_baseline_configs(FINAL_BASELINE_CONFIG_SETS[config_set], model_names=models)
        return filter_configs(configs, tasks=tasks, models=models)

    thresholds = parse_thresholds(thresholds_text)
    if config_set == "missingness_sensitivity_solo":
        configs = dl_missingness_sensitivity_hparams_solo
    elif config_set == "missingness_sensitivity_twin":
        configs = dl_missingness_sensitivity_hparams_twin
    elif config_set == "missingness_sensitivity_all":
        configs = dl_missingness_sensitivity_hparams_solo + dl_missingness_sensitivity_hparams_twin
    else:
        raise ValueError(f"Unsupported config set: {config_set}")
    configs = [stamp_config_with_dataset_defaults(config) for config in configs]
    return filter_configs(configs, thresholds=thresholds, tasks=tasks, models=models)


def parse_args():
    parser = argparse.ArgumentParser(description="Train EHR prediction models.")
    parser.add_argument(
        "--config-set",
        choices=[
            "default",
            "final_baselines",
            "final_baselines_solo",
            "final_baselines_twin",
            "missingness_sensitivity_solo",
            "missingness_sensitivity_twin",
            "missingness_sensitivity_all",
        ],
        default="default",
        help="Config group to train.",
    )
    parser.add_argument(
        "--thresholds",
        default="0.6,0.7,0.8",
        help="Comma-separated missingness thresholds for sensitivity configs, or all.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["multitask", "outcome", "los"],
        default=None,
        help="Optional task filter.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SELECTED_FINAL_BASELINE_MODELS,
        default=None,
        help="Optional model filter. Useful with final_baselines to train a subset.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds to train.",
    )
    parser.add_argument(
        "--data-view",
        choices=["fold", "final"],
        default="fold",
        help="Use fold_{k} data for cross-validation training or final full-cohort data.",
    )
    parser.add_argument(
        "--final-epoch-summary",
        choices=["median", "mean"],
        default="median",
        help="Summary of CV best epochs used as fixed final training epochs.",
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=None,
        help="Manual fixed epoch count for --data-view final. Overrides CV-derived epochs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected training jobs without running them.",
    )
    return parser.parse_args()


def get_accelerator():
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_checkpoint_dir(config):
    return build_log_dir(config) / "checkpoints"


def get_ml_artifact_filename(config):
    return "best.json" if config["model"] in ["XGBoost", "CatBoost"] else "best.pkl"


def get_expected_artifact_path(config):
    checkpoint_dir = build_checkpoint_dir(config)
    if is_ml_model(config):
        if get_config_data_view(config) == "final":
            suffix = ".json" if config["model"] in ["XGBoost", "CatBoost"] else ".pkl"
            return checkpoint_dir / f"final{suffix}"
        return checkpoint_dir / get_ml_artifact_filename(config)
    checkpoint_name = "final.ckpt" if get_config_data_view(config) == "final" else "best.ckpt"
    return checkpoint_dir / checkpoint_name


def copy_final_ml_artifact(config):
    if get_config_data_view(config) != "final" or not is_ml_model(config):
        return

    checkpoint_dir = build_checkpoint_dir(config)
    source_filename = get_ml_artifact_filename(config)
    source_path = checkpoint_dir / source_filename
    if not source_path.exists():
        return

    final_filename = "final.json" if source_path.suffix == ".json" else "final.pkl"
    final_path = checkpoint_dir / final_filename
    if final_path != source_path:
        shutil.copy2(source_path, final_path)
        print(f"Copied final ML artifact to {final_path}")


def run_ml_experiment(config):
    target_log_date = get_config_log_date(config)
    processed_data_path = build_processed_data_path(config)
    los_config = get_los_info(processed_data_path)
    config.update({"los_info": los_config})

    # data
    dm = EhrDataModule(processed_data_path, batch_size=config["batch_size"])
    # logger
    checkpoint_filename = build_checkpoint_filename(config)
    logger = CSVLogger(save_dir="logs", name=f'{target_log_date}/train/{config["dataset"]}/{config["task"]}', version=checkpoint_filename)
    L.seed_everything(config["seed"]) # seed for reproducibility
    log_dir = logger.log_dir
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)

    # train/val/test
    pipeline = MlPipeline(config)
    trainer = L.Trainer(accelerator=get_accelerator(), max_epochs=1, logger=logger, num_sanity_val_steps=0)
    trainer.fit(pipeline, dm)
    copy_final_ml_artifact(config)
    perf = pipeline.cur_best_performance
    return perf

def run_dl_experiment(config):
    target_log_date = get_config_log_date(config)
    processed_data_path = build_processed_data_path(config)
    los_config = get_los_info(processed_data_path)
    config.update({"los_info": los_config})

    # data
    dm = EhrDataModule(processed_data_path, batch_size=config["batch_size"])
    # logger
    checkpoint_filename = build_checkpoint_filename(config)
    logger = CSVLogger(save_dir="logs", name=f'{target_log_date}/train/{config["dataset"]}/{config["task"]}', version=checkpoint_filename)

    log_dir = logger.log_dir

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)

    L.seed_everything(config["seed"]) # seed for reproducibility
    set_default_largest_seq_len(config)
    # train/val/test

    is_final_training = get_config_data_view(config) == "final"
    final_epochs = resolve_final_epochs(config) if is_final_training else None
    pipeline = DlPipeline(config)

    if is_final_training:
        print(
            "Final full-cohort DL training uses fixed epochs without validation early stopping: "
            f"{final_epochs} epochs."
        )
        trainer = L.Trainer(
            accelerator=get_accelerator(),
            max_epochs=final_epochs,
            logger=logger,
            callbacks=[],
            gradient_clip_val=1.0,
            enable_checkpointing=False,
            limit_val_batches=0,
            num_sanity_val_steps=0,
        )
        trainer.fit(pipeline, dm)
        final_checkpoint_path = save_final_checkpoint(trainer, log_dir)
        return {
            "final_epochs": final_epochs,
            "final_epoch_source": config.get("final_epoch_source"),
            "final_epoch_cv_log_date": config.get("final_epoch_cv_log_date"),
            "final_checkpoint": str(final_checkpoint_path),
        }

    monitor, mode = get_monitor_metric(config)
    checkpoint_name = "best"
    early_stopping_callback = EarlyStopping(monitor=monitor, patience=config["patience"], mode=mode)
    checkpoint_callback = ModelCheckpoint(filename=checkpoint_name, monitor=monitor, mode=mode, save_top_k=1)
    trainer = L.Trainer(accelerator=get_accelerator(),max_epochs=config["epochs"], logger=logger, callbacks=[early_stopping_callback, checkpoint_callback],gradient_clip_val=1.0)
    trainer.fit(pipeline, dm)
    perf = pipeline.cur_best_performance
    return perf

def get_folds_for_training(config, data_view):
    if data_view == "final":
        return ["final"]
    return list(range(get_fold_count(config)))


def apply_final_epoch_args(config, args):
    if get_config_data_view(config) != "final" or is_ml_model(config):
        return
    config["final_epoch_summary"] = args.final_epoch_summary
    if args.final_epochs is not None:
        config["final_epochs"] = args.final_epochs
        config["final_epoch_source"] = "manual"


def run_training_suite(args):
    if args.final_epochs is not None and args.final_epochs < 1:
        raise ValueError("--final-epochs must be a positive integer.")

    data_view = args.data_view
    if args.config_set in FINAL_BASELINE_CONFIG_SETS and data_view != "final":
        data_view = "final"
        print("final_baselines uses the final full-cohort data view; overriding --data-view to final.")

    best_hparams = select_training_configs(args.config_set, args.thresholds, args.tasks, args.models)
    total_jobs = sum(len(get_folds_for_training(config, data_view)) * len(args.seeds) for config in best_hparams)
    job_index = 0

    for base_config in best_hparams:
        run_func = run_ml_experiment if is_ml_model(base_config) else run_dl_experiment
        for fold in get_folds_for_training(base_config, data_view):
            for seed in args.seeds:
                job_index += 1
                config = deepcopy(base_config)
                config["data_view"] = data_view
                config["fold"] = fold
                config["seed"] = seed
                apply_final_epoch_args(config, args)
                final_epoch_text = ""
                if data_view == "final" and not is_ml_model(config):
                    final_epochs = resolve_final_epochs(config)
                    final_epoch_text = (
                        f" final_epochs={final_epochs}"
                        f" final_epoch_source={config.get('final_epoch_source')}"
                        f" cv_log_date={config.get('final_epoch_cv_log_date')}"
                    )
                artifact_path = get_expected_artifact_path(config)
                print(
                    f"[{job_index}/{total_jobs}] "
                    f"{config['dataset']} {config['task']} {config['model']} "
                    f"view={data_view} fold={fold} seed={seed} "
                    f"dataset_date={get_config_dataset_date(config)} "
                    f"log_date={get_config_log_date(config)} "
                    f"artifact={artifact_path}"
                    f"{final_epoch_text}"
                )
                if args.dry_run:
                    continue
                perf = run_func(config)
                result_label = "Final Training Result" if data_view == "final" else "Val Performance"
                print(f"{config}, {result_label}: {perf}")


if __name__ == "__main__":
    run_training_suite(parse_args())
