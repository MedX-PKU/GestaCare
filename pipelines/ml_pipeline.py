import os
from pathlib import Path
import torch
import numpy as np
import pickle
import pandas as pd
import lightning as L
from models import XGBoost
from sklearn.linear_model import LogisticRegression, LinearRegression 
from datasets.loader.merge_dynamic_static import merge_dynamic_static
import models
from datasets.loader.unpad import unpad_batch
from metrics import check_metric_is_better, get_all_metrics
from datasets.loader.load_los_info import get_los_info 
from metrics import reverse_los

class MlPipeline(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.task = config["task"]

        # Load LOS info
        self.los_info = config["los_info"]
        if self.task == "los" and self.los_info is None: # Attempt to load LOS info if task is LOS
            try:
                # Assume los_info can be inferred from dataset path
                los_info_path = f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}'
                self.los_info = get_los_info(los_info_path)
                print(f"MlPipeline: LOS info loaded for task 'los'. Mean: {self.los_info['mean']:.2f}, Std: {self.los_info['std']:.2f}")
            except Exception as e:
                print(f"MlPipeline: Warning - Could not load los_info for task 'los'. Reverse LOS may not work. Error: {e}")

        self.model_name = config["model"]
        self.main_metric = config["main_metric"]
        self.cur_best_performance = {}
        self.optimal_decision_threshold = 0.5 # Default threshold
        model_class = getattr(models, self.model_name)
        self.model = model_class(**config)

        self.test_performance = {}
        self.test_outputs = {}

        self.classification_calibrator = None # For 'outcome' task, store LogisticRegression model
        self.classification_calibrated = False

        self.regression_cal_scale = 1.0 # For 'los' task
        self.regression_cal_bias = 0.0
        self.regression_calibrator = None # Linear regression model
        self.regression_calibrated = False
        
    def _extract_data_from_batch_for_ml(self, batch):
        """
        Extract and preprocess data from DataLoader batch for the ML model.
        Uses externally imported merge_dynamic_static and unpad_batch functions.
        """
        x_dyn_tensor, x_static_tensor, y_tensor, lens_tensor,_, original_nan_mask_tensor,_,_,_ = batch
        
        if x_dyn_tensor.size(0) == 0: # If batch is empty
            return None, None

        # 1. Merge dynamic and static features (tensor operations)
        merged_features_tensor = merge_dynamic_static(x_dyn_tensor, x_static_tensor)

        if lens_tensor.ndim > 1:
            lens_for_unpad = lens_tensor.squeeze() # If (B, 1), squeeze to (B,)
        else:
            lens_for_unpad = lens_tensor
        
        x_stacked_np, y_stacked_np, nan_mask_stacked_np = unpad_batch(
            merged_features_tensor, 
            y_tensor,               
            lens_for_unpad,         
            original_nan_mask_tensor 
        )
        if nan_mask_stacked_np.ndim != 1:
            print(f"Warning: nan_mask_stacked_np from unpad_batch has shape {nan_mask_stacked_np.shape}. Attempting to use its first column or treat as per-sample if 1D.")
            if nan_mask_stacked_np.shape[0] > 0 and nan_mask_stacked_np.ndim > 1 : # Ensure non-empty and multi-dim
                 valid_timepoints_mask = (nan_mask_stacked_np[:, 0] == 0) # Example: use first column
            elif nan_mask_stacked_np.shape[0] > 0 and nan_mask_stacked_np.ndim == 1:
                 valid_timepoints_mask = (nan_mask_stacked_np == 0)
            else: # Empty mask or unhandled shape
                 valid_timepoints_mask = np.array([], dtype=bool)
        else: # nan_mask_stacked_np is 1D
            valid_timepoints_mask = (nan_mask_stacked_np == 0)
        
        if x_stacked_np.shape[0] == 0 or not np.any(valid_timepoints_mask): 
             return None, None

        final_x_numpy = x_stacked_np[valid_timepoints_mask]
        final_y_numpy = y_stacked_np[valid_timepoints_mask] # y must be filtered with the same mask
        
        # Check if filtered dimensions match
        if final_x_numpy.shape[0] != final_y_numpy.shape[0]:
            print(f"CRITICAL WARNING: Mismatch in filtered samples after applying nan_mask. X_shape: {final_x_numpy.shape}, Y_shape: {final_y_numpy.shape}")
            return None, None 

        return final_x_numpy, final_y_numpy
    def forward(self, x):
        pass
    def training_step(self, batch, batch_idx):
        x_train_np, y_train_np_all_tasks = self._extract_data_from_batch_for_ml(batch)
        if x_train_np is None or x_train_np.shape[0] == 0 :
            return None 

        try:
            self.model.fit(x_train_np, y_train_np_all_tasks)
        except Exception as e:
            print(f"Error during model.fit in training_step: {e}")
            print(f"  x_train_np shape: {x_train_np.shape}, y_train_np_all_tasks shape: {y_train_np_all_tasks.shape}")
            if hasattr(self.model, 'task'): print(f"  Model wrapper's internal task: {self.model.task}")
            raise e

        self.log("train_samples", float(x_train_np.shape[0]), on_step=True, on_epoch=False, prog_bar=True, batch_size=x_train_np.shape[0] if x_train_np is not None else 1)
        return None
    def validation_step(self, batch, batch_idx):
        x_val_np, y_val_np_all_tasks = self._extract_data_from_batch_for_ml(batch)
        if x_val_np is None or x_val_np.shape[0] == 0: return None

        y_hat_raw = self.model.predict(x_val_np)
        metrics = get_all_metrics(y_hat_raw, y_val_np_all_tasks, self.task, self.los_info)
        
        batch_size_effective = x_val_np.shape[0]
        for k, v in metrics.items():
            self.log(f"val_{k}", v, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size_effective, sync_dist=True)

        main_score = metrics[self.main_metric]
        if check_metric_is_better(self.cur_best_performance, self.main_metric, main_score, self.task):
            self.cur_best_performance = metrics.copy()
            print(f"\nNew best ML model found at epoch {self.current_epoch if hasattr(self, 'current_epoch') else 'N/A'} with {self.main_metric}: {main_score:.4f}")
            for k_best, v_best in self.cur_best_performance.items(): 
                self.log("best_"+k_best, v_best, on_step=False, on_epoch=True, batch_size=batch_size_effective, sync_dist=True)
            try:
                # Dynamically get the correct log directory from trainer and logger
                if self.trainer and self.trainer.logger:
                    log_dir = self.trainer.logger.log_dir
                    # Build checkpoint_path for subsequent use (e.g., test_step)
                    self.checkpoint_path = os.path.join(log_dir, "checkpoints", "best.ckpt")

                    # Define directory for saving the model wrapper
                    model_wrapper_save_directory = os.path.join(log_dir, "checkpoints")
                    os.makedirs(model_wrapper_save_directory, exist_ok=True) # Ensure directory exists

                    # Save model
                    filename = "best.json" if self.model_name in ["XGBoost", "CatBoost"] else "best.pkl"
                    self.model.save_model_internal(model_wrapper_save_directory, filename=filename)
                    print(f"Best ML model saved in directory: {model_wrapper_save_directory}")
                else:
                    print("Warning: Cannot save ML model. self.trainer.logger is not available.")
            except Exception as e:
                print(f"Error manually saving ML model wrapper: {e}")
        return main_score
        
    def test_step(self, batch, batch_idx):
        if not (hasattr(self.model, 'model') and self.model.model is not None):
            raise RuntimeError(
                "The model wrapper or its internal model is not loaded. "
                "Please ensure the model is correctly loaded in your test script (e.g., test.py) "
                "before calling trainer.test()."
            )

        x_test_np, y_test_np_all_tasks = self._extract_data_from_batch_for_ml(batch)
        if x_test_np is None or x_test_np.shape[0] == 0: return None

        y_hat_calibrated = self.predict_calibrated(x_test_np) 
        
        y_true_for_metric = y_test_np_all_tasks 

        
        if y_hat_calibrated is None or y_true_for_metric is None or len(y_hat_calibrated) != len(y_true_for_metric):
            return None

        current_test_performance = get_all_metrics(y_hat_calibrated, y_true_for_metric, self.task, self.los_info)
        batch_size_effective = x_test_np.shape[0]
        for k, v in current_test_performance.items():
            self.log(f"test_{k}", v, on_step=False, on_epoch=True, batch_size=batch_size_effective, sync_dist=True)
        self.test_performance.update(current_test_performance) 
        return current_test_performance
    def configure_optimizers(self):
        pass

    def _get_raw_preds_and_true_labels(self, dataloader, target_label_column_idx):
        all_raw_model_preds, all_target_true_labels = [], []
        print(f"  MlPipeline: Collecting raw predictions and labels for calibration (true labels from y-column: {target_label_column_idx})...")
        for batch_idx, batch in enumerate(dataloader):
            x_np_flat, y_np_flat_all_tasks = self._extract_data_from_batch_for_ml(batch)
            if x_np_flat is None or x_np_flat.shape[0] == 0: continue
            raw_preds_batch = self.model.predict(x_np_flat)
            if raw_preds_batch is None: continue
            all_raw_model_preds.append(raw_preds_batch)
            current_y_true = None
            if y_np_flat_all_tasks.ndim > 1 and y_np_flat_all_tasks.shape[1] > target_label_column_idx: current_y_true = y_np_flat_all_tasks[:, target_label_column_idx]
            elif y_np_flat_all_tasks.ndim == 1 and target_label_column_idx == 0: current_y_true = y_np_flat_all_tasks
            else: continue
            all_target_true_labels.append(current_y_true)
        if not all_raw_model_preds: return np.array([]), np.array([])
        try:
            preds_concat, labels_concat = np.concatenate(all_raw_model_preds), np.concatenate(all_target_true_labels)
            if preds_concat.shape[0] != labels_concat.shape[0]:
                min_len = min(preds_concat.shape[0], labels_concat.shape[0]);
                if min_len == 0 : return np.array([]), np.array([])
                return preds_concat[:min_len], labels_concat[:min_len]
            return preds_concat, labels_concat
        except ValueError: return np.array([]), np.array([])

    def fit_classification_calibration(self, val_dataloader):
            if self.task != "outcome":
                print(f"MlPipeline DEBUG: Classification calibration not executed. Pipeline task is '{self.task}', but classification calibration applies only to 'outcome' tasks.")
                return 

            self.classification_calibrated = False
            self.classification_calibrator = None 
            print("MlPipeline: Starting attempt to fit classification calibrator (Platt Scaling for outcome task)...")


            if hasattr(self.model, 'model'): 
                actual_underlying_model = self.model.model
            else: 
                actual_underlying_model = self.model 

            if not hasattr(actual_underlying_model, 'predict_proba'):
                print(f"MlPipeline DEBUG: Cannot execute classification calibration. Wrapper '{type(self.model).__name__}' "
                    f"internal model '{type(actual_underlying_model).__name__}' "
                    f"lacks 'predict_proba' method, which is required for probability output.")
                self.classification_calibrated = False # Ensure flag is set
                return

            raw_probs, true_labels = self._get_raw_preds_and_true_labels(val_dataloader, target_label_column_idx=0)

            min_samples_needed = 10 # Define a clear minimum sample size threshold
            # Check if enough data for calibration
            if raw_probs.size < min_samples_needed or true_labels.size < min_samples_needed:
                print(f"MlPipeline DEBUG: Classification calibration skipped due to insufficient data.")
                print(f"  - Collected raw probs count: {raw_probs.size} (Required >= {min_samples_needed})")
                print(f"  - Collected true labels count: {true_labels.size} (Required >= {min_samples_needed})")
                return
            
            # Check if at least two unique classes exist in labels
            unique_labels = np.unique(true_labels)
            if len(unique_labels) < 2:
                print(f"MlPipeline DEBUG: Classification calibration skipped due to single class in true labels.")
                print(f"  - Unique labels found: {unique_labels} (Total {true_labels.size} label samples)")
                print(f"  - Calibration requires at least two distinct classes.")
                return

            # If all checks pass, proceed to fit calibrator
            print(f"  MlPipeline: Preparing to fit classification calibrator with {raw_probs.size} probs and {true_labels.size} labels.")
            
            class_weight_setting = None
            if true_labels.size > 0: # Avoid calculating mean on empty array
                mean_true_labels = np.mean(true_labels)
                if mean_true_labels < 0.1 or mean_true_labels > 0.9: 
                    class_weight_setting = 'balanced'
                    print(f"  MlPipeline: Class imbalance detected (Positive ratio: {mean_true_labels:.2f}), using class_weight='balanced' for calibrator.")
            
            current_calibrator = LogisticRegression(
                solver='liblinear', 
                class_weight=class_weight_setting
            )
            try:
                current_calibrator.fit(raw_probs.reshape(-1, 1), true_labels)
                self.classification_calibrator = current_calibrator 
                self.classification_calibrated = True               
                print(f"MlPipeline: Classification calibrator fitted successfully.")
                if hasattr(self.classification_calibrator, 'coef_') and hasattr(self.classification_calibrator, 'intercept_'):
                    print(f"  - Calibrator coef_: {self.classification_calibrator.coef_}, intercept_: {self.classification_calibrator.intercept_}")
            except Exception as e:
                print(f"MlPipeline: Error occurred while fitting classification calibrator: {e}")
                import traceback
                print("Detailed traceback:")
                traceback.print_exc()

    def fit_regression_calibration(self, val_dataloader):
        if self.task != "los": return
        print("MlPipeline: Fitting regression calibrator..."); raw_preds, true_labels = self._get_raw_preds_and_true_labels(val_dataloader, target_label_column_idx=1)
        if raw_preds.size < 10 or true_labels.size < 10: self.regression_calibrated = False; return
        current_reg_calibrator= LinearRegression()
        try:
            current_reg_calibrator.fit(raw_preds.reshape(-1, 1), true_labels.reshape(-1,1))
            self.regression_calibrator = current_reg_calibrator
            self.regression_calibrated = True
            self.regression_cal_scale, self.regression_cal_bias = self.regression_calibrator.coef_[0,0], self.regression_calibrator.intercept_[0]
            print(f"MlPipeline: Regression calibrator fitted. Scale: {self.regression_cal_scale:.4f}, Bias: {self.regression_cal_bias:.4f}")
        except Exception as e: print(f"MlPipeline: Error fitting regression calibrator: {e}"); self.regression_calibrated = False

    def predict_calibrated(self, x_numpy_flat):
        raw_model_output = self.model.predict(x_numpy_flat)

        if self.task == "outcome":
            if self.classification_calibrated and self.classification_calibrator:
                # raw_model_output should be raw probabilities from wrapper (N,)
                calibrated_probs = self.classification_calibrator.predict_proba(raw_model_output.reshape(-1, 1))[:, 1]
                return calibrated_probs
            return raw_model_output # Return raw probabilities
        elif self.task == "los":
            if self.regression_calibrated:
                calibrated_los = self.regression_cal_scale * raw_model_output + self.regression_cal_bias
                return calibrated_los
            return raw_model_output
        else: 
            print(f"Warning: Calibrated prediction for task '{self.task}' might return raw model output.")
            return raw_model_output 
    def _get_calibrated_preds_and_true_labels_for_outcome(self, dataloader):
        if not (self.task == "outcome" and self.classification_calibrated and self.classification_calibrator): return np.array([]), np.array([])
        all_calibrated_preds, all_true_labels = [], []
        print("  MlPipeline: Collecting CALIBRATED outcome predictions and labels...")
        for batch in dataloader:
            x_np, y_np_all = self._extract_data_from_batch_for_ml(batch)
            if x_np is None or x_np.shape[0] == 0: continue
            calibrated_preds_batch = self.predict_calibrated(x_np)
            all_calibrated_preds.append(calibrated_preds_batch)
            if y_np_all.ndim > 1: all_true_labels.append(y_np_all[:, 0])
            else: all_true_labels.append(y_np_all)
        if not all_calibrated_preds: return np.array([]), np.array([])
        return np.concatenate(all_calibrated_preds), np.concatenate(all_true_labels)