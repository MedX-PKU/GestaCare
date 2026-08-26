import os
import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import models
from datasets.loader.merge_dynamic_static import merge_dynamic_static
from datasets.loader.unpad import unpad_y
from losses import get_loss
from metrics import get_all_metrics, check_metric_is_better, SigmoidTemperatureScaling
from models.utils import generate_mask, get_last_visit
from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from torch.optim.lr_scheduler import CosineAnnealingLR
class LinearRegressionScaler(nn.Module):
    """
    Learns scaling and bias for regression calibration: y_calibrated = scale * y_raw + bias.
    """
    def __init__(self):
        super().__init__()
        # Initialize scale to 1, bias to 0 (identity transformation)
        # Set them as nn.Parameter but requires_grad=False because they are not learned by the main optimizer
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, raw_predictions):
        return self.scale * raw_predictions + self.bias

    @torch.no_grad()
    def fit(self, raw_predictions, true_targets):
        original_device = self.scale.device # Record original device
        cpu_device = torch.device('cpu')
        """
        Fit scale and bias using least squares.
        raw_predictions: 1D tensor, raw model outputs.
        true_targets: 1D tensor, corresponding true target values.
        """
        raw_predictions = raw_predictions.float().view(-1).to(cpu_device) # Ensure on same device
        true_targets = true_targets.float().to(cpu_device)

        if raw_predictions.numel() < 2 or true_targets.numel() < 2: 
            print("Warning (LinearRegressionScaler): Insufficient data points (<2) for fitting. Using default scale=1, bias=0.")
            self.scale.data.fill_(1.0)
            self.bias.data.fill_(0.0)
            return self

        # Add a column of ones for the bias term (construct X matrix)
        X = torch.stack([raw_predictions, torch.ones_like(raw_predictions)], dim=1)
        
        try:
            # Use torch.linalg.lstsq for robustness
            # params = [scale, bias]^T
            solution = torch.linalg.lstsq(X, true_targets).solution
            self.scale.data = solution[0].clone().detach().to(original_device) 
            self.bias.data = solution[1].clone().detach().to(original_device) 
        except Exception as e:
            print(f"Error during LinearRegressionScaler fitting: {e}. Using default scale=1, bias=0.")
            self.scale.data.fill_(1.0)
            self.bias.data.fill_(0.0)
            
        print(f"LinearRegressionScaler fitting complete. Learned scale: {self.scale.item():.4f}, bias: {self.bias.item():.4f}")
        return self

    def to(self, device):
        super().to(device)
        # Parameters are automatically moved by .to(device) if they are nn.Parameter
        return self


class DlPipeline(L.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.demo_dim = config["demo_dim"]
        self.lab_dim = config["lab_dim"]
        if config["model"] in ['GestaCare']:
            self.input_dim = self.lab_dim
        else:
            self.input_dim = self.demo_dim + self.lab_dim
        config["input_dim"] = self.input_dim
        self.largest_seq_len = config["largest_seq_len"]
        self.hidden_dim = config["hidden_dim"]
        self.output_dim = config["output_dim"]
        self.learning_rate = config["learning_rate"]
        self.task = config["task"]
        # Learnable parameters for multi-task learning, instantiated early to avoid re-instantiation issues
        self.alpha = nn.Parameter(torch.ones((2)))
        self.los_info = config["los_info"]
        self.model_name = config["model"]
        self.main_metric = config['main_metric']
        self.time_aware = config.get("time_aware", False)
        config['apply_mha_decov_loss'] = True
        self.cur_best_performance = {}
        self.embedding: torch.Tensor
        self.calibration_scaler = SigmoidTemperatureScaling()
        self.calibrated = False # Flag to indicate if classification is calibrated
        self.optimal_decision_threshold = 0.5 # Default threshold, will be calibrated during testing
        self.return_attention = config.get("return_attention", False) 
        self.return_sparse_output = config.get("return_sparse_output", False) 

        self.regression_calibrator = LinearRegressionScaler()
        self.regression_calibrated = False # Flag indicating if regression task is calibrated
        
        if self.model_name == "StageNet":
            config["chunk_size"] = self.hidden_dim

        model_class = getattr(models, self.model_name)  
        self.ehr_encoder = model_class(**config)

        if self.task == "outcome":
            self.head = nn.Sequential(nn.Linear(self.hidden_dim, self.output_dim), nn.Dropout(0.0), nn.Sigmoid())
        elif self.task == "los":
            self.head = nn.Sequential(nn.Linear(self.hidden_dim, self.output_dim), nn.Dropout(0.0))
        elif self.task == "multitask":
            self.head = models.heads.MultitaskHead(self.hidden_dim, self.output_dim, drop=0.0)

        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.test_performance = {}
        self.test_outputs = {}

    def forward(self, x, x_static, lens, time_interval=None, return_attention=False, return_sparse_output=False):
        if self.model_name == "ConCare":
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding, decov_loss, feature_weight = self.ehr_encoder(x_lab, x_demo, mask)
            embedding, decov_loss = embedding.to(x.device), decov_loss.to(x.device)
            self.feature_weight = feature_weight.detach().cpu()
            y_hat = self.head(embedding)
            return y_hat, embedding, decov_loss
        elif self.model_name == "GestaCare":
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            encoder_outputs = self.ehr_encoder(x_lab, x_demo, mask, time_interval, return_attention=return_attention)
            embedding = encoder_outputs[0]
            decov_loss = encoder_outputs[1] if len(encoder_outputs) > 1 and self.ehr_encoder.apply_mha_decov_loss else torch.tensor(0.0, device=x.device)
            attention_weights = encoder_outputs[-1].to(x.device) if return_attention else None
            embedding, decov_loss, attention_weights = embedding.to(x.device), decov_loss.to(x.device), attention_weights
            self.embedding = embedding
            y_hat = self.head(embedding)
            if return_attention:
                return y_hat, embedding, decov_loss, attention_weights
            else:
                return y_hat, embedding, decov_loss
        elif self.model_name in ["GRASP", "Agent"]:
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding = self.ehr_encoder(x_lab, x_demo, mask).to(x.device)
            self.embedding = embedding
            y_hat = self.head(embedding)
            return y_hat, embedding
        elif self.model_name in ["AdaCare", "RETAIN", "TCN", "Transformer", "StageNet"]:
            mask = generate_mask(lens)
            x = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x, mask).to(x.device)
            self.embedding = embedding
            y_hat = self.head(embedding)
            return y_hat, embedding
        elif self.model_name in ["GRU", "LSTM", "RNN", "MLP"]:
            # GRU script already includes FNN projection layer
            x = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x).to(x.device)
            y_hat = self.head(embedding)
            return y_hat, embedding
        elif self.model_name in ["MCGRU"]:
            x_demo, x_lab = x_static, x
            embedding = self.ehr_encoder(x_lab, x_demo).to(x.device)
            self.embedding = embedding
            y_hat = self.head(embedding)
            return y_hat, embedding

    def _get_loss(self, x, x_static, y, lens, mask_nan, missing_mask, time_interval=None):
        forward_outputs = self(x, x_static, lens, time_interval, self.return_attention, self.return_sparse_output)
        if self.model_name == "ConCare" or self.model_name == 'GestaCare':
            y_hat, embedding, decov_loss = forward_outputs[0], forward_outputs[1], forward_outputs[2]
            y_hat, y, mask_nan = unpad_y(y_hat, y, lens, mask_nan)
            is_valid_mask = (mask_nan == 0)
            y_hat = y_hat[is_valid_mask]
            y = y[is_valid_mask]
            loss = get_loss(y_hat, y, self.task, self.alpha, self.time_aware)
            loss += 10 * decov_loss
        else:
            y_hat, embedding = forward_outputs[0], forward_outputs[1]
            y_hat, y, mask_nan = unpad_y(y_hat, y, lens, mask_nan)
            is_valid_mask = (mask_nan == 0)
            y_hat = y_hat[is_valid_mask]
            y = y[is_valid_mask]
            loss = get_loss(y_hat, y, self.task, self.alpha, self.time_aware)
        return loss, y, y_hat, embedding

    def training_step(self, batch, batch_idx):
        x, x_static, y, lens, pid, nan_mask, time_interval, missing_mask = batch
        loss, y, y_hat, _ = self._get_loss(x, x_static, y, lens, nan_mask, missing_mask, time_interval)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, x_static, y, lens, pid, nan_mask, time_interval, missing_mask = batch
        loss, y, y_hat, _ = self._get_loss(x, x_static, y, lens, nan_mask, missing_mask, time_interval)
        self.log("val_loss", loss)
        outs = {'y_pred': y_hat, 'y_true': y, 'val_loss': loss}
        self.validation_step_outputs.append(outs)
        return loss

    def on_validation_epoch_end(self):
        y_pred = torch.cat([x['y_pred'] for x in self.validation_step_outputs]).detach().cpu()
        y_true = torch.cat([x['y_true'] for x in self.validation_step_outputs]).detach().cpu()
        loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean().detach().cpu()
        self.log("val_loss_epoch", loss)
        metrics = get_all_metrics(y_pred, y_true, self.task, self.los_info)
        for k, v in metrics.items(): self.log(k, v)
        main_score = metrics[self.main_metric]
        if check_metric_is_better(self.cur_best_performance, self.main_metric, main_score, self.task):
            self.cur_best_performance = metrics
            for k, v in metrics.items(): self.log("best_" + k, v)
        self.validation_step_outputs.clear()
        return main_score

    def test_step(self, batch, batch_idx):
        x, x_static, y_padded, lens_original, pid, mask_nan_padded, time_interval, missing_mask = batch
        loss, y, y_hat, embedding = self._get_loss(x, x_static, y_padded, lens_original, mask_nan_padded, missing_mask, time_interval)

        # Apply calibration
        raw_logits_padded = None
        raw_reg_output_padded = None
        current_device = x.device 

        # Move input data to model device
        x_dynamic_pad = x.to(current_device)
        x_static = x_static.to(current_device)
        y_padded = y_padded.to(current_device)
        lens_original_device = lens_original.to(current_device)
        mask_nan_padded = mask_nan_padded.to(current_device)
        time_interval_padded = time_interval.to(current_device)
        missing_mask = missing_mask.to(current_device)

        num_patients_in_batch = lens_original_device.shape[0]
        valid_steps_per_patient_list = []
        for i in range(num_patients_in_batch):
            # Extract mask part within actual length for current patient
            # mask_nan_padded[i, :lens_original_device[i], 0] shape is (lens_original_device[i],)
            num_valid = (mask_nan_padded[i, :lens_original_device[i], 0] == 0).sum().item()
            valid_steps_per_patient_list.append(num_valid)
        valid_lens_batch = torch.tensor(valid_steps_per_patient_list, dtype=torch.long, device=current_device)

        # 1. Get raw model output (for calibration) and embedding
        raw_logits_padded = None # For outcome, shape (B,S,1)
        raw_reg_output_padded = None # For LOS, shape (B,S,1)
        embedding = None 

        # Get embedding (available for all models)
        if self.model_name == "ConCare" or self.model_name in ["GestaCare"]:
            _, embedding, _ = self(x_dynamic_pad, x_static, lens_original_device, time_interval_padded)
        else:
            _, embedding = self(x_dynamic_pad, x_static, lens_original_device)

        if self.task == "outcome" or self.task == "multitask":
            raw_logits_padded = self._get_logits_for_calibration(x_dynamic_pad, x_static, lens_original_device, time_interval_padded)
        if self.task == "los" or self.task == "multitask":
            raw_reg_output_padded = self._get_raw_regression_output_for_calibration(x_dynamic_pad, x_static, lens_original_device, time_interval_padded)

        dummy_pred_for_true_unpad = torch.zeros_like(y_padded, device=current_device)

        _, y_true_unpadded, mask_nan_unpadded = unpad_y(
            dummy_pred_for_true_unpad, # Ignored
            y_padded,                  # (B,S,2) -> y_true_unpadded (TotalSteps, 2)
            lens_original_device,
            mask_nan_padded            # (B,S,1) -> mask_nan_unpadded (TotalSteps,)
        )
        valid_indices = (mask_nan_unpadded == 0)
        y_true_filtered = y_true_unpadded[valid_indices] # Shape (N_valid, 2)
        
        # 5. Unpad, filter, calibrate, and prepare predictions
        final_y_pred_filtered = None

        if self.task == "outcome":
            # Unpad raw_logits_padded (B,S,1) -> unpadded_logits (TotalSteps,)
            dummy_true_for_logits = torch.zeros_like(raw_logits_padded, device=current_device)
            dummy_mask_for_logits = torch.ones_like(raw_logits_padded, device=current_device) # Dummy mask
            unpadded_logits, _, _ = unpad_y(raw_logits_padded, dummy_true_for_logits, lens_original_device, dummy_mask_for_logits)
            
            unpadded_logits_filtered = unpadded_logits[valid_indices] # (N_valid,)

            scaled_logits = unpadded_logits_filtered
            if self.calibrated:
                self.calibration_scaler = self.calibration_scaler.to(unpadded_logits_filtered.device) # Ensure calibration is on correct device
                scaled_logits = self.calibration_scaler(unpadded_logits_filtered)
            probs_outcome_filtered = torch.sigmoid(scaled_logits) # (N_valid,)
            final_y_pred_filtered = probs_outcome_filtered.unsqueeze(-1) # (N_valid, 1)

        elif self.task == "los":
            dummy_true_for_los = torch.zeros_like(raw_reg_output_padded, device=current_device)
            dummy_mask_for_los = torch.ones_like(raw_reg_output_padded, device=current_device)
            unpadded_raw_reg, _, _ = unpad_y(raw_reg_output_padded, dummy_true_for_los, lens_original_device, dummy_mask_for_los) # (TotalSteps,)
            
            unpadded_raw_reg_filtered = unpadded_raw_reg[valid_indices] # (N_valid,)

            calibrated_los = unpadded_raw_reg_filtered
            if self.regression_calibrated:
                self.regression_calibrator = self.regression_calibrator.to(unpadded_raw_reg_filtered.device)
                calibrated_los = self.regression_calibrator(unpadded_raw_reg_filtered)
            final_y_pred_filtered = calibrated_los.unsqueeze(-1) # (N_valid, 1)

        elif self.task == "multitask":
            # Outcome part
            dummy_true_for_outcome = torch.zeros_like(raw_logits_padded, device=current_device)
            dummy_mask_for_outcome = torch.ones_like(raw_logits_padded, device=current_device)
            unpadded_logits_outcome, _, _ = unpad_y(raw_logits_padded, dummy_true_for_outcome, lens_original_device, dummy_mask_for_outcome) # (TotalSteps,)
            unpadded_logits_outcome_filtered = unpadded_logits_outcome[valid_indices] # (N_valid,)

            scaled_logits_outcome = unpadded_logits_outcome_filtered
            if self.calibrated:
                self.calibration_scaler = self.calibration_scaler.to(unpadded_logits_outcome_filtered.device)
                scaled_logits_outcome = self.calibration_scaler(unpadded_logits_outcome_filtered)
            probs_outcome_filtered = torch.sigmoid(scaled_logits_outcome).unsqueeze(-1) # (N_valid,1)

            # LOS part
            dummy_true_for_los_raw = torch.zeros_like(raw_reg_output_padded, device=current_device)
            dummy_mask_for_los_raw = torch.ones_like(raw_reg_output_padded, device=current_device)
            unpadded_raw_los, _, _ = unpad_y(raw_reg_output_padded, dummy_true_for_los_raw, lens_original_device, dummy_mask_for_los_raw) # (TotalSteps,)
            unpadded_raw_los_filtered = unpadded_raw_los[valid_indices] # (N_valid,)

            calibrated_los_filtered = unpadded_raw_los_filtered
            if self.regression_calibrated:
                self.regression_calibrator = self.regression_calibrator.to(unpadded_raw_los_filtered.device)
                calibrated_los_filtered = self.regression_calibrator(unpadded_raw_los_filtered)
            calibrated_los_filtered = calibrated_los_filtered.unsqueeze(-1) # (N_valid,1)
            
            final_y_pred_filtered = torch.cat((probs_outcome_filtered, calibrated_los_filtered), dim=-1) # (N_valid,2)

        # loss is not required for testing flow, set to 0
        loss = torch.tensor(0.0, device=current_device) 

        outs = {
            'y_pred_filtered': final_y_pred_filtered.cpu(), # Filtered predictions (N_valid, F_pred)
            'y_true_filtered': y_true_filtered.cpu(),     # Filtered true labels (N_valid, 2)
            'original_lens_batch': lens_original_device.cpu(),                     # Original batch lengths (per-patient)
            'valid_lens_batch': valid_lens_batch.cpu(), # Valid batch lengths (per-patient)
            'pids_batch': pid.cpu(),                      # Batch PIDs (per-patient)
            'embeddings_batch': embedding.cpu() if embedding is not None else torch.empty(0) # Batch embeddings
        }
        self.test_step_outputs.append(outs)
        return loss
    
    def on_test_epoch_end(self):

        preds_for_metrics = torch.cat([x['y_pred_filtered'] for x in self.test_step_outputs], dim=0)
        labels_for_metrics = torch.cat([x['y_true_filtered'] for x in self.test_step_outputs], dim=0)

        if preds_for_metrics.numel() == 0 or labels_for_metrics.numel() == 0:
            print("Warning: After filtering with mask_nan across all batches, no valid data remains for metric calculation.")
            metrics_keys = ['accuracy', 'auroc', 'auprc', 'es', 'mae', 'mse', 'rmse', 'r2', 'osmae']
            self.test_performance = {
                key: ([]) if key.endswith('_list') else (None if key == 'es' else 0.0) 
                for key in metrics_keys
            }
            self.test_outputs = {'preds': torch.empty(0), 'labels': torch.empty(0)}
            self.test_step_outputs.clear()
            return self.test_performance

        # `preds_for_metrics` and `labels_for_metrics` shapes conform to expectations of get_all_metrics
        #   - preds_for_metrics: (N_total_valid, 1) for single tasks, (N_total_valid, 2) for multitask
        #   - labels_for_metrics: (N_total_valid, 2) for all tasks involving outcome/LOS

        metrics_kwargs = {}
        if self.task == "outcome" or self.task == "multitask":
            metrics_kwargs['optimal_decision_threshold'] = getattr(self, 'optimal_decision_threshold', 0.5)

        self.test_performance = get_all_metrics(
            preds_for_metrics.squeeze(-1),  # Ensure prediction is (N_total_valid,) or (N_total_valid, 2)
            labels_for_metrics,
            self.task,
            self.los_info,
            **metrics_kwargs
        )

        pids_collated = []
        for x in self.test_step_outputs:
            p_batch = x['pids_batch']
            if isinstance(p_batch, torch.Tensor):
                pids_collated.extend(p_batch.tolist())
            elif isinstance(p_batch, (list, tuple)): # If pids_batch is already a list
                pids_collated.extend(p_batch)
            else: # Single pid case (if batch_size=1 and dataloader doesn't wrap)
                pids_collated.append(p_batch)

        embeddings_collated = torch.empty(0)
        valid_embeddings_batches = [x['embeddings_batch'] for x in self.test_step_outputs if x['embeddings_batch'].numel() > 0]
        if valid_embeddings_batches:
            max_s_emb = 0
            for emb_b in valid_embeddings_batches:
                if emb_b.ndim >= 2 and emb_b.shape[1] > max_s_emb:
                        max_s_emb = emb_b.shape[1]
            
            if max_s_emb > 0 : 
                padded_embs_list = []
                for emb_b in valid_embeddings_batches:
                    if emb_b.ndim >= 2: 
                        pad_len = max_s_emb - emb_b.shape[1]
                        if pad_len > 0:
                            padded_embs_list.append(torch.nn.functional.pad(emb_b, (0,0,0,pad_len)))
                        elif pad_len == 0: 
                                padded_embs_list.append(emb_b)
                if padded_embs_list:
                        embeddings_collated = torch.cat(padded_embs_list, dim=0)
        
        # Collect original lengths and valid label lengths
        original_lens_collated = torch.cat([x['original_lens_batch'] for x in self.test_step_outputs])
        valid_lens_collated = torch.cat([x['valid_lens_batch'] for x in self.test_step_outputs]) 

        self.test_outputs = {
            'preds': preds_for_metrics.cpu(),      # Predictions after filtering and task adaptation
            'labels': labels_for_metrics.cpu(),    # Labels after filtering and task adaptation
            'original_lens_patient': original_lens_collated.cpu(),
            'valid_lens_patient': valid_lens_collated.cpu(),
            'pids_unfiltered_patient': pids_collated,
            'embeddings_unfiltered_batch': embeddings_collated.cpu()
        }
        self.test_step_outputs.clear()
        return self.test_performance
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    @torch.no_grad()
    def fit_calibration_temperature(self, calibration_dataloader: DataLoader):
        """
        Learn temperature scaling parameters using the calibration dataloader.
        """
        print("Fitting calibration temperature...")
        self.ehr_encoder.eval() 
        if hasattr(self, 'head'):
            self.head.eval()

        all_unpadded_logits_list = [] 
        all_unpadded_labels_list = [] 
        
        device = self.device 

        for batch_idx, batch in enumerate(calibration_dataloader):
            x, x_static, y_padded, lens_batch, _, mask_nan, time_interval, missing_mask = batch
            x, x_static, y_padded, lens_batch, mask_nan = x.to(device), x_static.to(device), y_padded.to(device), lens_batch.to(device), mask_nan.to(device)
            time_interval = time_interval.to(device)
            missing_mask = missing_mask.to(device)

            # 1. Get padded logits for current batch
            # logits_padded_batch shape: (current_batch_size, max_seq_len_in_this_batch, num_logit_features)
            logits_padded_batch = self._get_logits_for_calibration(x, x_static, lens_batch, time_interval)
            y_padded_classification = y_padded[..., 0].unsqueeze(-1) # Shape (batch, seq, 1)

            # 2. Unpad logits and labels for current batch
            current_unpadded_logits, current_unpadded_labels, mask_nan_unpadded = unpad_y(
                logits_padded_batch, 
                y_padded_classification, # Use padded labels from dataloader corresponding to logits_padded_batch
                lens_batch, # Use actual length info for current batch
                mask_nan # Use nan mask info for current batch
            )
            
            is_valid_mask = (mask_nan_unpadded == 0) # mask_nan is boolean tensor indicating valid positions
            current_unpadded_logits = current_unpadded_logits[is_valid_mask]
            current_unpadded_labels = current_unpadded_labels[is_valid_mask]
            all_unpadded_logits_list.append(current_unpadded_logits)
            all_unpadded_labels_list.append(current_unpadded_labels)

        # 3. Concatenate all collected unpadded logits and labels
        if not all_unpadded_logits_list:
            print("Warning: No valid logits data found in calibration dataset. Calibration cannot be performed.")
            self.calibrated = False 
            return self

        final_unpadded_logits = torch.cat(all_unpadded_logits_list, dim=0)
        final_unpadded_labels = torch.cat(all_unpadded_labels_list, dim=0)

        # 4. Learn calibration parameters
        self.calibration_scaler = self.calibration_scaler.to(device) 
        self.calibration_scaler.fit(final_unpadded_logits, final_unpadded_labels.float()) # Ensure labels are float

        self.calibrated = True 
        print(f"Calibration complete. Learned temperature: {self.calibration_scaler.temperature.item():.4f}")
        return self 

    def _get_logits_for_calibration(self, x, x_static, lens, time_interval):
        """
        Helper function to get logits before the final Sigmoid.
        """
        if self.model_name == "ConCare":
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding, _, _ = self.ehr_encoder(x_lab, x_demo, mask)
        elif self.model_name in ['GestaCare']: 
            x_demo, x_lab, mask, time_interval = x_static, x, generate_mask(lens), time_interval
            encoder_outputs = self.ehr_encoder(x_lab, x_demo, mask, time_interval)
            embedding = encoder_outputs[0]
        elif self.model_name in ["GRASP", "Agent"]:
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding = self.ehr_encoder(x_lab, x_demo, mask)
        elif self.model_name in ["AdaCare", "RETAIN", "TCN", "Transformer", "StageNet"]:
            mask = generate_mask(lens)
            x_merged = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x_merged, mask)
        elif self.model_name in ["GRU", "LSTM", "RNN", "MLP"]:
            x_merged = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x_merged)
        elif self.model_name in ["MCGRU"]:
            x_demo, x_lab = x_static, x
            embedding = self.ehr_encoder(x_lab, x_demo)
        else:
            raise ValueError(f"Model {self.model_name} not supported for direct logit extraction here.")

        embedding = embedding.to(self.device)

        # Get output before Sigmoid in head
        if self.task == "outcome":
            # self.head = nn.Sequential(nn.Linear(self.hidden_dim, self.output_dim), nn.Dropout(0.0), nn.Sigmoid())
            if isinstance(self.head, nn.Sequential) and isinstance(self.head[-1], nn.Sigmoid):
                # Iterate through Sequential until the part before Sigmoid
                logits = embedding
                for layer_idx in range(len(self.head) - 1): # -1 to exclude final Sigmoid
                    logits = self.head[layer_idx](logits)
                return logits
            else: 
                raise NotImplementedError("Logit extraction for this 'outcome' head structure needs specific handling.")
        elif self.task == "los":
            # This itself is logits (as no Sigmoid/Softmax)
            return self.head(embedding)
        elif self.task == "multitask":
            # Ensure self.head is an instance of MultitaskHead
            if not isinstance(self.head, models.heads.MultitaskHead):
                raise TypeError(f"Expected self.head to be an instance of MultitaskHead for multitask, but got {type(self.head)}")

            # 1. Apply shared activation layer (self.act) of MultitaskHead
            x_activated = self.head.act(embedding)

            # 2. Get output before Sigmoid in outcome_task_head
            # outcome_task_head is nn.Sequential: (Linear, Dropout, Sigmoid)
            outcome_logits = x_activated
            for layer_idx in range(len(self.head.outcome_task_head) - 1): # -1 to exclude final Sigmoid
                outcome_logits = self.head.outcome_task_head[layer_idx](outcome_logits)
            return outcome_logits
        
        raise NotImplementedError(f"Please implement _get_logits_for_calibration for task: {self.task} and head type: {type(self.head)}")

    @torch.no_grad()
    def _get_raw_regression_output_for_calibration(self, x, x_static, lens, time_interval):
        """
        Helper function to get raw output values for regression tasks (e.g., value after self.head for LOS task).
        """
        # Get embedding (similar to _get_logits_for_calibration)
        if self.model_name == "ConCare":
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding, _, _ = self.ehr_encoder(x_lab, x_demo, mask) 
        elif self.model_name in ["GestaCare"]: 
            x_demo, x_lab, mask, time_interval = x_static, x, generate_mask(lens), time_interval
            encoder_outputs = self.ehr_encoder(x_lab, x_demo, mask, time_interval)
            embedding = encoder_outputs[0]
        elif self.model_name in ["GRASP", "Agent"]:
            x_demo, x_lab, mask = x_static, x, generate_mask(lens)
            embedding = self.ehr_encoder(x_lab, x_demo, mask)
        elif self.model_name in ["AdaCare", "RETAIN", "TCN", "Transformer", "StageNet"]:
            mask = generate_mask(lens)
            x_merged = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x_merged, mask)
        elif self.model_name in ["GRU", "LSTM", "RNN", "MLP"]:
            x_merged = merge_dynamic_static(x, x_static)
            embedding = self.ehr_encoder(x_merged)
        elif self.model_name in ["MCGRU"]:
            x_demo, x_lab = x_static, x
            embedding = self.ehr_encoder(x_lab, x_demo)
        else:
            raise ValueError(f"Model {self.model_name} not supported for direct raw regression output extraction.")

        embedding = embedding.to(self.device)

        # Get raw output of regression head
        if self.task == "los":
            return self.head(embedding)
        elif self.task == "multitask":
            if not isinstance(self.head, models.heads.MultitaskHead):
                raise TypeError(f"Expected self.head to be an instance of MultitaskHead for multitask regression, but got {type(self.head)}")
            
            x_activated = self.head.act(embedding)
            # los_task_head is usually nn.Sequential(nn.Linear(hidden_dim, output_dim_los), ...)
            raw_los_output = self.head.los_task_head(x_activated)
            return raw_los_output
        else:
            raise NotImplementedError(f"Raw regression output extraction not defined for task: {self.task}")

    @torch.no_grad()
    def fit_regression_calibration(self, calibration_dataloader: DataLoader):
        """
        Learn regression calibration parameters (scale and bias) using the calibration dataloader.
        """
        if self.task not in ["los", "multitask"]:
            print(f"Task type {self.task} does not require regression calibration. Skipping.")
            return self

        print("Fitting regression calibration (scale and bias)...")
        self.ehr_encoder.eval()
        if hasattr(self, 'head'):
            self.head.eval()

        all_unpadded_raw_preds_list = []
        all_unpadded_true_targets_list = []
        device = self.device
        self.regression_calibrator.to(device)

        for batch_idx, batch in enumerate(calibration_dataloader):
            x, x_static, y_padded, lens_batch, _, mask_nan, time_interval, missing_mask = batch
            x, x_static, y_padded, lens_batch, mask_nan = \
                x.to(device), x_static.to(device), y_padded.to(device), lens_batch.to(device), mask_nan.to(device)
            time_interval = time_interval.to(device)
            missing_mask = missing_mask.to(device)

            # 1. Get raw regression output for current batch (PADDED)
            raw_regression_preds_padded = self._get_raw_regression_output_for_calibration(x, x_static, lens_batch, time_interval)

            # 2. Prepare true regression targets
            # For "los" task, y_padded is usually (batch, seq, 1)
            # For "multitask", assuming LOS target is at index 1 of y_padded
            if self.task == "los":
                y_padded_regression_target = y_padded[..., 1].unsqueeze(-1)
            elif self.task == "multitask":
                # Assuming outcome is index 0, LOS is index 1
                if y_padded.shape[-1] < 2:
                    print("Warning: Multitask y_padded dimensions insufficient to extract regression target. Skipping batch.")
                    continue
                y_padded_regression_target = y_padded[..., 1].unsqueeze(-1) # Shape (batch, seq, 1)
            else:
                continue 

            # 3. Unpad
            current_unpadded_raw_preds, current_unpadded_true_targets, mask_nan_unpadded = unpad_y(
                raw_regression_preds_padded,
                y_padded_regression_target,
                lens_batch,
                mask_nan
            )
            
            is_valid_mask = (mask_nan_unpadded == 0)
            current_unpadded_raw_preds = current_unpadded_raw_preds[is_valid_mask]
            current_unpadded_true_targets = current_unpadded_true_targets[is_valid_mask]
            
            all_unpadded_raw_preds_list.append(current_unpadded_raw_preds)
            all_unpadded_true_targets_list.append(current_unpadded_true_targets)

        if not all_unpadded_raw_preds_list:
            print("Warning: No valid raw prediction data in regression calibration dataset. Cannot perform regression calibration.")
            self.regression_calibrated = False
            return self

        final_unpadded_raw_preds = torch.cat(all_unpadded_raw_preds_list, dim=0)
        final_unpadded_true_targets = torch.cat(all_unpadded_true_targets_list, dim=0)

        # 4. Learn calibration parameters
        self.regression_calibrator.fit(final_unpadded_raw_preds, final_unpadded_true_targets)
        self.regression_calibrated = True
        print(f"Regression calibration complete. Learned scale: {self.regression_calibrator.scale.item():.4f}, bias: {self.regression_calibrator.bias.item():.4f}")
        return self

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        super().on_save_checkpoint(checkpoint)
        # Save classification calibration state and decision threshold
        checkpoint['model_calibrated_flag'] = self.calibrated
        checkpoint['optimal_decision_threshold'] = self.optimal_decision_threshold
        # Save regression calibration state
        checkpoint['model_regression_calibrated_flag'] = self.regression_calibrated
        if self.regression_calibrated and hasattr(self, 'regression_calibrator'):
            checkpoint['regression_calibrator_scale'] = self.regression_calibrator.scale.data
            checkpoint['regression_calibrator_bias'] = self.regression_calibrator.bias.data

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        super().on_load_checkpoint(checkpoint) 
        
        # Restore calibration state
        loaded_calibrated_flag = checkpoint.get('model_calibrated_flag', False)
        if hasattr(self, 'calibration_scaler'):
            self.calibrated = loaded_calibrated_flag
            if self.calibrated:
                # Read temperature value directly from checkpoint state_dict for display
                state_dict = checkpoint.get('state_dict', {})
                temp_key = 'calibration_scaler.temperature'
                if temp_key in state_dict:
                    loaded_temp = state_dict[temp_key]
                    if hasattr(loaded_temp, 'item'):
                        temp_value = loaded_temp.item()
                    else:
                        temp_value = float(loaded_temp)
                    print(f"on_load_checkpoint: Classification model restored as CALIBRATED. Temperature: {temp_value:.4f}")
                else:
                    print(f"on_load_checkpoint: Classification model restored as CALIBRATED. Temperature key not found in state_dict.")
            else:
                print(f"on_load_checkpoint: Classification model restored as UNCALIBRATED. Current temperature: {self.calibration_scaler.temperature.item():.4f}")
        else:
            self.calibrated = False
            print("on_load_checkpoint: calibration_scaler not found. Classification calibration state not restored.")

        # Restore optimal decision threshold
        self.optimal_decision_threshold = checkpoint.get('optimal_decision_threshold', 0.5) 
        print(f"on_load_checkpoint: Loaded optimal decision threshold: {self.optimal_decision_threshold:.4f}")

        loaded_regression_calibrated_flag = checkpoint.get('model_regression_calibrated_flag', False)
        if hasattr(self, 'regression_calibrator'): # Ensure regression_calibrator is initialized
            self.regression_calibrated = loaded_regression_calibrated_flag
            if self.regression_calibrated:
                print(f"on_load_checkpoint: Regression model restored as CALIBRATED (flag is True). "
                      f"Scale from state_dict: {self.regression_calibrator.scale.item():.4f}, "
                      f"Bias from state_dict: {self.regression_calibrator.bias.item():.4f}")
                
                if torch.isclose(self.regression_calibrator.scale, torch.tensor(1.0)) and \
                   torch.isclose(self.regression_calibrator.bias, torch.tensor(0.0)) and \
                   (not (checkpoint.get('regression_calibrator_scale', 1.0) == 1.0 and checkpoint.get('regression_calibrator_bias', 0.0) == 0.0)): 
                    print("Warning: Regression calibration flag is True, but parameters in state_dict seem to be default (1.0, 0.0). "
                          "This might indicate an issue with how the checkpoint was saved.")
            else:
                print(f"on_load_checkpoint: Regression model restored as UNCALIBRATED (flag is False). "
                      f"Current scale: {self.regression_calibrator.scale.item():.4f}, "
                      f"bias: {self.regression_calibrator.bias.item():.4f}")
        else:
            self.regression_calibrated = False
            print("on_load_checkpoint: regression_calibrator not found. Regression calibration state not restored.")
        
    @torch.no_grad()
    def get_calibrated_probs_and_labels_for_threshold_tuning(self, dataloader: DataLoader):
        """
        Get calibrated probabilities (for classification) and true labels on the given dataloader.
        Ensures model is temperature calibrated (self.calibrated = True).
        """
        if not self.calibrated:
            print("Warning: Model not calibrated. Probabilities will be based on raw logits.")

        self.ehr_encoder.eval()
        if hasattr(self, 'head'):
            self.head.eval()

        all_unpadded_probs_list = []
        all_unpadded_labels_list = []
        device = self.device

        for batch_idx, batch in enumerate(dataloader):
            x, x_static, y_padded, lens_batch, _, mask_nan_unpadded, time_interval, missing_mask = batch
            x, x_static, y_padded, lens_batch, mask_nan = \
                x.to(device), x_static.to(device), y_padded.to(device), lens_batch.to(device), mask_nan_unpadded.to(device)
            time_interval = time_interval.to(device)
            missing_mask = missing_mask.to(device)

            # 1. Get raw logits (padded)
            logits_padded_batch = self._get_logits_for_calibration(x, x_static, lens_batch, time_interval)

            # 2. Apply temperature scaling (if calibrated)
            if self.calibrated:
                scaled_logits_padded_batch = self.calibration_scaler.to(logits_padded_batch.device)(logits_padded_batch)
            else:
                scaled_logits_padded_batch = logits_padded_batch

            # 3. Calculate probabilities (Sigmoid)
            probs_padded_batch = torch.sigmoid(scaled_logits_padded_batch)

            y_padded_classification_labels = y_padded[..., 0].unsqueeze(-1) # (B,S,1)

            # 5. Unpad probabilities and labels
            current_unpadded_probs, current_unpadded_labels, mask_nan_unpadded = unpad_y(
                probs_padded_batch,
                y_padded_classification_labels,
                lens_batch,
                mask_nan 
            )
            
            # 6. Apply NaN mask
            is_valid_mask = (mask_nan_unpadded == 0)
            current_unpadded_probs = current_unpadded_probs[is_valid_mask]
            current_unpadded_labels = current_unpadded_labels[is_valid_mask]

            all_unpadded_probs_list.append(current_unpadded_probs)
            all_unpadded_labels_list.append(current_unpadded_labels)

        if not all_unpadded_probs_list:
            print("Warning: Failed to extract any valid probabilities or labels from dataloader for threshold tuning.")
            return torch.empty(0), torch.empty(0)

        final_unpadded_probs = torch.cat(all_unpadded_probs_list, dim=0)
        final_unpadded_labels = torch.cat(all_unpadded_labels_list, dim=0)

        return final_unpadded_probs.squeeze(), final_unpadded_labels.squeeze().long()

    # Draw Global Feature Importance Heatmap
    @torch.no_grad()
    def generate_global_feature_importance_heatmap(
            self,
            dataloader: DataLoader,          # Dataloader for calculation (usually val_loader or test_loader)
            feature_names: list,             # List of feature names
            outcome_labels: list,            # Outcome labels, e.g., ['TB', 'PTB']
            dataset_date,
            save_dir: str = './plots'        # Directory to save plots
        ):
            print("\n--- Starting generation of global feature importance heatmap ---")

            # 1. Check if model supports feature attention
            if self.model_name != "GestaCare":
                print(f"Error: Model '{self.model_name}' does not support feature attention analysis. Skipping.")
                return

            # 2. Ensure model is in eval mode and on correct device
            self.eval()
            device = self.device

            # 3. Initialize data collector
            attentions_by_outcome = {label: [] for label in outcome_labels}

            # 4. Iterate dataloader to collect attention weights
            for batch in dataloader:
                x_dl, x_static_dl, y_dl, lens_dl, _, mask_nan_dl, time_interval_dl, _ = batch

                x_dl, x_static_dl, y_dl, lens_dl, mask_nan_dl, time_interval_dl = \
                    x_dl.to(device), x_static_dl.to(device), y_dl.to(device), \
                    lens_dl.to(device), mask_nan_dl.to(device), time_interval_dl.to(device)

                # --- Core: Get feature attention weights ---
                outputs = self(
                    x_dl,
                    x_static_dl,
                    lens_dl,
                    time_interval_dl,
                    return_attention=True
                )

                if len(outputs) < 4 or outputs[3] is None:
                    print("Warning: Model forward did not return expected attention_weights. Check model implementation.")
                    continue

                if self.config['model'] == 'GestaCare':
                    encoder_outputs = self.ehr_encoder(
                        x_dl, x_static_dl, generate_mask(lens_dl), time_interval_dl, return_attention=True
                    )

                if isinstance(encoder_outputs, tuple) and len(encoder_outputs) == 4:
                    # feature_attention_weights is the last element
                    feature_attention_weights = encoder_outputs[3]
                else:
                    print(f"Warning: Unexpected tuple structure from ehr_encoder. Expected length 4, got {type(encoder_outputs)} length {len(encoder_outputs) if isinstance(encoder_outputs, tuple) else 'N/A'}")
                    continue

                for i in range(x_dl.size(0)):
                    seq_len = lens_dl[i].item()
                    if seq_len == 0: continue

                    true_label_idx = 1 if torch.any(y_dl[i, :seq_len, 0] == 1) else 0

                    if true_label_idx < len(outcome_labels):
                        outcome_name = outcome_labels[true_label_idx]
                        last_step_attention = feature_attention_weights[i, seq_len - 1, :]
                        attentions_by_outcome[outcome_name].append(last_step_attention.cpu())

            # 5. Calculate average importance and construct matrix
            importance_matrix = []
            valid_outcome_labels = []

            for label in outcome_labels:
                attention_list = attentions_by_outcome[label]
                if not attention_list:
                    print(f"Warning: No attention data collected for outcome '{label}', skipping in plot.")
                    continue

                avg_attention_vector = torch.stack(attention_list).mean(dim=0)
                importance_matrix.append(avg_attention_vector)
                valid_outcome_labels.append(label)

            if not importance_matrix:
                print("Error: Failed to calculate feature importance for any outcome. Cannot generate heatmap.")
                return

            importance_matrix = torch.stack(importance_matrix).numpy()

            # 6. Plotting
            import matplotlib.pyplot as plt
            import seaborn as sns
            from pathlib import Path

            pdf_rc_params = {
                'font.family': 'sans-serif',
                'font.sans-serif': ['Arial'],
                'font.weight': 'normal',
                'axes.labelweight': 'normal',
                'pdf.fonttype': 42,
                'ps.fonttype': 42,
                'svg.fonttype': 'none',
                'text.usetex': False,
            }

            with plt.rc_context(pdf_rc_params):
                fig, ax = plt.subplots(figsize=(max(12, len(feature_names) * 0.8), 4 * 0.45 * 1.15))

                modified_feature_names = []
                for name in feature_names:
                    modified_feature_names.append(name)

                # Draw heatmap
                heatmap = sns.heatmap(
                    importance_matrix,
                    xticklabels=modified_feature_names,
                    yticklabels=valid_outcome_labels,
                    cmap="Blues",
                    annot=False,
                    linewidths=.5,
                    ax=ax,
                    cbar_kws={"aspect": 4, "pad": 0.01},
                    rasterized=False,
                )

                cbar = heatmap.collections[0].colorbar
                cbar.outline.set_edgecolor('black')
                cbar.ax.tick_params(labelsize=10)
                cbar.outline.set_linewidth(1.5)

                ax.set_xlabel('Feature', fontsize=12, fontname='Arial', fontweight='normal')
                ax.set_ylabel('Outcome', fontsize=12, fontname='Arial', fontweight='normal')

                ax.tick_params(axis='x', labelsize=10)
                ax.tick_params(axis='y', labelsize=10)
                plt.setp(ax.get_xticklabels(), rotation=0, ha='center', fontname='Arial', fontweight='normal')
                plt.setp(ax.get_yticklabels(), rotation=0, fontname='Arial', fontweight='normal')
                plt.setp(cbar.ax.get_yticklabels(), fontname='Arial', fontweight='normal')
                plt.tight_layout(pad=1.5)

                plots_dir = Path(save_dir)
                plots_dir.mkdir(parents=True, exist_ok=True)
                plot_filename = plots_dir / f'global_feature_importance_fold{self.config.get("fold")}_seed{self.config.get("seed")}.pdf'

                fig.savefig(plot_filename, dpi=600, format='pdf', bbox_inches='tight', transparent=False)
                print(f"[Global Feature Importance Plot] Saved to: {plot_filename}")
                plt.show(block=False)
                plt.pause(2)
                plt.close(fig)
