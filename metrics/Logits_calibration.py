import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import minimize
from datasets.loader.datamodule import EhrDataModule
import numpy as np
from configs.dl_best_hyparams_Obstetrics_solo import dl_best_hparams
import math
from scipy.optimize import minimize_scalar 

class SigmoidTemperatureScaling(nn.Module):
    def __init__(self, initial_temperature=1.2): 
        super(SigmoidTemperatureScaling, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temperature, requires_grad=False) 

    def forward(self, logits):
        """
        使用当前温度调整 logits。
        """
        return self.calibrate(logits)

    def calibrate(self, logits):
        current_temp = torch.max(self.temperature, torch.tensor(1e-6, device=self.temperature.device))
        return logits / current_temp

    def fit(self, logits_cal, labels_cal):
        logits_cal_np = logits_cal.detach().cpu().numpy()
        labels_cal_np = labels_cal.float().detach().cpu().numpy() 

        def bce_criterion_for_optimizer(temp_val_scalar):
            temp_val = float(temp_val_scalar) 
            temp_val = max(temp_val, 1e-6) 
            print(f"  Optimizer attempting temp_val (raw): {temp_val:.6f}, (bounded): {temp_val:.6f}")

            scaled_logits_np = logits_cal_np / temp_val
            if np.any(np.isinf(scaled_logits_np)) or np.any(np.isnan(scaled_logits_np)):
                print(f"    WARNING: scaled_logits_np contains Inf/NaN for temp_val={temp_val}.")
                return 1e20 
            
            scaled_logits_tensor = torch.from_numpy(logits_cal_np / temp_val).float().to(logits_cal.device)
            labels_tensor = torch.from_numpy(labels_cal_np).float().to(logits_cal.device)

            if scaled_logits_tensor.ndim == 1: # (N,)
                scaled_logits_tensor = scaled_logits_tensor.unsqueeze(1) # (N,1)
            if labels_tensor.ndim == 1: # (N,)
                labels_tensor = labels_tensor.unsqueeze(1) # (N,1)
            

            if scaled_logits_tensor.shape != labels_tensor.shape:
                if scaled_logits_tensor.shape[0] == labels_tensor.shape[0] and \
                   (scaled_logits_tensor.ndim == 1 or scaled_logits_tensor.shape[1] == 1) and \
                   (labels_tensor.ndim == 1 or labels_tensor.shape[1] == 1):
                    if scaled_logits_tensor.ndim == 1:
                        scaled_logits_tensor = scaled_logits_tensor.unsqueeze(1)
                    if labels_tensor.ndim == 1:
                        labels_tensor = labels_tensor.unsqueeze(1)
                else:
                    if logits_cal_np.ndim > 1 and logits_cal_np.shape[1] > 1 : 
                         assert scaled_logits_tensor.shape == labels_tensor.shape, \
                             f"Shape mismatch for multi-label: logits {scaled_logits_tensor.shape}, labels {labels_tensor.shape}"


            loss_fn = nn.BCEWithLogitsLoss() 
            loss = loss_fn(scaled_logits_tensor, labels_tensor)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"    WARNING: NaN/Inf loss detected for temp_val: {temp_val}.")
                return 1e20

            print(f"    Loss for temp_val={temp_val:.6f}: {loss.item():.8f}")
            return loss.item()

        initial_temp = self.temperature.item()
        if initial_temp <= 0: 
            initial_temp = 1.5 

        print("--- Manual BCE Criterion Check for Temperature Sensitivity ---")
        test_temps_manual = np.linspace(max(1e-5, initial_temp - 1.1), initial_temp + 3.8, num=30) 
        test_temps_manual = np.clip(test_temps_manual, 1e-5, None) 
        
        temp_losses_manual = []
        print("  Temp   | Loss")
        print("  -------|----------")
        for tt_manual in test_temps_manual:
            try:
                loss_val_manual = bce_criterion_for_optimizer(tt_manual) 
                print(f"  {tt_manual:<6.4f} | {loss_val_manual:.8f}")
                if not (math.isnan(loss_val_manual) or math.isinf(loss_val_manual)):
                    temp_losses_manual.append((tt_manual, loss_val_manual))
            except Exception as e_manual_test:
                print(f"  {tt_manual:<6.4f} | ERROR: {e_manual_test}")
        print("----------------------------------------------------------")



        print(f"--- Starting optimization with minimize_scalar, initial_temp_guess_for_bracket_or_brent_is_around: {initial_temp} ---")
        
        try:
            res = minimize_scalar(
                bce_criterion_for_optimizer, 
                bounds=(1e-5, 10.0),       
                method='bounded'           
            )
            success = res.success
            best_temp = res.x
            message = res.message
            fun_val = res.fun

            print(f"minimize_scalar result: success={success}, best_temp={best_temp:.4f}, final_loss={fun_val:.6f}, message='{message}'")

            if success: 
                self.temperature.data = torch.ones(1, device=logits_cal.device) * best_temp
                print(f"Optimal temperature found with minimize_scalar: {best_temp:.4f}")
            else:
                print(f"Temperature optimization with minimize_scalar failed or did not improve: {message}")
                print(f"Optimizer details: {res}")
                print("Using initial temperature or last successful temperature (if any).")

        except Exception as e_scalar_opt:
            print(f"Error during minimize_scalar: {e_scalar_opt}")
            print("Using initial temperature due to optimization error.")

        return self

if __name__ == '__main__':
    torch.manual_seed(42)

    best_hparams = dl_best_hparams # [TO-SPECIFY]
    config = best_hparams[i]
    dm = EhrDataModule(f'datasets/datasets/{config["dataset"]}/processed/fold_{config["fold"]}', batch_size=config["batch_size"])

    true_labels_cal = torch.randint(0, 2, (num_samples_cal, 1)).float() # Shape (N, 1), float
    
    for i in range(num_samples_cal):
        if true_labels_cal[i, 0] == 1.0:
            raw_logits_cal[i, 0] += (torch.rand(1) * 3 + 2).item() 
        else:
            raw_logits_cal[i, 0] -= (torch.rand(1) * 3 + 2).item() 
    
    raw_logits_test = torch.randn(num_samples_test, 1) * 2
    true_labels_test = torch.randint(0, 2, (num_samples_test, 1)).float()
    for i in range(num_samples_test):
        if true_labels_test[i, 0] == 1.0:
            raw_logits_test[i, 0] += (torch.rand(1) * 3 + 2).item()
        else:
            raw_logits_test[i, 0] -= (torch.rand(1) * 3 + 2).item()

    sigmoid_ts_model = SigmoidTemperatureScaling(initial_temperature=1.0) 
    print("Fitting Sigmoid Temperature Scaling model...")
    sigmoid_ts_model.fit(raw_logits_cal, true_labels_cal)
    print(f"Learned temperature: {sigmoid_ts_model.temperature.item():.4f}")

    calibrated_logits_test = sigmoid_ts_model.calibrate(raw_logits_test)

    probs_before_cal = torch.sigmoid(raw_logits_test)
    probs_after_cal = torch.sigmoid(calibrated_logits_test)

    print("\n--- Example Probabilities (Test Set - Binary Classification) ---")
    for i in range(min(5, num_samples_test)): 
        print(f"\nSample {i+1}:")
        print(f"  True Label: {true_labels_test[i].item():.1f}")
        print(f"  Logit (raw): {raw_logits_test[i].item():.4f}")
        print(f"  Prob before cal: {probs_before_cal[i].item():.4f}")

        print(f"  Logit (calibrated): {calibrated_logits_test[i].item():.4f}")
        print(f"  Prob after cal: {probs_after_cal[i].item():.4f}")


    def binary_ece_analysis(probs, labels, n_bins=10):
        # probs and labels should be flat tensors or (N,1)
        probs_np = probs.squeeze().detach().cpu().numpy() # (N,)
        labels_np = labels.squeeze().detach().cpu().numpy() # (N,)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0.0
        total_samples = len(labels_np)
        
        print("\nECE Analysis Bins:")
        print(f"{'Bin Range':<12} | {'Avg Conf':<10} | {'Accuracy':<10} | {'SamplesInBin':<12} | {'Bin ECE':<10}")
        print("-" * 70)

        for i in range(n_bins):
            bin_lower = bin_lowers[i]
            bin_upper = bin_uppers[i]
            
            in_bin = (probs_np > bin_lower) & (probs_np <= bin_upper) # Note: using > bin_lower
            if i == 0: # For the first bin, include 0
                 in_bin = (probs_np >= bin_lower) & (probs_np <= bin_upper)

            prop_in_bin_abs = np.sum(in_bin)

            if prop_in_bin_abs > 0:
                accuracy_in_bin = np.mean(labels_np[in_bin]) # Fraction of positives
                avg_confidence_in_bin = np.mean(probs_np[in_bin])
                
                bin_ece_value = np.abs(avg_confidence_in_bin - accuracy_in_bin) * (prop_in_bin_abs / total_samples)
                ece += bin_ece_value
                print(f"[{bin_lower:.1f}-{bin_upper:.1f}]      | {avg_confidence_in_bin:<10.3f} | {accuracy_in_bin:<10.3f} | {prop_in_bin_abs:<12} | {bin_ece_value:<10.4f}")
            else:
                print(f"[{bin_lower:.1f}-{bin_upper:.1f}]      | {'N/A':<10} | {'N/A':<10} | {0:<12} | {'N/A':<10}")
        return ece

    print("\n--- Calibration Analysis (Test Set - Binary ECE) ---")
    ece_before = binary_ece_analysis(probs_before_cal, true_labels_test)
    print(f"ECE before calibration: {ece_before:.4f}")

    ece_after = binary_ece_analysis(probs_after_cal, true_labels_test)
    print(f"ECE after calibration: {ece_after:.4f}")
    