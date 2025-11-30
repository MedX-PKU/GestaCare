import numpy as np
from sklearn.metrics import f1_score
from sklearn.metrics import f1_score, fbeta_score 

def check_metric_is_better(cur_best, main_metric, score, task):
    if task=="los":
        if cur_best=={}:
            return True
        if score < cur_best[main_metric]:
            return True
        return False
    elif task in ["outcome", "multitask"]:
        if cur_best=={}:
            return True
        if score > cur_best[main_metric]:
            return True
        return False
    else:
        raise ValueError("Task not supported")

def find_optimal_threshold(y_true_np, y_probs_np, metric='f1'):
    thresholds = np.linspace(0.01, 0.99, 200) 
    best_threshold = 0.5
    best_score = -1

    if y_true_np.size == 0 or y_probs_np.size == 0:
        print("Warning: Labels or probabilities are empty, unable to find optimal threshold. Returning default value 0.5.")
        return 0.5, 0.0

    if len(np.unique(y_true_np)) < 2 and metric != 'accuracy_if_single_class':
        print(f"Warning: Validation set contains only one class({np.unique(y_true_np)}). Cannot reasonably select threshold based on {metric}. Returning default threshold 0.5.")
        return 0.5, 0.0 

    print(f"Starting to find optimal threshold based on metric: {metric}")
    for threshold in thresholds:
        y_pred_binary = (y_probs_np >= threshold).astype(int)
        current_score = 0
        try:
            if metric == 'f1':
                current_score = f1_score(y_true_np, y_pred_binary, pos_label=1, zero_division=0)
            elif metric == 'youden':
                # Youden's J = Sensitivity + Specificity - 1
                # Sensitivity = TP / (TP + FN)
                # Specificity = TN / (TN + FP)
                tp = np.sum((y_pred_binary == 1) & (y_true_np == 1))
                fn = np.sum((y_pred_binary == 0) & (y_true_np == 1))
                tn = np.sum((y_pred_binary == 0) & (y_true_np == 0))
                fp = np.sum((y_pred_binary == 1) & (y_true_np == 0))
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                current_score = sensitivity + specificity - 1
            elif metric == 'pr_auc_based': 
                current_score = f1_score(y_true_np, y_pred_binary, pos_label=1, zero_division=0)
            elif metric == 'fbeta': 
                current_score = fbeta_score(y_true_np, y_pred_binary, beta=2.5, pos_label=1, zero_division=0)
            if current_score > best_score:
                best_score = current_score
                best_threshold = threshold
        except ValueError as e:
            pass 

    print(f"Found optimal threshold: {best_threshold:.4f}, corresponding {metric} score: {best_score:.4f}")
    return best_threshold, best_score
