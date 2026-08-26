from sklearn.metrics import f1_score, fbeta_score # Import the selected metrics.
import numpy as np
def find_optimal_threshold(y_true_np, y_probs_np, metric='fbeta', beta=1): 
    """
    Find the optimal threshold based on the given true labels and predicted probabilities.
    Args:
        y_true_np (np.array): True labels (0 or 1).
        y_probs_np (np.array): Predicted probabilities.
        metric (str): Metric used for optimization ('f1', 'youden', 'pr_auc_based').
    Returns:
        float: Best threshold.
        float: Best score at that threshold.
    """
    thresholds = np.linspace(0.01, 0.99, 200) # Candidate threshold range; adjust the count if needed.
    best_threshold = 0.5
    best_score = -1

    if y_true_np.size == 0 or y_probs_np.size == 0:
        print("警告: 标签或概率为空，无法寻找最优阈值。返回默认值 0.5。")
        return 0.5, 0.0

    if len(np.unique(y_true_np)) < 2 and metric != 'accuracy_if_single_class': # Check whether multiple classes are present.
        print(f"警告: 验证集只包含一个类别 ({np.unique(y_true_np)}). 无法基于 {metric} 合理地选择阈值。返回默认阈值0.5。")
        # In this case, metrics such as F1 may be undefined or meaningless.
        return 0.5, 0.0 # Alternatively, return a simple threshold based on the majority class and its corresponding accuracy.

    print(f"开始寻找最优阈值，基于指标: {metric}")
    for threshold in thresholds:
        y_pred_binary = (y_probs_np >= threshold).astype(int)
        current_score = 0
        try:
            if metric == 'f1':
                # For F1, pos_label=1 is the usual case; change it if the positive class is 0.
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
            elif metric == 'fbeta': 
                current_score = fbeta_score(y_true_np, y_pred_binary, beta=beta, pos_label=1, zero_division=0)
            if current_score > best_score:
                best_score = current_score
                best_threshold = threshold
        except ValueError as e:
            # print(f"Error while calculating the metric (threshold={threshold:.3f}): {e}. Skipping this threshold.")
            pass # Some metrics may raise errors when a class is never predicted.

    print(f"找到最优阈值: {best_threshold:.4f}，对应 {metric} 分数: {best_score:.4f}")
    return best_threshold, best_score
