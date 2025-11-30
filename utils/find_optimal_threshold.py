from sklearn.metrics import f1_score, fbeta_score # 导入你选择的指标
import numpy as np
def find_optimal_threshold(y_true_np, y_probs_np, metric='fbeta', beta=1): 
    """
    在给定的真实标签和预测概率上寻找最优阈值。
    Args:
        y_true_np (np.array): 真实标签 (0 或 1)。
        y_probs_np (np.array): 预测概率。
        metric (str): 用于优化的指标 ('f1', 'youden', 'pr_auc_based').
    Returns:
        float: 最佳阈值。
        float: 该阈值下的最佳分数。
    """
    thresholds = np.linspace(0.01, 0.99, 200) # 候选阈值范围，可以调整数量
    best_threshold = 0.5
    best_score = -1

    if y_true_np.size == 0 or y_probs_np.size == 0:
        print("警告: 标签或概率为空，无法寻找最优阈值。返回默认值 0.5。")
        return 0.5, 0.0

    if len(np.unique(y_true_np)) < 2 and metric != 'accuracy_if_single_class': # 检查是否有多个类别
        print(f"警告: 验证集只包含一个类别 ({np.unique(y_true_np)}). 无法基于 {metric} 合理地选择阈值。返回默认阈值0.5。")
        # 在这种情况下，F1分数等可能未定义或无意义
        return 0.5, 0.0 # 或者返回一个基于多数类的简单阈值和对应的准确率

    print(f"开始寻找最优阈值，基于指标: {metric}")
    for threshold in thresholds:
        y_pred_binary = (y_probs_np >= threshold).astype(int)
        current_score = 0
        try:
            if metric == 'f1':
                # 对于F1，pos_label=1是通常情况，如果你的正类是0，需要修改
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
            # print(f"计算指标时出错 (阈值={threshold:.3f}): {e}。跳过此阈值。")
            pass # 有时当一个类别完全没有被预测时，某些指标会报错

    print(f"找到最优阈值: {best_threshold:.4f}，对应 {metric} 分数: {best_score:.4f}")
    return best_threshold, best_score
