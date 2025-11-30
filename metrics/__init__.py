import torch

from .binary_classification_metrics import get_binary_metrics
from .es import es_score
from .osmae import osmae_score
from .regression_metrics import get_regression_metrics
from .utils import check_metric_is_better, find_optimal_threshold
from .Logits_calibration import SigmoidTemperatureScaling

def reverse_los(y, los_info): #反归一化
    return y * los_info["los_std"] + los_info["los_mean"]
def reverse_los_x(x,los_info): #反归一化
    if isinstance(x, torch.Tensor):
        return x * los_info["los_std"] + los_info["los_mean"]
    elif isinstance(x, list):
        return [i * los_info["los_std"] + los_info["los_mean"] for i in x]
    else:
        raise TypeError("Input must be a torch.Tensor or a list")

def get_all_metrics(preds, labels, task, los_info,optimal_decision_threshold=0.5):
    '''
    此处的labels包含LOS和Outcome
    preds根据任务调整
    '''
    threshold = los_info["threshold"]
    large_los = los_info["large_los"]

    # convert preds and labels to tensor if they are ndarray type
    if isinstance(preds, torch.Tensor) == False:
        preds = torch.tensor(preds)
    if isinstance(labels, torch.Tensor) == False:
        labels = torch.tensor(labels)

    if task == "outcome":#单任务，y_hat是outcome
        y_true_los = reverse_los(labels[:,1], los_info) 
        return get_binary_metrics(preds, labels[:,0],optimal_decision_threshold) | es_score(labels[:,0], y_true_los, preds, threshold)
    elif task == "los":#单任务，y_hat即pred是LOS！
        y_pred_los = reverse_los(preds, los_info)
        y_true_los = reverse_los(labels[:,1], los_info)
        return get_regression_metrics(y_pred_los, y_true_los)
    elif task == "multitask":
        if not isinstance(threshold, list):
            y_pred_los = reverse_los(preds[:,1], los_info)
            y_true_los = reverse_los(labels[:,1], los_info)

            # 将 optimal_decision_threshold 传递给 get_binary_metrics
            binary_metrics = get_binary_metrics(preds[:,0], labels[:,0], optimal_decision_threshold)
            regression_metrics = get_regression_metrics(y_pred_los, y_true_los)
            # osmae_score 和 es_score 使用它们自己的 los_info["threshold"]
            osmae_metrics = osmae_score(labels[:,0], y_true_los, preds[:,0], y_pred_los, los_info["large_los"], los_info["threshold"])
            es_metrics = es_score(labels[:,0], y_true_los, preds[:,0], los_info["threshold"])
            return binary_metrics | regression_metrics | osmae_metrics | es_metrics
        else:
            # ... (处理 threshold 列表的逻辑不变，osmae 和 es 使用 los_info["threshold"] 中的每个thr) ...
            y_pred_los = reverse_los(preds[:,1], los_info)
            y_true_los = reverse_los(labels[:,1], los_info)
            osmae_list = []
            es_list = []
            # Multitask 的二分类指标也应该使用 optimal_decision_threshold
            binary_metrics = get_binary_metrics(preds[:,0], labels[:,0], optimal_decision_threshold)
            # Multitask 的回归指标
            regression_metrics = get_regression_metrics(y_pred_los, y_true_los)

            for thr in los_info["threshold"]: # los_info["threshold"] 是用于osmae和es的
                osmae_list.append(osmae_score(labels[:,0], y_true_los, preds[:,0], y_pred_los, los_info["large_los"], thr)['osmae'])
                es_list.append(es_score(labels[:,0], y_true_los, preds[:,0], thr)['es'])
            # 返回所有指标
            # 注意：这里您可能需要调整返回结构，以包含 binary_metrics 和 regression_metrics
            # 例如： return binary_metrics | regression_metrics | {"osmae_list": osmae_list, "es_list": es_list}
            # 或者将 osmae_list 和 es_list 的结果合并到更大的字典中
            # 为了简单起见，如果 threshold 是列表，我们主要关注 osmae_list 和 es_list
            # 但通常情况下，即使 threshold 是列表，也应该报告标准的二分类和回归指标
            # 假设这里的 else 分支是特殊情况，主要用于生成列表形式的 es 和 osmae
            # 如果也需要其他指标，结构需要调整
            # 为了保持原样，我们假设这个分支下，binary 和 regression 指标不需要，但实际上它们是需要的
            # 更好的方式是：
            # all_metrics = binary_metrics | regression_metrics
            # all_metrics["osmae_list"] = osmae_list
            # all_metrics["es_list"] = es_list
            # return all_metrics
            # 为了与您的原始代码最接近：
            return {"osmae_list": osmae_list, "es_list": es_list} | binary_metrics | regression_metrics
    else:
        raise ValueError("Task not supported")