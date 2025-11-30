import torch
from torch import nn


class MultitaskLoss(nn.Module):
    def __init__(self, task_num=2):
        super(MultitaskLoss, self).__init__()
        self.task_num = task_num
        # self.alpha = nn.Parameter(torch.ones((task_num)))
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, outcome_pred, los_pred, outcome, los, alpha,sample_weights_clf=None):
        if sample_weights_clf is not None:
            loss0 = (self.bce(outcome_pred, outcome)*sample_weights_clf).sum()/sample_weights_clf.sum().clamp(min=1e-8)
            loss1 = self.mse(los_pred, los)
        else:
            loss0 = self.bce(outcome_pred, outcome).mean()
            loss1 = self.mse(los_pred, los)
        return loss0 * torch.exp(alpha[0]) + loss1 * torch.exp(alpha[1])

def get_multitask_loss(outcome_pred, los_pred, outcome, los, alpha, sample_weights_clf=None):
    mtl = MultitaskLoss(task_num=2)
    if sample_weights_clf is not None:
        return mtl(outcome_pred, los_pred, outcome, los, alpha,sample_weights_clf)
    else:
        return mtl(outcome_pred, los_pred, outcome, los,alpha)