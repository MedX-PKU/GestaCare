import torch
from torch.nn.utils.rnn import unpad_sequence

def unpad_y(y_pred, y_true, lens,mask_nan):
    raw_device = y_pred.device
    device = torch.device("cpu")
    y_pred, y_true, lens,mask_nan = y_pred.to(device), y_true.to(device), lens.to(device),mask_nan.to(device)
    y_pred_unpad = unpad_sequence(y_pred, batch_first=True, lengths=lens)
    y_pred_stack = torch.vstack(y_pred_unpad).squeeze(dim=-1)
    y_true_unpad = unpad_sequence(y_true, batch_first=True, lengths=lens)
    y_true_stack = torch.vstack(y_true_unpad).squeeze(dim=-1)
    mask_nan_unpad = unpad_sequence(mask_nan, batch_first=True, lengths=lens)
    mask_nan_stack = torch.vstack(mask_nan_unpad).squeeze(dim=-1)
    return y_pred_stack.to(raw_device), y_true_stack.to(raw_device), mask_nan_stack.to(raw_device)

def unpad_batch(x, y, lens,mask_nan):
    x = x.detach().cpu()
    y = y.detach().cpu()
    lens = lens.detach().cpu()
    mask_nan = mask_nan.detach().cpu()
    x_unpad = unpad_sequence(x, batch_first=True, lengths=lens)
    x_stack = torch.vstack(x_unpad).squeeze(dim=-1)
    y_unpad = unpad_sequence(y, batch_first=True, lengths=lens)
    y_stack = torch.vstack(y_unpad).squeeze(dim=-1)
    mask_nan_unpad = unpad_sequence(mask_nan, batch_first=True, lengths=lens)
    mask_nan_stack = torch.vstack(mask_nan_unpad).squeeze(dim=-1)
    return x_stack.numpy(), y_stack.numpy(), mask_nan_stack.numpy()