import torch

def merge_dynamic_static(x, x_static):
    batch_size, seq_len, d_dynamic = x.shape
    batch_size_static, d_static = x_static.shape
    
    assert batch_size == batch_size_static, f"批次大小不匹配: 动态数据={batch_size}, 静态数据={batch_size_static}"
    
    expanded_static = x_static.unsqueeze(1).expand(-1, seq_len, -1)
    
    combined = torch.cat([x, expanded_static], dim=2)
    
    return combined