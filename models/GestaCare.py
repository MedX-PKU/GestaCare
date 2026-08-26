import math
from typing import Dict, List, Optional, Tuple
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class FeatureRecalibration(nn.Module):
    """
    Dynamic Time-Varying Channel Attention Module
    """
    def __init__(self, num_channels, hidden_dim):
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim

        self.att_W = nn.Linear(hidden_dim, hidden_dim)
        self.att_u = nn.Parameter(torch.randn(hidden_dim, 1)) 
        self.tanh = nn.Tanh()
        self.softmax_time = nn.Softmax(dim=1)

        self.W_q = nn.Linear(num_channels * hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.alpha = nn.Parameter(torch.randn(1, 1, num_channels)) #  (1, 1, F) 
        self.relu = nn.ReLU()
        self.sigmoid_channel = nn.Sigmoid()

    def forward(self, full_sequence_outputs, time_intervals, mask):
        """
        Args:
                full_sequence_outputs (torch.Tensor): Shape (B, T, F, H).
                time_intervals (torch.Tensor): Shape (B, T, D).
                mask (torch.Tensor): Shape (B, T).

        Returns:
            torch.Tensor: Dynamic channel decay coefficients, shape (B, T, F).
        """
        B, T, F, H = full_sequence_outputs.shape
        
        x_reshaped = full_sequence_outputs.permute(0, 2, 1, 3).reshape(B * F, T, H)
        mask_reshaped = mask.unsqueeze(1).repeat(1, F, 1).reshape(B * F, T)
        uit = self.tanh(self.att_W(x_reshaped))  # (B*F, T, H)
        ait = torch.matmul(uit, self.att_u).squeeze(2)
        ait.masked_fill_(mask_reshaped == 0, -1e9)
        att_weights_time = self.softmax_time(ait).unsqueeze(1)
        channel_summary_vectors = torch.matmul(att_weights_time, x_reshaped).squeeze(1)
        channel_summary_vectors = channel_summary_vectors.reshape(B, F, H)

        context_flat = channel_summary_vectors.reshape(B, -1)
        q = self.W_q(context_flat).unsqueeze(1)
        k = self.W_k(channel_summary_vectors)
        att_channel = self.sigmoid_channel(torch.matmul(q, k.transpose(1, 2)).squeeze(1)) # (B, F)

        decay_potential = (1 - att_channel).unsqueeze(1)    # (B, 1, F)

        #    (B, 1, F) * (B, T, 1) -> (B, T, F)
        #    alpha (1, 1, F) 
        dynamic_interaction = self.relu(self.alpha) * decay_potential * time_intervals

        decay_factors = torch.log(math.e + dynamic_interaction) # (B, T, F)
        
        return decay_factors
class Sparsemax(nn.Module):
    """Sparsemax function."""

    def __init__(self, dim=None):
        super(Sparsemax, self).__init__()

        self.dim = -1 if dim is None else dim

    def forward(self, input):
        original_size = input.size()
        input_device = input.device
        input = input.view(-1, input.size(self.dim))

        dim = 1
        number_of_logits = input.size(dim)
        input = input - torch.max(input, dim=dim, keepdim=True)[0].expand_as(input)
        
        zs = torch.sort(input=input, dim=dim, descending=True)[0]
        range = torch.arange(
            start=1, end=number_of_logits + 1, dtype=torch.float32
        ).view(1, -1).to(input_device)
        range = range.expand_as(zs)

        bound = 1 + range * zs
        cumulative_sum_zs = torch.cumsum(zs, dim)
        is_gt = torch.gt(bound, cumulative_sum_zs).type(input.type())
        k = torch.max(is_gt * range, dim, keepdim=True)[0]

        zs_sparse = is_gt * zs
        taus = (torch.sum(zs_sparse, dim, keepdim=True) - 1) / k
        taus = taus.expand_as(input)

        self.output = torch.max(torch.zeros_like(input), input - taus)

        output = self.output.view(original_size)

        return output
        
class Recalibration(nn.Module):
    def __init__(
        self, channel, reduction=9, use_h=True, use_c=True, activation="sparsemax" 
    ):
        super(Recalibration, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.use_h = use_h
        self.use_c = use_c
        scale_dim = 0
        self.activation = activation

        self.nn_c = nn.Linear(channel, channel // reduction)
        scale_dim += channel // reduction

        self.nn_rescale = nn.Linear(scale_dim, channel)
        self.sparsemax = Sparsemax(dim=1)

    def forward(self, x):
        # x (B, C, T)
        b, c, t = x.size()

        y_origin = x[:, :, -1]  # Shape: (b, c)
        
        se_c = self.nn_c(y_origin)
        se_c = F.relu(se_c)
        y = se_c # Shape: (b, c // reduction)

        y = self.nn_rescale(y).view(b, c, 1) # Shape: (b, c, 1)
        
        if self.activation == "sigmoid":
            y = torch.sigmoid(y)
        else:
            y = self.sparsemax(y)
        
        # y.expand_as(x) -> (b, c, 1) -> (b, c, t)
        return x * y.expand_as(x), y 

class SingleAttention(nn.Module): 
    def __init__(self, attention_input_dim, largest_seq_len, attention_hidden_dim, demographic_dim, attention_type, time_aware=False, use_demographic=False, device='cuda'):
        super(SingleAttention, self).__init__()
        self.largest_seq_len = largest_seq_len 
        self.attention_type = attention_type   
        self.attention_hidden_dim = attention_hidden_dim 
        self.attention_input_dim = attention_input_dim   
        self.use_demographic = use_demographic 
        self.demographic_dim = demographic_dim 
        self.time_aware = time_aware           
        self.device = device                   

        if attention_type == 'add': 
            if self.time_aware:
                self.Wx = nn.Parameter(torch.randn(attention_input_dim, attention_hidden_dim))
                self.Wtime_aware = nn.Parameter(torch.randn(1, attention_hidden_dim)) 
                nn.init.kaiming_uniform_(self.Wtime_aware, a=math.sqrt(5))
            else:
                self.Wx = nn.Parameter(torch.randn(attention_input_dim, attention_hidden_dim))
            self.Wt = nn.Parameter(torch.randn(attention_input_dim, attention_hidden_dim)) 
            self.Wd = nn.Parameter(torch.randn(demographic_dim, attention_hidden_dim))    
            self.bh = nn.Parameter(torch.zeros(attention_hidden_dim,))                    
            self.Wa = nn.Parameter(torch.randn(attention_hidden_dim, 1))                 
            self.ba = nn.Parameter(torch.zeros(1,))                                       
            
            nn.init.kaiming_uniform_(self.Wd, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.Wx, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.Wt, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.Wa, a=math.sqrt(5))
        elif attention_type == 'mul': 
            self.Wa = nn.Parameter(torch.randn(attention_input_dim, attention_input_dim))
            self.ba = nn.Parameter(torch.zeros(1,))
            nn.init.kaiming_uniform_(self.Wa, a=math.sqrt(5))
        elif attention_type == 'concat': 
            concat_input_dim = 2 * attention_input_dim
            if self.time_aware:
                concat_input_dim += 1 
            self.Wh = nn.Parameter(torch.randn(concat_input_dim, attention_hidden_dim)) 
            self.Wa = nn.Parameter(torch.randn(attention_hidden_dim, 1))             
            self.ba = nn.Parameter(torch.zeros(1,))                                    
            nn.init.kaiming_uniform_(self.Wh, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.Wa, a=math.sqrt(5))
        else:
            raise RuntimeError('Invalid attention type. Options: "add", "mul", "concat"')
        
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1) 
    
    def forward(self, input_tensor, demo=None):
        batch_size, time_step, local_input_dim = input_tensor.size()
        current_device = input_tensor.device 

        _time_decays_fixed = torch.arange(self.largest_seq_len, -1, -1, dtype=torch.float32, device=current_device).unsqueeze(-1).unsqueeze(0)
        if time_step > _time_decays_fixed.size(1):
            effective_time_decays = torch.arange(time_step - 1, -1, -1, dtype=torch.float32, device=current_device).unsqueeze(-1).unsqueeze(0)
        else:
            effective_time_decays = _time_decays_fixed[:, -time_step:, :] 

        b_time_decays = effective_time_decays.repeat(batch_size, 1, 1) # (batch_size, time_step, 1)

        if self.attention_type == 'add':
            q_context = torch.matmul(input_tensor[:,-1,:], self.Wt) 
            q_context = torch.reshape(q_context, (batch_size, 1, self.attention_hidden_dim)) 
            k_context = torch.matmul(input_tensor, self.Wx)
            h_intermediate = q_context + k_context + self.bh 
            if self.time_aware:
                time_hidden = torch.matmul(b_time_decays, self.Wtime_aware)
                h_intermediate += time_hidden
            if self.use_demographic and demo is not None:
                d_context = torch.matmul(demo, self.Wd) 
                d_context = torch.reshape(d_context, (batch_size, 1, self.attention_hidden_dim)) 
                h_intermediate += d_context 
            h_activated = self.tanh(h_intermediate) 
            e_scores = torch.matmul(h_activated, self.Wa) + self.ba 
            e_scores = torch.reshape(e_scores, (batch_size, time_step))
        elif self.attention_type == 'mul':
            q_context = torch.matmul(input_tensor[:,-1,:], self.Wa)
            e_scores = torch.matmul(q_context.unsqueeze(1), input_tensor.permute(0,2,1)).squeeze(1) + self.ba 
        elif self.attention_type == 'concat':
            q_context = input_tensor[:,-1,:].unsqueeze(1).repeat(1,time_step,1)
            k_context = input_tensor 
            c_combined = torch.cat((q_context, k_context), dim=-1) 
            if self.time_aware:
                c_combined = torch.cat((c_combined, b_time_decays), dim=-1) 
            h_intermediate = torch.matmul(c_combined, self.Wh)
            h_activated = self.tanh(h_intermediate) 
            e_scores = torch.matmul(h_activated, self.Wa) + self.ba 
            e_scores = torch.reshape(e_scores, (batch_size, time_step)) 
        else: 
            raise RuntimeError('Invalid attention type.')

        a_weights = self.softmax(e_scores) 
        v_context_vector = torch.matmul(a_weights.unsqueeze(1), input_tensor).squeeze(1) 
        return v_context_vector, a_weights




def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

def tile(a, dim, n_tile):
    init_dim = a.size(dim)
    repeat_idx = [1] * a.dim()
    repeat_idx[dim] = n_tile
    a = a.repeat(*(repeat_idx))
    order_index = torch.LongTensor(np.concatenate([init_dim * np.arange(n_tile) + i for i in range(init_dim)])).to(a.device)
    return torch.index_select(a, dim, order_index).to(a.device)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff) 
        self.w_2 = nn.Linear(d_ff, d_model) 
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout_layer(F.relu(self.w_1(x)))), None 

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=400):
        super(PositionalEncoding, self).__init__()
        self.dropout_layer = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model) 
        position = torch.arange(0., max_len).unsqueeze(1) # (max_len, 1)
        div_term = torch.exp(torch.arange(0., d_model, 2) * -(math.log(10000.0) / d_model)) # (d_model/2)
        
        pe[:, 0::2] = torch.sin(position * div_term) 
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term) 
        else:
            pe[:, 1::2] = torch.cos(position * div_term)[:,:d_model//2] 

        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe) 
        
    def forward(self, x): 
        x = x + self.pe[:, :x.size(1)].to(x.device).requires_grad_(False)
        return self.dropout_layer(x)

def subsequent_mask(size): 
    attn_shape = (1, size, size) 
    subsequent_mask_val = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask_val) == 0

def attention(query, key, value, mask=None, dropout=None): 
    d_k = query.size(-1) 
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9) 
        
    p_attn = F.softmax(scores, dim = -1) 
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn 

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model_input, dropout=0, apply_decov_loss=True): 
        super(MultiHeadedAttention, self).__init__()
        assert d_model_input % h == 0, "d_model_input must be divisible by number of heads h"
        self.d_k = d_model_input // h 
        self.h = h                    
        self.linears = clones(nn.Linear(d_model_input, d_model_input), 3)
        self.final_linear = nn.Linear(d_model_input, d_model_input)
        self.attn_weights = None 
        self.dropout_layer = nn.Dropout(p=dropout)
        self.apply_decov_loss = apply_decov_loss 
        
    def forward(self, query, key, value, mask=None):
        
        nbatches = query.size(0)
        
        query, key, value = \
            [l(x_input).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x_input in zip(self.linears, (query, key, value))]
        
        x_attn, self.attn_weights = attention(query, key, value, mask=mask, dropout=self.dropout_layer)  
        
        x_concat = x_attn.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        x_final = self.final_linear(x_concat) 

        DeCov_loss = torch.tensor(0.0, device=x_final.device)
        if self.apply_decov_loss:
            DeCov_contexts = x_final.transpose(0, 1).transpose(1, 2) 
            actual_seq_len_q = DeCov_contexts.size(0) 
            if actual_seq_len_q > 0 and DeCov_contexts.size(1) > 1 and DeCov_contexts.size(2) > 1:
                for t in range(actual_seq_len_q): 
                    representation_at_t = DeCov_contexts[t, :, :] 
                    Covs_t = cov(representation_at_t) 
                    if Covs_t.numel() > 0 and Covs_t.size(0) == Covs_t.size(1): 
                        DeCov_loss_t = 0.5 * (torch.norm(Covs_t, p='fro')**2 - torch.norm(torch.diag(Covs_t))**2)
                        if not torch.isnan(DeCov_loss_t) and not torch.isinf(DeCov_loss_t): 
                             DeCov_loss += DeCov_loss_t
        return x_final, DeCov_loss


class LayerNorm(nn.Module):
    def __init__(self, size, eps=1e-6): 
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(size))  
        self.b_2 = nn.Parameter(torch.zeros(size)) 
        self.eps = eps 

    def forward(self, x): 
        mean = x.mean(-1, keepdim=True) 
        std = x.std(-1, keepdim=True)   
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


def cov(m, y=None): 
    if y is not None: 
        m = torch.cat((m, y), dim=0) 
    
    if m.ndim < 2 or m.size(1) <= 1: 
        return torch.zeros((m.size(0), m.size(0)), device=m.device, dtype=m.dtype)
    if m.size(0) == 0 : 
        return torch.zeros((0,0), device=m.device, dtype=m.dtype)

    m_exp = torch.mean(m, dim=1) 
    x_cen = m - m_exp.unsqueeze(1) 
    cov_matrix = (1 / (m.size(1) - 1)) * x_cen.matmul(x_cen.transpose(-1, -2))
    return cov_matrix


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout): 
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size) 
        self.dropout_layer = nn.Dropout(dropout) 

    def forward(self, x, sublayer_module): 
        normed_x = self.norm(x) 
        sublayer_output, aux_loss = sublayer_module(normed_x) 
        
        if torch.is_tensor(sublayer_output):
            res_output = x + self.dropout_layer(sublayer_output)
        else: 
            res_output = x 
            
        return res_output, aux_loss

class FeatureAttention(nn.Module):
    def __init__(self, num_features, feature_dim, attention_dim,
                 important_feature_index:Optional[int]=None,
                 boost_lower_bound:float=0.0):
        super(FeatureAttention, self).__init__()
        self.num_features = num_features
        self.feature_dim = feature_dim
        self.important_feature_index = important_feature_index
        self.boost_lower_bound = boost_lower_bound 
        if self.important_feature_index is not None:
            self.learnable_boost_component = nn.Parameter(torch.tensor(0.0))
        self.W = nn.Linear(feature_dim, attention_dim)
        self.u_w = nn.Parameter(torch.randn(attention_dim, 1))
        
        nn.init.kaiming_uniform_(self.W.weight, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.u_w)
        
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, feature_sequences):
        # (B, T, F, D_in) -> (B, T, F, D_att)
        uit = self.tanh(self.W(feature_sequences))
        
        # (B, T, F, D_att) @ (D_att, 1) -> (B, T, F, 1)
        ait = torch.matmul(uit, self.u_w)
        ait = ait.squeeze(-1) # -> (B, T, F)

        if self.important_feature_index is not None :
            effective_boost = self.boost_lower_bound + F.softplus(self.learnable_boost_component)
            ait[:, :, self.important_feature_index] += effective_boost

        alpha = self.softmax(ait) # -> (B, T, F)
        
        # alpha.unsqueeze(-1): (B, T, F, 1)
        # (B, T, F, D_in) * (B, T, F, 1) -> (B, T, F, D_in)
        # torch.sum(..., dim=2) -> (B, T, D_in)
        context_vector = torch.sum(feature_sequences * alpha.unsqueeze(-1), dim=2)
        return context_vector, alpha
class GestaCare(nn.Module):
    def __init__(self, input_dim, demo_dim, largest_seq_len, hidden_dim, d_model=32, MHD_num_head=4, d_ff=64,
                 output_dim=1, device='None', 
                 keep_prob=0.5, apply_mha_decov_loss=True,squeeze_factor=8,output_activation='sparsemax',
                 important_feature_index:Optional[int]=None,
                 boost_lower_bound:float=0.0,
                   **kwargs):
        super(GestaCare, self).__init__()
        if device is None or (isinstance(device, str) and device.lower() == 'none'):
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
            print(f"GestaCare: device not specified, automatically selecting {self.device}")
        else:
            self.device = torch.device(device) 
        self.largest_seq = largest_seq_len 
        self.static_dim = demo_dim         
        self.input_dim = input_dim         
        self.hidden_dim = hidden_dim       
        self.d_model = d_model             
        self.MHD_num_head = MHD_num_head   
        self.d_ff = d_ff                   
        self.output_dim = hidden_dim       
                                           
        self.keep_prob = keep_prob         
        self.dropout_rate = 1 - keep_prob
        self.apply_mha_decov_loss = apply_mha_decov_loss 

        self.GRUs = clones(nn.GRU(1, self.hidden_dim, bidirectional=False, batch_first=True), self.input_dim)
        rnn_output_dim = self.hidden_dim
        self.dynamic_decay = FeatureRecalibration(num_channels=self.input_dim, hidden_dim=rnn_output_dim)



        self.feature_attention = FeatureAttention(
            num_features=self.input_dim, 
            feature_dim=rnn_output_dim, 
            attention_dim=rnn_output_dim // 2,
            important_feature_index = important_feature_index,
            boost_lower_bound=boost_lower_bound
        )

        self.demo_proj_main = nn.Linear(self.static_dim, self.hidden_dim)
        self.demo_activation = nn.Tanh() 

        self.temporal_input_projection = nn.Linear(rnn_output_dim + self.hidden_dim, self.d_model)
        self.temporal_input_activation = nn.Tanh() 

        self.PositionalEncoding = PositionalEncoding(self.d_model, dropout=self.dropout_rate, max_len=self.largest_seq + 10) 

        self.MultiHeadedAttention = MultiHeadedAttention(h=self.MHD_num_head,
                                                       d_model_input=self.d_model, 
                                                       dropout=self.dropout_rate,
                                                       apply_decov_loss=self.apply_mha_decov_loss)
        self.SublayerConnection = SublayerConnection(size=self.d_model, dropout=self.dropout_rate)
        self.PositionwiseFeedForward = PositionwiseFeedForward(d_model=self.d_model, d_ff=self.d_ff, dropout=0.1) 

        self.final_projection_layer = nn.Linear(self.d_model, self.output_dim)

        self.dropout_layer = nn.Dropout(p=self.dropout_rate)
        
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        self.recalibration_module = Recalibration(
            channel=self.output_dim,      
            reduction=squeeze_factor,     
            activation=output_activation    
        )

    def forward(self, input_tensor, demo_input, input_attention_mask,time_intervals,return_attention=False,return_sparse_output=False):
        
        expected_device = input_tensor.device
        if time_intervals.device != expected_device:
            time_intervals = time_intervals.to(expected_device)
        if demo_input.device != expected_device:
            demo_input = demo_input.to(expected_device)
        if input_attention_mask.device != expected_device:
            input_attention_mask = input_attention_mask.to(expected_device)
            
        batch_size = input_tensor.size(0)
        max_time_step = input_tensor.size(1) 
        assert(input_tensor.size(2) == self.input_dim), "Input tensor feature dimension does not match model input_dim."
        assert(self.d_model % self.MHD_num_head == 0), "d_model must be divisible by the number of heads in multi-head attention MHD_num_head."

        derived_seq_lens = input_attention_mask.long().sum(dim=1)

        all_feature_gru_outputs = [] 
        for i in range(self.input_dim): 
            current_feature = input_tensor[:, :, i].unsqueeze(-1)  #(B, T_max, 1)
            
            packed_input = pack_padded_sequence(current_feature, derived_seq_lens.cpu(), batch_first=True, enforce_sorted=False)
        
            gru_outputs_packed, _ = self.GRUs[i](packed_input) 
            
            gru_outputs_padded, _ = pad_packed_sequence(gru_outputs_packed, batch_first=True, total_length=max_time_step)
            all_feature_gru_outputs.append(gru_outputs_padded)

        stacked_feature_outputs = torch.stack(all_feature_gru_outputs, dim=2) # Shape: (B, T, F, H)
        decay_factors = self.dynamic_decay(stacked_feature_outputs, time_intervals, input_attention_mask)
        reshaped_decay_factors = decay_factors.unsqueeze(-1)
        epsilon = 1e-8
        decayed_stacked_outputs = stacked_feature_outputs / (reshaped_decay_factors + epsilon)# b t d h
        # combined_feature_repr -> (B, T, h)
        # feature_attention_weights -> (B, T, F) 
        combined_feature_repr, feature_attention_weights = self.feature_attention(decayed_stacked_outputs)


        demo_projected = self.demo_activation(self.demo_proj_main(demo_input))
        # demo_expanded  (B, T_max, self.hidden_dim) 
        demo_expanded = demo_projected.unsqueeze(1).repeat(1, max_time_step, 1)
        
        temporal_input_concat = torch.cat((combined_feature_repr, demo_expanded), dim=2)
        temporal_input_projected = self.temporal_input_activation(self.temporal_input_projection(temporal_input_concat))
        
        # sequence_with_pe  (B, T_max, self.d_model)
        sequence_with_pe = self.PositionalEncoding(temporal_input_projected)

        current_tensor_device = input_tensor.device 
        padding_idx_mask = torch.arange(max_time_step, device=current_tensor_device)[None, :] >= derived_seq_lens.to(current_tensor_device)[:, None]
        # padding_idx_mask = torch.arange(max_time_step, device=self.device)[None, :] >= derived_seq_lens.to(self.device)[:, None]
        mha_padding_mask = (~padding_idx_mask).unsqueeze(1).unsqueeze(2) 

        x = sequence_with_pe 
        total_decov_loss = torch.tensor(0.0, device=self.device) 

        causal_mask = subsequent_mask(max_time_step).to(current_tensor_device)

        final_mask = mha_padding_mask & causal_mask
        # final_mask = mha_padding_mask
        temporal_attention_weights=None 
        def mha_lambda_wrapper(normed_x):
            nonlocal temporal_attention_weights 
            output, decov = self.MultiHeadedAttention(normed_x, normed_x, normed_x, mask=final_mask)
            temporal_attention_weights = self.MultiHeadedAttention.attn_weights 
            return output, decov 

        attention_output, decov_loss_mha = self.SublayerConnection(x, mha_lambda_wrapper)

        total_decov_loss = torch.tensor(0.0, device=self.device)
        if self.apply_mha_decov_loss and decov_loss_mha is not None and torch.is_tensor(decov_loss_mha):
            total_decov_loss += decov_loss_mha 
        
        final_processed_sequence, aux_loss_ffn = self.SublayerConnection(attention_output, 
                                                                         self.PositionwiseFeedForward)# final_processed_sequence (B, T_max, self.d_model)
        if aux_loss_ffn is not None and torch.is_tensor(aux_loss_ffn): # aux_loss_ffn  None
            total_decov_loss += aux_loss_ffn
        
        output_sequence = self.final_projection_layer(final_processed_sequence) # b t  h 
        output_sequence_permuted = output_sequence.permute(0, 2, 1)   # b h t    
        recalibrated_sequence, recalibration_weights = self.recalibration_module(output_sequence_permuted)
        recalibrated_sequence = recalibrated_sequence.permute(0, 2, 1) # b t h 


        base_output = (recalibrated_sequence, total_decov_loss)
        extra_returns=()
        if return_attention:
            extra_returns += (temporal_attention_weights,feature_attention_weights)
        if return_sparse_output:
            extra_returns += (recalibration_weights,)
        if extra_returns:
            return base_output + extra_returns
        else:
            return base_output