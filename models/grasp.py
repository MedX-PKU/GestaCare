import copy
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
from sklearn.neighbors import kneighbors_graph

# Helper functions (assuming these are utility functions, e.g., from models.utils)
# If get_last_visit and generate_mask are not standard, their definitions would be needed.
# For now, I'll create placeholders if they are used by the provided ConCare/RNN.
# generate_mask is used in the ConCare __main__ example.
# get_last_visit is used in ConCare's SingleAttention.

def generate_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """
    Generates a mask tensor from a tensor of sequence lengths.
    Args:
        lengths: Tensor of sequence lengths (batch_size,).
        max_len: Optional maximum length for the mask. If None, uses max(lengths).
    Returns:
        Mask tensor (batch_size, max_len).
    """
    if max_len is None:
        max_len = torch.max(lengths).item()
    batch_size = lengths.size(0)
    mask = torch.arange(max_len).expand(batch_size, max_len) < lengths.unsqueeze(1)
    return mask.to(lengths.device)

def get_last_visit(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Gets the last valid visit features based on the mask.
    Args:
        x: Input tensor (batch_size, seq_len, feature_dim).
        mask: Mask tensor (batch_size, seq_len).
    Returns:
        Tensor of last valid visits (batch_size, feature_dim).
    """
    batch_size = x.size(0)
    seq_len = x.size(1)
    
    # Get the length of each sequence from the mask
    lengths = torch.sum(mask.int(), dim=1) # (batch_size,)
    
    # Handle cases where lengths might be 0 (all padding)
    # Create an index tensor for gathering
    # Subtract 1 because lengths are 1-indexed, and we need 0-indexed
    # Clamp at 0 for sequences of length 0 to avoid negative indices
    last_indices = (lengths - 1).clamp(min=0) 
    
    # For sequences of length 0, we want to gather from index 0, but their contribution
    # should ideally be zeroed out or handled based on downstream logic.
    # Here, we gather and rely on the fact that if a sequence is all padding,
    # the "last visit" is a padding vector.

    # Use advanced indexing to gather the last valid hidden state for each sequence
    # last_indices needs to be shaped correctly for gather or direct indexing
    # x[torch.arange(batch_size), last_indices, :]
    last_visits = x[torch.arange(batch_size, device=x.device), last_indices, :]
    
    # If a sequence had length 0, its 'last_visit' as gathered above would be x[:, 0, :].
    # If this needs to be zero for zero-length sequences:
    is_zero_length = (lengths == 0).unsqueeze(1).float() # (batch_size, 1)
    last_visits = last_visits * (1 - is_zero_length) # Zero out if length was 0

    return last_visits

# --- Start of ConCareLayer specific sub-modules (from user provided concare.py) ---
class FinalAttentionQKV(nn.Module):
    def __init__(
        self,
        attention_input_dim: int,
        attention_hidden_dim: int,
        attention_type: str = "add",
        dropout: float = 0.5,
    ):
        super(FinalAttentionQKV, self).__init__()

        self.attention_type = attention_type
        self.attention_hidden_dim = attention_hidden_dim
        self.attention_input_dim = attention_input_dim

        self.W_q = nn.Linear(attention_input_dim, attention_hidden_dim)
        self.W_k = nn.Linear(attention_input_dim, attention_hidden_dim)
        self.W_v = nn.Linear(attention_input_dim, attention_hidden_dim)

        self.W_out = nn.Linear(attention_hidden_dim, 1)

        self.b_in = nn.Parameter(torch.zeros(1,))
        self.b_out = nn.Parameter(torch.zeros(1,))

        nn.init.kaiming_uniform_(self.W_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_k.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_v.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_out.weight, a=math.sqrt(5))

        # Parameters for 'concat' attention type
        self.Wh_concat = nn.Linear(2 * attention_input_dim, attention_hidden_dim) # Renamed to avoid clash
        self.Wa_concat = nn.Linear(attention_hidden_dim, 1) # Renamed
        self.ba_concat = nn.Parameter(torch.zeros(1,)) # Renamed

        nn.init.kaiming_uniform_(self.Wh_concat.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.Wa_concat.weight, a=math.sqrt(5))

        self.dropout_layer = nn.Dropout(p=dropout) # Renamed to avoid clash with self.dropout in GRASP
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        # self.sigmoid = nn.Sigmoid() # Not used in this forward

    def forward(self, x):
        batch_size, time_step, lab_dim = x.size() 
        input_q = self.W_q(x[:, -1, :])  # b h (using last time step of x as query)
        input_k = self.W_k(x)  # b t h
        input_v = self.W_v(x)  # b t h

        if self.attention_type == "add":
            q = input_q.unsqueeze(1)  # B*1*H
            h = q + input_k + self.b_in  # b t h
            h = self.tanh(h)  # B*T*H
            e = self.W_out(h)  # b t 1
            e = e.squeeze(-1)  # b t

        elif self.attention_type == "mul":
            q = input_q.unsqueeze(2)  # B*h*1
            e = torch.matmul(input_k, q).squeeze(-1)  # b t

        elif self.attention_type == "concat":
            q = input_q.unsqueeze(1).repeat(1, time_step, 1)  # b t h
            # k = input_k # k is already input_k
            c = torch.cat((q, input_k), dim=-1)  # B*T*2I (here I is attention_input_dim)
            # The original ConCare code uses self.Wh and self.Wa for concat in FinalAttentionQKV
            # but those were defined outside. Assuming they meant to use specific layers for this.
            # Using the renamed Wh_concat, Wa_concat for clarity.
            h = self.tanh(self.Wh_concat(c)) # Apply linear transformation then tanh
            e = self.Wa_concat(h) + self.ba_concat  # B*T*1
            e = e.squeeze(-1)  # b t
        else:
            raise ValueError(
                f"Unknown attention type: {self.attention_type}, please use add, mul, concat"
            )

        a = self.softmax(e)  # B*T
        if self.dropout_layer.p > 0: # Check if dropout is actually enabled
            a = self.dropout_layer(a)
        v = torch.matmul(a.unsqueeze(1), input_v).squeeze(1)  # B*H (attention_hidden_dim)

        return v, a

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout_ffn = nn.Dropout(dropout) # Renamed
        self.relu = nn.ReLU()

    def forward(self, x):
        # The original ConCare returns (output, None)
        # GRASP expects the backbone to return (patient_embedding, possibly_other_stuff_like_loss)
        # So, the second element (None) is compatible.
        return self.w_2(self.dropout_ffn(self.relu(self.w_1(x)))), None

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout_pe_rate, max_len=400): # Renamed dropout
        super(PositionalEncoding, self).__init__()
        self.dropout_pe = nn.Dropout(p=dropout_pe_rate) # Renamed

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0.0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0.0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        pos = self.pe[:, : x.size(1)].clone().detach() # Use detach instead of requires_grad_
        x = x + pos
        return self.dropout_pe(x)

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout_mha_rate=0): # Renamed dropout
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList(
            [nn.Linear(d_model, self.d_k * self.h) for _ in range(3)] # Q, K, V
        )
        self.final_linear = nn.Linear(d_model, d_model)
        self.attn = None
        self.dropout_mha = nn.Dropout(p=dropout_mha_rate) # Renamed

    def attention(self, query, key, value, mask=None, dropout_attn=None): # Renamed dropout
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        p_attn = torch.softmax(scores, dim=-1)
        if dropout_attn is not None and dropout_attn.p > 0:
            p_attn = dropout_attn(p_attn)
        return torch.matmul(p_attn, value), p_attn

    def cov(self, m, y=None): # This seems to be for DeCov loss calculation
        if y is not None:
            m = torch.cat((m, y), dim=0)
        m_exp = torch.mean(m, dim=1)
        x_cov = m - m_exp[:, None] # Renamed to avoid clash
        # Original had x.mm(x.t()) which implies x_cov is 2D.
        # m is [num_heads, batch_size_for_cov_calc]
        # So m_exp is [num_heads], x_cov is [num_heads, batch_size_for_cov_calc]
        # cov_val = 1 / (x_cov.size(1) - 1) * x_cov.mm(x_cov.t()) # This would be [num_heads, num_heads]
        # Let's ensure the dimensions match original intent if DeCov_contexts is [feature_dim, num_heads, batch_size]
        # If m is [Heads, Batch], then x_cov.mm(x_cov.t()) is [Heads, Heads]
        # If m is [Batch, Heads], then x_cov.t().mm(x_cov) is [Heads, Heads]
        # The original DeCov_contexts[0,:,:] would be [num_heads, batch_size]
        if x_cov.size(1) <= 1: # Cannot compute covariance with 0 or 1 sample
            return torch.zeros(x_cov.size(0), x_cov.size(0), device=m.device, dtype=m.dtype)
        cov_val = 1 / (x_cov.size(1) - 1) * torch.matmul(x_cov, x_cov.transpose(-1, -2))
        return cov_val


    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1) # [B, 1, T, T] or [B, 1, 1, T] for self-attention on sequence
                                     # ConCare uses it on features, so mask might be [B, 1, num_features, num_features]

        nbatches = query.size(0)
        # Assuming query, key, value are [batch_size, num_features_or_seqlen, d_model]
        
        query, key, value = [
            l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for l, x in zip(self.linears, (query, key, value))
        ] # query is [B, num_heads, num_features_or_seqlen, d_k]

        x_attn, self.attn = self.attention( # Renamed x to x_attn
            query, key, value, mask=mask, dropout_attn=self.dropout_mha
        ) # x_attn is [B, num_heads, num_features_or_seqlen, d_k]

        x_attn = (
            x_attn.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        ) # x_attn is [B, num_features_or_seqlen, d_model]

        # DeCov calculation from ConCare
        # x_attn is [batch_size, num_input_features, hidden_dim (d_model)]
        # DeCov_contexts expects [num_input_features, num_heads, batch_size]
        # This requires re-interpreting x_attn or the cov calculation.
        # The original ConCare paper calculates DeCov on the *heads* of the attention output.
        # x before concatenation was [nbatches, self.h, num_features_or_seqlen, self.d_k]
        # Let's assume num_features_or_seqlen is the dimension over which DeCov is applied.
        # If DeCov_contexts = x.transpose(0, 1).transpose(1, 2)
        # and x was [B, num_features, d_model], then DeCov_contexts is [num_features, d_model, B]
        # This doesn't seem to align with "heads".
        # The original ConCare code's DeCov_contexts = x.transpose(0,1).transpose(1,2)
        # where x is the output of MHA *before* final_linear, of shape [B, I+1, H*d_k] (I+1 is num_features)
        # So DeCov_contexts is [I+1, H*d_k, B].
        # Then Covs = self.cov(DeCov_contexts[0, :, :]) means it takes one feature's representation
        # across all batches, where that representation is H*d_k dimensional.
        # And cov is calculated on this [H*d_k, B] tensor. This is not head decorrelation.

        # Re-evaluating DeCov based on the paper's intent (decorrelate heads):
        # query/key/value after linear and reshape: [B, num_heads, num_features, d_k]
        # Let's take 'value' as an example of what might be decorrelated.
        # value_for_decov is [B, H, N, D_k]. We want to decorrelate H.
        # Reshape to [N, D_k, H, B] -> then take slices [H, B] for each N, D_k. This is complex.
        # A simpler interpretation might be to apply DeCov to the concatenated head outputs
        # *before* the final linear layer.
        # x_transposed_for_decov = x_attn.view(nbatches, -1, self.h, self.d_k) # [B, N, H, Dk]
        # x_permuted = x_transposed_for_decov.permute(1, 3, 2, 0) # [N, Dk, H, B]
        
        DeCov_loss = torch.tensor(0.0, device=x_attn.device)
        # The DeCov implementation in the provided ConCare code seems to operate on the feature dimension
        # of the output of MHA (x_attn), not directly on heads.
        # x_attn is [batch_size, num_features, d_model]
        # DeCov_contexts becomes [num_features, d_model, batch_size]
        if x_attn.size(0) > 1 and x_attn.size(1) > 0: # Need batch_size > 1 for meaningful covariance
            DeCov_contexts = x_attn.permute(1, 2, 0) # [num_features, d_model, batch_size]
            num_features_for_decov = DeCov_contexts.size(0)
            for i in range(num_features_for_decov):
                # Covs input: [d_model, batch_size]
                # The cov function expects [dim_to_calc_cov_over, num_samples]
                # The original cov was m.mm(m.t()) so it calculated cov between rows.
                # If input is [d_model, B], cov is [d_model, d_model]
                Covs = self.cov(DeCov_contexts[i, :, :]) # Covariance matrix for the i-th feature slot
                DeCov_loss += 0.5 * (
                    torch.norm(Covs, p="fro") ** 2 - torch.norm(torch.diag(Covs)) ** 2
                )
        
        return self.final_linear(x_attn), DeCov_loss


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-7): # Original ConCare used 1e-7
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

class SublayerConnection(nn.Module):
    def __init__(self, size, dropout_sublayer_rate): # Renamed dropout
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout_sublayer = nn.Dropout(dropout_sublayer_rate) # Renamed

    def forward(self, x, sublayer):
        # sublayer is a lambda function that returns (output, loss_or_None)
        sublayer_output, loss_or_none = sublayer(self.norm(x))
        return x + self.dropout_sublayer(sublayer_output), loss_or_none


class SingleAttention(nn.Module):
    def __init__(
        self,
        attention_input_dim,
        attention_hidden_dim, # Note: ConCare uses 8 here.
        attention_type="add",
        time_aware=False,
    ):
        super(SingleAttention, self).__init__()

        self.attention_type = attention_type
        self.attention_hidden_dim = attention_hidden_dim
        self.attention_input_dim = attention_input_dim
        self.time_aware = time_aware

        if attention_type == "add":
            self.Wx = nn.Linear(attention_input_dim, attention_hidden_dim)
            self.Wt_query = nn.Linear(attention_input_dim, attention_hidden_dim) # For query based on last_visit
            self.bh = nn.Parameter(torch.zeros(attention_hidden_dim,))
            self.Wa_score = nn.Linear(attention_hidden_dim, 1) # For scoring
            self.ba_score = nn.Parameter(torch.zeros(1,))
            if self.time_aware:
                self.Wtime_aware = nn.Linear(1, attention_hidden_dim) # Time decay transformed to hidden_dim
        elif attention_type == "mul":
            self.Wa_mul = nn.Linear(attention_input_dim, attention_input_dim) # Renamed
            self.ba_mul = nn.Parameter(torch.zeros(1,)) # Renamed
        elif attention_type == "concat":
            concat_dim = 2 * attention_input_dim
            if self.time_aware:
                concat_dim += 1
            self.Wh_concat_sa = nn.Linear(concat_dim, attention_hidden_dim) # Renamed
            self.Wa_concat_sa = nn.Linear(attention_hidden_dim, 1) # Renamed
            self.ba_concat_sa = nn.Parameter(torch.zeros(1,)) # Renamed
        elif attention_type == "new": # As in ConCare
            self.Wx_new = nn.Linear(attention_input_dim, attention_hidden_dim) # Renamed
            self.Wt_new = nn.Linear(attention_input_dim, attention_hidden_dim) # Renamed
            self.rate_new = nn.Parameter(torch.zeros(1) + 0.8) # Renamed
        else:
            raise RuntimeError("Wrong attention type.")

        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()

    def forward(self, x, mask, device): # x is [B, T, H_gru_feat]
        batch_size, time_step, lab_dim = x.size()

        time_decays = (
            torch.arange(time_step - 1, -1, -1, dtype=torch.float32, device=device)
            .unsqueeze(0).unsqueeze(-1) # [1, T, 1]
        )
        b_time_decays = time_decays.repeat(batch_size, 1, 1) + 1  # B T 1

        last_visit_feat = get_last_visit(x, mask) # [B, H_gru_feat]

        if self.attention_type == "add":
            q = self.Wt_query(last_visit_feat).unsqueeze(1)  # B*1*H_att
            k = self.Wx(x)  # B*T*H_att
            h_att = q + k + self.bh  # B*T*H_att
            if self.time_aware:
                time_hidden = self.Wtime_aware(b_time_decays) # B*T*H_att
                h_att += time_hidden
            h_att = self.tanh(h_att)
            e = self.Wa_score(h_att).squeeze(-1) + self.ba_score  # B*T
        elif self.attention_type == "mul":
            # Original ConCare: e = torch.matmul(last_visit, self.Wa) # b i
            # e = (torch.matmul(e.unsqueeze(1), x.permute(0, 2, 1)).reshape(batch_size, time_step) + self.ba )
            # This is complex. A simpler multiplicative attention:
            q_mul = self.Wa_mul(last_visit_feat).unsqueeze(1) # B * 1 * I
            e = torch.matmul(q_mul, x.transpose(1,2)).squeeze(1) + self.ba_mul # B * T
        elif self.attention_type == "concat":
            q_concat = last_visit_feat.unsqueeze(1).repeat(1, time_step, 1)  # B*T*I
            c = torch.cat((q_concat, x), dim=-1)  # B*T*2I
            if self.time_aware:
                c = torch.cat((c, b_time_decays), dim=-1)  # B*T*(2I+1)
            h_concat = self.tanh(self.Wh_concat_sa(c))
            e = self.Wa_concat_sa(h_concat).squeeze(-1) + self.ba_concat_sa  # B*T
        elif self.attention_type == "new":
            q_new = self.Wt_new(last_visit_feat).unsqueeze(1) # B*1*H_att
            k_new = self.Wx_new(x) # B*T*H_att
            dot_product = torch.matmul(q_new, k_new.transpose(1,2)).squeeze(1) # B*T
            denominator = self.sigmoid(self.rate_new) * (
                torch.log(2.72 + (1 - self.sigmoid(dot_product))) # Element-wise log
                * (b_time_decays.squeeze(-1)) # B*T
            )
            # Add epsilon to denominator to prevent division by zero
            e = self.relu(self.sigmoid(dot_product) / (denominator + 1e-9))
        else:
            raise ValueError("Wrong attention type.")

        if mask is not None:
            e = e.masked_fill(mask == 0, -1e9) # mask is [B,T]
        
        a = self.softmax(e)  # B*T
        v = torch.matmul(a.unsqueeze(1), x).squeeze(1)  # B*I (H_gru_feat)
        return v, a

class ConCareLayer(nn.Module):
    def __init__(
        self,
        lab_dim: int, # Input feature dim per time step
        demo_dim: int = 0,
        hidden_dim: int = 128, # Output patient embedding dim, also GRU hidden and Transformer d_model
        num_head: int = 4,
        # pe_hidden in original ConCare was for PositionWiseFeedForward's d_ff, not PE's dim
        ff_hidden_dim: int = 64, # d_ff for PositionWiseFeedForward
        dropout: float = 0.5, # Original ConCare had int, changed to float
    ):
        super(ConCareLayer, self).__init__()
        self.lab_dim = lab_dim
        self.hidden_dim = hidden_dim  # d_model for transformer, output of GRUs
        self.transformer_hidden = hidden_dim # Explicitly for transformer d_model
        self.num_head = num_head
        self.ff_hidden_dim = ff_hidden_dim # d_ff for PositionwiseFeedForward
        self.dropout_rate = dropout # Renamed
        self.demo_dim = demo_dim

        # No PositionalEncoding in the original ConCareLayer forward pass, it was in __init__ but not used.
        # self.PositionalEncoding = PositionalEncoding(self.transformer_hidden, dropout_pe_rate=0, max_len=400)

        self.GRUs = nn.ModuleList(
            [nn.GRU(1, self.hidden_dim, batch_first=True) for _ in range(self.lab_dim)]
        )
        self.LastStepAttentions = nn.ModuleList(
            [
                SingleAttention(
                    self.hidden_dim, # Input to SingleAttention is output of GRU
                    8, # Attention hidden dim for SingleAttention (ConCare used 8)
                    attention_type="new",
                    time_aware=True,
                )
                for _ in range(self.lab_dim)
            ]
        )

        self.FinalAttentionQKV = FinalAttentionQKV(
            self.hidden_dim, # Input is feature embeddings after MHA & FFN
            self.hidden_dim, # Attention hidden dim
            attention_type="mul", # ConCare used 'mul'
            dropout=self.dropout_rate,
        )

        self.MultiHeadedAttention = MultiHeadedAttention(
            self.num_head, self.transformer_hidden, dropout_mha_rate=self.dropout_rate
        )
        self.SublayerConnection1 = SublayerConnection( # Explicit names for multiple connections
            self.transformer_hidden, dropout_sublayer_rate=self.dropout_rate
        )
        self.SublayerConnection2 = SublayerConnection(
            self.transformer_hidden, dropout_sublayer_rate=self.dropout_rate
        )

        self.PositionwiseFeedForward = PositionwiseFeedForward(
            self.transformer_hidden, self.ff_hidden_dim, dropout=0.1 # Original ConCare FFN dropout
        )

        if self.demo_dim > 0:
            self.demo_proj_main = nn.Linear(self.demo_dim, self.hidden_dim)

        self.dropout_layer_main = nn.Dropout(p=self.dropout_rate) # Renamed
        self.tanh = nn.Tanh()
        # self.softmax = nn.Softmax() # Defined in specific attention modules
        # self.sigmoid = nn.Sigmoid() # Defined in specific attention modules
        self.relu = nn.ReLU()


    def forward(
        self,
        x: torch.tensor, # [batch size, sequence len, lab_dim]
        static: Optional[torch.tensor] = None, # [batch size, demo_dim]
        mask: Optional[torch.tensor] = None, # [batch size, sequence len]
    ) -> Tuple[torch.tensor, torch.tensor]:
        
        demo_main_transformed = None
        if self.demo_dim > 0 and static is not None:
            demo_main_transformed = self.tanh(self.demo_proj_main(static)).unsqueeze(1)  # b 1 hidden_dim

        batch_size = x.size(0)
        time_step = x.size(1)
        # feature_dim_input = x.size(2) # This is self.lab_dim

        if self.transformer_hidden % self.num_head != 0:
            raise ValueError("transformer_hidden must be divisible by num_head")

        # Channel-wise GRU and SingleAttention
        attention_outputs_list = []
        for i in range(self.lab_dim):
            # x_feature is [B, T, 1]
            x_feature = x[:, :, i].unsqueeze(-1)
            
            # GRU expects h_0 of shape (num_layers*num_directions, batch, H_out)
            # Your GRU is (1, hidden_dim), batch_first=True, so num_layers=1, num_dir=1
            # h_0 should be (1, batch_size, self.hidden_dim)
            h_0_gru = torch.zeros(1, batch_size, self.hidden_dim, device=x.device)
            gru_embedded_feature, _ = self.GRUs[i](x_feature, h_0_gru)  # [B, T, H_gru]
            
            # SingleAttention takes [B, T, H_gru], mask [B,T]
            # It returns [B, H_gru], alpha [B,T]
            attended_feature, _ = self.LastStepAttentions[i](gru_embedded_feature, mask, x.device) # [B, H_gru]
            attention_outputs_list.append(attended_feature.unsqueeze(1)) # [B, 1, H_gru]
        
        # Concatenate outputs from all lab features
        Attention_embeded_input = torch.cat(attention_outputs_list, dim=1)  # [B, lab_dim, H_gru]

        if demo_main_transformed is not None:
            Attention_embeded_input = torch.cat(
                (Attention_embeded_input, demo_main_transformed), dim=1
            )  # [B, lab_dim + (1 if demo else 0), H_gru]
        
        # This is the input to the Transformer-like part, which operates on the *feature* dimension
        # Let's call it 'feature_sequence_embeddings'
        feature_sequence_embeddings = self.dropout_layer_main(Attention_embeded_input)

        # Transformer part
        # MultiHeadedAttention expects (query, key, value, mask_for_attention)
        # Here, self-attention is applied over the sequence of feature embeddings
        # No explicit mask is passed to MHA in original ConCare, implying full attention over features
        contexts, DeCov_loss = self.SublayerConnection1(
            feature_sequence_embeddings,
            lambda norm_x: self.MultiHeadedAttention(norm_x, norm_x, norm_x, None),
        )
        
        contexts, _ = self.SublayerConnection2( # Loss from FFN is None
            contexts, 
            lambda norm_x: self.PositionwiseFeedForward(norm_x)
        )
        
        # Final attention over the processed feature sequence
        weighted_contexts, _ = self.FinalAttentionQKV(contexts) # [B, H_gru], alpha [B, num_features]
        
        # GRASP expects (patient_embedding, loss_if_any)
        # patient_embedding should be [batch, hidden_dim]
        # weighted_contexts is already [B, H_gru] which is [B, self.hidden_dim]
        return weighted_contexts, DeCov_loss
# --- End of ConCareLayer specific sub-modules ---


# --- RNNLayer (from user provided rnn.py) ---
class RNNLayer(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        rnn_type: str = "GRU",
        num_layers: int = 1,
        dropout: float = 0.5, # This is for dropout between RNN layers if num_layers > 1
        bidirectional: bool = False,
    ):
        super(RNNLayer, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.rnn_type = rnn_type
        self.num_layers = num_layers
        # self.dropout = dropout # This param is for inter-layer dropout
        self.bidirectional = bidirectional

        self.dropout_on_input_layer = nn.Dropout(dropout) # Dropout on input features to RNN
        self.num_directions = 2 if bidirectional else 1
        
        rnn_module = getattr(nn, rnn_type)
        self.rnn = rnn_module(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0, # Inter-layer dropout
            bidirectional=bidirectional,
            batch_first=True,
        )
        if bidirectional:
            # Output of bidirectional RNN is hidden_size * 2 for each direction's output
            # This projects it back to hidden_size for 'outputs' and 'last_outputs'
            self.down_projection = nn.Linear(hidden_size * 2, hidden_size)

    def forward(
        self,
        x: torch.tensor, # [batch size, sequence len, input size]
        mask: Optional[torch.tensor] = None, # [batch size, sequence len]
    ) -> Tuple[torch.tensor, torch.tensor]:
        
        x_dropped = self.dropout_on_input_layer(x) # Apply dropout to input features
        batch_size = x_dropped.size(0)
        
        if mask is None:
            lengths = torch.full(
                size=(batch_size,), fill_value=x_dropped.size(1), dtype=torch.int64, device=x.device
            )
        else:
            lengths = torch.sum(mask.int(), dim=-1).cpu() # pack_padded_sequence expects lengths on CPU

        # Ensure lengths are at least 1 for pack_padded_sequence if all are zero
        # However, if a length is 0, it means the sequence is empty.
        # pack_padded_sequence might have issues with 0 lengths.
        # Typically, sequences with 0 length are filtered or padded to length 1 with a zero vector.
        # For now, assume lengths are > 0 if mask indicates any valid steps.
        # If all lengths are 0, this will likely cause an error in pack_padded_sequence.
        # A common fix is to ensure lengths are at least 1, but this might need careful handling
        # of what the RNN sees for an all-padding sequence.
        
        # Filter out sequences with length 0 before packing, then re-pad later
        valid_indices = lengths > 0
        if not torch.all(valid_indices):
            # This part needs careful implementation if we want to handle all-zero-length sequences
            # For now, we proceed assuming most sequences have length > 0.
            # If a batch contains only zero-length sequences, RNN won't run.
            # print("Warning: RNNLayer encountered sequences with zero length based on mask.")
            # A robust solution would involve padding these to 1, getting output, then masking.
            # Or, returning zeros for these sequences.
            # For simplicity, let's assume lengths are valid for pack_padded_sequence.
            # If lengths can be 0, pack_padded_sequence will error.
            # Let's ensure lengths are at least 1 to avoid error, but this is a workaround.
            # The "correct" way is to handle zero-length sequences by returning zero embeddings.
            clamped_lengths = lengths.clamp(min=1)
        else:
            clamped_lengths = lengths

        if batch_size == 0 or not torch.any(valid_indices): # If batch is empty or all sequences are zero length
            # Return zero tensors of expected shape
            seq_len_out = x.size(1) # Original sequence length
            outputs_zeros = torch.zeros(batch_size, seq_len_out, self.hidden_size, device=x.device)
            last_outputs_zeros = torch.zeros(batch_size, self.hidden_size, device=x.device)
            return outputs_zeros, last_outputs_zeros

        # Pack sequence
        packed_x = rnn_utils.pack_padded_sequence(
            x_dropped[valid_indices], clamped_lengths[valid_indices], batch_first=True, enforce_sorted=False
        )
        
        packed_outputs, _ = self.rnn(packed_x) # RNN hidden state not directly used here for output
        
        # Unpack sequence
        # pad_packed_sequence will pad to the max length in the *packed batch*
        unpacked_outputs, _ = rnn_utils.pad_packed_sequence(packed_outputs, batch_first=True)

        # Now, restore to original batch size and sequence length if some were filtered
        final_outputs = torch.zeros(batch_size, x.size(1), unpacked_outputs.size(-1), device=x.device, dtype=unpacked_outputs.dtype)
        final_last_outputs = torch.zeros(batch_size, unpacked_outputs.size(-1) // (2 if self.bidirectional else 1) * (2 if self.bidirectional else 1) , device=x.device, dtype=unpacked_outputs.dtype) # Before projection for last

        if unpacked_outputs.size(0) > 0: # If there were any valid sequences
            # Place unpacked_outputs back into a tensor of original batch_size
            # Max length for padding should be based on original x.size(1) or max(clamped_lengths[valid_indices])
            # Pad to max_len of the valid sub-batch first
            max_len_in_unpacked = unpacked_outputs.size(1)
            
            # Create placeholder for all outputs (including for zero-length sequences)
            outputs_placeholder = torch.zeros(batch_size, max_len_in_unpacked, unpacked_outputs.size(2), device=x.device, dtype=x.dtype)
            outputs_placeholder[valid_indices, :, :] = unpacked_outputs

            # Extract last outputs based on original lengths for valid sequences
            # For bidirectional, last_outputs are concatenated from forward (at lengths-1) and backward (at 0)
            if not self.bidirectional:
                # Indices must be valid for outputs_placeholder. lengths[valid_indices]-1 might be -1 if length was 0.
                # Use clamped_lengths for indexing.
                indices_for_last = (clamped_lengths[valid_indices] - 1).clamp(min=0)
                last_o = outputs_placeholder[valid_indices, indices_for_last, :]
                final_last_outputs[valid_indices] = last_o
            else:
                # outputs_placeholder is [B_valid, T_valid, H*2]
                # Need to reshape to access directions
                reshaped_valid_outputs = outputs_placeholder[valid_indices].view(
                    unpacked_outputs.size(0), max_len_in_unpacked, 2, self.hidden_size
                )
                
                f_last_indices = (clamped_lengths[valid_indices] - 1).clamp(min=0)
                f_last_o = reshaped_valid_outputs[torch.arange(unpacked_outputs.size(0)), f_last_indices, 0, :]
                b_last_o = reshaped_valid_outputs[:, 0, 1, :] # First time step for backward pass
                
                concatenated_last = torch.cat([f_last_o, b_last_o], dim=-1)
                final_last_outputs[valid_indices] = concatenated_last # Shape [B_valid, H*2]

            # Pad outputs_placeholder to original sequence length x.size(1) if necessary
            if max_len_in_unpacked < x.size(1):
                padding_size = x.size(1) - max_len_in_unpacked
                padding = torch.zeros(batch_size, padding_size, unpacked_outputs.size(2), device=x.device, dtype=x.dtype)
                final_outputs = torch.cat([outputs_placeholder, padding], dim=1)
            else: # Or truncate if somehow it became longer (should not happen with pack/pad)
                final_outputs = outputs_placeholder[:, :x.size(1), :]


        # Apply down-projection if bidirectional
        if self.bidirectional:
            # final_last_outputs is [B, H*2], project to [B, H]
            projected_last_outputs = self.down_projection(final_last_outputs)
            # final_outputs is [B, T, H*2], project to [B, T, H]
            projected_outputs = self.down_projection(final_outputs)
            return projected_outputs, projected_last_outputs
        else:
            return final_outputs, final_last_outputs # final_last_outputs is already [B,H]

# --- End of RNNLayer ---


# --- GRASP Specific Helper Functions ---
def random_init(dataset: torch.Tensor, num_centers: int, device: torch.device) -> torch.Tensor:
    num_points = dataset.size(0)
    dimension = dataset.size(1)
    if num_points == 0:
        return torch.empty(0, dimension, dtype=dataset.dtype, device=device)
    if num_centers == 0:
        return torch.empty(0, dimension, dtype=dataset.dtype, device=device)
    # This was the failing line: k (num_centers) must be <= num_points
    # This is handled by the GRASPLayer logic that adjusts effective_cluster_num
    indices = torch.tensor(
        np.array(random.sample(range(num_points), k=min(num_points, num_centers))), # Ensure k <= population
        dtype=torch.long,
        device=device # Create tensor directly on device
    )
    centers = torch.gather(dataset, 0, indices.view(-1, 1).expand(-1, dimension))
    return centers

def compute_codes(dataset: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    num_points = dataset.size(0)
    num_centers_val = centers.size(0)

    if num_points == 0:
        return torch.empty(0, dtype=torch.long, device=dataset.device)
    if num_centers_val == 0: # No centers to assign to
        return torch.zeros(num_points, dtype=torch.long, device=dataset.device) # Or handle as error

    chunk_size = int(5e8 / num_centers_val) if num_centers_val > 0 else num_points
    if chunk_size == 0 : chunk_size = num_points # Avoid division by zero

    codes = torch.zeros(num_points, dtype=torch.long, device=dataset.device)
    centers_t = centers.transpose(0, 1)
    centers_norms = torch.sum(centers**2, dim=1).view(1, -1)
    
    for i in range(0, num_points, chunk_size):
        begin = i
        end = min(begin + chunk_size, num_points)
        if begin == end: continue
        dataset_piece = dataset[begin:end, :]
        dataset_norms = torch.sum(dataset_piece**2, dim=1).view(-1, 1)
        
        # distances = dataset_piece @ centers_t (gives negative of what's needed for squared Euclidean)
        # Correct L2 distance squared: (a-b)^2 = a^2 - 2ab + b^2
        distances = torch.mm(dataset_piece, centers_t) # Term -2ab needs multiplication by -2 later
        distances *= -2.0
        distances += dataset_norms  # Add a^2
        distances += centers_norms  # Add b^2
        _, min_ind = torch.min(distances, dim=1)
        codes[begin:end] = min_ind
    return codes

def update_centers(dataset: torch.Tensor, codes: torch.Tensor, num_centers_val: int, device: torch.device) -> torch.Tensor:
    num_points = dataset.size(0)
    dimension = dataset.size(1)
    
    if num_centers_val == 0:
        return torch.empty(0, dimension, dtype=dataset.dtype, device=device)
    if num_points == 0: # No data to update centers from
        return torch.zeros(num_centers_val, dimension, dtype=dataset.dtype, device=device)


    centers = torch.zeros(num_centers_val, dimension, dtype=dataset.dtype, device=device)
    cnt = torch.zeros(num_centers_val, dtype=torch.float32, device=device) # Use float32 for counts for stability
    
    codes_device = codes.to(device=device) # Ensure codes are on the correct device

    # Expand codes for scatter_add_
    idx_expanded = codes_device.view(-1, 1).expand(-1, dimension)
    centers.scatter_add_(0, idx_expanded, dataset.to(centers.dtype)) # Ensure dataset matches centers dtype
    
    # Update counts for each cluster
    cnt.scatter_add_(0, codes_device, torch.ones(num_points, dtype=torch.float32, device=device))
    
    # Avoid division by zero for empty clusters
    cnt_mask = cnt > 0.5 # Check if count is substantial
    # If cnt is zero, division results in NaN. If ones_like(cnt), division is by 1.
    cnt_safe = torch.where(cnt_mask, cnt, torch.ones_like(cnt)) 
    
    updated_centers = centers / cnt_safe.view(-1, 1)
    
    # Handle clusters that became empty: re-initialize them?
    # For now, their centers will be 0 if cnt was 0 and cnt_safe became 1.
    # Or they might inherit from a previous state if not updated.
    # If a cluster had no points, its center becomes [0,0,...0] / 1 = [0,0,...0]
    # If `centers` started as zeros, and a cluster has no points, it remains zero.

    return updated_centers

def cluster(dataset: torch.Tensor, num_centers_to_use: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if dataset.size(0) == 0 or num_centers_to_use == 0:
        return torch.empty(0, dataset.size(1) if dataset.size(0) > 0 else 0, device=device, dtype=dataset.dtype), \
               torch.empty(0, device=device, dtype=torch.long)

    centers = random_init(dataset, num_centers_to_use, device)
    if centers.size(0) == 0 : # random_init might return empty if num_centers_to_use was 0
         return torch.empty(0, dataset.size(1), device=device, dtype=dataset.dtype), \
               torch.empty(0, device=device, dtype=torch.long)

    codes = compute_codes(dataset, centers)
    num_iterations = 0
    while True:
        num_iterations += 1
        old_centers = centers.clone() # Keep old centers for comparison or fallback
        centers = update_centers(dataset, codes, num_centers_to_use, device)
        
        # Check for NaN centers which can happen if a cluster becomes empty
        if torch.isnan(centers).any():
            # print(f"Warning: NaN detected in new_centers. Using previous centers.")
            centers = old_centers # Fallback to old centers
            break 
            
        new_codes = compute_codes(dataset, centers)
        
        if torch.equal(codes, new_codes):
            break
        # Max iterations to prevent infinite loops if not converging strictly
        if num_iterations > 100: # Original was 1000, 100 is usually enough for k-means
            break
        codes = new_codes
    return centers, codes

class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.initialize_parameters()

    def initialize_parameters(self):
        # Kaiming uniform for weights is often a good default
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            # Standard deviation for bias initialization
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, adj: torch.Tensor, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        if x.size(0) == 0: # No nodes (centers) to convolve
             return torch.zeros(0, self.out_features, device=device, dtype=x.dtype)
        
        # Ensure float type for matrix multiplications
        y = torch.mm(x.float(), self.weight.float())
        output = torch.mm(adj.float(), y) # Adjacency matrix times transformed features
        
        if self.bias is not None:
            return output + self.bias.float() # Bias is already on device if model is .to(device)
        else:
            return output
# --- End of GRASP Specific Helper Functions ---


# --- Main GRASP Model Components ---
class GRASPLayer(nn.Module):
    def __init__(
        self,
        lab_dim: int, # Input feature dim for the backbone (e.g., from EHR data)
        demo_dim: int = 0, # Dimension of static demographic features
        hidden_dim: int = 128, # Hidden dimension for backbone and GRASP output
        cluster_num: int = 12, # Desired number of clusters
        dropout: float = 0.5, 
        block: str = "GRU", # Backbone type: "GRU", "LSTM", or "ConCare"
    ):
        super(GRASPLayer, self).__init__()

        self.lab_dim = lab_dim
        self.demo_dim = demo_dim
        self.hidden_dim = hidden_dim # This will be the output dim of GRASPLayer
        self.cluster_num = cluster_num # Configured number of clusters
        self.dropout_rate = dropout
        self.block = block

        # Initialize backbone model
        if self.block == "ConCare":
            # Assuming ConCareLayer's hidden_dim is its output patient embedding dimension
            self.backbone = ConCareLayer(
                lab_dim=lab_dim, 
                demo_dim=demo_dim, 
                hidden_dim=hidden_dim, # ConCare output dim should match GRASP hidden_dim
                # num_head, ff_hidden_dim, dropout are ConCare specific, use defaults or make configurable
                num_head=4, 
                ff_hidden_dim=hidden_dim * 2, # Example: d_ff is often 2-4x d_model
                dropout=0.1 # ConCare's internal dropout for its components
            )
        elif self.block in ["GRU", "LSTM"]:
            self.backbone = RNNLayer(
                input_size=lab_dim, 
                hidden_size=hidden_dim, # RNN output dim should match GRASP hidden_dim
                rnn_type=self.block, 
                num_layers=1, # Example: single layer RNN
                dropout=dropout, # This is dropout on RNN input features
                bidirectional=False # Example: uni-directional
            )
        else:
            raise ValueError(f"Unsupported block type: {self.block}")

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        
        # Linear layers for weighting patient embedding and cluster-enhanced embedding
        self.weight1 = nn.Linear(self.hidden_dim, 1)
        self.weight2 = nn.Linear(self.hidden_dim, 1)
        
        # Graph Convolutional Network layers for cluster prototypes
        self.GCN = GraphConvolution(self.hidden_dim, self.hidden_dim, bias=True)
        self.GCN_2 = GraphConvolution(self.hidden_dim, self.hidden_dim, bias=True)
        
        # Batch normalization for the final output embedding
        self.bn = nn.BatchNorm1d(self.hidden_dim)

    def sample_gumbel(self, shape: torch.Size, eps: float = 1e-20, device: Optional[torch.device] = None) -> torch.Tensor:
        # Ensure U is on the correct device. If shape is from a tensor, shape.device works.
        # Otherwise, explicitly pass device.
        target_device = shape.device if isinstance(shape, torch.Tensor) else device
        if target_device is None:
            raise ValueError("Device for Gumbel sampling not specified and cannot be inferred.")
        U = torch.rand(shape, device=target_device)
        return -torch.log(-torch.log(U + eps) + eps)

    def gumbel_softmax_sample(self, logits: torch.Tensor, temperature: float, device: torch.device) -> torch.Tensor:
        y = logits + self.sample_gumbel(logits.size(), device=device)
        return torch.softmax(y / temperature, dim=-1)

    def gumbel_softmax(self, logits: torch.Tensor, temperature: float, device: torch.device, 
                       num_effective_clusters: int, hard: bool = False) -> torch.Tensor:
        y = self.gumbel_softmax_sample(logits, temperature, device) # y is [B, num_effective_clusters]

        if not hard:
            return y # Shape is already [B, num_effective_clusters]
            # Original: return y.view(-1, self.cluster_num) - this self.cluster_num might be different from num_effective_clusters

        shape = y.size() # [B, num_effective_clusters]
        _, ind = y.max(dim=-1) # [B]
        y_hard = torch.zeros_like(y) # [B, num_effective_clusters]
        y_hard.scatter_(1, ind.view(-1, 1), 1) # Fill with 1 at max indices
        
        # Straight-through estimator
        y_hard = (y_hard - y).detach() + y
        return y_hard


    def forward(
        self,
        x: torch.tensor, # Dynamic features: [batch_size, sequence_len, lab_dim]
        static: Optional[torch.tensor] = None, # Static features: [batch_size, demo_dim]
        mask: Optional[torch.tensor] = None, # Mask for dynamic features: [batch_size, sequence_len]
    ) -> torch.tensor: # Output: [batch_size, self.hidden_dim]
        
        # 1. Get patient embedding from the backbone
        if self.block == "ConCare":
            # ConCareLayer returns (weighted_contexts, DeCov_loss)
            # weighted_contexts is the patient embedding [B, H]
            hidden_t, _ = self.backbone(x, static=static, mask=mask)
        else: # GRU or LSTM using RNNLayer
            # RNNLayer returns (all_outputs, last_step_output)
            # last_step_output is the patient embedding [B, H]
            _, hidden_t = self.backbone(x, mask=mask)
        
        current_batch_size = hidden_t.size(0)

        # Handle empty batch (e.g. if all sequences had zero length and RNNLayer returned zeros)
        if current_batch_size == 0:
            return torch.zeros(0, self.hidden_dim, device=x.device, dtype=hidden_t.dtype)
        
        # If any patient embedding is all NaN (e.g. from bad data or backbone issue),
        # GRASP cannot proceed. Return hidden_t as is.
        if torch.isnan(hidden_t).all(dim=1).any():
             # print("Warning: NaN patient embeddings detected from backbone. Skipping GRASP enhancement.")
             return hidden_t


        # --- GRASP Enhancement Logic ---
        # If batch size is too small for configured cluster_num, skip GRASP enhancement.
        if current_batch_size < self.cluster_num:
            # print(f"Warning: GRASPLayer - Batch size ({current_batch_size}) < cluster_num ({self.cluster_num}). "
            #       f"Skipping GRASP clustering for this batch.")
            # Apply BN even if skipping GRASP part, for consistency, if batch size allows.
            if current_batch_size > 1 or (current_batch_size == 1 and not self.bn.track_running_stats):
                return self.bn(hidden_t)
            return hidden_t
        
        effective_cluster_num = self.cluster_num

        # 2. Cluster patient embeddings to find prototypes (centers)
        centers, _ = cluster(hidden_t.detach(), effective_cluster_num, x.device) # Detach hidden_t for clustering

        if centers.size(0) == 0 or centers.size(0) < effective_cluster_num: # Clustering failed or produced too few centers
            # print(f"Warning: Clustering produced {centers.size(0)} centers, expected {effective_cluster_num}. Skipping GRASP enhancement.")
            if current_batch_size > 1 or (current_batch_size == 1 and not self.bn.track_running_stats):
                 return self.bn(hidden_t)
            return hidden_t

        # 3. Build adjacency matrix for cluster graph
        # For simplicity, use k-NN graph on cluster centers. Add self-loops.
        adj_mat_np = np.eye(effective_cluster_num) # Default to identity (no connections other than self)
        if effective_cluster_num > 1:
            # n_neighbors for knn_graph must be < number of samples (centers)
            n_neighbors_knn = min(effective_cluster_num - 1, 5) # Connect to up to 5 nearest
            if n_neighbors_knn > 0 :
                try:
                    A_mat_knn = kneighbors_graph(
                        centers.detach().cpu().numpy(), 
                        n_neighbors=n_neighbors_knn, 
                        mode="connectivity", 
                        include_self=False 
                    ).toarray()
                    # Make symmetric and add self-loops
                    adj_mat_np = np.maximum(A_mat_knn, A_mat_knn.T)
                    np.fill_diagonal(adj_mat_np, 1) # Ensure self-loops
                except Exception as e:
                    # print(f"Kneighbors_graph failed: {e}. Using identity adjacency matrix.")
                    adj_mat_np = np.eye(effective_cluster_num) # Fallback
        adj_mat = torch.tensor(adj_mat_np, dtype=torch.float, device=x.device)

        # 4. Assign patient embeddings to clusters (soft or hard assignment)
        # e_scores: similarity between patient embeddings and cluster centers [B, eff_cluster_num]
        e_scores = self.relu(torch.matmul(hidden_t, centers.transpose(0, 1))) 
        # scores: Gumbel-Softmax assignments [B, eff_cluster_num]
        scores = self.gumbel_softmax(e_scores, temperature=1.0, device=x.device, 
                                     num_effective_clusters=effective_cluster_num, hard=True)

        # 5. Enhance cluster prototypes using GCN
        # h_prime: enhanced cluster prototypes [eff_cluster_num, H]
        h_prime = self.relu(self.GCN(adj_mat, centers, x.device))
        h_prime = self.relu(self.GCN_2(adj_mat, h_prime, x.device))

        # 6. Create cluster-enhanced appendix for each patient
        # clu_appendix: weighted sum of enhanced prototypes based on patient scores [B, H]
        clu_appendix = torch.matmul(scores, h_prime)

        # 7. Combine original patient embedding and cluster-enhanced appendix
        gate1 = torch.sigmoid(self.weight1(clu_appendix))
        gate2 = torch.sigmoid(self.weight2(hidden_t))
        
        sum_gates = gate1 + gate2
        # Avoid division by zero if both gates are ~0 (sigmoid output is always > 0 unless input is -inf)
        sum_gates = torch.where(sum_gates == 0, torch.ones_like(sum_gates) * 1e-9, sum_gates)

        norm_gate1 = gate1 / sum_gates
        norm_gate2 = gate2 / sum_gates # Or 1.0 - norm_gate1 for strict sum-to-1

        final_h = norm_gate1 * clu_appendix + norm_gate2 * hidden_t
        
        # 8. Apply Batch Normalization
        # BN1d expects input of (N, C) or (N, C, L). Here, (Batch, Features)
        if final_h.size(0) > 1 : # BN1d with track_running_stats=True needs >1 sample
            out = self.bn(final_h)
        elif final_h.size(0) == 1 and not self.bn.track_running_stats: # Can apply if not tracking stats
            out = self.bn(final_h)
        else: # Batch size 1 and tracking stats, skip BN or use InstanceNorm
            out = final_h 
            
        return out

class GRASP(nn.Module):
    def __init__(
        self,
        lab_dim: int, # Input feature dimension for time-series data
        demo_dim: int = 0, # Dimension for static demographic data
        hidden_dim: int = 64, # Hidden dimension for GRASPLayer and final output per time step
        cluster_num: int = 12, # Number of clusters for GRASPLayer
        dropout: float = 0.5, # Dropout rate for GRASPLayer
        block: str = "GRU", # Backbone type: "GRU", "LSTM", or "ConCare"
        **kwargs # To catch any other model-specific args from config
    ):
        super(GRASP, self).__init__()
        self.lab_dim = lab_dim
        self.demo_dim = demo_dim
        self.hidden_dim = hidden_dim # Output dim for each time step's embedding

        self.grasp_encoder = GRASPLayer(
            lab_dim=lab_dim, 
            demo_dim=demo_dim, 
            hidden_dim=hidden_dim, 
            cluster_num=cluster_num, 
            dropout=dropout, 
            block=block
        )
    
    def forward(
        self,
        x: torch.tensor, # Dynamic features [batch_size, time_steps, lab_dim]
        static: Optional[torch.tensor] = None, # Static features [batch_size, demo_dim]
        mask: Optional[torch.tensor] = None, # Mask for dynamic features [batch_size, time_steps]
    ) -> torch.tensor: # Output: [batch_size, time_steps, self.hidden_dim]
        
        batch_size, time_steps, _ = x.size()
        
        # Store embeddings for each time step
        output_embeddings_over_time = []

        for t in range(time_steps):
            # For each time step t, use data up to and including t
            current_x_sequence = x[:, :t+1, :] # [B, t+1, lab_dim]
            
            current_mask_sequence = None
            if mask is not None:
                current_mask_sequence = mask[:, :t+1] # [B, t+1]
            
            # GRASPLayer processes the sequence up to 't+1' and returns a single embedding
            # representing the patient's state at time 't' (based on history up to t).
            # This embedding should be [batch_size, self.hidden_dim].
            embedding_at_t = self.grasp_encoder(
                current_x_sequence, 
                static, # Static features are constant over time
                current_mask_sequence
            )
            output_embeddings_over_time.append(embedding_at_t)
        
        # Stack the list of [B, H] tensors along a new dimension (dim=1) to get [B, T, H]
        if output_embeddings_over_time:
            final_output_sequence = torch.stack(output_embeddings_over_time, dim=1)
        else: # Should not happen if time_steps > 0
            final_output_sequence = torch.empty(batch_size, 0, self.hidden_dim, device=x.device, dtype=x.dtype)
            
        return final_output_sequence

# Example Usage (Illustrative)
if __name__ == '__main__':
    # Configuration
    bs = 8 # Batch size
    max_len = 15 # Max sequence length
    lab_dim_ehr = 50 # Number of lab features
    demo_dim_ehr = 5 # Number of demographic features
    
    hidden_dim_model = 128 # GRASP model hidden dimension
    cluster_num_grasp = 4 # Number of clusters (ensure bs >= cluster_num_grasp for GRASP part to run)
    
    # Create dummy data
    ehr_dynamic_data = torch.randn(bs, max_len, lab_dim_ehr)
    ehr_static_data = torch.randn(bs, demo_dim_ehr)
    # Simulate variable sequence lengths
    sequence_lengths = torch.randint(low=1, high=max_len + 1, size=(bs,))
    # sequence_lengths = torch.tensor([max_len, 7, 3, 10, max_len, 1, 5, 8]) # Example lengths
    # Ensure at least one batch has enough samples for clustering if testing that path
    # For this example, bs=8, cluster_num=4, so GRASP part should run.
    # If bs < cluster_num, GRASP enhancement is skipped.

    ehr_mask = generate_mask(sequence_lengths, max_len)

    print(f"Batch size: {bs}, Max seq len: {max_len}, Lab dim: {lab_dim_ehr}")
    print(f"Sequence lengths: {sequence_lengths}")
    print(f"Mask shape: {ehr_mask.shape}")
    print("-" * 30)

    # --- Test GRASP with RNN Backbone ---
    print("Testing GRASP with GRU Backbone...")
    grasp_model_gru = GRASP(
        lab_dim=lab_dim_ehr,
        demo_dim=demo_dim_ehr, # GRU/LSTM backbones in this setup don't use static, but GRASPLayer takes it
        hidden_dim=hidden_dim_model,
        cluster_num=cluster_num_grasp,
        dropout=0.1,
        block="GRU"
    )
    output_gru = grasp_model_gru(ehr_dynamic_data, ehr_static_data, ehr_mask)
    print(f"GRASP (GRU) output shape: {output_gru.shape}") # Expected: [bs, max_len, hidden_dim_model]
    if not torch.isnan(output_gru).any():
        print("GRASP (GRU) output contains no NaNs.")
    else:
        print("WARNING: GRASP (GRU) output contains NaNs!")
    print("-" * 30)

    # --- Test GRASP with ConCare Backbone ---
    print("Testing GRASP with ConCare Backbone...")
    grasp_model_concare = GRASP(
        lab_dim=lab_dim_ehr,
        demo_dim=demo_dim_ehr,
        hidden_dim=hidden_dim_model,
        cluster_num=cluster_num_grasp,
        dropout=0.1, # This dropout is for GRASPLayer's own components if any, not ConCare's internal
        block="ConCare"
    )
    # Ensure ConCareLayer's demo_dim matches what's passed if demo_dim_ehr > 0
    if demo_dim_ehr == 0: # If no static data, pass None
        ehr_static_data_for_concare = None
    else:
        ehr_static_data_for_concare = ehr_static_data

    output_concare = grasp_model_concare(ehr_dynamic_data, ehr_static_data_for_concare, ehr_mask)
    print(f"GRASP (ConCare) output shape: {output_concare.shape}") # Expected: [bs, max_len, hidden_dim_model]
    if not torch.isnan(output_concare).any():
        print("GRASP (ConCare) output contains no NaNs.")
    else:
        print("WARNING: GRASP (ConCare) output contains NaNs!")
    print("-" * 30)

    # Test with a small batch size to check the skip logic for GRASP enhancement
    print("Testing GRASP with small batch (skipping GRASP enhancement)...")
    bs_small = 2 # cluster_num_grasp is 4, so 2 < 4
    ehr_dynamic_small = torch.randn(bs_small, max_len, lab_dim_ehr)
    ehr_static_small = torch.randn(bs_small, demo_dim_ehr) if demo_dim_ehr > 0 else None
    lengths_small = torch.randint(low=1, high=max_len + 1, size=(bs_small,))
    mask_small = generate_mask(lengths_small, max_len)

    output_small_batch = grasp_model_gru(ehr_dynamic_small, ehr_static_small, mask_small)
    print(f"GRASP (GRU) small batch output shape: {output_small_batch.shape}")
    if not torch.isnan(output_small_batch).any():
        print("GRASP (GRU) small batch output contains no NaNs.")
    else:
        print("WARNING: GRASP (GRU) small batch output contains NaNs!")

