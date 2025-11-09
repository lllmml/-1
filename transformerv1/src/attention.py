import torch
import torch.nn as nn
from einops import rearrange, einsum, reduce
from torch import Tensor
from jaxtyping import Float,Int
import math

from .linear   import Linear
from .rope     import RoPE
from .utils  import softmax

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys d_k"],
        V: Float[Tensor, " ... values d_v"],
        mask: Float[Tensor, " ... queries keys"] | None = None,
    )->Float[Tensor, "... queries d_k"]:
        Q_K = einsum(Q,K,
        "... queries d_k, ... keys d_k -> ... queries keys"
        ) / math.sqrt(Q.shape[-1])
        if mask is not None:
            Q_K = Q_K.masked_fill(~mask,float("-inf"))
        attention = torch.softmax(Q_K,dim=-1)
        out = einsum(attention,V,
        "... queries keys, ... keys d_v -> ... queries d_v"
                     )
        return out

class MultiheadSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()

    
    def forward(
        self,
        d_model:int,
        num_heads:int,
        q_proj_weight: Float[Tensor, " d_k d_in"],
        k_proj_weight: Float[Tensor, " d_k d_in"],
        v_proj_weight: Float[Tensor, " d_v d_in"],
        o_proj_weight: Float[Tensor, " d_model d_v"],
        in_features: Float[Tensor," ... seq_len d_in"]
    )-> Float[Tensor," ... seq_len d_out"]:
        
        d_h = d_model // num_heads 
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        seq_len = in_features.shape[-2]
        Q = einsum(in_features,q_proj_weight,
        "... s d_in, d_model d_in -> ... s d_model"
                   )
        K = einsum(in_features,k_proj_weight,
        "... s d_in, d_model d_in -> ... s d_model"
                   )
        V = einsum(in_features,v_proj_weight,
        "... s d_in, d_model d_in -> ... s d_model"
                   )
        Q = rearrange(
            Q,
            "... s (h d) -> ... h s d",
            h=num_heads
        )
        K = rearrange(
            K,
            "... s (h d) -> ... h s d",
            h=num_heads
        )
        V = rearrange(
            V,
            "... s (h d) -> ... h s d",
            h=num_heads
        )
        scale = 1.0 /math.sqrt(d_h)
        Q_K = einsum(
            Q,
            K,
            "... h q d, ... h k d-> ... h q k"
        ) * scale
        casual_mask = torch.triu(
            torch.ones(seq_len,seq_len,dtype=torch.bool,device=Q.device),
            diagonal=1
        )
        Q_K = Q_K.masked_fill(casual_mask,float("-inf"))
        att_weight = Q_K.softmax(dim=-1)
        o = einsum(
            att_weight,
            V,
            "... h q k, ... h k d -> ... h q d"
        )
        o = rearrange(
            o,
            "... h s d -> ... s (h d)"
        )
        out = einsum(
            o,
            o_proj_weight,
            "... s d_out, d_model d_out -> ... s d_model"
        )
        return out
        
class MultiheadSelfAttentionWithRope(nn.Module):
    def __init__(
        self,
        d_model:int,
        num_heads:int,
        max_seq_len:int,
        theta:float,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model,d_model,device,dtype)
        self.k_proj = Linear(d_model,d_model,device,dtype)
        self.v_proj = Linear(d_model,d_model,device,dtype)
        self.output_proj = Linear(d_model,d_model,device,dtype)
        self.rope = RoPE(theta,self.head_dim,max_seq_len,device,dtype)

    def forward(
        self,
        x:Float[Tensor,"b s d_model"],
        token_positions:Int[Tensor,"b s"],
    ) -> Float[Tensor, "b s d_model"]:
        b,s,_ = x.shape
        h,d = self.num_heads,self.head_dim 
        Q = rearrange(
            self.q_proj(x),
            "... s (h d) -> ... h s d",
            h=h,d=d
        )
        K = rearrange(
            self.k_proj(x),
            "... s (h d) -> ... h s d",
            h=h,d=d
        )
        V = rearrange(
            self.v_proj(x),
            "... s (h d) -> ... h s d",
            h=h,d=d
        )
        Q = self.rope(Q,token_positions)
        K = self.rope(K,token_positions)

        Q_K = einsum(
            Q,K,
            "... h q d, ... h k d -> ... h q k"
        ) / math.sqrt(d)
        casual_mask=torch.triu(
            torch.ones(s,s,dtype=torch.bool,device=x.device),
            diagonal=1
        )
        Q_K = Q_K.masked_fill(casual_mask,float("-inf"))
        att_logit = softmax(Q_K,dim=-1)
        o = einsum(
            att_logit,V,
            "... h q k, ... h k v -> ... h q v"
        )
        o = rearrange(
            o,
            "... h q v -> ... q (h v)"
        )
        out = self.output_proj(o)
        return out
            
class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model:int,
        num_heads:int,
        device=None,
        dtype=None,
        ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model,d_model,device,dtype)
        self.k_proj = Linear(d_model,d_model,device,dtype)
        self.v_proj = Linear(d_model,d_model,device,dtype)
        self.output_proj = Linear(d_model,d_model,device,dtype)

    def forward(
        self,
        q:Float[Tensor,"b s d_model"],
        k:Float[Tensor,"b s d_model"],
        v:Float[Tensor,"b s d_model"],
        token_positions:Int[Tensor,"b s"],
        mask=None,
    ) -> Float[Tensor, "b s d_model"]:
        d_dim = k.shape[-1]
        h,d = self.num_heads,self.head_dim
        Q = rearrange(
            self.q_proj(q),
            "... s (h d) -> ... h s d",
            h=h
        )
        K = rearrange(
            self.k_proj(k),
            "... s (h d) -> ... h s d",
            h=h
        )
        V = rearrange(
            self.v_proj(v),
            "... s (h d) -> ... h s d",
            h=h
        )
        Q_K = einsum(
            Q,
            K,
            "... h q d , ... h k d -> ... h q k"
        ) / math.sqrt(d_dim)        
        Q_K = Q_K.masked_fill(mask,float("-inf"))
        att_logit = softmax(Q_K,dim=-1)
        o = einsum(
            att_logit,
            V,
            "... h q k , ... h k d -> ... h q d"
        )
        o = rearrange(
            o,
            "... h q d -> ... q (h d)"
        )
        out = self.output_proj(o)
        return out 


        
        
        