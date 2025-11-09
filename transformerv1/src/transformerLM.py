import torch, math, torch.nn as nn
from jaxtyping import Float, Int
from torch import Tensor
from einops import rearrange, einsum, reduce

from .rmsnorm import RMSNorm
from .swiglu import SiLU, SwiGLU, SwiGLUFFN  # 只用激活函数，权重自己建
from .rope import RoPE
from .utils import softmax, cross_entropy_loss
from .linear import Linear
from .attention import MultiheadSelfAttentionWithRope,MultiHeadAttention
from .embedding import Embedding


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model:int,
        num_heads:int,
        d_ff:int,
        max_seq_len:int,
        theta:float,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.attn = MultiheadSelfAttentionWithRope(d_model,num_heads,max_seq_len,theta,device,dtype)
        self.ln1 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ln2 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ffn = SwiGLUFFN(d_model,d_ff,device=device,dtype=dtype)

    def forward(
        self,
        x:Float[Tensor,"b s d"],
        token_positions: Int[Tensor,"b s"] | None=None
    ) -> Float[Tensor,"b s d"]:
        if token_positions is None:
            token_positions = torch.arange(x.size(1),device=x.device).expand(
                x.size(0),-1
            )
        x = x + self.attn(self.ln1(x),token_positions)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size:int,
        d_model:int,
        num_heads:int,
        d_ff:int,
        max_seq_len:int,
        theta:float,
        num_layers:int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.num_layers = num_layers
        self.device = device
        self.dtype = dtype
        self.layers = nn.ModuleList()

        param_dtype = (
            dtype
            if(
                dtype is not None and torch.is_floating_point(torch.tensor([],dtype=dtype))
            )
            else torch.float32
        )
        self.token_embeddings = Embedding(vocab_size,d_model,device=device,dtype=param_dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=max_seq_len,
                    theta=theta,
                    device=device,
                    dtype=param_dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model,device=device,dtype=param_dtype)
        self.lm_head = Linear(d_model,vocab_size,device=device,dtype=param_dtype)

    def forward(
        self,
        x:Float[Tensor,"b s d"],
        token_positions:Float[Tensor,"b s"] | None=None
    )-> Float[Tensor,"b s vocab"]:
        x = self.token_embeddings(x)
        if token_positions is None:
            token_positions = torch.arange(x.size(1), device=x.device).expand(
                x.size(0), -1
            )

        for layer in self.layers:
            x =layer(x,token_positions)
        x = self.ln_final(x)
        out = self.lm_head(x) 
        return out 
    
    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the lm_head parameters get subtracted.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.lm_head.weight.numel()

        return n_params
    
    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ):
        """
        Args:
            x: LongTensor of shape `(1, sequence_length,)` or `(sequence_length, )`.
                Input IDs to condition on when generating.
            max_new_tokens: int
                Maximum number of tokens to generate.
            temperature: float
                Temperature to use during generation.
            top_k: int
                If provided, only sample from the `top_k` vocab items (by probability).
            eos_token_id: int
                If provided, stop generation when we generate this ID.

        Returns: A LongTensor of shape (max_new_tokens,) with the generated model output.
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
            
        original_sequence_length = x.size(-1)
        for _ in range(max_new_tokens):
            # Take the last `context_length` tokens if the input is
            # beyond the model's context length
            x = x[:, -self.max_seq_len :] if x.size(1) > self.max_seq_len else x
            # Get the logits from the model
            logits = self.forward(x)
            # Take the logits for the next token
            next_token_logits = logits[:, -1]
            # apply temperature scaling
            temperature_scaled_next_token_logits = next_token_logits / temperature
            # If top-k is provided, take the tokens with the highest score
            if top_k:
                topk_values, _ = torch.topk(
                    temperature_scaled_next_token_logits,
                    min(top_k, temperature_scaled_next_token_logits.size(-1)),
                )
                # Get the score of the kth item that we kept---items with lower scores should be masked.
                threshold = topk_values[:, -1]
                topk_mask = temperature_scaled_next_token_logits < threshold
                temperature_scaled_next_token_logits.masked_fill(topk_mask, float("-inf"))
            next_token_probabilities = softmax(temperature_scaled_next_token_logits, dim=-1)
            next_token_id = torch.multinomial(next_token_probabilities, 1)
            # End generation if we see the EOS token ID
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
            x = torch.cat((x, next_token_id), dim=-1)
        new_token_ids = x[:, original_sequence_length:]
        return new_token_ids

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str):
        config_path = os.path.join(pretrained_model_path, "model_config.json")
        with open(config_path) as f:
            config = json.load(f)
        model = cls(**config)
        weights_path = os.path.join(pretrained_model_path, "model.pt")
        state_dict = torch.load(weights_path)

        # Remove _orig_mod. prefix that comes from serializing a compiled model
        unwanted_prefix = "_orig_mod."
        for k, _ in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        return model
    
class TransformerEncoderLayer(nn.Module):
    r"""TransformerEncoderLayer is made up of self-attn and feedforward network.
    This standard encoder layer is based on the paper "Attention Is All You Need".
    Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
    Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in
    Neural Information Processing Systems, pages 6000-6010. Users may modify or implement
    in a different way during application.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).

    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)
    """

    def __init__(
        self, 
        d_model:int, 
        nhead:int, 
        d_ff:int, 
        dropout=0.1, 
        device=None,
        dtype=None,
    ):
        super(TransformerEncoderLayer, self).__init__()
        self.attn = MultiHeadAttention(d_model, nhead,d_ff,device,dtype)
        self.ln1 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ln2 = RMSNorm(d_model,device=device,dtype=dtype)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(d_model,d_ff,device=device,dtype=dtype)

    def forward(
        self, 
        x:Float[Tensor,"b s d_model"],
        token_positions:Int[Tensor,"b s"],
        mask=None,
    ):
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequnce to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).

        Shape:
            see the docs in Transformer class.
        """
        x = x + self.dropout1(self.attn(self.ln1(x),self.ln1(x),self.ln1(x),token_positions,mask))
        x = x + self.dropout2(self.ffn(self.ln2(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    r"""TransformerDecoderLayer is made up of self-attn, multi-head-attn and feedforward network.
    This standard decoder layer is based on the paper "Attention Is All You Need".
    Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
    Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in
    Neural Information Processing Systems, pages 6000-6010. Users may modify or implement
    in a different way during application.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).

    Examples::
        >>> decoder_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8)
        >>> memory = torch.rand(10, 32, 512)
        >>> tgt = torch.rand(20, 32, 512)
        >>> out = decoder_layer(tgt, memory)
    """

    def __init__(
        self, 
        d_model:int, 
        nhead:int, 
        d_ff:int, 
        max_seq_len:int,
        dropout=0.1, 
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, nhead,d_ff,device,dtype)
        self.enc_dec_attn = MultiHeadAttention(d_model, nhead,d_ff,device,dtype)
        # Implementation of Feedforward model
        self.ln1 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ln2 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ln3 = RMSNorm(d_model,device=device,dtype=dtype)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(d_model,d_ff,device=device,dtype=dtype)

    def forward(
        self, 
        dec, 
        enc, 
        dec_mask=None, 
        enc_mask=None,
    ):
        x = dec
        x = x + self.dropout1(self.attn(self.ln1(dec),self.ln1(dec),self.ln1(dec),dec_mask))
        if enc is not None:
            x = x + self.dropout2(self.enc_dec_attn(self.ln2(x),self.ln2(enc),self.ln2(enc)),enc_mask)
        x = x + self.dropout3(self.ffn(self.ln3(x)))
        return x
