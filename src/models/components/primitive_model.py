import torch
import torch.nn.functional as F

from src.sketch_handlers.constants import PrimitiveToken, PrimitiveAttrToken, PRIMITIVE_VAL_OFFSET


class RotaryEmbedding(torch.nn.Module):
    """Rotary position embedding: cos / sin tables of shape [max_seq_len, head_dim]."""

    def __init__(self, head_dim: int, base: float = 10_000, max_seq_len: int = 8192):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        # Tables are built once here, not per call: torch.compile cannot trace a cache
        # that the forward mutates.
        angles = torch.outer(torch.arange(max_seq_len, dtype=inv_freq.dtype), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:seq_len], self.sin[:seq_len]


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [B, L, H, D] by the per-position angles in cos / sin [L, D]."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


class FP32LayerNorm(torch.nn.Module):
    """Bias-free LayerNorm that normalizes in float32 even inside a bf16 autocast region."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), x.shape[-1:])
        return x * self.weight


class EncoderBlock(torch.nn.Module):
    """Pre-norm transformer block: rotary self-attention, then a GELU MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.norm1 = FP32LayerNorm(dim)
        self.attn_qkv = torch.nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = torch.nn.Linear(dim, dim, bias=False)
        self.norm2 = FP32LayerNorm(dim)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(dim, mlp_ratio * dim),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(mlp_ratio * dim, dim),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape[0], x.shape[1]
        qkv = self.attn_qkv(self.norm1(x)).view(batch_size, seq_len, 3, self.num_heads, -1)
        q, k, v = qkv.unbind(dim=2)
        with torch.amp.autocast("cuda", enabled=False):
            cos, sin = cos.to(qkv.dtype), sin.to(qkv.dtype)
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = self.attn_out(attn.transpose(1, 2).reshape(batch_size, seq_len, -1))
        x = x + F.dropout(attn, p=self.dropout, training=self.training)
        return x + F.dropout(self.mlp(self.norm2(x)), p=self.dropout, training=self.training)


class PrimitiveModel(torch.nn.Module):
    def __init__(
        self,
        num_bins: int,
        max_token_length: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0,
    ):
        super().__init__()

        # Embeddings
        # Value embeddings
        num_val_embeddings = PRIMITIVE_VAL_OFFSET + num_bins + 2  # 2 -> isConstruction
        self.val_embed = torch.nn.Embedding(num_val_embeddings, embed_dim, padding_idx=PrimitiveToken.Pad)

        # Coordinate embeddings (use PrimitiveParamToken size for semantic param types)
        num_attr_embeddings = len(PrimitiveAttrToken)
        self.attr_embed = torch.nn.Embedding(num_attr_embeddings, embed_dim, padding_idx=PrimitiveAttrToken.Pad)

        # Position embeddings
        # NOTE: num_pos_embedding is redundantly large, but it's fine
        num_pos_embeddings = max_token_length // 2
        self.pos_embed = torch.nn.Embedding(num_pos_embeddings, embed_dim, padding_idx=PrimitiveToken.Pad)

        # Rotary
        self.rotary_emb = RotaryEmbedding(embed_dim // num_heads)

        # Transformer Blocks
        self.blocks = torch.nn.ModuleList([
            EncoderBlock(embed_dim, num_heads, dropout=dropout) for _ in range(num_layers)
        ])

        # Final Norm
        self.norm = FP32LayerNorm(embed_dim)

    def forward(self, src: dict[str, torch.Tensor]) -> torch.Tensor:
        # Embed
        val_embeddings = self.val_embed(src['p_val'])
        attr_embeddings = self.attr_embed(src['p_attr'])
        pos_embeddings = self.pos_embed(src['p_pos'])
        x = val_embeddings + attr_embeddings + pos_embeddings

        # Rotary
        cos, sin = self.rotary_emb(x.shape[1])

        # Blocks run in bfloat16; the norms stay in float32.
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for block in self.blocks:
                x = block(x, cos, sin)
            x = self.norm(x)

        return x
