"""GPT-2 style decoder-only transformer."""

import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    seq_len: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    dropout: float = 0.0
    pos: str = "learned"  # "learned" (GPT-2) or "rope"
    rope_base: float = 10000.0
    norm: str = "layer"  # "layer" (GPT-2) or "rms"
    bias: bool = True  # biases in linear layers and LayerNorm
    mlp: str = "gelu"  # "gelu" (GPT-2) or "swiglu"
    n_kv_head: int | None = None  # key/value heads, shared by groups of query heads (GQA)
    doc_mask: bool = False  # attention stays inside each document of a packed sequence
    eos_id: int = 1  # the token that opens each document, for doc_mask

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head


PRESETS = {
    "xs": dict(n_layer=4, n_head=4, d_model=256),
    "s": dict(n_layer=6, n_head=6, d_model=384),
    "m": dict(n_layer=12, n_head=12, d_model=768),
    "l": dict(n_layer=24, n_head=16, d_model=1024),
    "gpt2": dict(n_layer=12, n_head=12, d_model=768, vocab_size=50257),
}


class KVCache:
    """Keys and values of past tokens for every layer, filled during generation."""

    def __init__(self, cfg: GPTConfig, batch_size: int, max_len: int, device, dtype):
        shape = (cfg.n_layer, batch_size, cfg.kv_heads, max_len, cfg.d_model // cfg.n_head)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0  # number of tokens already cached, advanced by GPT.forward

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        end = self.pos + k.size(2)
        if end > self.k.size(3):
            raise ValueError(f"KV cache full: {end} tokens, capacity {self.k.size(3)}")
        self.k[layer, :, :, self.pos : end] = k
        self.v[layer, :, :, self.pos : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]


def rope_tables(cfg: GPTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of the angle pos * theta_i, shape (seq_len, head_dim / 2)."""
    head_dim = cfg.d_model // cfg.n_head
    theta = cfg.rope_base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(cfg.seq_len, dtype=torch.float64), theta)
    return angles.cos().float(), angles.sin().float()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotates each pair of coordinates (i, i + head_dim/2) of x by its angle."""
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


class RMSNorm(nn.Module):
    """x / rms(x) * weight, without the mean subtraction and shift of LayerNorm."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In float32, like LayerNorm under autocast.
        y = F.rms_norm(x.float(), (x.size(-1),), self.weight.float(), self.eps)
        return y.type_as(x)


def make_norm(cfg: GPTConfig) -> nn.Module:
    if cfg.norm == "layer":
        return nn.LayerNorm(cfg.d_model, bias=cfg.bias)
    if cfg.norm == "rms":
        return RMSNorm(cfg.d_model)
    raise ValueError(f"unknown norm {cfg.norm!r}")


_flex = None
# Below this many queries FlexAttention uses a decoding kernel that only takes GQA groups
# of a power of two, and the S model has 3 query heads per kv head.
FLEX_MIN_LEN = 128


def flex_attention(q, k, v, **kwargs):
    """FlexAttention, compiled once on CUDA so that it runs as a fused kernel even in an
    eager model. Elsewhere the eager version, slow but exact, for tests."""
    global _flex
    from torch.nn.attention.flex_attention import flex_attention as fa

    if not q.is_cuda:
        return fa(q, k, v, **kwargs)
    if _flex is None:
        _flex = torch.compile(fa, dynamic=False)
    return _flex(q, k, v, **kwargs)


def document_mask(idx: torch.Tensor, eos_id: int, flex: bool | None = None):
    """Causal mask restricted to the document of each token. eos opens a new document,
    as at the start of a generation prompt. A FlexAttention BlockMask on CUDA, which skips
    the blocks that are fully masked, and a dense (B, 1, T, T) boolean mask elsewhere.
    Short sequences, like the prompts of the recall probe, also get the dense mask."""
    docs = (idx == eos_id).cumsum(dim=1)
    B, T = idx.shape
    if flex if flex is not None else (idx.is_cuda and T >= FLEX_MIN_LEN):
        from torch.nn.attention.flex_attention import create_block_mask

        def same_doc(b, h, q, k):
            return (q >= k) & (docs[b, q] == docs[b, k])

        return create_block_mask(same_doc, B, None, T, T, device=idx.device)
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    return ((docs[:, :, None] == docs[:, None, :]) & causal)[:, None]


def attend(q, k, v, offset: int, dropout: float = 0.0, mask=None) -> torch.Tensor:
    """Causal attention where query i sits at absolute position offset + i.
    k and v may have fewer heads than q: query head i reads kv head i // group.
    mask, from document_mask, replaces the plain causal mask."""
    gqa = k.size(1) != q.size(1)
    if mask is not None:
        assert offset == 0 and dropout == 0.0, "document masks are for training and evaluation"
        if isinstance(mask, torch.Tensor):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        return flex_attention(q, k, v, block_mask=mask, enable_gqa=gqa)
    sdpa = F.scaled_dot_product_attention
    if gqa:
        sdpa = partial(sdpa, enable_gqa=True)
    if q.size(2) == 1:
        return sdpa(q, k, v)
    if offset == 0:
        return sdpa(q, k, v, is_causal=True, dropout_p=dropout)
    # is_causal aligns the mask top-left, which is wrong once keys are cached.
    mask = torch.ones(q.size(2), k.size(2), dtype=torch.bool, device=q.device)
    return sdpa(q, k, v, attn_mask=mask.tril(diagonal=offset))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        if cfg.n_head % cfg.kv_heads:
            raise ValueError(f"n_head {cfg.n_head} is not a multiple of n_kv_head {cfg.kv_heads}")
        self.layer_idx = layer_idx
        self.n_head, self.n_kv_head = cfg.n_head, cfg.kv_heads
        self.dropout = cfg.dropout
        kv_dim = cfg.kv_heads * (cfg.d_model // cfg.n_head)
        self.split = (cfg.d_model, kv_dim, kv_dim)
        self.qkv = nn.Linear(cfg.d_model, sum(self.split), bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(
        self, x: torch.Tensor, cache: KVCache | None = None, rope=None, mask=None
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.split, dim=2)
        # (B, T, heads * head_dim) -> (B, heads, T, head_dim), with fewer heads for k and v in GQA
        q = q.view(B, T, self.n_head, -1).transpose(1, 2)
        k, v = (t.view(B, T, self.n_kv_head, -1).transpose(1, 2) for t in (k, v))
        if rope is not None:
            # Keys are rotated before they enter the cache, so they are never touched again.
            q, k = rotate(q, *rope), rotate(k, *rope)
        offset = 0
        if cache is not None:
            offset = cache.pos
            k, v = cache.update(self.layer_idx, k, v)
        y = attend(q, k, v, offset, self.dropout if self.training else 0.0, mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


def swiglu_hidden(d_model: int) -> int:
    """8d/3 keeps the parameters of a 4d GELU MLP with three matrices instead of two.
    Rounded up to a multiple of 64 for the matmul kernels."""
    return 64 * math.ceil(8 * d_model / 3 / 64)


class SwiGLU(nn.Module):
    """proj(silu(x W_gate) * x W_up), with W_gate and W_up in one matmul."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = swiglu_hidden(cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, 2 * hidden, bias=cfg.bias)
        self.proj = nn.Linear(hidden, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc(x).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * up)


def make_mlp(cfg: GPTConfig) -> nn.Module:
    if cfg.mlp == "gelu":
        return MLP(cfg)
    if cfg.mlp == "swiglu":
        return SwiGLU(cfg)
    raise ValueError(f"unknown mlp {cfg.mlp!r}")


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln2 = make_norm(cfg)
        self.mlp = make_mlp(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, cache: KVCache | None = None, rope=None, mask=None
    ) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), cache, rope, mask))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos == "learned":
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        elif cfg.pos == "rope":
            self.pos_emb = None
            cos, sin = rope_tables(cfg)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            raise ValueError(f"unknown position encoding {cfg.pos!r}")
        if cfg.doc_mask and cfg.pos != "rope":
            # Learned positions would see each document start at an arbitrary position.
            raise ValueError("doc_mask needs pos='rope'")
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)
        # Projections that write into the residual stream are scaled down,
        # since each block adds two of them.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "GPT":
        return cls(GPTConfig(**{**PRESETS[name], **overrides}))

    @classmethod
    def from_checkpoint(cls, path, device="cpu", **overrides) -> "GPT":
        """overrides can change seq_len of a RoPE model, which has no position table."""
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(GPTConfig(**{**ckpt["config"], **overrides})).to(device)
        model.load_state_dict(ckpt["model"])
        return model

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights counted once
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def block_matrices(self) -> list[tuple[nn.Parameter, tuple[int, ...]]]:
        """The 2D weights inside the blocks, each with the row sizes of the matrices fused
        in it: q, k and v in the attention input, gate and up in the SwiGLU input."""
        out = []
        for block in self.blocks:
            attn, mlp = block.attn, block.mlp
            hidden = mlp.proj.weight.size(1)
            fc_parts = (hidden, hidden) if isinstance(mlp, SwiGLU) else (hidden,)
            for weight, parts in (
                (attn.qkv.weight, attn.split),
                (attn.proj.weight, (attn.proj.weight.size(0),)),
                (mlp.fc.weight, fc_parts),
                (mlp.proj.weight, (mlp.proj.weight.size(0),)),
            ):
                assert sum(parts) == weight.size(0)
                out.append((weight, tuple(parts)))
        return out

    def make_cache(self, batch_size: int, max_len: int | None = None) -> KVCache:
        p = self.tok_emb.weight
        return KVCache(self.cfg, batch_size, max_len or self.cfg.seq_len, p.device, p.dtype)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        start = cache.pos if cache is not None else 0
        end = start + idx.size(1)
        assert end <= self.cfg.seq_len, f"position {end} beyond max {self.cfg.seq_len}"
        x = self.tok_emb(idx)
        rope = None
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(start, end, device=idx.device))
        else:
            rope = self.rope_cos[start:end], self.rope_sin[start:end]
        x = self.drop(x)
        mask = None
        if self.cfg.doc_mask and cache is None:
            # With a cache the model generates, and a prompt is a single document.
            mask = document_mask(idx, self.cfg.eos_id)
        for block in self.blocks:
            x = block(x, cache, rope, mask)
        if cache is not None:
            cache.pos = end
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        return logits, loss
