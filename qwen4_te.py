"""EXPERIMENTAL Qwen4-MoE (Qwen4-35B-A3B) text encoder for ComfyUI.

Written the way comfy/text_encoders/* models are (comfy.ops, MixedPrecisionOps,
MoEExperts + moe_experts_forward, SD1ClipModel / SDClipModel wrappers) and reusing
ComfyUI's Qwen3.5 building blocks, so the bf16 checkpoint can be loaded as a CLIP
for GPTQ calibration (TE converter: calib_clip) and the quantized file can be
loaded back to measure / use it. Encoding only (no generation, no KV cache, no
vision tower, no MTP head).

Reference: transformers/models/qwen4_moe/modeling_qwen4_moe.py.
  * 40 layers: 3 x (Gated DeltaNet -> MoE) + 1 x (QSA gated attention -> MoE), x10
  * MoE: 256 experts, top-8 softmax routing (normalised), + 1 sigmoid-gated shared expert
  * gated residual "hyper-connections": 4 residual streams, low-rank input mixer
  * PLE at layer 2: hashed bi/tri-gram embeddings (~20B params, 128 row shards)
    gated into every stream + dilated depthwise conv
  * DeltaNet output norm uses a sigmoid gate (output_gate_type = "sigmoid")
  * QSA indexer: only changes anything beyond indexer_budget (2048) tokens
  * no final norm: the hyper_connection_mixer output is the last hidden state
Checkpoint key map: "model.language_model.X" -> "model.X"; bare expert banks
"...experts.gate_up_proj" -> "...experts.gate_up_proj.weight"; vision / mtp / lm_head
are not used and are dropped.
"""

import logging
import math
import numbers
import os
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.sd
import comfy.utils
import folder_paths
from comfy import sd1_clip
from comfy.ldm.modules.attention import optimized_attention_for_device
from comfy.text_encoders.llama import (MLP, RMSNorm, BaseLlama, BaseGenerate, generate_dtype, moe_experts_forward,
                                       penalty_active, precompute_freqs_cis)
from comfy.text_encoders.qwen35 import (GatedAttention, GatedDeltaNet, Qwen35ImageTokenizer, Qwen35VisionModel,
                                        apply_partial_rope, torch_chunk_gated_delta_rule)
try:
    from comfy.text_encoders.token_stream import report_generated_tokens
except Exception:  # older ComfyUI
    def report_generated_tokens(ids):
        return None
import comfy.text_encoders.qwen_vl

from .grouped_quant import shard_paths


def _qwen4_layer_types(n, interval=4):
    return [("full_attention" if (i + 1) % interval == 0 else "linear_attention") for i in range(n)]


@dataclass
class Qwen4MoeConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    conv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    mrope_section: list = field(default_factory=lambda: [11, 11, 10])
    layer_types: list = field(default_factory=lambda: _qwen4_layer_types(40))
    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    # gated residual (hyper-connections)
    hc_count: int = 4
    hc_lowrank: int = 256
    # PLE / n-gram embeddings
    ple_layer_ids: list = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: int = 248044
    # QSA indexer
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    # what the shared ComfyUI blocks read
    rms_norm_add: bool = True
    qkv_bias: bool = False
    mlp_activation: str = "silu"
    intermediate_size: int = 512
    transformer_type: str = "qwen4_moe"
    stop_tokens: list = field(default_factory=lambda: [248044, 248046])
    lm_head: bool = True
    vision: bool = False
    ple_debug: str = "normal"   # normal | off | shards_lexicographic (diagnostics)
    image_token_id: int = 248056
    video_token_id: int = 248057


# Qwen4MoeVisionConfig (config.json vision_config) — the same tower as ComfyUI's Qwen3.5-9B/27B one:
# axial 2D RoPE on half the head dim per axis, bilinear (align_corners) learned position grid,
# LayerNorm -> 2x2 patch merger (no post-shuffle norm), GELU-tanh MLP, bidirectional attention per frame.
QWEN4_VISION = dict(hidden_size=1152, num_heads=16, intermediate_size=4304, depth=27, patch_size=16,
                    temporal_patch_size=2, in_channels=3, spatial_merge_size=2, num_position_embeddings=2304,
                    out_hidden_size=2048)
# preprocessor_config.json: shortest_edge / longest_edge are pixel-count bounds
QWEN4_IMAGE_MIN_PIXELS, QWEN4_IMAGE_MAX_PIXELS = 65536, 16777216


# ---------------------------------------------------------------- norms

class GroupRMSNorm(nn.Module):
    """RMSNorm over groups of `group` channels, (1 + weight) scaling (Qwen4MoeTextRMSNorm(group_size=...))."""

    def __init__(self, dim, group, eps=1e-6, device=None, dtype=None):
        super().__init__()
        self.group, self.eps = group, eps
        self.weight = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))

    def forward(self, x):
        xf = x.float()
        xg = xf.unflatten(-1, (-1, self.group))
        xg = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.eps)
        w = comfy.model_management.cast_to(self.weight, dtype=torch.float32, device=x.device)
        return (xg.flatten(-2) * (1.0 + w)).to(x.dtype)


class SigmoidRMSNormGated(RMSNorm):
    """Qwen4 DeltaNet output norm: RMSNorm(weight) * sigmoid(gate)."""

    def forward(self, x, gate):
        return super().forward(x) * torch.sigmoid(gate.to(x.dtype))


# ---------------------------------------------------------------- attention / linear attention

class Qwen4GatedDeltaNet(GatedDeltaNet):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__(config, device=device, dtype=dtype, ops=ops)
        if (config.output_gate_type or config.mlp_activation) == "sigmoid":
            self.norm = SigmoidRMSNormGated(self.value_head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)

    def forward_cached(self, x, c):
        """Generation: carries the conv state and the recurrent (delta-rule) state in dict c."""
        b, s, _ = x.shape
        proj = self.in_proj_qkv(x)
        z = self.in_proj_z(x)
        beta = self.in_proj_b(x).sigmoid()
        a = self.in_proj_a(x)
        k = self.conv_kernel_size
        mixed = proj.transpose(1, 2)                                   # [B, C, S]
        prev = c.get("conv")
        if prev is None:
            prev = mixed.new_zeros(b, mixed.shape[1], k - 1)
        full = torch.cat([prev.to(mixed.dtype), mixed], dim=-1)
        c["conv"] = full[..., -(k - 1):].detach()
        mixed = F.silu(self.conv1d(full)[..., k - 1:k - 1 + s]).transpose(1, 2)
        q, kk, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        g_decay = -comfy.model_management.cast_to_device(self.A_log, x.device, torch.float32).exp()
        dt_bias = comfy.model_management.cast_to_device(self.dt_bias, x.device, torch.float32)
        g = g_decay * F.softplus(a.float() + dt_bias)                  # [B, S, Hv]
        q = q.reshape(b, s, self.num_key_heads, self.key_head_dim)
        kk = kk.reshape(b, s, self.num_key_heads, self.key_head_dim)
        v = v.reshape(b, s, self.num_value_heads, self.value_head_dim)
        if self.num_value_heads != self.num_key_heads:
            rep = self.num_value_heads // self.num_key_heads
            q, kk = q.repeat_interleave(rep, dim=2), kk.repeat_interleave(rep, dim=2)
        state = c.get("rec")
        if s == 1 and state is not None:
            qn = F.normalize(q[:, 0].float(), dim=-1) * (self.key_head_dim ** -0.5)   # [B, H, dk]
            kn = F.normalize(kk[:, 0].float(), dim=-1)
            state = state * g[:, 0].exp()[..., None, None]                            # [B, H, dk, dv]
            kv_mem = (state * kn[..., None]).sum(-2)
            delta = (v[:, 0].float() - kv_mem) * beta[:, 0].float()[..., None]
            state = state + kn[..., None] * delta[..., None, :]
            core = (state * qn[..., None]).sum(-2)[:, None].to(x.dtype)               # [B, 1, H, dv]
        else:
            core, state = torch_chunk_gated_delta_rule(q, kk, v, g=g, beta=beta, initial_state=state,
                                                       output_final_state=True)
        c["rec"] = state
        core = self.norm(core.reshape(-1, self.value_head_dim), z.reshape(-1, self.value_head_dim))
        return self.out_proj(core.reshape(b, s, -1))


def _rope_cos_sin(positions, dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    f = positions.float().unsqueeze(-1) * inv
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


def _rope_partial(x, cos, sin):
    d = cos.shape[-1]
    xr, xp = x[..., :d], x[..., d:]
    x1, x2 = xr[..., : d // 2], xr[..., d // 2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return torch.cat((xr * cos + rot * sin, xp), dim=-1)


class Qwen4QSAIndexer(nn.Module):
    """Qwen Sparse Attention token selection. Every query keeps the top
    budget/compress_ratio blocks of 4 mean-pooled keys (+ its incomplete tail block);
    with <= budget visible tokens that is everything, so short prompts are exact."""

    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.n_heads, self.kv_heads = config.indexer_n_heads, config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.budget, self.ratio = config.indexer_budget, config.indexer_compress_ratio
        self.block_topk = self.budget // self.ratio
        self.rotary_dim = int(config.head_dim * config.partial_rotary_factor)
        self.theta = config.rope_theta
        self.index_qk_proj = ops.Linear(config.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim,
                                        bias=False, device=device, dtype=dtype)
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, add=True, device=device, dtype=dtype)

    def selection(self, x, positions):
        """x [B, S, H], positions [S] -> bool [B, 1, S, S] (True = may attend) or None (all)."""
        b, s, _ = x.shape
        if s <= self.budget:
            return None
        qk = self.index_qk_proj(x)
        q, k = qk.split((self.n_heads * self.head_dim, self.kv_heads * self.head_dim), dim=-1)
        q = self.q_layernorm(q.view(b, s, self.n_heads, self.head_dim))
        cos, sin = _rope_cos_sin(positions, self.rotary_dim, self.theta, x.device)
        q = _rope_partial(q.float(), cos[None, :, None], sin[None, :, None])
        nb = s // self.ratio
        blocks = k.view(b, s, self.head_dim)[:, : nb * self.ratio].float().view(b, nb, self.ratio, self.head_dim).mean(2)
        blocks = self.k_layernorm(blocks.to(k.dtype)).float()
        starts = torch.arange(nb, device=x.device) * self.ratio
        blocks = _rope_partial(blocks, cos[starts][None], sin[starts][None])
        scores = torch.relu(torch.einsum("bshd,bnd->bsnh", q, blocks)).sum(-1) / math.sqrt(self.head_dim)
        t = torch.arange(s, device=x.device)
        complete = (t + 1) // self.ratio                                    # complete blocks visible to query t
        valid = torch.arange(nb, device=x.device)[None, :] < complete[:, None]   # [S, nb]
        scores = scores.masked_fill(~valid[None], float("-inf"))
        kk = min(self.block_topk, nb)
        top = scores.topk(kk, dim=-1).indices                                # [B, S, kk]
        chosen = torch.zeros((b, s, nb), dtype=torch.bool, device=x.device)
        chosen.scatter_(-1, top, True)
        chosen &= valid[None]
        tok_sel = chosen.repeat_interleave(self.ratio, dim=-1)              # [B, S, nb*ratio]
        sel = torch.zeros((b, s, s), dtype=torch.bool, device=x.device)
        sel[:, :, : nb * self.ratio] = tok_sel
        tail = (t[None, :] >= (complete * self.ratio)[:, None]) & (t[None, :] <= t[:, None])  # incomplete tail block
        sel |= tail[None]
        return sel.unsqueeze(1)


_WARNED = {}


class Qwen4Attention(GatedAttention):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__(config, device=device, dtype=dtype, ops=ops)
        self.indexer = Qwen4QSAIndexer(config, device=device, dtype=dtype, ops=ops)
        self._warned_long = False

    def forward_cached(self, x, freqs_cis, mask, c):
        """Generation: plain concatenating KV cache in dict c (SDPA)."""
        b, s, _ = x.shape
        qg = self.q_proj(x).view(b, s, self.num_heads, self.head_dim * 2)
        xq, gate = qg[..., :self.head_dim], qg[..., self.head_dim:]
        gate = gate.reshape(b, s, -1)
        xk = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim)
        xv = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim)
        xq = self.q_norm(xq).transpose(1, 2)
        xk = self.k_norm(xk).transpose(1, 2)
        xv = xv.transpose(1, 2)
        xq, xk = apply_partial_rope(xq, xk, freqs_cis, self.rotary_dim)
        if "k" in c:
            xk = torch.cat([c["k"], xk.to(c["k"].dtype)], dim=2)
            xv = torch.cat([c["v"], xv.to(c["v"].dtype)], dim=2)
        c["k"], c["v"] = xk, xv
        if xk.shape[2] > self.indexer.budget and not c.get("_warned_long") and not _WARNED.get("qsa"):
            logging.warning(f"Qwen4 generate: {xk.shape[2]} tokens of context > QSA budget {self.indexer.budget} — "
                            "sparse token selection is not applied during generation (dense attention, approximate).")
            _WARNED["qsa"] = True
        c["_warned_long"] = True
        k, v = xk.to(xq.dtype), xv.to(xq.dtype)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(xq, k, v, attn_mask=mask.to(xq.dtype) if mask is not None else None)
        out = out.transpose(1, 2).reshape(b, s, -1) * gate.sigmoid()
        return self.o_proj(out)


# ---------------------------------------------------------------- MoE

class Qwen4Experts(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.num_experts = config.num_experts
        self.gate_up_proj = ops.MoEExperts(num_experts=config.num_experts, in_features=config.hidden_size,
                                           out_features=2 * config.moe_intermediate_size, bias=False,
                                           device=device, dtype=dtype)
        self.down_proj = ops.MoEExperts(num_experts=config.num_experts, in_features=config.moe_intermediate_size,
                                        out_features=config.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x, topk_idx, topk_weight):
        return moe_experts_forward(x, topk_idx, topk_weight, self.num_experts, self.gate_up_proj, self.down_proj,
                                   comfy.ops._swiglu_eager)


class Qwen4SparseMoE(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.top_k, self.norm_topk = config.num_experts_per_tok, config.norm_topk_prob
        self.gate = ops.Linear(config.hidden_size, config.num_experts, bias=False, device=device, dtype=dtype)
        self.experts = Qwen4Experts(config, device=device, dtype=dtype, ops=ops)
        self.shared_expert = MLP(config, device=device, dtype=dtype, ops=ops,
                                 intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = ops.Linear(config.hidden_size, 1, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = torch.softmax(self.gate(flat).float(), dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        out = self.experts(flat, top_i, top_w.to(flat.dtype))
        shared = self.shared_expert(flat) * torch.sigmoid(self.shared_expert_gate(flat))
        return (out + shared).view(shape)


# ---------------------------------------------------------------- gated residual (hyper-connections)

class Qwen4GatedResidual(nn.Module):
    def __init__(self, config, use_combine=True, device=None, dtype=None, ops=None):
        super().__init__()
        self.hc, self.hidden = config.hc_count, config.hidden_size
        hc_hidden = self.hc * self.hidden
        self.hc_norm = GroupRMSNorm(hc_hidden, self.hidden, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.input_mix_weight_down = ops.Linear(hc_hidden, config.hc_lowrank, bias=False, device=device, dtype=dtype)
        self.input_mix_weight_up = ops.Linear(config.hc_lowrank, hc_hidden, bias=False, device=device, dtype=dtype)
        self.block_inject_weight = (ops.Linear(hc_hidden, self.hc, bias=False, device=device, dtype=dtype)
                                    if use_combine else None)

    def forward(self, h):
        hn = self.hc_norm(h)
        w = F.silu(self.input_mix_weight_down(hn) / self.hc)
        w = torch.sigmoid(self.input_mix_weight_up(w)).unflatten(-1, (self.hc, self.hidden))
        mixed = (w * hn.unflatten(-1, (self.hc, self.hidden))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2 * torch.sigmoid(self.block_inject_weight(hn) / self.hc)
        return mixed, h, inject


# ---------------------------------------------------------------- PLE: hashed n-gram embeddings

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1, _M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v):
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _layer_multipliers(vocab, ngram_size, ple_index, seed):
    max_long = (1 << 63) - 1
    half = max(1, (max_long // max(vocab, 1)) // 2)
    base = seed + _PRIME_1 * ple_index
    return [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class _Shards(nn.Module):
    pass


def ngram_table_rows(config, ple_index=0):
    heads = (config.ngram_size - 1) * config.heads_per_ngram
    total = sum(_nth_prime_after(config.ngram_vocab_size_base - 1, ple_index * heads + h + 1) for h in range(heads))
    div = config.make_ngram_vocab_size_divisible_by
    return math.ceil(total / div) * div


class Qwen4NGramEmbedding(nn.Module):
    """Hashed bigram/trigram lookups (16 heads x 128 dims). The ~160M-row table is stored as
    split_ngram_parts contiguous row shards; rows are gathered on the host (host_rows) so the
    table never has to be resident on the GPU."""

    def __init__(self, config, ple_index=0, device=None, dtype=None, ops=None):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos = config.eos_token_id
        self.head_dim = config.ple_embed_dim // self.ngram_heads
        sizes, offsets, total = [], [], 0  # (same numbers as ngram_table_rows)
        for h in range(self.ngram_heads):
            size = _nth_prime_after(config.ngram_vocab_size_base - 1, ple_index * self.ngram_heads + h + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        div = config.make_ngram_vocab_size_divisible_by
        self.padded = math.ceil(total / div) * div
        self.parts = config.split_ngram_parts
        if self.padded % self.parts:
            raise ValueError(f"n-gram table rows {self.padded} not divisible by {self.parts} shards")
        self.rows = self.padded // self.parts
        # position of a row block in the concatenated table -> shard tensor that holds it
        self.ple_debug = config.ple_debug
        if config.ple_debug == "shards_lexicographic":   # shard_0, shard_1, shard_10, shard_100, ...
            self.block_to_shard = sorted(range(self.parts), key=lambda i: str(i))
        else:
            self.block_to_shard = list(range(self.parts))
        self.register_buffer("mults", torch.tensor(_layer_multipliers(config.vocab_size, self.ngram_size, ple_index,
                                                                      config.seed), dtype=torch.long), persistent=False)
        self.register_buffer("head_sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        self.register_buffer("head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.ngram_embedding = _Shards()
        for i in range(self.parts):
            self.ngram_embedding.add_module(f"shard_{i}", ops.Embedding(self.rows, self.head_dim, device=device, dtype=dtype))

    def _shift(self, ids, shift):
        if shift == 0:
            return ids
        b, s = ids.shape
        pos = torch.arange(s, device=ids.device, dtype=torch.long)
        eos_pos = torch.where(ids == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([eos_pos.new_full((b, 1), -1), prev_incl[:, :-1]], dim=1)
        in_seg = pos.unsqueeze(0) - (prev + 1)
        src = pos - shift
        gathered = ids.gather(1, src.clamp_min(0).unsqueeze(0).expand(b, -1))
        valid = (in_seg >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, gathered, ids.new_full((), self.eos))

    def ngram_ids(self, input_ids):
        ids = input_ids.long()
        hist = torch.cat([ids.new_full((ids.shape[0], self.context_len), self.eos), ids], dim=-1)
        shifted = [self._shift(hist, k) for k in range(self.ngram_size)]
        mults = self.mults.to(ids.device)
        sizes, offs = self.head_sizes.to(ids.device), self.head_offsets.to(ids.device)
        blocks = []
        for n in range(2, self.ngram_size + 1):
            a = (n - 2) * self.heads_per_ngram
            bnd = a + self.heads_per_ngram
            mixed = shifted[0] * mults[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[a:bnd].view(1, 1, -1)) + offs[a:bnd].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -ids.shape[1]:]

    def forward(self, input_ids, out_dtype=None, last=None):
        idx = self.ngram_ids(input_ids)                     # [B, S, heads]
        if last is not None:
            idx = idx[:, -last:]                            # history given: only the new positions
        flat = idx.reshape(-1)
        shard, local = flat // self.rows, flat % self.rows
        out = None
        for sid in torch.unique(shard).tolist():
            sel = (shard == sid).nonzero(as_tuple=True)[0]
            emb = getattr(self.ngram_embedding, f"shard_{self.block_to_shard[sid]}")
            w = getattr(emb, "weight", None)
            if hasattr(emb, "host_rows") and (w is None or w.device.type != input_ids.device.type):
                rows = emb.host_rows(local[sel].to(input_ids.device), out_dtype=out_dtype)
            else:
                rows = emb(local[sel].to(input_ids.device), out_dtype=out_dtype)
            if out is None:
                out = torch.empty((flat.numel(), rows.shape[-1]), device=input_ids.device, dtype=rows.dtype)
            out[sel] = rows.to(out.dtype)
        return out.view(*idx.shape[:2], -1)                 # [B, S, heads * head_dim]


class Qwen4PLE(nn.Module):
    def __init__(self, config, ple_index=0, device=None, dtype=None, ops=None):
        super().__init__()
        self.hidden, self.hc = config.hidden_size, config.hc_count
        hc_hidden = self.hidden * self.hc
        self.ple_embedding = Qwen4NGramEmbedding(config, ple_index, device=device, dtype=dtype, ops=ops)
        self.state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        self.key_proj = ops.Linear(config.ple_embed_dim, hc_hidden, bias=False, device=device, dtype=dtype)
        self.value_proj = ops.Linear(config.ple_embed_dim, self.hidden, bias=False, device=device, dtype=dtype)
        self.norm_key = GroupRMSNorm(hc_hidden, self.hidden, config.rms_norm_eps, device=device, dtype=dtype)
        self.norm_query = GroupRMSNorm(hc_hidden, self.hidden, config.rms_norm_eps, device=device, dtype=dtype)
        self.norm_conv = GroupRMSNorm(hc_hidden, self.hidden, config.rms_norm_eps, device=device, dtype=dtype)
        self.conv1d = ops.Conv1d(hc_hidden, hc_hidden, kernel_size=config.ple_conv_kernel_size, groups=hc_hidden,
                                 dilation=config.ngram_size, bias=False, device=device, dtype=dtype)

    def forward(self, h, input_ids, conv_mask=None, cache=None):
        s = h.shape[1]
        if self.ple_embedding.ple_debug == "off":
            return torch.zeros_like(h)
        emb = self.ple_embedding(input_ids, last=s if input_ids.shape[1] != s else None).to(h.dtype)
        key = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.hc, self.hidden))
        value = self.value_proj(emb)
        query = self.norm_query(h).unflatten(-1, (self.hc, self.hidden))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_normed = self.norm_conv(gated.flatten(-2))
        gated = gated.flatten(-2)
        if conv_mask is not None:
            m = conv_mask[:, :, None].to(gated.dtype)
            gated, gated_normed = gated * m, gated_normed * m
        cur = gated_normed.transpose(1, 2)
        if cache is not None:
            prev = cache.get("ple_conv")
            if prev is None:
                prev = cur.new_zeros(cur.shape[0], cur.shape[1], self.state_len)
            c = torch.cat([prev.to(cur.dtype), cur], dim=-1)
            cache["ple_conv"] = c[..., -self.state_len:].detach()
        else:
            c = F.pad(cur, (self.state_len, 0))
        c = F.silu(self.conv1d(c)).transpose(1, 2)
        return gated + c


# ---------------------------------------------------------------- blocks / model

class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, ops=None):
        super().__init__()
        self.layer_type = config.layer_types[index]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config, device=device, dtype=dtype, ops=ops)
        else:
            self.self_attn = Qwen4Attention(config, device=device, dtype=dtype, ops=ops)
        self.mlp = Qwen4SparseMoE(config, device=device, dtype=dtype, ops=ops)
        self.ple = (Qwen4PLE(config, config.ple_layer_ids.index(index + 1), device=device, dtype=dtype, ops=ops)
                    if (index + 1) in config.ple_layer_ids else None)
        self.attn_hyper_connection = Qwen4GatedResidual(config, device=device, dtype=dtype, ops=ops)
        self.mlp_hyper_connection = Qwen4GatedResidual(config, device=device, dtype=dtype, ops=ops)

    def forward(self, x, attention_mask=None, freqs_cis=None, optimized_attention=None, input_ids=None,
                conv_mask=None, positions=None, cache=None):
        if self.ple is not None:
            if input_ids is None:
                raise RuntimeError("Qwen4 PLE needs the token ids (encode through the Qwen4 text encoder wrapper).")
            x = x + self.ple(x, input_ids, conv_mask, cache=cache)
        h, hyper, inject = self.attn_hyper_connection(x)
        if cache is not None:
            if self.layer_type == "linear_attention":
                h = self.linear_attn.forward_cached(h, cache)
            else:
                h = self.self_attn.forward_cached(h, freqs_cis, attention_mask, cache)
        elif self.layer_type == "linear_attention":
            if conv_mask is not None:
                h = h * conv_mask[:, :, None].to(h.dtype)
            h, _ = self.linear_attn(h)
        else:
            mask = attention_mask
            sel = self.self_attn.indexer.selection(h, positions)
            if sel is not None:
                fill = torch.finfo(h.dtype).min / 4
                base = mask if mask is not None else torch.zeros(sel.shape, dtype=h.dtype, device=h.device)
                mask = base.masked_fill(~sel, fill)
            h, _ = self.self_attn(h, attention_mask=mask, freqs_cis=freqs_cis, optimized_attention=optimized_attention)
        x = hyper + (h.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        h, hyper, inject = self.mlp_hyper_connection(x)
        h = self.mlp(h)
        return hyper + (h.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class Qwen4Transformer(nn.Module):
    def __init__(self, config, device=None, dtype=None, ops=None):
        super().__init__()
        self.config = config
        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([Qwen4DecoderLayer(config, i, device=device, dtype=dtype, ops=ops)
                                     for i in range(config.num_hidden_layers)])
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False, device=device, dtype=dtype, ops=ops)
        if config.lm_head:
            self.lm_head = ops.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, embeds_info=[], input_ids=None, cache=None,
                pos_offset=0, position_ids=None, **kwargs):
        if embeds is None:
            input_ids = x if input_ids is None else input_ids
            embeds = self.embed_tokens(x, out_dtype=dtype)
        h = embeds
        b, s, _ = h.shape
        cfg = self.config
        if cache is not None:
            # generation: the PLE n-grams need the whole token history
            if input_ids is not None:
                hist = cache.get("ids")
                cache["ids"] = input_ids if hist is None else torch.cat([hist, input_ids.to(hist.device)], dim=1)
                input_ids = cache["ids"]
            if position_ids is None:
                position_ids = torch.arange(pos_offset, pos_offset + s, device=h.device).unsqueeze(0)
            attention_mask = None
        else:
            position_ids = comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids(embeds_info, s, h.device)
        if position_ids is None:
            position_ids = torch.arange(s, device=h.device).unsqueeze(0)
        rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        freqs_cis = precompute_freqs_cis(rotary_dim, position_ids, cfg.rope_theta, rope_dims=cfg.mrope_section,
                                         interleaved_mrope=True, device=h.device)
        positions = torch.arange(s, device=h.device)

        mask, conv_mask = None, None
        if attention_mask is not None:
            conv_mask = attention_mask.to(h.device)
            mask = 1.0 - attention_mask.to(h.dtype).reshape((b, 1, -1, attention_mask.shape[-1])).expand(b, 1, s, attention_mask.shape[-1])
            mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(h.dtype).min / 4)
            if input_ids is not None:
                input_ids = torch.where(conv_mask.bool(), input_ids, torch.full_like(input_ids, cfg.eos_token_id))
        if s > 1:
            causal = torch.empty(s, s, dtype=h.dtype, device=h.device).fill_(torch.finfo(h.dtype).min / 4).triu_(1)
            mask = causal if mask is None else mask + causal
        optimized_attention = optimized_attention_for_device(h.device, mask=mask is not None, small_input=True)

        # intermediate_output like Llama2_: an int (that layer's output), a list of layer indices or "all"
        # (hidden state entering each listed layer, index n = final output) -> [B, n_layers, S, H]
        all_hidden, only = None, None
        if isinstance(intermediate_output, list):
            all_hidden, only = [], set(intermediate_output)
            intermediate_output = None
        elif intermediate_output == "all":
            all_hidden, intermediate_output = [], None
        elif intermediate_output is not None and intermediate_output < 0:
            intermediate_output = len(self.layers) + intermediate_output
        intermediate = None
        h = h.repeat(1, 1, cfg.hc_count)
        for i, layer in enumerate(self.layers):
            if all_hidden is not None and (only is None or i in only):
                all_hidden.append(self.hyper_connection_mixer(h).unsqueeze(1))
            h = layer(h, attention_mask=mask, freqs_cis=freqs_cis, optimized_attention=optimized_attention,
                      input_ids=input_ids, conv_mask=conv_mask, positions=positions,
                      cache=cache["layers"][i] if cache is not None else None)
            if i == intermediate_output:
                intermediate = self.hyper_connection_mixer(h)  # streams -> hidden, like the final output
        out = self.hyper_connection_mixer(h)
        if all_hidden is not None:
            if only is None or len(self.layers) in only:
                all_hidden.append(out.unsqueeze(1))
            intermediate = torch.cat(all_hidden, dim=1) if all_hidden else None
        return out, intermediate


class Qwen4LM(BaseLlama, BaseGenerate, nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen4MoeConfig(**{k: v for k, v in config_dict.items() if k in Qwen4MoeConfig.__dataclass_fields__})
        self.num_layers = config.num_hidden_layers
        self.model = Qwen4Transformer(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype
        self.ple_input_ids = None
        self.visual = None
        if config.vision:
            self.visual = Qwen35VisionModel(dict(QWEN4_VISION, out_hidden_size=config.hidden_size),
                                            device=device, dtype=dtype, ops=operations)

    def preprocess_embed(self, embed, device):
        if self.visual is None:
            return None, None
        if embed["type"] == "image":
            image, grid = comfy.text_encoders.qwen_vl.process_qwen2vl_images(
                embed["data"], min_pixels=QWEN4_IMAGE_MIN_PIXELS, max_pixels=QWEN4_IMAGE_MAX_PIXELS, patch_size=16,
                image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
            return self.visual(image.to(device, dtype=torch.float32), grid), grid
        if embed["type"] == "video":
            height, width = embed["size"]
            video, grid = comfy.text_encoders.qwen_vl.process_qwen2vl_video(
                embed["data"], height, width, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
            return self.visual(video.to(device, dtype=torch.float32), grid), grid
        return None, None

    def get_dynamic_vram__units(self):
        # the n-gram shards and the token table go last: their rows are gathered from the host
        late = [m for m in self.model.modules() if isinstance(m, Qwen4NGramEmbedding)] + [self.model.embed_tokens]
        return [], late

    @torch.no_grad()
    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9,
                 min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, presence_penalty=0.0,
                 position_ids=None, **kwargs):
        """Text generation for ComfyUI's Generate Text node: prefill + token-by-token decode with
        simple per-layer caches (KV, DeltaNet conv/recurrent state, PLE n-gram history/conv)."""
        model = self.model
        if getattr(model, "lm_head", None) is None:
            raise RuntimeError("Qwen4: this file has no lm_head — generation needs it (load the full checkpoint).")
        device = embeds.device
        dtype = generate_dtype(device)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)
        embeds = embeds.to(dtype)
        ids = self.ple_input_ids
        if ids is None or tuple(ids.shape) != tuple(embeds.shape[:2]):
            raise RuntimeError("Qwen4 generate: token ids do not line up with the embeddings.")
        ids = ids.to(device)
        stop = list(stop_tokens) if stop_tokens is not None else list(model.config.stop_tokens)
        generator = torch.Generator(device=device).manual_seed(int(seed)) if do_sample and seed is not None else None
        cache = {"layers": [dict() for _ in model.layers], "ids": None}
        _WARNED.clear()
        penalty_mask = None
        if penalty_active(repetition_penalty, presence_penalty):
            penalty_mask = torch.zeros((model.config.vocab_size,), dtype=torch.bool, device=device)
        out_ids = []
        pbar = comfy.utils.ProgressBar(max_length)
        if position_ids is not None:
            position_ids = position_ids.to(device=device, dtype=torch.long)
            pos = int(position_ids.max()) + 1   # MRoPE: decode continues after the largest position (t = h = w)
        else:
            pos = embeds.shape[1]
        x, _ = model(None, embeds=embeds, input_ids=ids, cache=cache, pos_offset=0, position_ids=position_ids)
        for _ in range(max_length):
            logits = model.lm_head(x[:, -1:]).float()[:, -1]
            if penalty_mask is not None and logits.shape[-1] != penalty_mask.shape[0]:
                penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
            tok = self.sample_token(logits, temperature, top_k, top_p, min_p, repetition_penalty, [], generator,
                                    do_sample=do_sample, presence_penalty=presence_penalty, penalty_mask=penalty_mask)
            tid = int(tok.reshape(-1)[0].item())
            out_ids.append(tid)
            if penalty_mask is not None:
                penalty_mask[tid] = True
            report_generated_tokens(out_ids)
            pbar.update(1)
            if tid in stop:
                break
            t = torch.tensor([[tid]], device=device, dtype=torch.long)
            emb = model.embed_tokens
            w = getattr(emb, "weight", None)
            if hasattr(emb, "host_rows") and (w is None or w.device.type != device.type):
                e = emb.host_rows(t, out_dtype=dtype)
            else:
                e = emb(t, out_dtype=dtype)
            x, _ = model(None, embeds=e.to(dtype), input_ids=t, cache=cache, pos_offset=pos)
            pos += 1
        return out_ids

    def forward(self, x, attention_mask=None, embeds=None, **kwargs):
        ids = kwargs.pop("input_ids", None)
        if ids is None and self.ple_input_ids is not None and embeds is not None \
                and tuple(self.ple_input_ids.shape) == tuple(embeds.shape[:2]):
            ids = self.ple_input_ids.to(embeds.device)
        return self.model(x, attention_mask=attention_mask, embeds=embeds, input_ids=ids, **kwargs)


# ---------------------------------------------------------------- ComfyUI wrappers

class Qwen4Tokenizer(Qwen35ImageTokenizer):
    # Qwen4 uses the Qwen3.5 BPE vocabulary (README-tokenizer.md); the reference tokenizer only differs
    # for control tokens typed inside user text. The Qwen3.5 image tokenizer inserts the image / video
    # embeds at the <|image_pad|> / <|video_pad|> placeholders; only the chat template is Qwen4's own.
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, model_type="qwen4")
        self.llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

    def tokenize_with_weights(self, text, return_word_ids=False, llama_template=None, images=[], videos=[], **kwargs):
        image = kwargs.get("image", None)
        if image is not None and len(images) == 0:
            images = [image[i:i + 1] for i in range(image.shape[0])]
        video = kwargs.get("video", None)
        if video is not None and len(videos) == 0:
            videos = [video]
        if kwargs.get("audio") is not None:
            logging.warning("Qwen4: audio input is ignored.")
        if text.startswith("<|im_start|>") or kwargs.get("skip_template", False) or llama_template is not None:
            return super().tokenize_with_weights(text, return_word_ids=return_word_ids, llama_template=llama_template,
                                                 images=images, videos=videos, **kwargs)
        vision = "<|vision_start|><|image_pad|><|vision_end|>" * len(images)
        for v in videos:
            vision += self.video_embeds(v, kwargs.get("fps", 24))[0]
        if "thinking" in kwargs:
            # Generate Text node: Qwen4 chat template (tokenizer-compat/chat_template.jinja)
            effort = kwargs.get("reasoning_effort") or ("high" if kwargs.get("thinking") else "off")
            llama_text = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
            system_prompt = (kwargs.get("system_prompt") or "").strip()
            if system_prompt:
                llama_text += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            llama_text += f"<|im_start|>user\n{vision}{text}<|im_end|>\n<|im_start|>assistant\n<think>"
            if effort == "off":
                llama_text += "</think>"
        else:  # CLIP Text Encode / GPTQ calibration (unchanged plain chat turn)
            llama_text = f"<|im_start|>user\n{vision}{text}<|im_end|>\n<|im_start|>assistant\n"
        for k in ("thinking", "system_prompt", "reasoning_effort", "image", "video", "audio", "skip_template"):
            kwargs.pop(k, None)
        # skip_template: the text is complete; the parent only swaps the placeholders for the embeds
        return super().tokenize_with_weights(llama_text, return_word_ids=return_word_ids, images=images,
                                             videos=videos, skip_template=True, **kwargs)


class Qwen4ClipModel(sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, attention_mask=True, model_options={},
                 config={}):
        super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config=dict(config),
                         dtype=dtype, special_tokens={"pad": 248044}, layer_norm_hidden_state=False,
                         model_class=Qwen4LM, enable_attention_masks=attention_mask,
                         return_attention_masks=attention_mask, model_options=model_options)

    def process_tokens(self, tokens, device):
        out = super().process_tokens(tokens, device)
        embeds, embeds_info = out[0], out[3]
        cfg = self.transformer.model.config
        rows = []
        for x in tokens:
            ids = [int(y) for y in x if isinstance(y, numbers.Integral)]
            for info in (embeds_info if len(tokens) == 1 else []):
                # the PLE n-grams see an image / video span as its placeholder token, as in HF
                tid = cfg.video_token_id if info.get("type") == "video" else cfg.image_token_id
                ids[info["index"]:info["index"]] = [tid] * int(info["size"])
            rows.append(ids)
        if len({len(r) for r in rows}) == 1 and len(rows[0]) == embeds.shape[1]:
            self.transformer.ple_input_ids = torch.tensor(rows, dtype=torch.long)
        else:
            self.transformer.ple_input_ids = None
            logging.warning("Qwen4: token ids do not line up with the embeddings — PLE disabled for this batch; "
                            "the output will be approximate.")
        return out

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                 presence_penalty=0.0, mtp=True):
        if isinstance(tokens, dict):
            tokens = next(iter(tokens.values()))
        tokens_only = [[t[0] for t in b] for b in tokens]
        embeds, _, _, embeds_info = self.process_tokens(tokens_only, self.execution_device)
        position_ids = comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids(embeds_info, embeds.shape[1], embeds.device)
        return self.transformer.generate(embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
                                         repetition_penalty, seed, presence_penalty=presence_penalty,
                                         position_ids=position_ids)


def te(dtype_llama=None, quantization_metadata=None, config={}):
    class Qwen4TEModel(sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            if dtype_llama is not None:
                dtype = dtype_llama
            model_options = model_options.copy()
            if "custom_operations" not in model_options:
                # MoEExperts lives in the mixed-precision ops (also for a plain bf16 file), as in ming_image
                model_options["custom_operations"] = comfy.ops.mixed_precision_ops(quantization_metadata or {}, dtype,
                                                                                    full_precision_mm=True)
            clip_model = lambda **kw: Qwen4ClipModel(**kw, config=config)
            super().__init__(device=device, dtype=dtype, name="qwen4", clip_model=clip_model,
                             model_options=model_options)
    return Qwen4TEModel


_BANK_RE = re.compile(r"\.experts\.(gate_up_proj|down_proj)$")


def convert_state_dict(sd):
    """HF / converter keys -> this model's keys (see module docstring)."""
    out = {}
    for k, v in sd.items():
        if k.startswith("model.language_model."):
            nk = "model." + k[len("model.language_model."):]
        elif k.startswith("lm_head."):
            nk = "model." + k                      # generation needs the head
        elif k.startswith("model.visual."):
            nk = k[len("model."):]                 # Qwen4LM.visual
        elif k.startswith(("mtp.", "model.mtp.")):
            continue
        else:
            nk = k
        if _BANK_RE.search(nk) and getattr(v, "ndim", 0) == 3:
            nk += ".weight"
        out[nk] = v
    return out


def detect_config(sd):
    """Read the architecture numbers from the (converted) state dict."""
    cfg = {}
    layer_ids = {int(m.group(1)) for k in sd for m in [re.match(r"model\.layers\.(\d+)\.", k)] if m}
    if layer_ids:
        n = max(layer_ids) + 1
        cfg["num_hidden_layers"] = n
        types = ["full_attention" if f"model.layers.{i}.self_attn.q_proj.weight" in sd else "linear_attention"
                 for i in range(n)]
        cfg["layer_types"] = types
        cfg["ple_layer_ids"] = sorted({i + 1 for i in range(n) if f"model.layers.{i}.ple.key_proj.weight" in sd})
        shards = [k for k in sd if re.match(r"model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$", k)]
        if shards:
            cfg["split_ngram_parts"] = len({k for k in shards if k.startswith(f"model.layers.{cfg['ple_layer_ids'][0] - 1}.")})
    cfg["lm_head"] = "model.lm_head.weight" in sd
    cfg["vision"] = "visual.patch_embed.proj.weight" in sd
    emb = sd.get("model.embed_tokens.weight")
    if emb is not None:
        cfg["vocab_size"], cfg["hidden_size"] = int(emb.shape[0]), int(emb.shape[1])
    g = sd.get("model.layers.0.mlp.gate.weight")
    if g is not None:
        cfg["num_experts"] = int(g.shape[0])
    d = sd.get("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
    if d is not None:
        cfg["hc_lowrank"] = int(d.shape[0])
        if "hidden_size" in cfg:
            cfg["hc_count"] = int(d.shape[1]) // cfg["hidden_size"]
    return cfg


class Qwen4MoETextEncoderLoader:
    """EXPERIMENTAL: load Qwen4-MoE (e.g. Qwen4-35B-A3B) as a CLIP: the bf16 HF shards (select
    model-00001-of-000NN.safetensors) or a file written by the TE converter."""

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = ("EXPERIMENTAL Qwen4-MoE text encoder (encoding only): for GPTQ calibration of the TE converter "
                   "(calib_clip) and for loading the quantized result. Sharded HF checkpoints: pick the first shard.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip_name": (folder_paths.get_filename_list("text_encoders"),
                          {"tooltip": "Qwen4-MoE weights. For the HF release put all 33 shards in one folder under "
                                      "models/text_encoders and pick model-00001-of-00033.safetensors."}),
            "device": (["default", "cpu"], {"default": "default"}),
        }, "optional": {
            "ple_debug": (["normal", "off", "shards_lexicographic"], {"default": "normal", "tooltip": "Diagnostics for the n-gram (PLE) embedding: off = drop the PLE branch; shards_lexicographic = assume the 128 table shards are concatenated in text order (shard_0, shard_1, shard_10, ...)."}),
        }}

    def load(self, clip_name, device="default", ple_debug="normal"):
        full = folder_paths.get_full_path("text_encoders", clip_name)
        if full is None:
            raise RuntimeError(f"Qwen4 loader: text encoder not found: {clip_name}")
        paths = shard_paths(full)
        sd, tokenizer_data = {}, {}
        for p in paths:
            part = comfy.utils.load_torch_file(p, safe_load=True)
            sd.update(part)
            del part
        sd = convert_state_dict(sd)
        if "model.embed_tokens.weight" not in sd:
            raise RuntimeError("Qwen4 loader: no model.language_model.embed_tokens.weight — not a Qwen4-MoE checkpoint?")
        config = detect_config(sd)
        config["ple_debug"] = ple_debug
        if config.get("ple_layer_ids"):
            li = config["ple_layer_ids"][0] - 1
            w0 = sd.get(f"model.layers.{li}.ple.ple_embedding.ngram_embedding.shard_0.weight")
            if w0 is not None:
                cfg = Qwen4MoeConfig(**{k: v for k, v in config.items() if k in Qwen4MoeConfig.__dataclass_fields__})
                want = ngram_table_rows(cfg)
                have = int(w0.shape[0]) * cfg.split_ngram_parts
                if want != have:
                    raise RuntimeError(f"Qwen4 loader: n-gram table has {have} rows, the hash setup expects {want} "
                                       "(different ngram_vocab_size_base / divisor than Qwen4-35B-A3B).")
        quant = comfy.utils.detect_layer_quantization(sd, "")
        dtype = sd["model.embed_tokens.weight"].dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.bfloat16

        class Target:
            pass
        target = Target()
        target.params = {}
        target.clip = te(dtype_llama=dtype, quantization_metadata=quant, config=config)
        target.tokenizer = Qwen4Tokenizer
        model_options = {}
        if device == "cpu":
            model_options["load_device"] = model_options["offload_device"] = torch.device("cpu")
        parameters = comfy.utils.calculate_parameters(sd)
        logging.info(f"Qwen4 MoE: {len(paths)} file(s), {parameters / 1e9:.1f}B parameters, layers "
                     f"{config.get('num_hidden_layers')}, experts {config.get('num_experts')}, PLE layers "
                     f"{config.get('ple_layer_ids')}, quantized: {quant is not None}")
        clip = comfy.sd.CLIP(target, embedding_directory=folder_paths.get_folder_paths("embeddings"),
                             parameters=parameters, tokenizer_data=tokenizer_data, state_dict=[sd],
                             model_options=model_options)
        return (clip,)
