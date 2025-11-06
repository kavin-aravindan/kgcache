# keygraph_cache.py
# Minimal KeyGraph cache for TinyLlama 1.1B (HF LlamaAttn, transformers==4.36.2)
# Python 3.10, torch==2.1.2
from __future__ import annotations
import math, types
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- helpers: RoPE, graph, union-find ---------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # [*, d] where d is even
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # broadcast cos/sin to x
    return (x * cos) + (rotate_half(x) * sin)

def unrope(x_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Inverse rotation = apply angle -theta => sin -> -sin
    return apply_rotary(x_rot, cos, -sin)

def build_rope_cos_sin(inv_freq: torch.Tensor, seq_len: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    # inv_freq: [d/2], standard llama RoPE (no scaling)
    t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)          # [seq, d/2]
    emb = torch.cat([freqs, freqs], dim=-1)   # [seq, d]
    cos = emb.cos().to(dtype)[None, None, ...]  # [1,1,seq,d]
    sin = emb.sin().to(dtype)[None, None, ...]
    return cos, sin

class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n
    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1

# ---- config and cache structs -----------------------------------------------

@dataclass
class KeygraphCacheConfig:
    proj_dim: int = 64         # RP target r
    knn_k: int = 8             # keep top-k neighbors (symmetric)
    tau: float = 0.85          # cosine threshold
    dtype: torch.dtype = torch.float16  # will adapt to model dtype
    device: str | torch.device = "cuda"
    seed: int = 0

class LayerKeygraph:
    # Stores per-layer compressed reps
    def __init__(self, kstar: torch.Tensor, vstar: torch.Tensor, log_sizes: torch.Tensor):
        # kstar/vstar: [H_kv, C, d], log_sizes: [C]
        self.kstar = kstar
        self.vstar = vstar
        self.log_sizes = log_sizes

# ---- main class --------------------------------------------------------------

class KeygraphCache:
    """
    Minimal KeyGraph for Llama: build once per prompt, per layer.
    Prefill uses stock attn. Decode uses reps-only attention with log-mass compensation.
    """
    def __init__(self, model: nn.Module, cfg: KeygraphCacheConfig):
        self.model = model
        self.cfg = cfg
        self.layers = model.model.layers  # LlamaForCausalLM -> LlamaModel -> layers
        self.num_layers = len(self.layers)
        self.layer_caches: List[LayerKeygraph] = []
        self._orig_forwards: Dict[int, types.FunctionType] = {}

    # ------- building the graph from past_kv ----------------------------------

    @torch.no_grad()
    def build_from_past(self, past_key_values: List[Tuple[torch.Tensor, torch.Tensor]]):
        """
        past_key_values: list of (k,v) per layer with shapes
            k: [1, H_kv, N, d], v: [1, H_kv, N, d]  (transformers==4.36.2 eager)
        """
        torch.manual_seed(self.cfg.seed)
        device = self.cfg.device
        self.layer_caches.clear()

        for l, (k, v) in enumerate(past_key_values):
            # shapes
            # bsz=1 assumed (minimal impl)
            _, H_kv, N, d = k.shape
            k = k.squeeze(0).to(device)  # [H_kv, N, d]
            v = v.squeeze(0).to(device)  # [H_kv, N, d]
            dtype = k.dtype

            # --- UnRoPE-based head-invariant descriptor φ_l(i)
            rotary = self.layers[l].self_attn.rotary_emb  # HF LlamaRotaryEmbedding
            inv_freq = rotary.inv_freq.to(device)  # [d/2]
            cos, sin = build_rope_cos_sin(inv_freq, N, device, dtype)   # [1,1,N,d]

            k_norm = k / (k.norm(dim=-1, keepdim=True) + 1e-6)          # [H_kv, N, d]
            k_unrot = unrope(k_norm, cos.squeeze(0).squeeze(0), sin.squeeze(0).squeeze(0))  # [H_kv,N,d]
            phi = k_unrot.mean(dim=0)   # [N, d] (head-invariant)

            # RP down to r
            r = self.cfg.proj_dim
            rp = torch.randn(d, r, device=device, dtype=phi.dtype) / math.sqrt(d)
            z = phi @ rp  # [N, r]
            z = F.normalize(z, dim=-1)

            # kNN + threshold => union-find CCs
            # compute sims (O(N^2) - minimal impl; OK for N up to ~4k with r=64 on GPU)
            sims = z @ z.T  # [N, N]
            topk = torch.topk(sims, k=min(self.cfg.knn_k + 1, N), dim=-1).indices  # include self
            dsu = DSU(N)
            for i in range(N):
                for j in topk[i].tolist():
                    if i == j: 
                        continue
                    if sims[i, j] >= self.cfg.tau:
                        dsu.union(i, j)

            # collect components
            comp_id = {}
            comps: List[List[int]] = []
            for i in range(N):
                r_i = dsu.find(i)
                if r_i not in comp_id:
                    comp_id[r_i] = len(comps)
                    comps.append([])
                comps[comp_id[r_i]].append(i)

            C = len(comps)
            # mean K*, V* over original (rotated) keys/vals per component (per kv-head)
            kstar = torch.zeros(H_kv, C, d, device=device, dtype=dtype)
            vstar = torch.zeros(H_kv, C, d, device=device, dtype=dtype)
            sizes = torch.tensor([len(c) for c in comps], device=device, dtype=torch.int64)
            for ci, idxs in enumerate(comps):
                idxs_t = torch.tensor(idxs, device=device, dtype=torch.long)
                kstar[:, ci, :] = k.index_select(1, idxs_t).mean(dim=1)
                vstar[:, ci, :] = v.index_select(1, idxs_t).mean(dim=1)

            log_sizes = sizes.to(kstar.dtype).log()  # mass compensation
            self.layer_caches.append(LayerKeygraph(kstar, vstar, log_sizes))

    # ------- patching attention for decode ------------------------------------

    def _kgraph_forward(self, layer_idx: int):

        kg_layer = self.layer_caches[layer_idx]
        orig_forward = self._orig_forwards[layer_idx]

        def forward(self_attn,
                    hidden_states: torch.Tensor,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions: bool = False,
                    use_cache: bool = False,
                    **kwargs):  # absorb extras like cache_position if present
            # use the actual module passed in by MethodType
            attn = self_attn
            H_kv = attn.num_key_value_heads
            H = attn.num_heads
            head_dim = attn.head_dim
            rep_factor = H // H_kv

            # reps for this layer
            kstar = kg_layer.kstar          # [H_kv, C, d]
            vstar = kg_layer.vstar          # [H_kv, C, d]
            log_sizes = kg_layer.log_sizes  # [C]

            # expand reps to per-query-head (GQA)
            kstar_H = kstar.repeat_interleave(rep_factor, dim=0)  # [H, C, d]
            vstar_H = vstar.repeat_interleave(rep_factor, dim=0)  # [H, C, d]

            bsz, q_len, _ = hidden_states.shape
            # fall back to the original path if not single-token decode
            if q_len != 1:
                return orig_forward(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )

            # projections
            q = attn.q_proj(hidden_states)                           # [B,1,H*d]
            q = q.view(bsz, 1, H, head_dim).transpose(1, 2)          # [B,H,1,d]

            # RoPE for the current step (require position_ids)
            if position_ids is None:
                raise RuntimeError("position_ids is required for KeyGraph decode step.")
            pos = int(position_ids[:, -1].item())
            inv_freq = attn.rotary_emb.inv_freq.to(q.device)
            cos, sin = build_rope_cos_sin(inv_freq, pos + 1, q.device, q.dtype)  # [1,1,pos+1,d]
            cos_t = cos[..., -1:, :]   # [1,1,1,d] (last position)
            sin_t = sin[..., -1:, :]
            q = apply_rotary(q, cos_t, sin_t)                         # [B,H,1,d]

            # logits = (q · K*)/sqrt(d) + log|C|
            q_ = q.squeeze(2)                                         # [B,H,d]
            ks = kstar_H.unsqueeze(0)                                 # [1,H,C,d]
            logits = torch.einsum("bhd,bhcd->bhc", q_, ks) / math.sqrt(head_dim)
            logits = logits + log_sizes.to(logits.dtype)[None, None, :]   # [B,H,C]
            attn_probs = F.softmax(logits, dim=-1)                    # [B,H,C]

            vs = vstar_H.unsqueeze(0)                                 # [1,H,C,d]
            ctx = torch.einsum("bhc,bhcd->bhd", attn_probs, vs).unsqueeze(2)  # [B,H,1,d]

            # merge heads and project out
            ctx = ctx.transpose(1, 2).reshape(bsz, 1, H * head_dim)   # [B,1,H*d]
            out = attn.o_proj(ctx)                                    # [B,1,embed]

            # return API-compatible triple
            return out, (attn_probs if output_attentions else None), None

        return forward


    def enable(self):
        # Save originals & patch
        for l in range(self.num_layers):
            attn = self.layers[l].self_attn
            if l not in self._orig_forwards:
                self._orig_forwards[l] = attn.forward
            attn.forward = types.MethodType(self._kgraph_forward(l), attn)


    def disable(self):
        # restore originals
        for l in list(self._orig_forwards.keys()):
            self.layers[l].self_attn.forward = self._orig_forwards[l]
        self._orig_forwards.clear()

    # ------- end-to-end convenience -------------------------------------------

    @torch.no_grad()
    def prefill_and_build(self, tokenizer, prompt: str) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        self.model.eval()
        device = self.cfg.device
        tok = tokenizer(prompt, return_tensors="pt").to(device)
        out = self.model(**tok, use_cache=True, output_attentions=False, return_dict=True)
        # transformers==4.36.2 => list of tuples
        pkv = out.past_key_values
        self.build_from_past(pkv)
        return tok["input_ids"], pkv

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0) -> torch.Tensor:
        """
        Decode one token at a time, q_len=1. The patched attention uses KeyGraph reps.
        We keep a manual loop to avoid HF's cache plumbing (kept minimal).
        """
        self.enable()
        device = input_ids.device
        seq_len0 = input_ids.shape[1]
        pos = seq_len0
        cur = input_ids

        for _ in range(max_new_tokens):
            # feed only the last token; position_ids continues from prompt length
            last = cur[:, -1:]
            pos_ids = torch.arange(pos, pos + 1, device=device).unsqueeze(0)
            out = self.model(input_ids=last, position_ids=pos_ids, use_cache=False, return_dict=True)
            logits = out.logits[:, -1, :] / max(temperature, 1e-6) if temperature > 0 else out.logits[:, -1, :]
            next_id = torch.argmax(logits, dim=-1, keepdim=True) if temperature == 0 else torch.multinomial(F.softmax(logits, -1), 1)
            cur = torch.cat([cur, next_id], dim=-1)
            pos += 1

        self.disable()
        return cur