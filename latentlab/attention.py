"""Recover per-head attention weights from common PyTorch attention modules (no model edits).

Fused kernels (SDPA / FlashAttention) never materialize the attention matrix, so instead of
asking the model for it we recompute ``softmax(q k^T * scale)`` from the module's own
projections inside a forward hook. Supported layouts:

- ``hf``:    HuggingFace (transformers < 5) self-attention with ``query`` / ``key`` Linear
             layers and ``num_attention_heads`` (ViT, DeiT, BEiT-like, DINOv2 ports).
- ``timm``:  timm-style ``qkv`` Linear with ``num_heads`` (optional ``q_norm`` / ``k_norm``).
- ``qk_proj``: separate ``q_proj`` / ``k_proj`` Linear layers with a head count (or
             ``head_dim``) attribute: transformers >= 5 ViT/DINO attention, many custom models.
- ``mha``:   ``torch.nn.MultiheadAttention``.

Not supported (reported as such): rotary / relative position biases added to the logits,
attention masks, and cross-attention with different key inputs. For those, pass maps to
``RunStore.log_step(attention=...)`` from your own code.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

_HEAD_ATTRS = ("num_heads", "num_attention_heads", "n_heads", "heads", "n_head")


def _head_count(module: Any) -> int | None:
    for attr in _HEAD_ATTRS:
        val = getattr(module, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    head_dim = getattr(module, "head_dim", None)
    proj = getattr(module, "q_proj", None) or getattr(module, "query", None)
    if isinstance(head_dim, int) and head_dim > 0 and proj is not None and hasattr(proj, "out_features"):
        if proj.out_features % head_dim == 0:
            return proj.out_features // head_dim
    return None


def attention_kind(module: Any, torch: Any) -> str | None:
    nn = torch.nn
    if isinstance(module, nn.MultiheadAttention):
        return "mha"
    if isinstance(getattr(module, "query", None), nn.Linear) and isinstance(getattr(module, "key", None), nn.Linear):
        if _head_count(module):
            return "hf"
    if isinstance(getattr(module, "qkv", None), nn.Linear) and _head_count(module):
        return "timm"
    if isinstance(getattr(module, "q_proj", None), nn.Linear) and isinstance(getattr(module, "k_proj", None), nn.Linear):
        if _head_count(module):
            return "qk_proj"
    return None


def find_attention_modules(model: Any, block_names: Sequence[str], torch: Any) -> dict[str, tuple[str, str]]:
    """Map each hooked block to the first (outermost) supported attention module inside it."""
    named = list(model.named_modules())
    found: dict[str, tuple[str, str]] = {}
    for block in block_names:
        best: tuple[str, str] | None = None
        for name, mod in named:
            if name != block and not name.startswith(block + "."):
                continue
            kind = attention_kind(mod, torch)
            if kind is None:
                continue
            if best is None or name.count(".") < best[0].count("."):
                best = (name, kind)
        if best is not None:
            found[block] = best
    return found


def _split_heads(x: Any, heads: int) -> Any:
    b, t, d = x.shape
    return x.reshape(b, t, heads, d // heads).permute(0, 2, 1, 3)


def compute_attention(module: Any, kind: str, args: tuple, kwargs: Mapping[str, Any], torch: Any) -> Any | None:
    """Return attention probabilities [B, H, T, T] (float32) for one forward call, or None."""
    with torch.no_grad():
        if kind == "mha":
            q_in = args[0] if args else kwargs.get("query")
            k_in = args[1] if len(args) > 1 else kwargs.get("key", q_in)
            if q_in is None or k_in is None or q_in is not k_in and q_in.shape != k_in.shape:
                return None
            if not getattr(module, "batch_first", False):
                q_in, k_in = q_in.transpose(0, 1), k_in.transpose(0, 1)
            e = module.embed_dim
            if module.in_proj_weight is not None:
                wq, wk = module.in_proj_weight[:e], module.in_proj_weight[e : 2 * e]
            else:
                wq, wk = module.q_proj_weight, module.k_proj_weight
            bq = bk = None
            if module.in_proj_bias is not None:
                bq, bk = module.in_proj_bias[:e], module.in_proj_bias[e : 2 * e]
            q = torch.nn.functional.linear(q_in.float(), wq.float(), None if bq is None else bq.float())
            k = torch.nn.functional.linear(k_in.float(), wk.float(), None if bk is None else bk.float())
            heads = module.num_heads
        else:
            x = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
            if x is None or x.ndim != 3:
                return None
            heads = _head_count(module)
            if kind == "hf":
                q = module.query(x).float()
                k = module.key(x).float()
            elif kind == "timm":
                qkv = module.qkv(x).float()
                d = qkv.shape[-1] // 3
                q, k = qkv[..., :d], qkv[..., d : 2 * d]
            else:
                q = module.q_proj(x).float()
                k = module.k_proj(x).float()
        if heads is None or q.shape[-1] % heads != 0:
            return None
        qh, kh = _split_heads(q, heads), _split_heads(k, heads)
        for attr, tensor_name in (("q_norm", "qh"), ("k_norm", "kh")):
            norm = getattr(module, attr, None)
            if norm is not None and not isinstance(norm, torch.nn.Identity):
                if tensor_name == "qh":
                    qh = norm(qh)
                else:
                    kh = norm(kh)
        scale = getattr(module, "scale", None)
        if not isinstance(scale, float):
            scale = getattr(module, "scaling", None)
        if not isinstance(scale, float):
            scale = 1.0 / math.sqrt(qh.shape[-1])
        logits = (qh @ kh.transpose(-1, -2)) * scale
        return torch.softmax(logits, dim=-1)
