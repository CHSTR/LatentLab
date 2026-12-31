from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import fnmatch
import inspect
import math
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
import warnings

import numpy as np

from latentlab.metrics import gradient_conflict_stats
from latentlab.store import RunStore


def _import_torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "LatentProbe requires PyTorch (`pip install torch`). "
            "For NumPy/JAX arrays without PyTorch, use RunStore.log_step() directly."
        ) from error
    return torch


def _extract_primary_tensor(obj: Any, torch: Any) -> Any | None:
    """Extract the primary activation tensor from arbitrary PyTorch module outputs."""
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, Mapping):
        for key in ("last_hidden_state", "hidden_states", "pooler_output", "emb", "z", "out", "logits"):
            val = obj.get(key)
            if isinstance(val, torch.Tensor):
                return val
        for val in obj.values():
            found = _extract_primary_tensor(val, torch)
            if found is not None:
                return found
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _extract_primary_tensor(item, torch)
            if found is not None:
                return found
    # HuggingFace ModelOutput / dataclass with tensor attributes
    for attr in ("last_hidden_state", "pooler_output", "logits"):
        val = getattr(obj, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    return None


def _collect_tensors(obj: Any, torch: Any, *, max_depth: int = 4) -> list[Any]:
    """Collect all torch.Tensor instances nested inside module inputs/outputs."""
    out: list[Any] = []
    if max_depth < 0 or obj is None:
        return out
    if isinstance(obj, torch.Tensor):
        out.append(obj)
        return out
    if isinstance(obj, Mapping):
        for val in obj.values():
            out.extend(_collect_tensors(val, torch, max_depth=max_depth - 1))
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            out.extend(_collect_tensors(item, torch, max_depth=max_depth - 1))
    return out


def _upstream_hooked_layers(
    tensors: Sequence[Any],
    fn_to_layer: Mapping[Any, str],
    *,
    exclude: str | None = None,
    max_nodes: int = 2048,
) -> list[str]:
    """Walk PyTorch autograd grad_fn graph backwards to locate direct upstream hooked layers."""
    q: deque[Any] = deque()
    visited: set[Any] = set()
    found: list[str] = []
    found_set: set[str] = set()

    for t in tensors:
        fn = getattr(t, "grad_fn", None)
        if fn is not None and fn not in visited:
            visited.add(fn)
            q.append(fn)

    steps = 0
    while q and steps < max_nodes:
        fn = q.popleft()
        steps += 1
        owner = fn_to_layer.get(fn)
        if owner is not None and owner != exclude:
            if owner not in found_set:
                found_set.add(owner)
                found.append(owner)
            continue
        for nxt_fn, _ in getattr(fn, "next_functions", ()) or ():
            if nxt_fn is not None and nxt_fn not in visited:
                visited.add(nxt_fn)
                q.append(nxt_fn)
    return found


def _is_ancestor(
    candidate: str,
    target: str,
    parents_map: Mapping[str, Sequence[str]],
) -> bool:
    """Return True if `candidate` can reach `target` via existing directed parent links."""
    seen: set[str] = set()
    q: deque[str] = deque(parents_map.get(target, ()))
    while q:
        cur = q.popleft()
        if cur == candidate:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        for p in parents_map.get(cur, ()):
            if p not in seen:
                q.append(p)
    return False


def _invoke_losses_fn(
    losses_fn: Callable[..., Any],
    out: Any,
    live_tensors: Mapping[str, Any],
) -> tuple[Any, Any, str, str]:
    """Invoke user losses_fn(out) or losses_fn(out, activations) and normalize its return."""
    try:
        sig = inspect.signature(losses_fn)
        req_pos = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        takes_two = has_varargs or len(req_pos) >= 2
    except (TypeError, ValueError):
        takes_two = False

    res = losses_fn(out, live_tensors) if takes_two else losses_fn(out)
    task_label = "L_task"
    reg_label = "L_reg"
    if isinstance(res, Mapping):
        loss_task = res.get("task")
        loss_reg = res.get("reg")
        if res.get("task_label"):
            task_label = str(res["task_label"])
        if res.get("reg_label"):
            reg_label = str(res["reg_label"])
    elif isinstance(res, (tuple, list)) and len(res) == 2:
        loss_task, loss_reg = res[0], res[1]
    else:
        raise ValueError(
            "losses_fn must return (loss_task, loss_reg) or a dict {'task': ..., 'reg': ...}"
        )
    return loss_task, loss_reg, task_label, reg_label


def _is_norm_module(module: Any, torch: Any) -> bool:
    nn = torch.nn
    norm_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    if isinstance(module, norm_types):
        return True
    cls_name = type(module).__name__.lower()
    return "rmsnorm" in cls_name or "layernorm" in cls_name


def _is_batchnorm(module: Any, torch: Any) -> bool:
    nn = torch.nn
    return isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))


def _compute_pre_bn_stats(inp_tensor: Any, module: Any, torch: Any) -> dict[str, Any]:
    """Compute pre-BatchNorm dispersion & collapse diagnostics before BN rescales the signal."""
    out: dict[str, Any] = {}
    if inp_tensor is None or inp_tensor.ndim < 2:
        return out
    x = inp_tensor.detach().float()
    reduce_dims = tuple(d for d in range(x.ndim) if d != 1)
    if not reduce_dims:
        return out
    # Per-channel standard deviation before BN normalization (catches BN-masked variance collapse)
    b_var = x.var(dim=reduce_dims, unbiased=False)
    b_std = torch.sqrt(torch.clamp(b_var, min=0.0))
    if b_std.numel() > 0:
        out["pre_bn_std_mean"] = float(b_std.mean().item())
        out["pre_bn_std_median"] = float(b_std.median().item())
        out["pre_bn_std_p10"] = float(torch.quantile(b_std, 0.10).item())
        out["pre_bn_std_min"] = float(b_std.min().item())
        out["pre_bn_dead_frac"] = float((b_std < 1e-2).float().mean().item())

    # Pre-BN Centered Energy Fraction (catches BN-masked mean-shift / cone collapse)
    x_2d = x if x.ndim == 2 else x.movedim(1, -1).reshape(-1, x.shape[1])
    total_e = float((x_2d * x_2d).sum().item())
    if total_e > 1e-12:
        centered = x_2d - x_2d.mean(dim=0, keepdim=True)
        out["pre_bn_cef"] = float(np.clip((centered * centered).sum().item() / total_e, 0.0, 1.0))
    else:
        out["pre_bn_cef"] = 0.0

    # Batch-vs-running drift diagnostic
    if getattr(module, "running_var", None) is not None:
        r_var = module.running_var.detach().float()
        r_mean_val = float(r_var.mean().item())
        if r_mean_val > 1e-8:
            out["bn_var_ratio"] = float(b_var.mean().item() / r_mean_val)
    if getattr(module, "running_mean", None) is not None:
        b_mean = x.mean(dim=reduce_dims)
        r_mean = module.running_mean.detach().float()
        denom = float(torch.linalg.norm(r_mean).item()) + 1e-6
        out["bn_mean_shift"] = float(torch.linalg.norm(b_mean - r_mean).item() / denom)
    return out


def discover_layers(
    model: Any,
    layers: str | Sequence[str] | Callable[[str, Any], bool] = "auto",
    *,
    include_norms: bool = False,
    max_auto_layers: int = 32,
) -> list[str]:
    """Select module names to hook on ANY PyTorch nn.Module without model-specific assumptions."""
    torch = _import_torch()
    named = dict(model.named_modules())

    if callable(layers):
        return [name for name, mod in named.items() if name and layers(name, mod)]

    if isinstance(layers, str):
        if layers.startswith("regex:"):
            pattern = re.compile(layers[len("regex:") :])
            return [name for name in named if name and pattern.search(name)]
        if layers == "all":
            return [
                name
                for name, mod in named.items()
                if name and len(list(mod.children())) == 0
            ][:max_auto_layers]
        if layers != "auto":
            if layers in named:
                return [layers]
            raise ValueError(f"Unknown layer specification or module name: {layers!r}")

        # Smart auto-discovery:
        # 1) Children of Sequential / ModuleList containers (blocks, stages, layers)
        # 2) Top-level non-container submodules (stem, projector, head, norm)
        # 3) Optional normalization modules
        selected: list[str] = []
        seen: set[str] = set()

        def add(name: str) -> None:
            if name and name not in seen and not isinstance(named.get(name), torch.nn.Identity):
                seen.add(name)
                selected.append(name)

        def walk(prefix: str, module: Any, depth: int) -> None:
            children = list(module.named_children())
            if not children:
                if prefix:
                    add(prefix)
                return
            if isinstance(module, (torch.nn.Sequential, torch.nn.ModuleList)):
                for child_name, child in children:
                    full = f"{prefix}.{child_name}" if prefix else child_name
                    # If child is itself a Sequential of blocks (e.g. ResNet layer1..4), include child as stage
                    add(full)
                    if include_norms:
                        for sub_name, sub_mod in child.named_modules():
                            if sub_name and _is_norm_module(sub_mod, torch):
                                add(f"{full}.{sub_name}")
                return
            for child_name, child in children:
                full = f"{prefix}.{child_name}" if prefix else child_name
                child_children = list(child.named_children())
                if isinstance(child, (torch.nn.Sequential, torch.nn.ModuleList)):
                    walk(full, child, depth + 1)
                elif not child_children:
                    # Leaf module at top level (e.g. Linear, LayerNorm, Conv2d)
                    if depth <= 2 or (include_norms and _is_norm_module(child, torch)):
                        add(full)
                elif depth < 2:
                    # Recurse into top-level logical containers like `encoder`, `backbone`, `projector`
                    walk(full, child, depth + 1)
                    # Also capture the container output itself if it has multiple sublayers (e.g. backbone -> H)
                    add(full)
                else:
                    add(full)

        walk("", model, 0)
        if not selected:
            # Fallback to leaf modules
            for name, mod in named.items():
                if name and not list(mod.children()):
                    add(name)
        if len(selected) > max_auto_layers:
            # Keep evenly spaced layers plus first and last so full depth is preserved
            idxs = np.unique(
                np.round(np.linspace(0, len(selected) - 1, max_auto_layers)).astype(int)
            )
            selected = [selected[int(i)] for i in idxs]
        return selected

    # Explicit sequence of layer names
    out: list[str] = []
    for name in layers:
        if name not in named:
            raise ValueError(
                f"Module {name!r} not found in model. Available top-level modules: "
                f"{[n for n, _ in model.named_children()]}"
            )
        out.append(str(name))
    return out


def _reduce_tensor_and_stats(
    tensor: Any,
    *,
    pool: str = "auto",
    capture_tokens: bool = True,
    max_tokens_map: int = 512,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """Convert any activation tensor [B, ...] into a 2D [B, D] matrix + token/spatial health stats."""
    arr = tensor.detach().float().cpu().numpy()
    stats: dict[str, Any] = {
        "raw_shape": [int(s) for s in arr.shape[1:]],
        "zero_activation_fraction": float(np.mean(np.abs(arr) < 1e-6)),
    }
    token_map: np.ndarray | None = None

    if arr.ndim == 1:
        arr = arr[:, None]
        stats["shape_kind"] = "scalar"
        return np.ascontiguousarray(arr, dtype=np.float32), stats, None

    if arr.ndim == 2:
        stats["shape_kind"] = "vector"
        return np.ascontiguousarray(arr, dtype=np.float32), stats, None

    # Identify layout: CNN [B, C, H, W] vs Sequence/ViT [B, T, D]
    if arr.ndim == 4:
        b, c, h, w = arr.shape
        stats["shape_kind"] = "spatial_2d"
        stats["spatial_grid"] = [int(h), int(w)]
        # Tokens are [B, H*W, C]
        tokens = np.transpose(arr, (0, 2, 3, 1)).reshape(b, h * w, c)
        if pool == "max":
            vec = tokens.max(axis=1)
        else:
            vec = tokens.mean(axis=1)
    elif arr.ndim == 3:
        b, t, d = arr.shape
        stats["shape_kind"] = "sequence"
        stats["num_tokens"] = int(t)
        tokens = arr
        if pool == "cls":
            vec = tokens[:, 0, :]
        elif pool == "last":
            vec = tokens[:, -1, :]
        elif pool == "max":
            vec = tokens.max(axis=1)
        else:
            # "auto" or "mean"
            vec = tokens.mean(axis=1)
    else:
        b = arr.shape[0]
        stats["shape_kind"] = f"nd_{arr.ndim}"
        tokens = arr.reshape(b, -1, arr.shape[-1])
        vec = tokens.mean(axis=1)

    if capture_tokens and tokens.shape[1] >= 2:
        t_norms = np.linalg.norm(tokens, axis=2)  # [B, T]
        med = np.median(t_norms, axis=1)
        mx = np.max(t_norms, axis=1)
        valid_med = med > 1e-8
        if np.any(valid_med):
            stats["token_norm_max_ratio"] = float(np.mean(mx[valid_med] / med[valid_med]))
        # Exact intra-sample pairwise cosine across tokens in O(B*T*D)
        safe_norms = np.where(t_norms > 1e-8, t_norms, 1.0)
        unit = np.where(t_norms[:, :, None] > 1e-8, tokens / safe_norms[:, :, None], 0.0)
        t_count = float(tokens.shape[1])
        sum_vec = unit.sum(axis=1)  # [B, D]
        sum_sq = np.sum(sum_vec * sum_vec, axis=1)
        valid_cnt = np.sum(t_norms > 1e-8, axis=1).astype(np.float64)
        denom = valid_cnt * (valid_cnt - 1.0)
        valid_b = denom > 0.0
        if np.any(valid_b):
            cos_per_b = (sum_sq[valid_b] - valid_cnt[valid_b]) / denom[valid_b]
            stats["token_cosine_mean"] = float(np.mean(np.clip(cos_per_b, -1.0, 1.0)))
        stats.update(_token_health_stats(tokens))
        if tokens.shape[1] <= max_tokens_map:
            token_map = np.ascontiguousarray(t_norms, dtype=np.float32)

    return np.ascontiguousarray(vec, dtype=np.float32), stats, token_map


def _token_health_stats(tokens: np.ndarray, *, max_samples: int = 16) -> dict[str, float]:
    """Token diversity beyond the per-sample shared offset.

    A deterministic evenly spaced subset of rows (``max_samples``) is used instead of the
    first rows: a canary ordered by episode would otherwise summarize only one episode.

    - ``token_dc_fraction``: share of token energy carried by the per-sample mean token
      (1 = all tokens identical, ~1/T for zero-mean independent tokens).
    - ``token_residual_erank``: entropy effective rank of the tokens after subtracting that
      mean token (0 when nothing is left). A high raw token cosine together with a high
      residual erank means a large shared offset (DC), not over-smoothing.
    """
    if tokens.ndim != 3 or tokens.shape[1] < 2:
        return {}
    if tokens.shape[0] > max_samples:
        idx = np.unique(
            np.linspace(0, tokens.shape[0] - 1, num=int(max_samples)).astype(int)
        )
        sub = np.asarray(tokens[idx], dtype=np.float64)
    else:
        sub = np.asarray(tokens, dtype=np.float64)
    mean_tok = sub.mean(axis=1, keepdims=True)
    resid = sub - mean_tok
    total = np.sum(sub * sub, axis=(1, 2))
    dc = sub.shape[1] * np.sum(mean_tok[:, 0, :] ** 2, axis=1)
    out: dict[str, float] = {}
    valid = total > 1e-12
    if not np.any(valid):
        return out
    out["token_dc_fraction"] = float(np.mean(np.clip(dc[valid] / total[valid], 0.0, 1.0)))
    eranks: list[float] = []
    for b in np.flatnonzero(valid):
        r = resid[b]
        energy = float(np.sum(r * r))
        if energy <= 1e-10 * float(total[b]):
            eranks.append(0.0)
            continue
        gram = r @ r.T if r.shape[0] <= r.shape[1] else r.T @ r
        lam = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
        p = lam / max(float(lam.sum()), 1e-30)
        p = p[p > 1e-15]
        eranks.append(float(np.exp(-np.sum(p * np.log(p)))))
    out["token_residual_erank"] = float(np.mean(eranks))
    return out


def _tensor_tokens(tensor: Any) -> np.ndarray | None:
    """Raw tokens [B, T, D] (float16) from a [B, T, D] sequence or a [B, C, H, W] feature map."""
    if tensor.ndim == 3:
        return tensor.detach().float().cpu().numpy().astype(np.float16)
    if tensor.ndim == 4:
        arr = tensor.detach().float().cpu().numpy()
        b, c, h, w = arr.shape
        return np.transpose(arr, (0, 2, 3, 1)).reshape(b, h * w, c).astype(np.float16)
    return None


def _layout_from(token_layout: Mapping[str, Any] | None, layer: str, num_tokens: int) -> dict[str, Any]:
    from latentlab.spatial import infer_token_layout

    spec: Mapping[str, Any] = {}
    if token_layout:
        if isinstance(token_layout.get(layer), Mapping):
            spec = token_layout[layer]
        elif "grid" in token_layout or "num_prefix" in token_layout:
            spec = token_layout
    return infer_token_layout(num_tokens, grid=spec.get("grid"), num_prefix=spec.get("num_prefix"))


def _merged_layout(
    declared: Mapping[str, Any] | None, hook_stats: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Per-layer layouts: CNN feature maps know their grid; declared layouts take precedence."""
    out: dict[str, Any] = {}
    for layer, st in hook_stats.items():
        grid = st.get("spatial_grid")
        if grid and len(grid) == 2:
            out[layer] = {"grid": [int(grid[0]), int(grid[1])], "num_prefix": 0}
    if declared:
        if "grid" in declared or "num_prefix" in declared:
            for layer in list(hook_stats.keys()):
                out.setdefault(layer, dict(declared))
        else:
            out.update({k: dict(v) for k, v in declared.items() if isinstance(v, Mapping)})
    return out or None


@dataclass
class CaptureResult:
    layers: list[str]
    activations: dict[str, np.ndarray]
    hook_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    token_maps: dict[str, np.ndarray] = field(default_factory=dict)
    graph: dict[str, Any] | None = None
    grad_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    grad_meta: dict[str, Any] = field(default_factory=dict)
    output: Any = None
    tokens: dict[str, np.ndarray] = field(default_factory=dict)
    attention_q0: dict[str, np.ndarray] = field(default_factory=dict)
    attention_stats: dict[str, dict[str, Any]] = field(default_factory=dict)


def resolve_named_taps(
    model: Any,
    taps: Mapping[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Resolve a mapping of ``{alias: selector}`` into ``(module_names, module_to_alias)``.

    Each selector can be:
      - an exact module name in ``model.named_modules()`` (e.g. ``"encoder.norm"``)
      - a glob pattern with ``*`` / ``?`` (e.g. ``"encoder.blocks.*"``)
      - a regex prefixed with ``"regex:"`` (e.g. ``"regex:^blocks\\.[0-9]+$"``)
    """
    named = [name for name, _ in model.named_modules() if name]
    named_set = set(named)
    ordered_mods: list[str] = []
    mod_to_alias: dict[str, str] = {}

    for alias, selector in taps.items():
        alias_str = str(alias).strip()
        sel = str(selector).strip()
        if not alias_str or not sel:
            continue
        matched: list[str] = []
        if sel in named_set:
            matched = [sel]
        elif sel.startswith("regex:"):
            pat = re.compile(sel[len("regex:"):])
            matched = [n for n in named if pat.search(n)]
        elif any(ch in sel for ch in ("*", "?", "[")):
            matched = [n for n in named if fnmatch.fnmatch(n, sel)]
        else:
            matched = [n for n in named if n == sel or n.endswith("." + sel)]

        if len(matched) == 1:
            m = matched[0]
            if m not in mod_to_alias:
                ordered_mods.append(m)
            mod_to_alias[m] = alias_str
        elif len(matched) > 1:
            prefix = sel.split("*", 1)[0]
            for idx, m in enumerate(matched):
                suffix = m[len(prefix):].lstrip(".") if prefix and m.startswith(prefix) else str(idx)
                name_out = f"{alias_str}.{suffix}" if suffix else f"{alias_str}.{idx}"
                if m not in mod_to_alias:
                    ordered_mods.append(m)
                mod_to_alias[m] = name_out
    return ordered_mods, mod_to_alias


class LatentProbe:
    """Universal forward-hook probe for ANY PyTorch nn.Module (offline or during training).

    Supports automatic layer discovery (``layers="auto"``) and explicit named taps
    (``taps={"vit": "blocks.*", "pre_proj": "norm", "post_proj": "projector"}``) with
    semantic roles (``roles={"backbone": "pre_proj", "latent": "post_proj"}``).
    """

    def __init__(
        self,
        model: Any,
        *,
        layers: str | Sequence[str] | Callable[[str, Any], bool] = "auto",
        taps: Mapping[str, str] | None = None,
        roles: Mapping[str, str] | None = None,
        pool: str = "auto",
        eval_mode: bool = False,
        include_norms: bool = False,
        capture_tokens: bool = True,
        capture_residuals: bool = True,
        capture_output: bool = True,
        output_name: str = "output",
        max_auto_layers: int = 32,
        capture_token_layers: str | Sequence[str] | None = None,
        capture_attention: bool = False,
        token_layout: Mapping[str, Any] | None = None,
    ) -> None:
        self._torch = _import_torch()
        self.model = model
        self.pool = pool
        self.eval_mode = bool(eval_mode)
        self.include_norms = bool(include_norms)
        self.capture_tokens = bool(capture_tokens)
        self.capture_residuals = bool(capture_residuals)
        self.capture_output = bool(capture_output)
        self.output_name = str(output_name)
        self.roles: dict[str, str] = {str(k): str(v) for k, v in (roles or {}).items()}
        self._module_to_alias: dict[str, str] = {}
        if taps:
            mods, mod_map = resolve_named_taps(model, taps)
            self.target_layers = mods
            self._module_to_alias = mod_map
        else:
            self.target_layers = discover_layers(
                model,
                layers=layers,
                include_norms=include_norms,
                max_auto_layers=max_auto_layers,
            )
        self.capture_token_layers = capture_token_layers
        self.capture_attention = bool(capture_attention)
        self.token_layout = dict(token_layout) if token_layout else None

    def _alias_of(self, mod_name: str) -> str:
        return self._module_to_alias.get(mod_name, mod_name)

    def model_info(self) -> dict[str, Any]:
        total_params = int(sum(p.numel() for p in self.model.parameters()))
        trainable_params = int(
            sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        )
        return {
            "class": type(self.model).__name__,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "target_layers": [self._alias_of(l) for l in self.target_layers],
            "roles": dict(self.roles),
            "pool": self.pool,
        }

    def _move_batch(self, batch: Any, device: Any) -> Any:
        torch = self._torch
        if isinstance(batch, torch.Tensor):
            return batch.to(device)
        if isinstance(batch, Mapping):
            return {k: self._move_batch(v, device) for k, v in batch.items()}
        if isinstance(batch, tuple):
            return tuple(self._move_batch(v, device) for v in batch)
        if isinstance(batch, list):
            return [self._move_batch(v, device) for v in batch]
        return batch

    def _model_device(self) -> Any | None:
        for param in self.model.parameters():
            return param.device
        for buf in self.model.buffers():
            return buf.device
        return None

    def capture(
        self,
        batch: Any,
        *,
        forward_fn: Callable[[Any, Any], Any] | None = None,
        losses_fn: Callable[..., Any] | None = None,
        move_to_model_device: bool = True,
    ) -> CaptureResult:
        """Run one forward pass, capturing execution-ordered embeddings, DAG topology, and optional
        non-invasive Task-vs-Regularizer gradient conflict stats (via torch.autograd.grad)."""
        torch = _import_torch()
        named = dict(self.model.named_modules())
        execution_order: list[str] = []
        activations: dict[str, np.ndarray] = {}
        hook_stats: dict[str, dict[str, Any]] = {}
        inner_bn_stats: dict[str, dict[str, Any]] = {}
        token_maps: dict[str, np.ndarray] = {}
        handles: list[Any] = []
        kept_tokens: dict[str, np.ndarray] = {}
        attn_q0: dict[str, np.ndarray] = {}
        attn_stats: dict[str, dict[str, Any]] = {}
        if self.capture_token_layers == "auto":
            token_layer_set = set(self.target_layers)
        elif self.capture_token_layers:
            token_layer_set = set(self.capture_token_layers)
        else:
            token_layer_set = set()

        need_grad = losses_fn is not None
        live_tensors: dict[str, Any] = {}
        fn_to_layer: dict[Any, str] = {}
        tensor_id_to_layer: dict[int, str] = {}
        kept_refs: list[Any] = []
        parents_map: dict[str, list[str]] = {}
        flow_parents_map: dict[str, list[str]] = {}
        raw_edges: list[dict[str, str]] = []
        edge_keys: set[tuple[str, str]] = set()

        def add_edge(src: str, dst: str, kind: str = "flow") -> None:
            if src == dst or (src, dst) in edge_keys:
                return
            edge_keys.add((src, dst))
            raw_edges.append({"source": src, "target": dst, "kind": kind})

        def make_hook(name: str, module: Any):
            mod_params = int(sum(p.numel() for p in module.parameters()))

            def hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
                tensor = _extract_primary_tensor(output, torch)
                if tensor is None or tensor.ndim == 0:
                    return
                vec, stats, tmap = _reduce_tensor_and_stats(
                    tensor, pool=self.pool, capture_tokens=self.capture_tokens
                )
                stats["module_type"] = type(module).__name__
                stats["params"] = mod_params

                inp_tensors = _collect_tensors(inputs, torch)
                discovered: list[str] = []
                if need_grad and fn_to_layer:
                    discovered = _upstream_hooked_layers(inp_tensors, fn_to_layer, exclude=name)
                    if not discovered:
                        discovered = _upstream_hooked_layers([tensor], fn_to_layer, exclude=name)
                else:
                    for it in inp_tensors:
                        owner = tensor_id_to_layer.get(id(it))
                        if owner and owner != name and owner not in discovered:
                            discovered.append(owner)
                    if not discovered and execution_order:
                        prev = execution_order[-1]
                        if prev != name:
                            discovered = [prev]

                order_pos = {ln: idx for idx, ln in enumerate(execution_order)}
                discovered.sort(key=lambda ln: order_pos.get(ln, -1))
                # Keep direct (maximal) parents as main "flow" edges + at most immediate 1-hop residual skips
                direct_parents = [
                    p
                    for p in discovered
                    if not any(other != p and _is_ancestor(p, other, parents_map) for other in discovered)
                ]
                direct_set = set(direct_parents)
                skip_parents = [
                    p
                    for p in discovered
                    if p not in direct_set
                    and any(p in flow_parents_map.get(d, ()) for d in direct_parents)
                ]
                kept_parents = direct_parents + skip_parents
                kept_parents.sort(key=lambda ln: order_pos.get(ln, -1))
                for p in kept_parents:
                    add_edge(p, name, kind="flow" if p in direct_set else "skip")
                parents_map[name] = list(kept_parents)
                flow_parents_map[name] = list(direct_parents)

                # Residual stream update ratio & input-output cosine when shapes match
                if self.capture_residuals and inputs:
                    inp_tensor = _extract_primary_tensor(inputs[0], torch)
                    if (
                        inp_tensor is not None
                        and tuple(inp_tensor.shape) == tuple(tensor.shape)
                        and inp_tensor.ndim >= 2
                    ):
                        x_f = inp_tensor.detach().float().reshape(inp_tensor.shape[0], -1)
                        y_f = tensor.detach().float().reshape(tensor.shape[0], -1)
                        delta = y_f - x_f
                        x_norm = torch.linalg.norm(x_f, dim=1)
                        d_norm = torch.linalg.norm(delta, dim=1)
                        y_norm = torch.linalg.norm(y_f, dim=1)
                        valid = x_norm > 1e-8
                        if valid.any():
                            stats["residual_update_ratio"] = float(
                                (d_norm[valid] / x_norm[valid]).mean().item()
                            )
                        valid_both = (x_norm > 1e-8) & (y_norm > 1e-8)
                        if valid_both.any():
                            cos = (x_f[valid_both] * y_f[valid_both]).sum(dim=1) / (
                                x_norm[valid_both] * y_norm[valid_both]
                            )
                            stats["io_cosine"] = float(cos.clamp(-1.0, 1.0).mean().item())

                # BatchNorm pre-BN std & batch-vs-running drift diagnostic
                if _is_batchnorm(module, torch) and inputs:
                    inp_tensor = _extract_primary_tensor(inputs[0], torch)
                    stats.update(_compute_pre_bn_stats(inp_tensor, module, torch))
                elif name in inner_bn_stats:
                    stats.update(inner_bn_stats[name])

                if name not in activations:
                    execution_order.append(name)
                activations[name] = vec
                hook_stats[name] = stats
                if tmap is not None:
                    token_maps[name] = tmap
                if name in token_layer_set:
                    tok = _tensor_tokens(tensor)
                    if tok is not None:
                        kept_tokens[name] = tok

                tensor_id_to_layer[id(tensor)] = name
                if need_grad:
                    live_tensors[name] = tensor
                    if getattr(tensor, "grad_fn", None) is not None:
                        fn_to_layer[tensor.grad_fn] = name
                else:
                    kept_refs.append(tensor)

            return hook

        def make_inner_bn_hook(parent_name: str, sub_name: str, bn_mod: Any):
            def _bn_hook(_mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
                if not inputs:
                    return
                inp_tensor = _extract_primary_tensor(inputs[0], torch)
                bn_diag = _compute_pre_bn_stats(inp_tensor, bn_mod, torch)
                if bn_diag:
                    bn_diag["pre_bn_submodule"] = sub_name
                    inner_bn_stats[parent_name] = bn_diag

            return _bn_hook

        was_training = bool(self.model.training)
        grad_stats: dict[str, dict[str, Any]] = {}
        grad_meta: dict[str, Any] = {}
        loss_nodes: list[dict[str, Any]] = []

        try:
            if self.capture_attention:
                from latentlab.attention import compute_attention, find_attention_modules
                from latentlab.spatial import attention_head_stats

                attn_map = find_attention_modules(self.model, self.target_layers, torch)

                def make_attn_hook(block: str, kind: str):
                    out_label = self._alias_of(block)

                    def _attn_hook(mod: Any, args: tuple, kwargs: dict, _out: Any) -> None:
                        probs = compute_attention(mod, kind, args, kwargs, torch)
                        if probs is None:
                            return
                        arr = probs.detach().float().cpu().numpy()
                        layout = _layout_from(self.token_layout, out_label, arr.shape[-1])
                        st = attention_head_stats(arr, layout)
                        st["layout"] = layout
                        st["attention_module"] = attn_map[block][0]
                        st["kind"] = kind
                        attn_stats[out_label] = st
                        attn_q0[out_label] = arr[:, :, 0, :].astype(np.float16)

                    return _attn_hook

                for block, (mod_name, kind) in attn_map.items():
                    handles.append(
                        named[mod_name].register_forward_hook(make_attn_hook(block, kind), with_kwargs=True)
                    )

            target_set = set(self.target_layers)
            for name in self.target_layers:
                if name in named:
                    mod = named[name]
                    out_label = self._alias_of(name)
                    if not _is_batchnorm(mod, torch):
                        for sub_name, sub_mod in mod.named_modules():
                            if sub_name and _is_batchnorm(sub_mod, torch):
                                full_sub = f"{name}.{sub_name}"
                                if full_sub not in target_set:
                                    handles.append(
                                        sub_mod.register_forward_hook(
                                            make_inner_bn_hook(out_label, sub_name, sub_mod)
                                        )
                                    )
                    handles.append(mod.register_forward_hook(make_hook(out_label, mod)))

            if self.eval_mode and was_training:
                self.model.eval()
            device = self._model_device() if move_to_model_device else None
            prepared = self._move_batch(batch, device) if device is not None else batch
            grad_ctx = torch.enable_grad() if need_grad else torch.no_grad()
            with grad_ctx:
                if forward_fn is not None:
                    out = forward_fn(self.model, prepared)
                elif isinstance(prepared, Mapping):
                    out = self.model(**prepared)
                else:
                    out = self.model(prepared)

                # Ensure final model output is captured as the reference embedding if not already identical to last layer
                if self.capture_output:
                    out_tensor = _extract_primary_tensor(out, torch)
                    if out_tensor is not None and out_tensor.ndim >= 2:
                        vec, stats, tmap = _reduce_tensor_and_stats(
                            out_tensor, pool=self.pool, capture_tokens=self.capture_tokens
                        )
                        stats["module_type"] = "model_output"
                        duplicate = False
                        if execution_order:
                            last = activations[execution_order[-1]]
                            if last.shape == vec.shape and np.allclose(last, vec, atol=1e-6, rtol=1e-5):
                                duplicate = True
                        if not duplicate:
                            out_name = self.output_name
                            if out_name in activations:
                                out_name = f"{out_name}_final"
                            prev_parents: list[str] = []
                            if need_grad and fn_to_layer:
                                prev_parents = _upstream_hooked_layers([out_tensor], fn_to_layer)
                            if not prev_parents and execution_order:
                                prev_parents = [execution_order[-1]]
                            for p in prev_parents:
                                add_edge(p, out_name, kind="flow")
                            execution_order.append(out_name)
                            activations[out_name] = vec
                            hook_stats[out_name] = stats
                            if tmap is not None:
                                token_maps[out_name] = tmap
                            if need_grad:
                                live_tensors[out_name] = out_tensor
                                if getattr(out_tensor, "grad_fn", None) is not None:
                                    fn_to_layer[out_tensor.grad_fn] = out_name

                if losses_fn is not None and execution_order:
                    loss_task, loss_reg, task_label, reg_label = _invoke_losses_fn(
                        losses_fn, out, live_tensors
                    )
                    grad_layers = [
                        ln
                        for ln in execution_order
                        if ln in live_tensors
                        and isinstance(live_tensors[ln], torch.Tensor)
                        and live_tensors[ln].requires_grad
                    ]
                    grad_tensors = [live_tensors[ln] for ln in grad_layers]

                    has_task = isinstance(loss_task, torch.Tensor) and bool(loss_task.requires_grad)
                    has_reg = isinstance(loss_reg, torch.Tensor) and bool(loss_reg.requires_grad)

                    gt_map: dict[str, np.ndarray | None] = {ln: None for ln in execution_order}
                    gr_map: dict[str, np.ndarray | None] = {ln: None for ln in execution_order}

                    if grad_tensors and has_task:
                        raw_gt = torch.autograd.grad(
                            loss_task,
                            grad_tensors,
                            retain_graph=has_reg,
                            allow_unused=True,
                        )
                        for ln, g in zip(grad_layers, raw_gt):
                            if g is not None:
                                gt_map[ln] = g.detach().float().cpu().numpy()

                    if grad_tensors and has_reg:
                        raw_gr = torch.autograd.grad(
                            loss_reg,
                            grad_tensors,
                            retain_graph=False,
                            allow_unused=True,
                        )
                        for ln, g in zip(grad_layers, raw_gr):
                            if g is not None:
                                gr_map[ln] = g.detach().float().cpu().numpy()

                    for ln in execution_order:
                        grad_stats[ln] = gradient_conflict_stats(gt_map[ln], gr_map[ln])

                    task_val = (
                        float(loss_task.detach().item())
                        if isinstance(loss_task, torch.Tensor)
                        else (float(loss_task) if loss_task is not None else None)
                    )
                    reg_val = (
                        float(loss_reg.detach().item())
                        if isinstance(loss_reg, torch.Tensor)
                        else (float(loss_reg) if loss_reg is not None else None)
                    )
                    grad_meta = {
                        "task_label": task_label,
                        "reg_label": reg_label,
                        "task_loss": task_val,
                        "reg_loss": reg_val,
                        "has_task_grad": has_task,
                        "has_reg_grad": has_reg,
                    }

                    if loss_task is not None:
                        t_parents = (
                            _upstream_hooked_layers([loss_task], fn_to_layer) if has_task else []
                        )
                        if not t_parents and execution_order:
                            t_parents = [execution_order[-1]]
                        loss_nodes.append(
                            {
                                "id": "__loss_task__",
                                "kind": "loss",
                                "role": "task",
                                "label": task_label,
                                "value": task_val,
                                "active": has_task,
                            }
                        )
                        for p in t_parents:
                            add_edge(p, "__loss_task__", kind="loss_task")

                    if loss_reg is not None:
                        r_parents = (
                            _upstream_hooked_layers([loss_reg], fn_to_layer) if has_reg else []
                        )
                        if not r_parents and execution_order:
                            r_parents = [execution_order[-1]]
                        loss_nodes.append(
                            {
                                "id": "__loss_reg__",
                                "kind": "loss",
                                "role": "reg",
                                "label": reg_label,
                                "value": reg_val,
                                "active": has_reg,
                            }
                        )
                        for p in r_parents:
                            add_edge(p, "__loss_reg__", kind="loss_reg")
        finally:
            for handle in handles:
                handle.remove()
            kept_refs.clear()
            live_tensors.clear()
            if self.eval_mode and was_training:
                self.model.train(True)

        graph_nodes: list[dict[str, Any]] = []
        for ln in execution_order:
            hs = hook_stats.get(ln) or {}
            graph_nodes.append(
                {
                    "id": ln,
                    "kind": "layer",
                    "label": ln,
                    "module_type": hs.get("module_type", "Module"),
                    "shape": hs.get("raw_shape"),
                    "params": hs.get("params"),
                }
            )
        graph_nodes.extend(loss_nodes)
        graph = {"nodes": graph_nodes, "edges": raw_edges}

        return CaptureResult(
            layers=execution_order,
            activations=activations,
            hook_stats=hook_stats,
            token_maps=token_maps,
            graph=graph,
            grad_stats=grad_stats,
            grad_meta=grad_meta,
            output=out,
            tokens=kept_tokens,
            attention_q0=attn_q0,
            attention_stats=attn_stats,
        )

    def capture_loader(
        self,
        loader: Iterable[Any],
        *,
        max_samples: int = 512,
        forward_fn: Callable[[Any, Any], Any] | None = None,
        extract_inputs: Callable[[Any], Any] | None = None,
    ) -> CaptureResult:
        """Capture and concatenate activations across multiple batches from any iterable/DataLoader."""
        order: list[str] = []
        acc_acts: dict[str, list[np.ndarray]] = {}
        acc_tmaps: dict[str, list[np.ndarray]] = {}
        acc_stats: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        acc_tokens: dict[str, list[np.ndarray]] = {}
        acc_q0: dict[str, list[np.ndarray]] = {}
        acc_attn_stats: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        first_graph: dict[str, Any] | None = None
        collected = 0

        for raw_batch in loader:
            if collected >= max_samples:
                break
            if extract_inputs is not None:
                model_input = extract_inputs(raw_batch)
            elif isinstance(raw_batch, (tuple, list)) and len(raw_batch) >= 1:
                model_input = raw_batch[0]
            else:
                model_input = raw_batch

            res = self.capture(model_input, forward_fn=forward_fn)
            if not res.layers:
                continue
            if first_graph is None and res.graph is not None:
                first_graph = res.graph
            batch_n = int(res.activations[res.layers[0]].shape[0])
            take = min(batch_n, max_samples - collected)
            if not order:
                order = list(res.layers)
            for layer in order:
                if layer not in res.activations:
                    continue
                acc_acts.setdefault(layer, []).append(res.activations[layer][:take])
                if layer in res.token_maps:
                    acc_tmaps.setdefault(layer, []).append(res.token_maps[layer][:take])
                if layer in res.hook_stats:
                    acc_stats.setdefault(layer, []).append((take, res.hook_stats[layer]))
                if layer in res.tokens:
                    acc_tokens.setdefault(layer, []).append(res.tokens[layer][:take])
                if layer in res.attention_q0:
                    acc_q0.setdefault(layer, []).append(res.attention_q0[layer][:take])
                if layer in res.attention_stats:
                    acc_attn_stats.setdefault(layer, []).append((take, res.attention_stats[layer]))
            collected += take

        merged_acts = {
            layer: np.concatenate(chunks, axis=0)
            for layer, chunks in acc_acts.items()
        }
        merged_tmaps = {
            layer: np.concatenate(chunks, axis=0)
            for layer, chunks in acc_tmaps.items()
            if len(chunks) == len(acc_acts.get(layer, []))
        }
        merged_stats: dict[str, dict[str, Any]] = {}
        for layer, items in acc_stats.items():
            base = dict(items[0][1])
            total_w = float(sum(w for w, _ in items))
            for key in (
                "zero_activation_fraction",
                "token_norm_max_ratio",
                "token_cosine_mean",
                "token_dc_fraction",
                "token_residual_erank",
                "residual_update_ratio",
                "io_cosine",
                "pre_bn_std_mean",
                "pre_bn_std_median",
                "pre_bn_std_p10",
                "pre_bn_std_min",
                "pre_bn_cef",
                "pre_bn_dead_frac",
                "bn_var_ratio",
                "bn_mean_shift",
            ):
                vals = [(w, d[key]) for w, d in items if key in d and d[key] is not None]
                if vals:
                    w_sum = float(sum(w for w, _ in vals))
                    base[key] = float(sum(w * v for w, v in vals) / max(w_sum, 1.0))
            merged_stats[layer] = base

        from latentlab.spatial import aggregate_head_stats

        final_order = [layer for layer in order if layer in merged_acts]
        n_batches = {layer: len(chunks) for layer, chunks in acc_acts.items()}
        return CaptureResult(
            layers=final_order,
            activations=merged_acts,
            hook_stats=merged_stats,
            token_maps=merged_tmaps,
            graph=first_graph,
            tokens={
                layer: np.concatenate(chunks, axis=0)
                for layer, chunks in acc_tokens.items()
                if len(chunks) == n_batches.get(layer)
            },
            attention_q0={
                layer: np.concatenate(chunks, axis=0)
                for layer, chunks in acc_q0.items()
                if len(chunks) == n_batches.get(layer)
            },
            attention_stats={layer: aggregate_head_stats(items) for layer, items in acc_attn_stats.items()},
        )

    def log_step(
        self,
        store: RunStore,
        step: int,
        batch_or_loader: Any,
        *,
        is_loader: bool = False,
        max_samples: int = 512,
        forward_fn: Callable[[Any, Any], Any] | None = None,
        losses_fn: Callable[..., Any] | None = None,
        extract_inputs: Callable[[Any], Any] | None = None,
        scalars: Mapping[str, float] | None = None,
        ref_layer: str | None = None,
        roles: Mapping[str, str] | None = None,
        compute: str = "eager",
        metadata: Mapping[str, Sequence[Any]] | None = None,
        texts: Sequence[str] | None = None,
        images: Sequence[np.ndarray] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """One-line training-loop logger: captures internal embeddings, DAG topology & optional gradients."""
        if is_loader:
            if losses_fn is not None:
                warnings.warn(
                    "losses_fn is ignored when is_loader=True; pass a single canary batch for gradient conflict.",
                    UserWarning,
                    stacklevel=2,
                )
            res = self.capture_loader(
                batch_or_loader,
                max_samples=max_samples,
                forward_fn=forward_fn,
                extract_inputs=extract_inputs,
            )
        else:
            res = self.capture(batch_or_loader, forward_fn=forward_fn, losses_fn=losses_fn)
        if not res.layers:
            raise RuntimeError("LatentProbe captured zero layers during forward pass")
        n_samples = int(res.activations[res.layers[0]].shape[0])

        meta = store.read_meta()
        if not meta.get("model"):
            RunStore(store.root, model_info=self.model_info())
        if metadata is not None or texts is not None or images is not None:
            store.set_samples(n_samples, metadata=metadata, texts=texts, images=images)

        merged_roles = dict(self.roles)
        if roles:
            merged_roles.update({str(k): str(v) for k, v in roles.items()})
        effective_ref = ref_layer or merged_roles.get("latent") or merged_roles.get("post_proj")

        return store.log_step(
            step,
            res.activations,
            layer_order=res.layers,
            hook_stats=res.hook_stats,
            token_maps=res.token_maps,
            graph=res.graph,
            grad_stats=res.grad_stats or None,
            grad_meta=res.grad_meta or None,
            scalars=scalars,
            ref_layer=effective_ref,
            roles=merged_roles or None,
            compute=compute,
            tokens=res.tokens or None,
            attention=res.attention_q0 or None,
            attention_stats=res.attention_stats or None,
            token_layout=_merged_layout(self.token_layout, res.hook_stats),
        )
