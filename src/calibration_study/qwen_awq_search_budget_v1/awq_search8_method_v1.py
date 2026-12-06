"""AWQ-style Qwen2 reimplementation for the FP16/RTN/AWQ project.

Quality experiment only: quantized/dequantized weights are stored in FP16.
This is NOT a packed INT4 inference backend and cannot establish memory savings.

Algorithm reference: MIT Han Lab llm-awq, awq/quantize/{auto_scale,auto_clip,
pre_quant}.py, https://github.com/mit-han-lab/llm-awq .
Reference revision inspected: d6e797a42b9ef7778de8ee2352116e0f48a78d61.
Uses the reference scale grid (alpha = 0, .05, ..., .95), attention/MLP/linear
reconstruction scopes, equivalent folded transformations, and per-group clipping
ratios (1.0, .95, ..., .55). Q/K are excluded from clipping. Attention-output
scaling is skipped when V and O weight shapes differ, as in the reference.

Documented adaptations: batch-one reconstruction over every calibration sequence;
FP32 quantizer arithmetic matching the project's RTN; FP32 means and clipping
error calculations; grouped dot products avoid a large broadcast temporary;
modern Qwen2 tensor returns and externally supplied rotary embeddings; per-block
checkpoints. This is an independent reimplementation, not an official-library run
or a claim of bitwise reproduction. Quantizer arithmetic/rounding and calibration
sampling differ from the reference defaults. Validate on the actual GPU before
treating its outputs as experimental results.
"""

# Algorithm adapted from MIT Han Lab llm-awq (MIT License):
# Copyright (c) 2023 MIT HAN Lab
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from pathlib import Path
import copy
import gc
import hashlib
import json
import math
import shutil
import time
import torch
from tqdm.auto import tqdm

VERSION = "qwen-awq-search-budget-v1"
POLICY = 'full20'
BUDGET = {'full20':20,'uniform8':8,'adaptive8':8}
FIXED = (0,3,5,8,11,14,16,19)
COARSE = (0,6,13,19)

def trial_indices(policy, history):
    """Use integer indices on alpha=i/20. Refine only after observing four coarse losses."""
    if policy == 'full20':
        yield from range(20); return
    if policy == 'uniform8':
        yield from FIXED; return
    if policy != 'adaptive8': raise ValueError(policy)
    yield from COARSE
    if len(history) != 4: raise RuntimeError("Four live coarse trials required.")
    j = min(range(4), key=lambda k:(history[k]["mse"], COARSE[k]))
    center = COARSE[j]
    yield from sorted(set(range(20))-set(COARSE),key=lambda i:(abs(i-center),i))[:4]

SCALE_GRID = tuple(i / 20 for i in range(20))
CLIP_GRID = tuple(1 - i / 20 for i in range(10))


def tree_to(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(tree_to(v, device) for v in value)
    if isinstance(value, list):
        return [tree_to(v, device) for v in value]
    if isinstance(value, dict):
        return {k: tree_to(v, device) for k, v in value.items()}
    return value


def tensor_output(value):
    value = value[0] if isinstance(value, tuple) else value
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        raise TypeError("Expected a [batch, sequence, channel] tensor.")
    return value


@torch.no_grad()
def quantize_weight(weight, group_size=128):
    """Exactly the project's uniform asymmetric RTN quantizer."""
    shape, dtype = weight.shape, weight.dtype
    if weight.ndim != 2 or shape[1] % group_size:
        raise ValueError("Weight input dimension must be divisible by group_size.")
    groups = weight.float().reshape(-1, group_size)
    lo = groups.amin(1, keepdim=True)
    hi = groups.amax(1, keepdim=True)
    step = (hi - lo).clamp(min=1e-5) / 15
    zero = (-torch.round(lo / step)).clamp(0, 15)
    codes = (torch.round(groups / step) + zero).clamp(0, 15)
    return ((codes - zero) * step).reshape(shape).to(dtype)


@torch.no_grad()
def collect_features(block, hidden, kwargs, collect=True):
    """Keep four unique activation streams; Q/K/V and gate/up share inputs."""
    names = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
    features = {name: [] for name in names}
    handles, outputs = [], []
    device = next(block.parameters()).device
    call_kwargs = tree_to(kwargs, device)

    def make_hook(name):
        def hook(module, args):
            features[name].append(args[0].detach().cpu())
        return hook

    try:
        if collect:
            for name in names:
                handles.append(block.get_submodule(name).register_forward_pre_hook(make_hook(name)))
        for sample in hidden.split(1):
            y = tensor_output(block(sample.to(device), **call_kwargs))
            if not torch.isfinite(y).all():
                raise RuntimeError("Non-finite original block output.")
            outputs.append(y.detach().cpu())
    finally:
        for handle in handles:
            handle.remove()
    if collect:
        features = {k: torch.cat(v, dim=0) for k, v in features.items()}
    else:
        features = {}
    return torch.cat(outputs, dim=0), features


@torch.no_grad()
def search_scale(module, linears, inputs, kwargs, group_size, label):
    device = next(module.parameters()).device
    kwargs = tree_to(kwargs, device)
    originals = [layer.weight.detach().clone() for layer in linears]
    # Accumulate channel means without materializing a full FP32 CPU activation tensor.
    magnitude = torch.zeros(inputs.shape[-1], device=device, dtype=torch.float32)
    reference = []
    count = 0
    for sample in inputs.split(1):
        x = sample.to(device)
        magnitude.add_(x.float().abs().sum((0, 1)))
        count += x.shape[0] * x.shape[1]
        reference.append(tensor_output(module(x, **kwargs)).detach().cpu())
    magnitude.div_(count)
    best_loss, best_scale, best_alpha = math.inf, None, None
    history = []
    try:
        for candidate in trial_indices(POLICY, history):
            alpha = SCALE_GRID[candidate]
            scales = magnitude.pow(alpha).clamp(min=1e-4)
            scales /= (scales.max() * scales.min()).sqrt()
            scales = scales.to(originals[0].dtype)
            if not torch.isfinite(scales).all() or not (scales > 0).all():
                raise RuntimeError("Invalid scaling factors.")
            for layer, original in zip(linears, originals):
                scaled = (original.float() * scales.float()).to(original.dtype)
                reconstructed = quantize_weight(scaled, group_size)
                layer.weight.copy_((reconstructed.float() / scales.float()).to(original.dtype))
            squared_error, elements = 0.0, 0
            for sample, expected in zip(inputs.split(1), reference):
                actual = tensor_output(module(sample.to(device), **kwargs))
                delta = actual.float() - expected.to(device).float()
                squared_error += delta.square().sum().item()
                elements += delta.numel()
            loss = squared_error / elements
            if not math.isfinite(loss):
                raise RuntimeError(f"Non-finite reconstruction loss at alpha={alpha}.")
            history.append({"alpha": alpha, "mse": loss})
            if loss < best_loss or (loss == best_loss and best_alpha is not None and alpha < best_alpha):
                best_loss, best_scale, best_alpha = loss, scales.detach().cpu().clone(), alpha
    finally:
        for layer, original in zip(linears, originals):
            layer.weight.copy_(original)
    assert best_loss <= history[0]["mse"]
    return best_scale, {"alpha": best_alpha, "rtn_mse": history[0]["mse"],
                        "selected_mse": best_loss, "history": history}


def scale_specs(block):
    specs = [("attention_input", "input_layernorm",
              ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
              "self_attn.q_proj", "self_attn")]
    if block.self_attn.v_proj.weight.shape == block.self_attn.o_proj.weight.shape:
        specs.append(("attention_output", "self_attn.v_proj", ["self_attn.o_proj"],
                      "self_attn.o_proj", "self_attn.o_proj"))
    specs.extend([
        ("mlp_input", "post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"],
         "mlp.gate_proj", "mlp"),
        ("mlp_output", "mlp.up_proj", ["mlp.down_proj"], "mlp.down_proj", "mlp.down_proj"),
    ])
    return specs


@torch.no_grad()
def apply_scales(block, recipes, features=None):
    for entry in recipes:
        previous = block.get_submodule(entry["previous"])
        scales = entry["scales"].to(previous.weight.device, previous.weight.dtype)
        if isinstance(previous, torch.nn.Linear):
            if previous.weight.shape[0] != scales.numel():
                raise ValueError("Cannot fold scaling into this projection.")
            previous.weight.div_(scales[:, None])
        else:
            previous.weight.div_(scales)
        if getattr(previous, "bias", None) is not None:
            previous.bias.div_(scales)
        for name in entry["layers"]:
            block.get_submodule(name).weight.mul_(scales[None, :])
        if features is not None:
            features[entry["feature"]].div_(scales.cpu())


@torch.no_grad()
def search_clip(weight, features, group_size=128, sample_tokens=512, row_chunk=128):
    """Reference per-group partial-output objective, with FP32 dot products."""
    device, dtype = weight.device, weight.dtype
    flat = features.reshape(-1, features.shape[-1])
    sampled = flat[::max(1, flat.shape[0] // sample_tokens)][:sample_tokens]
    x = sampled.to(device).float().reshape(-1, weight.shape[1] // group_size, group_size)
    thresholds, gains = [], []
    for start in range(0, weight.shape[0], row_chunk):
        raw = weight[start:start + row_chunk].detach().float()
        w = raw.reshape(raw.shape[0], -1, group_size)
        max_abs = w.abs().amax(-1, keepdim=True)
        expected = torch.einsum("ogn,tgn->otg", w, x)
        best_error = torch.full_like(max_abs.squeeze(-1), math.inf)
        best_limit = max_abs.clone()
        initial_error = None
        for ratio in CLIP_GRID:
            limit = (max_abs * ratio).to(dtype).float()
            clipped = torch.minimum(torch.maximum(w, -limit), limit)
            q = quantize_weight(clipped.reshape_as(raw).to(dtype), group_size).float().reshape_as(w)
            actual = torch.einsum("ogn,tgn->otg", q, x)
            error = (actual - expected).square().mean(dim=1)
            if not torch.isfinite(error).all():
                raise RuntimeError("Non-finite clipping objective.")
            if initial_error is None:
                initial_error = error.clone()
            improves = error < best_error
            best_error = torch.where(improves, error, best_error)
            best_limit = torch.where(improves[..., None], limit, best_limit)
        thresholds.append(best_limit.to(dtype).cpu())
        gains.append((initial_error.sum().item(), best_error.sum().item(), best_error.numel()))
    n = sum(g[2] for g in gains)
    return torch.cat(thresholds), {
        "unclipped_group_mse": sum(g[0] for g in gains) / n,
        "selected_group_mse": sum(g[1] for g in gains) / n,
        "sampled_tokens": x.shape[0],
    }


@torch.no_grad()
def apply_clips(block, entries, group_size):
    for entry in entries:
        weight = block.get_submodule(entry["name"]).weight
        limit = entry["limits"].to(weight.device, weight.dtype)
        groups = weight.reshape(weight.shape[0], -1, group_size)
        groups.copy_(torch.minimum(torch.maximum(groups, -limit), limit))


@torch.no_grad()
def quantize_block(block, group_size):
    for module in block.modules():
        if isinstance(module, torch.nn.Linear):
            module.weight.copy_(quantize_weight(module.weight, group_size))


@torch.no_grad()
def equivalence_error(block, inputs, original_outputs, kwargs):
    """Check four spread-out calibration examples before any clipping/rounding."""
    device = next(block.parameters()).device
    kwargs = tree_to(kwargs, device)
    indices = sorted(set([0, len(inputs) // 3, 2 * len(inputs) // 3, len(inputs) - 1]))
    error, signal = 0.0, 0.0
    for i in indices:
        output = tensor_output(block(inputs[i:i+1].to(device), **kwargs)).float()
        reference = original_outputs[i:i+1].to(device).float()
        error += (output - reference).square().sum().item()
        signal += reference.square().sum().item()
    relative_rms = math.sqrt(error / max(signal, 1e-30))
    if not math.isfinite(relative_rms) or relative_rms > 0.02:
        raise RuntimeError(f"Scaling-equivalence check failed: relative RMS={relative_rms:.6g}")
    return relative_rms


def atomic_json(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temporary.replace(path)


def atomic_torch_save(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


@torch.no_grad()
def run_awq(model_fp16, first_block_inputs, first_block_kwargs, *, metadata,
            output_dir="/content/awq_checkpoints_seed42", group_size=128):
    """Return (model_awq, summary). Rerunning resumes saved per-block recipes.

    Input model must be the unchanged FP16 baseline. Results in /content are
    temporary: use a mounted Drive directory or download checkpoints/results.
    This study worker mutates its own freshly loaded FP16 model; never pass a shared baseline.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("The complete experiment requires a CUDA GPU.")
    torch.backends.cuda.matmul.allow_tf32 = False
    if model_fp16.config.model_type != "qwen2":
        raise ValueError("This runner targets Qwen2/Qwen2.5 text models.")
    if first_block_inputs.ndim != 3 or first_block_inputs.shape[0] < 1:
        raise ValueError("Invalid captured block inputs.")
    if first_block_kwargs.get("past_key_values") is not None:
        raise ValueError("Calibration requires use_cache=False and no existing KV cache.")
    required = {"position_embeddings", "attention_mask"}
    if not required.issubset(first_block_kwargs):
        raise ValueError("Missing captured rotary embeddings or attention-mask argument.")
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    settings = {"version": VERSION, "metadata": metadata, "group_size": group_size,
                "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reference_revision": "d6e797a42b9ef7778de8ee2352116e0f48a78d61",
                "quantizer_arithmetic": "float32", "minimum_group_range": 1e-5,
                "matmul_allow_tf32": False,
                "candidate_universe": list(SCALE_GRID), "search_policy": POLICY, "trials_per_scope": BUDGET[POLICY], "clip_grid": list(CLIP_GRID),
                "clip_sample_tokens": 512, "batch_size": 1,
                "representation": "simulated_4bit_weights_stored_as_fp16",
                "calibration_propagation": "original FP16 outputs, as in llm-awq",
                "input_shape": list(first_block_inputs.shape),
                "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0)}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    manifest_path = outdir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["fingerprint"] != fingerprint:
            raise RuntimeError("Checkpoint settings differ. Choose a new output_dir.")
    atomic_json(manifest_path, {"fingerprint": fingerprint, **settings})
    if Path(__file__).resolve().parent != outdir.resolve():
        shutil.copy2(__file__, outdir / "awq_qwen_runner.py")
    started = time.perf_counter()
    model_awq = model_fp16.eval()  # Fresh private model in each study worker.
    hidden = first_block_inputs.detach().cpu()
    kwargs = first_block_kwargs
    summaries = []
    blocks = model_awq.model.layers
    for index, block in enumerate(blocks):
        torch.cuda.synchronize()
        block_started = time.perf_counter()
        print(f"\nBlock {index + 1}/{len(blocks)}", flush=True)
        checkpoint = outdir / f"block_{index:02d}.pt"
        # Original outputs are propagated, not outputs of already quantized blocks.
        next_hidden, features = collect_features(block, hidden, kwargs,
                                                  collect=not checkpoint.exists())
        if checkpoint.exists():
            recipe = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if recipe["fingerprint"] != fingerprint or recipe["index"] != index:
                raise RuntimeError("Checkpoint identity mismatch.")
            apply_scales(block, recipe["scales"])
            apply_clips(block, recipe["clips"], group_size)
            quantize_block(block, group_size)
            print("Restored saved block.", flush=True)
        else:
            torch.cuda.synchronize()
            scale_started = time.perf_counter()
            scale_entries, scale_log = [], {}
            for label, previous, names, feature, scope in scale_specs(block):
                scope_kwargs = {}
                if scope == "self_attn":
                    scope_kwargs = {k: v for k, v in kwargs.items()
                                    if k not in ("position_ids", "use_cache")}
                scales, log = search_scale(
                    block.get_submodule(scope), [block.get_submodule(n) for n in names],
                    features[feature], scope_kwargs, group_size, label)
                scale_entries.append({"previous": previous, "layers": names,
                                      "feature": feature, "scales": scales})
                scale_log[label] = log
            torch.cuda.synchronize()
            scale_seconds = time.perf_counter() - scale_started
            apply_scales(block, scale_entries, features)
            relative_rms = equivalence_error(block, hidden, next_hidden, kwargs)
            feature_for = {"self_attn.v_proj": "self_attn.q_proj",
                           "self_attn.o_proj": "self_attn.o_proj",
                           "mlp.gate_proj": "mlp.gate_proj", "mlp.up_proj": "mlp.gate_proj",
                           "mlp.down_proj": "mlp.down_proj"}
            clip_entries, clip_log = [], {}
            for name, feature in tqdm(feature_for.items(), desc="Clipping", leave=False):
                limits, log = search_clip(block.get_submodule(name).weight,
                                           features[feature], group_size)
                clip_entries.append({"name": name, "limits": limits})
                clip_log[name] = log
            apply_clips(block, clip_entries, group_size)
            quantize_block(block, group_size)
            torch.cuda.synchronize()
            block_summary = {"block": index, "scale_search": scale_log, "scale_seconds": scale_seconds,
                             "clip_search": clip_log, "scaling_relative_rms": relative_rms,
                             "elapsed_seconds": time.perf_counter() - block_started}
            recipe = {"fingerprint": fingerprint, "index": index,
                      "scales": scale_entries, "clips": clip_entries, "summary": block_summary}
            atomic_torch_save(checkpoint, recipe)
        summaries.append(recipe["summary"])
        atomic_json(outdir / "progress.json", {"completed_blocks": index + 1,
                                                "total_blocks": len(blocks), "blocks": summaries})
        print(f"Saved {index + 1}/{len(blocks)}; elapsed this block: "
              f"{time.perf_counter() - block_started:.1f}s", flush=True)
        hidden = next_hidden
        del features, recipe
        gc.collect()
        torch.cuda.empty_cache()
    summary = {**settings, "fingerprint": fingerprint, "complete": True,
               "completed_blocks": len(blocks), "blocks": summaries,
               "elapsed_seconds_this_invocation": time.perf_counter() - started}
    atomic_json(outdir / "awq_summary.json", summary)
    print("\nAWQ reimplementation complete. Ready for the same perplexity evaluation.", flush=True)
    return model_awq, summary
