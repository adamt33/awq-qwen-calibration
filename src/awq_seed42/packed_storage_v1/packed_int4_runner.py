"""Controlled INT4 packing for the AWQ course project.

Reference backend: two 4-bit codes per uint8, one FP32 scale and one uint8
zero point per 128 weights (4.3125 stored bits per quantized weight, before
file metadata). Embeddings, normalization, biases and lm_head stay FP16.
Weights are reconstructed temporarily for F.linear. This backend establishes
storage/resident/peak allocation measurements, NOT optimized INT4 speedups.
Never call model.half() on a packed model: scales must remain FP32.
Packed checkpoint files require this custom class; they are not standard AWQ
kernel checkpoints. Existing simulation/checkpoint files are not overwritten.
"""
from pathlib import Path
import copy, gc, hashlib, json, shutil, subprocess, sys, tempfile
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import awq_qwen_runner as awq


class PackedLinear(torch.nn.Module):
    def __init__(self, linear, group_size=128):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        if self.in_features % group_size or group_size % 2:
            raise ValueError("Input dimension must be divisible by an even group size.")
        w = linear.weight.detach().float().reshape(-1, group_size)
        lo, hi = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
        scale = (hi-lo).clamp(min=1e-5)/15
        zero = (-torch.round(lo/scale)).clamp(0,15)
        codes = (torch.round(w/scale)+zero).clamp(0,15).to(torch.uint8).reshape(-1)
        packed = codes[::2] | (codes[1::2] << 4)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scales", scale)
        self.register_buffer("zeros", zero.to(torch.uint8))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.compute_dtype = linear.weight.dtype

    def unpack(self):
        codes = torch.empty(self.out_features*self.in_features, device=self.packed_weight.device,
                            dtype=torch.uint8)
        codes[::2] = self.packed_weight & 15
        codes[1::2] = self.packed_weight >> 4
        groups = codes.reshape(-1,self.group_size).float()
        groups.sub_(self.zeros.float()).mul_(self.scales)
        return groups.reshape(self.out_features,self.in_features).to(self.compute_dtype)

    def forward(self, inputs):
        return F.linear(inputs, self.unpack(), self.bias)


@torch.no_grad()
def build_packed(source, method, checkpoint_dir=None, expected_awq=None, group_size=128):
    """Rebuild pre-quantization weights, then pack; never re-quantize simulated weights."""
    if method not in ("rtn","awq"):
        raise ValueError(method)
    source.to("cuda:0").eval()
    packed = copy.deepcopy(source).eval()
    if method == "awq":
        manifest = json.loads((Path(checkpoint_dir)/"manifest.json").read_text())
        script_hash = hashlib.sha256(Path(awq.__file__).read_bytes()).hexdigest()
        if manifest["implementation_sha256"] != script_hash:
            raise RuntimeError("Use the exact AWQ runner that produced these checkpoints.")
    verified, verified_simulation = 0, 0
    for i, block in enumerate(tqdm(packed.model.layers, desc=f"Packing {method.upper()}")):
        if method == "awq":
            recipe = torch.load(Path(checkpoint_dir)/f"block_{i:02d}.pt",
                                map_location="cpu", weights_only=True)
            if recipe["fingerprint"] != manifest["fingerprint"] or recipe["index"] != i:
                raise RuntimeError("Checkpoint identity mismatch.")
            awq.apply_scales(block,recipe["scales"])
            awq.apply_clips(block,recipe["clips"],group_size)
        names = [n for n,m in block.named_modules() if isinstance(m,torch.nn.Linear)]
        for name in names:
            linear = block.get_submodule(name)
            q = PackedLinear(linear,group_size)
            restored = q.unpack()
            expected = awq.quantize_weight(linear.weight,group_size)
            if not torch.equal(restored,expected):
                raise RuntimeError(f"Packing mismatch in block {i}, {name}.")
            verified += 1
            if method == "awq" and expected_awq is not None:
                simulation = expected_awq.model.layers[i].get_submodule(name).weight
                if not torch.equal(restored.cpu(),simulation.detach().cpu()):
                    raise RuntimeError(f"AWQ simulation mismatch in block {i}, {name}.")
                verified_simulation += 1
            parent_name, leaf = name.rsplit(".",1)
            setattr(block.get_submodule(parent_name),leaf,q)
            del linear,q,restored,expected
    return packed, {"verified_linear_weights":verified,
                    "matched_existing_awq_linear_weights":verified_simulation}


def tensor_bytes(model):
    # Parameters() and buffers() deduplicate shared objects, including tied embeddings.
    return sum(t.numel()*t.element_size() for t in model.parameters()) + sum(
        t.numel()*t.element_size() for t in model.buffers())


@torch.inference_mode()
def _measure_memory_current_process(model, token_ids):
    model.eval()
    probe = token_ids[:,:1024].to("cuda:0")
    warmup = model(input_ids=probe,use_cache=False)
    torch.cuda.synchronize()
    del warmup,probe
    gc.collect(); torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated()
    logical = tensor_bytes(model)
    if resident-logical > 32*2**20:
        raise RuntimeError(f"Profiler process has unexpected allocations: allocated={resident/2**20:.2f} MiB, model={logical/2**20:.2f} MiB.")
    probe = token_ids[:,:1024].to("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    output = model(input_ids=probe,use_cache=False)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del output,probe
    gc.collect(); torch.cuda.empty_cache()
    return {"gpu":torch.cuda.get_device_name(0),"batch_size":1,"sequence_length":1024,
            "use_cache":False,"workload":"forward pass returning full vocabulary logits",
            "model_tensor_GiB":logical/2**30,"resident_allocated_GiB":resident/2**30,
            "peak_allocated_GiB":peak/2**30,
            "measurement":"PyTorch tensor allocations; excludes CUDA context"}


def _load_profile_model(directory):
    """Reconstruct the exact Qwen2 state without allocating a second CPU model."""
    from transformers import AutoConfig, AutoModelForCausalLM
    directory = Path(directory)
    spec = json.loads((directory/"profile_spec.json").read_text())
    config_values = spec["config"]
    model_type = config_values.pop("model_type")
    if model_type != "qwen2":
        raise ValueError("This profiler reconstruction is validated only for Qwen2.")
    config = AutoConfig.for_model(model_type, **config_values)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, dtype=getattr(torch, spec["dtype"]), attn_implementation="sdpa"
        ).eval()
        for entry in spec["packed_modules"]:
            linear = model.get_submodule(entry["name"])
            model.set_submodule(entry["name"], PackedLinear(linear, entry["group_size"]))
    state = torch.load(directory/"profile_state.pt", map_location="cpu",
                       weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    model.tie_weights()
    # Preserve the exact non-persistent rotary buffers, including their dtype.
    extra_buffers = torch.load(directory/"profile_buffers.pt",map_location="cpu",weights_only=True)
    for name, tensor in extra_buffers.items():
        parent_name, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent_name),leaf,tensor)
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("Profiler reconstruction left a meta tensor.")
    del state
    return model


def _write_profile_input(model, token_ids, directory):
    directory = Path(directory)
    spec = {"config":model.config.to_dict(),
            "dtype":str(next(model.parameters()).dtype).removeprefix("torch."),
            "packed_modules":[{"name":n,"group_size":m.group_size}
                              for n,m in model.named_modules() if isinstance(m,PackedLinear)]}
    (directory/"profile_spec.json").write_text(json.dumps(spec))
    torch.save(cpu_state_preserving_aliases(model),directory/"profile_state.pt")
    state_names = set(model.state_dict())
    extra_buffers = {n:t.detach().cpu() for n,t in model.named_buffers() if n not in state_names}
    torch.save(extra_buffers,directory/"profile_buffers.pt")
    torch.save(token_ids[:,:1024].detach().cpu(),directory/"profile_tokens.pt")


@torch.inference_mode()
def measure_memory(model, token_ids):
    """Profile in a fresh process so notebook-held models cannot affect counts.

    This remains a PyTorch per-process tensor allocation measurement. CUDA
    context and allocations belonging to other processes are not included.
    A temporary local state file is removed when this function exits.
    """
    original_device = next(model.parameters()).device
    if original_device.type != "cuda":
        raise ValueError("Expected the comparison model on CUDA before profiling.")
    print("Measuring memory in a fresh Python process...",flush=True)
    try:
        model.to("cpu")
        gc.collect(); torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(prefix="awq_profile_") as directory:
            _write_profile_input(model,token_ids,directory)
            completed = subprocess.run(
                [sys.executable,str(Path(__file__).resolve()),"--profile-worker",directory],
                capture_output=True,text=True,timeout=900
            )
            if completed.returncode:
                raise RuntimeError("Isolated memory worker failed:\n" + completed.stderr[-6000:]
                                   + "\n" + completed.stdout[-2000:])
            result = json.loads((Path(directory)/"profile_result.json").read_text())
            result["process_isolation"] = "fresh Python process; one reconstructed model"
            print(f"Resident: {result['resident_allocated_GiB']:.3f} GiB; "
                  f"peak: {result['peak_allocated_GiB']:.3f} GiB",flush=True)
            return result
    finally:
        model.to(original_device)


def cpu_state_preserving_aliases(model):
    cache, result = {}, {}
    for name,tensor in model.state_dict().items():
        key = (str(tensor.device),tensor.data_ptr(),tuple(tensor.shape),tuple(tensor.stride()))
        if key not in cache:
            cache[key]=tensor.detach().cpu()
        result[name]=cache[key]
    return result


def save_model_file(model,path,metadata):
    state=cpu_state_preserving_aliases(model)
    torch.save({"state_dict":state,"metadata":metadata},path)
    size=Path(path).stat().st_size
    del state
    gc.collect()
    return {"path":str(path),"file_bytes":size,"file_GiB":size/2**30}


@torch.no_grad()
def run_packed_comparison(model_fp16, model_awq, test_ids, evaluate_perplexity,
                          comparison, checkpoint_dir):
    """Measure one GPU model at a time; save all three weight files to Drive.

    Allow roughly 6 GB of free checkpoint storage. Large model files are
    saved there, not downloaded to the laptop. Full PPL is repeated for both
    packed models. On success only the final packed AWQ model remains on GPU.
    """
    output=Path(checkpoint_dir)/"packed_storage_v1"
    output.mkdir(parents=True,exist_ok=True)
    if Path(__file__).resolve() != (output/"packed_int4_runner.py").resolve():
        shutil.copy2(__file__,output/"packed_int4_runner.py")
    (output/"model_config.json").write_text(model_fp16.config.to_json_string())
    result=copy.deepcopy(comparison)
    result["packed_backend"]={"format":"custom_packed_int4_reference_v1",
                              "implementation_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              "weight_bits":4,"group_size":128,"scale_bits":32,"zero_storage_bits":8,
                              "stored_bits_per_quantized_weight":4.3125,
                              "arithmetic":"temporary FP16 reconstruction and F.linear",
                              "optimized_int4_kernels":False}
    base=result["fp16"]
    model_awq.to("cpu")
    model_fp16.to("cuda:0")
    gc.collect(); torch.cuda.empty_cache()
    result.setdefault("packed_storage",{})
    result.setdefault("memory_measurements",{})
    result.setdefault("packed_quality",{})
    def save_results():
        awq.atomic_json(output/"packed_comparison.json",result)
    print("Measuring FP16 in the same profiling routine...",flush=True)
    result["memory_measurements"]["fp16"]=measure_memory(model_fp16,test_ids)
    print("Saving FP16 weights to Drive...",flush=True)
    result["packed_storage"]["fp16"]=save_model_file(model_fp16,output/"fp16_weights.pt",
                                                    {"model":base["model"],"revision":base["model_revision"],"format":"FP16"})
    save_results()
    packed=None
    for method in ("rtn","awq"):
        if packed is not None:
            del packed
            gc.collect(); torch.cuda.empty_cache()
        model_fp16.to("cuda:0")
        packed,validation=build_packed(model_fp16,method,checkpoint_dir,
                                      expected_awq=model_awq if method=="awq" else None)
        model_fp16.to("cpu")
        gc.collect(); torch.cuda.empty_cache()
        key=method+"_packed"
        result["memory_measurements"][key]=measure_memory(packed,test_ids)
        metadata={"model":base["model"],"revision":base["model_revision"],"method":method,
                  "format":"custom_packed_int4_reference_v1","group_size":128,
                  "scale_dtype":"float32","zero_dtype":"uint8","compute_dtype":"float16",
                  "backend":"unpack each linear weight for FP16 F.linear; no optimized INT4 kernels"}
        result["packed_storage"][key]=save_model_file(packed,output/f"{method}_int4_weights.pt",metadata)
        save_results()
        print(f"Evaluating packed {method.upper()} on the same test tokens...",flush=True)
        ppl,count=evaluate_perplexity(packed,test_ids,context_length=base["context_length"],stride=base["stride"])
        if count != base["scored_tokens"]:
            raise RuntimeError("Evaluation token count changed.")
        result["packed_quality"][key]={"perplexity":ppl,"scored_tokens":count,
                                      "difference_from_simulation":ppl-result[method]["perplexity"],
                                      "validation":validation,**metadata}
        save_results()
        print(json.dumps({"method":key,"perplexity":ppl,**result["memory_measurements"][key]},indent=2),flush=True)
    print("\nCompleted. Summary:",flush=True)
    print(json.dumps({k:result[k] for k in ["memory_measurements","packed_storage","packed_quality"]},indent=2))
    return packed,result,str(output/"packed_comparison.json")


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--profile-worker":
    profile_directory = Path(sys.argv[2])
    profile_model = _load_profile_model(profile_directory).to("cuda:0").eval()
    profile_tokens = torch.load(profile_directory/"profile_tokens.pt",weights_only=True)
    profile_result = _measure_memory_current_process(profile_model,profile_tokens)
    (profile_directory/"profile_result.json").write_text(json.dumps(profile_result,indent=2))
