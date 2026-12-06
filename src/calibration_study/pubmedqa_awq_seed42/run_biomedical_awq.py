"""Run the project's unchanged AWQ algorithm with biomedical calibration.

Use the original FP16 model, not an already-quantized model. This helper
captures first-block inputs, calls the previously validated AWQ runner,
and evaluates the resulting simulated W4A16 model on both fixed corpora.
Packing/memory measurements are separate; this run measures quality only.
"""
from pathlib import Path
import copy
import gc
import hashlib
import importlib.util
import json
import math
import shutil
import torch
from tqdm.auto import tqdm

AWQ_SOURCE_SHA256 = "eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd"


def _token_hash(tokens):
    raw = tokens.detach().cpu().contiguous().numpy().astype("<i8",copy=False).tobytes()
    return hashlib.sha256(raw).hexdigest()


def _cpu_tree(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu()
    if isinstance(value,dict):
        return {k:_cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return type(value)(_cpu_tree(v) for v in value)
    if value is None or isinstance(value,(bool,int,float,str)):
        return value
    raise TypeError(f"Unexpected captured argument: {type(value).__name__}")


def _same_tree(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,torch.Tensor):
        return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(_same_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(_same_tree(x,y) for x,y in zip(a,b))
    return a==b


@torch.no_grad()
def capture_first_block(model, token_ids):
    """Capture batch-one inputs; always remove the temporary hook."""
    class CapturedInput(Exception):
        pass
    captured, shared_kwargs = [], None
    device = next(model.parameters()).device
    def hook(module,args,kwargs):
        nonlocal shared_kwargs
        call_kwargs = dict(kwargs)
        if len(args)==1:
            hidden = args[0]
        elif len(args)==0 and "hidden_states" in call_kwargs:
            hidden = call_kwargs.pop("hidden_states")
        else:
            raise RuntimeError("Unexpected decoder argument layout.")
        cpu_kwargs = _cpu_tree(call_kwargs)
        if shared_kwargs is None:
            shared_kwargs = cpu_kwargs
        elif not _same_tree(shared_kwargs,cpu_kwargs):
            raise RuntimeError("Position/mask arguments changed between calibration blocks.")
        captured.append(hidden.detach().cpu())
        raise CapturedInput()
    handle = model.model.layers[0].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        for row in tqdm(token_ids.split(1),desc="Collecting biomedical inputs"):
            before = len(captured)
            try:
                model(input_ids=row.to(device),use_cache=False)
            except CapturedInput:
                pass
            if len(captured)!=before+1:
                raise RuntimeError("First-block input capture failed.")
    finally:
        handle.remove()
    inputs = torch.cat(captured,dim=0)
    if not torch.isfinite(inputs).all():
        raise RuntimeError("Non-finite calibration inputs.")
    return inputs,shared_kwargs


def _load_original_runner(original_checkpoint_dir):
    path = Path(original_checkpoint_dir)/"awq_qwen_runner.py"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=AWQ_SOURCE_SHA256:
        raise RuntimeError("The original AWQ runner changed; do not mix implementations.")
    spec = importlib.util.spec_from_file_location("validated_awq_runner",path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def run_biomedical_awq(model_fp16, biomedical_data, wiki_test_ids,
                       evaluate_perplexity, comparison, original_checkpoint_dir,
                       seed=42):
    """Preserve the FP16 model; resume saved AWQ blocks and completed evaluations.

    Returns (new_simulated_awq_model, result_dict, result_json_path).
    The returned model remains on CUDA; the FP16 source is moved to CPU.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Reconnect a GPU runtime before running this experiment.")
    awq = _load_original_runner(original_checkpoint_dir)
    original = json.loads((Path(original_checkpoint_dir)/"manifest.json").read_text())
    baseline = comparison["fp16"]
    if original["metadata"]["baseline"] != baseline:
        raise RuntimeError("Baseline metadata changed.")
    if original["group_size"]!=128 or original["implementation_sha256"]!=AWQ_SOURCE_SHA256:
        raise RuntimeError("Quantization settings differ from the completed run.")
    if model_fp16.config.model_type!="qwen2" or next(model_fp16.parameters()).dtype!=torch.float16:
        raise RuntimeError("Pass the original FP16 Qwen model.")
    revision = getattr(model_fp16.config,"_commit_hash",None)
    if revision and revision!=baseline["model_revision"]:
        raise RuntimeError("Source model revision differs.")
    if sum(isinstance(m,torch.nn.Linear) for b in model_fp16.model.layers for m in b.modules())!=196:
        raise RuntimeError("Source model must contain its original 196 decoder linear layers.")

    summary = biomedical_data["summary"]
    calibration = biomedical_data["calibration_ids"][seed].cpu()
    calibration_manifest = copy.deepcopy(biomedical_data["calibration_manifests"][str(seed)])
    bio_ids = biomedical_data["evaluation_ids"].cpu()
    wiki_ids = wiki_test_ids.cpu()
    if tuple(calibration.shape)!=(128,512) or _token_hash(calibration)!=calibration_manifest["tokens_sha256"]:
        raise RuntimeError("Biomedical calibration tokens changed.")
    if _token_hash(bio_ids)!=summary["evaluation_tokens_sha256"]:
        raise RuntimeError("Biomedical evaluation tokens changed.")
    if wiki_ids.shape!=(1,baseline["scored_tokens"]+1):
        raise RuntimeError("WikiText evaluation token count changed.")
    if summary["checks"]["shared_pmids"] or summary["checks"]["shared_normalized_exact_contexts"]:
        raise RuntimeError("Calibration/evaluation overlap detected.")

    output = Path(original_checkpoint_dir).parent/"calibration_study"/f"pubmedqa_awq_seed{seed}"
    output.mkdir(parents=True,exist_ok=True)
    if Path(__file__).resolve()!=(output/"run_biomedical_awq.py").resolve():
        shutil.copy2(__file__,output/"run_biomedical_awq.py")
    metadata = {"baseline":copy.deepcopy(baseline),"calibration":calibration_manifest}
    model_fp16.to("cuda:0").eval()
    print("Capturing original-model activations for biomedical calibration...",flush=True)
    inputs,kwargs = capture_first_block(model_fp16,calibration)
    print("Captured input shape:",tuple(inputs.shape),flush=True)
    print("Running the same AWQ scaling/clipping searches; each block is saved to Drive.",flush=True)
    model_bio,awq_summary = awq.run_awq(model_fp16,inputs,kwargs,metadata=metadata,
                                     output_dir=str(output),group_size=128)
    del inputs,kwargs
    model_fp16.to("cpu")
    gc.collect(); torch.cuda.empty_cache()

    protocol = {
        "context_length":baseline["context_length"],"stride":baseline["stride"],
        "add_special_tokens":False,"text_separator":"\n\n",
        "wiki_dataset":baseline["dataset"],"wiki_dataset_revision":baseline["dataset_revision"],
        "wiki_dataset_config":baseline["dataset_config"],"wiki_split":baseline["split"],
        "wiki_tokens_sha256":_token_hash(wiki_ids),"wiki_scored_tokens":wiki_ids.numel()-1,
        "biomedical_dataset":summary["dataset"],"biomedical_dataset_revision":summary["dataset_revision"],
        "biomedical_split":"official test article IDs; CONTEXTS only",
        "biomedical_tokens_sha256":_token_hash(bio_ids),"biomedical_scored_tokens":bio_ids.numel()-1,
    }
    path = output/"domain_evaluation.json"
    result = {
        "model":baseline["model"],"model_revision":baseline["model_revision"],
        "method":"AWQ reimplementation: scaling and clipping",
        "representation":"simulated_4bit_weights_stored_as_fp16",
        "precision":"W4A16","group_size":128,
        "calibration":calibration_manifest,"awq_fingerprint":awq_summary["fingerprint"],
        "awq_implementation_sha256":AWQ_SOURCE_SHA256,
        "orchestration_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(0),
        "evaluation_protocol":protocol,"results":{},
    }
    if path.exists():
        previous = json.loads(path.read_text())
        if any(previous.get(k)!=v for k,v in result.items() if k!="results"):
            raise RuntimeError("Existing evaluation settings differ; results were not overwritten.")
        result = previous
    awq.atomic_json(path,result)
    for domain,ids in [("wikitext",wiki_ids),("biomedical",bio_ids)]:
        if domain in result["results"]:
            print(f"Reusing saved {domain} evaluation.",flush=True)
            continue
        print(f"Evaluating biomedical-calibrated AWQ on {domain}...",flush=True)
        ppl,scored = evaluate_perplexity(model_bio,ids,context_length=protocol["context_length"],
                                        stride=protocol["stride"])
        if scored!=ids.numel()-1 or not math.isfinite(ppl):
            raise RuntimeError("Invalid perplexity or scored-token count.")
        result["results"][domain]={"perplexity":ppl,"scored_tokens":scored}
        awq.atomic_json(path,result)
        print(f"{domain}: perplexity={ppl:.6f}; scored tokens={scored}",flush=True)
    print("\nSaved both evaluations:",str(path),flush=True)
    print(json.dumps(result["results"],indent=2),flush=True)
    return model_bio,result,str(path)
