"""Complete the seed-42 domain comparison without repeating AWQ calibration.

Evaluates FP16, reconstructed RTN, and the existing WikiText-calibrated AWQ
model on the fixed biomedical test tokens. Reuses completed Wikipedia scores
and the two scores of the biomedical-calibrated AWQ model. Each new result
is saved immediately and skipped on a matching rerun.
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


def _tokens_sha(tokens):
    return hashlib.sha256(tokens.detach().cpu().contiguous().numpy().astype("<i8",copy=False).tobytes()).hexdigest()


@torch.no_grad()
def evaluate_biomedical_baselines(model_fp16, model_wiki_awq, model_bio_awq,
                                  biomedical_data, comparison, bio_results,
                                  evaluate_perplexity, checkpoint_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required.")
    checkpoint_dir = Path(checkpoint_dir)
    source = checkpoint_dir/"awq_qwen_runner.py"
    original = json.loads((checkpoint_dir/"manifest.json").read_text())
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != original["implementation_sha256"] or source_sha != bio_results["awq_implementation_sha256"]:
        raise RuntimeError("AWQ implementations differ between runs.")
    spec = importlib.util.spec_from_file_location("baseline_awq_reference",source)
    awq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(awq)
    base = comparison["fp16"]
    if original["metadata"]["baseline"] != base:
        raise RuntimeError("Original baseline metadata changed.")
    if comparison["awq"]["implementation_fingerprint"] != original["fingerprint"]:
        raise RuntimeError("WikiText AWQ checkpoint identity differs.")
    if original["metadata"]["calibration"]["seed"] != 42 or bio_results["calibration"]["seed"] != 42:
        raise RuntimeError("This comparison expects seed 42 for both calibration sources.")
    for key in ("model", "model_revision"):
        if bio_results[key] != base[key]:
            raise RuntimeError(f"Biomedical AWQ used a different {key}.")
    protocol = bio_results["evaluation_protocol"]
    for key in ("context_length", "stride", "add_special_tokens", "text_separator"):
        if protocol[key] != base[key]:
            raise RuntimeError(f"Evaluation setting differs between runs: {key}.")
    tokens = biomedical_data["evaluation_ids"].cpu()
    if _tokens_sha(tokens) != biomedical_data["summary"]["evaluation_tokens_sha256"]:
        raise RuntimeError("Biomedical evaluation tokens changed.")
    if _tokens_sha(tokens) != bio_results["evaluation_protocol"]["biomedical_tokens_sha256"]:
        raise RuntimeError("Evaluation data differs from the biomedical AWQ run.")
    if original["group_size"] != 128 or comparison["rtn"]["group_size"] != 128:
        raise RuntimeError("Quantizer group size changed.")
    if bio_results["group_size"] != 128:
        raise RuntimeError("Biomedical AWQ group size differs.")

    output = checkpoint_dir.parent/"calibration_study"
    output.mkdir(parents=True,exist_ok=True)
    if Path(__file__).resolve() != (output/"evaluate_biomedical_baselines.py").resolve():
        shutil.copy2(__file__,output/"evaluate_biomedical_baselines.py")
    path = output/"biomedical_baselines.json"
    metadata = {
        "model":base["model"],"model_revision":base["model_revision"],
        "dataset":biomedical_data["summary"]["dataset"],
        "dataset_revision":biomedical_data["summary"]["dataset_revision"],
        "split":"official test articles; CONTEXTS only",
        "tokens_sha256":_tokens_sha(tokens),"scored_tokens":tokens.numel()-1,
        "context_length":base["context_length"],"stride":base["stride"],
        "add_special_tokens":False,"text_separator":"\n\n",
        "quantizer":"uniform_asymmetric","group_size":128,
        "quantizer_arithmetic":"float32","minimum_group_range":1e-5,
        "awq_implementation_sha256":source_sha,
        "wiki_awq_fingerprint":original["fingerprint"],
        "orchestration_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment":comparison["environment"],"gpu":torch.cuda.get_device_name(0),
    }
    saved = {"metadata":metadata,"results":{}}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["metadata"] != metadata:
            raise RuntimeError("Saved baseline evaluation settings differ; no results overwritten.")
    awq.atomic_json(path,saved)

    def score(key,model):
        if key in saved["results"]:
            print(f"Reusing saved biomedical score: {key}",flush=True)
            return
        print(f"Evaluating {key} on the same biomedical test text...",flush=True)
        ppl,count = evaluate_perplexity(model,tokens,context_length=base["context_length"],stride=base["stride"])
        if count!=tokens.numel()-1 or not math.isfinite(ppl):
            raise RuntimeError("Invalid evaluation result.")
        saved["results"][key] = {"perplexity":ppl,"scored_tokens":count,
                                 "representation":"original_fp16" if key=="fp16" else "simulated_4bit_weights_stored_as_fp16"}
        awq.atomic_json(path,saved)
        print(f"Saved {key}: perplexity={ppl:.6f}",flush=True)

    # Move FP16 to GPU first, freeing host memory before parking the newer AWQ copy.
    model_fp16.to("cuda:0").eval()
    model_bio_awq.to("cpu")
    model_wiki_awq.to("cpu")
    gc.collect(); torch.cuda.empty_cache()
    score("fp16",model_fp16)
    if "rtn" not in saved["results"]:
        print("Reconstructing RTN from the original FP16 weights...",flush=True)
        rtn = copy.deepcopy(model_fp16).eval()
        try:
            count = 0
            for block in rtn.model.layers:
                count += sum(isinstance(m,torch.nn.Linear) for m in block.modules())
                awq.quantize_block(block,128)
            if count!=196:
                raise RuntimeError("Unexpected number of RTN linear layers.")
            score("rtn",rtn)
        finally:
            del rtn
            gc.collect(); torch.cuda.empty_cache()
    else:
        print("Reusing saved biomedical score: rtn",flush=True)
    # Move the old AWQ model to GPU before moving FP16 back, limiting host RAM use.
    model_wiki_awq.to("cuda:0").eval()
    model_fp16.to("cpu")
    gc.collect(); torch.cuda.empty_cache()
    score("awq_wikitext_seed42",model_wiki_awq)

    rows = {}
    for label,key in [("FP16","fp16"),("RTN_4bit","rtn"),("AWQ_WikiText_seed42","awq")]:
        bio_key = "awq_wikitext_seed42" if key=="awq" else key
        rows[label] = {"wikitext_perplexity":comparison[key]["perplexity"],
                       "biomedical_perplexity":saved["results"][bio_key]["perplexity"]}
    rows["AWQ_PubMedQA_seed42"] = {
        "wikitext_perplexity":bio_results["results"]["wikitext"]["perplexity"],
        "biomedical_perplexity":bio_results["results"]["biomedical"]["perplexity"],
    }
    combined = {"model":base["model"],"model_revision":base["model_revision"],
                "rows":rows,"biomedical_baselines":saved,
                "biomedical_calibrated_awq":bio_results,
                "original_comparison":comparison,
                "interpretation_limits":["One calibration draw per source; repeats are still needed.",
                                         "Compare models within a test corpus, not raw perplexities across corpora.",
                                         "Biomedical results measure abstract-context perplexity, not medical QA accuracy."]}
    combined_path = output/"domain_comparison_seed42.json"
    awq.atomic_json(combined_path,combined)
    print("\nCompleted seed-42 comparison:",flush=True)
    print(json.dumps(rows,indent=2),flush=True)
    print("Saved:",str(combined_path),flush=True)
    return combined,str(combined_path)
