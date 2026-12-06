"""Prepare a reproducible biomedical calibration/perplexity study on CPU.

Uses the original PubMedQA PQA-L data and official test article IDs:
https://github.com/pubmedqa/pubmedqa (Jin et al., EMNLP 2019).
Only CONTEXTS enter the language-model input. This is abstract-context
perplexity, not the official yes/no/maybe question-answering benchmark.
No model weights or existing WikiText results are modified.
"""
from pathlib import Path
import hashlib
import json
import random
import shutil
import urllib.request
import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DATA_REVISION = "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997"
SOURCE_ROOT = f"https://raw.githubusercontent.com/pubmedqa/pubmedqa/{DATA_REVISION}/data"
SOURCE_HASHES = {
    "ori_pqal.json": "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d",
    "test_ground_truth.json": "939fe566f09017d13b1ca64d2ddfee0bc2374b366048152997669cccedc44d51",
}
SEEDS = (42, 123, 456)
SAMPLES, BLOCK_LENGTH = 128, 512
SEPARATOR = "\n\n"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def token_hash(tokens):
    return sha256(tokens.detach().cpu().contiguous().numpy().astype("<i8",copy=False).tobytes())


def normalized_hash(text):
    return sha256(" ".join(text.split()).casefold().encode("utf-8"))


def _get_source(directory, name):
    path = directory / name
    if path.exists():
        raw = path.read_bytes()
    else:
        request = urllib.request.Request(f"{SOURCE_ROOT}/{name}",
                                         headers={"User-Agent":"AWQ-course-project"})
        with urllib.request.urlopen(request,timeout=60) as response:
            raw = response.read()
    if sha256(raw) != SOURCE_HASHES[name]:
        raise RuntimeError(f"Source checksum mismatch: {name}. Nothing was overwritten.")
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)


def _save_json_once(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Existing metadata differs: {path}. Use a new study directory.")
        return
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def _save_tokens_once(path, tokens):
    if path.exists():
        saved = torch.load(path,map_location="cpu",weights_only=True)
        if saved.shape != tokens.shape or saved.dtype != tokens.dtype or token_hash(saved) != token_hash(tokens):
            raise RuntimeError(f"Existing tokens differ: {path}. Nothing was overwritten.")
        return
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(tokens,temporary)
    temporary.replace(path)


def prepare_pubmedqa(tokenizer, baseline, output_dir):
    """Return CPU evaluation/calibration tokens plus a saved preparation report.

    Every seed uses the same calibration document pool and fixed evaluation
    documents. It varies only which 128 non-overlapping 512-token blocks are
    sampled. Different seeds may share sampled blocks; overlaps are reported.
    """
    if baseline["model"] != MODEL_ID or baseline["model_revision"] != MODEL_REVISION:
        raise ValueError("Use the same pinned Qwen model as the completed baseline.")
    if baseline["context_length"] != 1024 or baseline["stride"] != 512 or baseline["add_special_tokens"]:
        raise ValueError("Baseline evaluation protocol differs from this study.")
    tokenizer_revision = tokenizer.init_kwargs.get("_commit_hash")
    if tokenizer_revision and tokenizer_revision != MODEL_REVISION:
        raise ValueError("Tokenizer revision differs from the baseline.")
    if tokenizer.name_or_path != MODEL_ID:
        raise ValueError("Pass the original Qwen tokenizer from the notebook.")

    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    source_dir = output/"source"
    source_dir.mkdir(exist_ok=True)
    print("Loading pinned PubMedQA data and official test article IDs...",flush=True)
    dataset = _get_source(source_dir,"ori_pqal.json")
    test_ids = set(_get_source(source_dir,"test_ground_truth.json"))
    if len(dataset) != 1000 or len(test_ids) != 500 or not test_ids.issubset(dataset):
        raise RuntimeError("Unexpected source size or test article IDs.")

    documents = {}
    for pmid, row in dataset.items():
        sections = row["CONTEXTS"]
        if not isinstance(sections,list) or not all(isinstance(s,str) for s in sections):
            raise TypeError(f"Unexpected CONTEXTS structure for article {pmid}.")
        text = SEPARATOR.join(s.strip() for s in sections if s.strip())
        if not text:
            raise ValueError(f"Empty context in article {pmid}.")
        documents[pmid] = {"text":text,"normalized_sha256":normalized_hash(text)}

    evaluation_pmids = sorted(test_ids,key=int)
    evaluation_hashes = {documents[p]["normalized_sha256"] for p in evaluation_pmids}
    calibration_pmids, excluded, seen = [], [], set()
    for pmid in sorted(set(dataset)-test_ids,key=int):
        digest = documents[pmid]["normalized_sha256"]
        if digest in evaluation_hashes or digest in seen:
            excluded.append(pmid)
        else:
            calibration_pmids.append(pmid)
            seen.add(digest)
    if set(calibration_pmids) & test_ids or seen & evaluation_hashes:
        raise RuntimeError("Calibration/evaluation overlap detected.")

    print("Tokenizing calibration and evaluation documents on CPU...",flush=True)
    calibration_text = SEPARATOR.join(documents[p]["text"] for p in calibration_pmids)
    evaluation_text = SEPARATOR.join(documents[p]["text"] for p in evaluation_pmids)
    def encode(text):
        return tokenizer(text,add_special_tokens=False,truncation=False,
                         return_tensors="pt",verbose=False)["input_ids"].cpu().long().contiguous()
    pool_tokens = encode(calibration_text)
    evaluation_tokens = encode(evaluation_text)
    n_blocks = pool_tokens.numel()//BLOCK_LENGTH
    if n_blocks < SAMPLES:
        raise RuntimeError(f"Only {n_blocks} full calibration blocks; need {SAMPLES}.")
    if evaluation_tokens.numel() <= baseline["context_length"]:
        raise RuntimeError("Evaluation corpus is unexpectedly short.")

    document_manifest = {
        "calibration_pmids":calibration_pmids,
        "evaluation_pmids":evaluation_pmids,
        "excluded_calibration_pmids":excluded,
        "normalized_context_sha256":{p:documents[p]["normalized_sha256"] for p in sorted(documents,key=int)},
    }
    _save_json_once(output/"document_manifest.json",document_manifest)
    _save_tokens_once(output/"evaluation_tokens.pt",evaluation_tokens)
    calibration_tensors, calibration_manifests = {}, {}
    for seed in SEEDS:
        indices = random.Random(seed).sample(range(n_blocks),SAMPLES)
        tokens = torch.stack([pool_tokens[0,i*BLOCK_LENGTH:(i+1)*BLOCK_LENGTH] for i in indices]).contiguous()
        seed_dir = output/f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        manifest = {
            "dataset":"PubMedQA/PQA-L","dataset_revision":DATA_REVISION,
            "dataset_source":"https://github.com/pubmedqa/pubmedqa",
            "split":"official non-test articles, normalized exact duplicates excluded",
            "text_field":"CONTEXTS only","tokenizer":MODEL_ID,"tokenizer_revision":MODEL_REVISION,
            "text_separator":SEPARATOR,"add_special_tokens":False,
            "document_order":"ascending numeric PMID",
            "sampling":"distinct non-overlapping blocks from concatenated calibration contexts",
            "seed":seed,"samples":SAMPLES,"sequence_length":BLOCK_LENGTH,
            "total_tokens":tokens.numel(),"block_indices":indices,
            "tokens_sha256":token_hash(tokens),
            "pool_tokens_sha256":token_hash(pool_tokens),"pool_full_blocks":n_blocks,
        }
        _save_tokens_once(seed_dir/"calibration_tokens.pt",tokens)
        _save_json_once(seed_dir/"calibration_manifest.json",manifest)
        calibration_tensors[seed] = tokens
        calibration_manifests[str(seed)] = manifest

    overlap = {}
    for i,a in enumerate(SEEDS):
        for b in SEEDS[i+1:]:
            overlap[f"{a}_vs_{b}"] = len(set(calibration_manifests[str(a)]["block_indices"]) &
                                              set(calibration_manifests[str(b)]["block_indices"]))
    summary = {
        "dataset":"PubMedQA/PQA-L","dataset_revision":DATA_REVISION,
        "source_sha256":SOURCE_HASHES,
        "purpose":"calibration-domain sensitivity measured by abstract-context perplexity",
        "official_qa_accuracy":False,
        "implementation_sha256":sha256(Path(__file__).read_bytes()),
        "tokenizer":MODEL_ID,"tokenizer_revision":MODEL_REVISION,
        "text_field":"CONTEXTS only; questions and answers excluded",
        "text_separator":SEPARATOR,"add_special_tokens":False,
        "calibration_pool_documents":len(calibration_pmids),
        "evaluation_documents":len(evaluation_pmids),
        "excluded_calibration_pmids":excluded,
        "calibration_pool_tokens":pool_tokens.numel(),"calibration_pool_full_blocks":n_blocks,
        "calibration_pool_unused_tail_tokens":pool_tokens.numel()%BLOCK_LENGTH,
        "calibration_pool_text_sha256":sha256(calibration_text.encode()),
        "calibration_pool_tokens_sha256":token_hash(pool_tokens),
        "evaluation_text_sha256":sha256(evaluation_text.encode()),
        "evaluation_tokens_sha256":token_hash(evaluation_tokens),
        "evaluation_total_tokens":evaluation_tokens.numel(),
        "evaluation_expected_scored_tokens":evaluation_tokens.numel()-1,
        "evaluation_context_length":baseline["context_length"],"evaluation_stride":baseline["stride"],
        "checks":{"shared_pmids":0,"shared_normalized_exact_contexts":0,
                  "evaluation_duplicate_context_count":len(evaluation_pmids)-len(evaluation_hashes)},
        "limitations":["Near-duplicate text and overlap with model pretraining were not assessed.",
                       "Different sampling seeds share one calibration pool and can share blocks.",
                       "This is perplexity on PubMedQA contexts, not medical QA accuracy."],
        "calibration_seeds":list(SEEDS),"sampled_block_overlap_counts":overlap,
        "calibrations":calibration_manifests,
    }
    summary_path = output/"biomedical_data_summary.json"
    _save_json_once(summary_path,summary)
    script_target = output/"prepare_pubmedqa.py"
    if Path(__file__).resolve() != script_target.resolve():
        if script_target.exists() and script_target.read_bytes() != Path(__file__).read_bytes():
            raise RuntimeError("Saved preparation script differs. Use a new study directory.")
        shutil.copy2(__file__,script_target)
    print(json.dumps({
        "calibration_pool_documents":len(calibration_pmids),
        "evaluation_documents":len(evaluation_pmids),
        "calibration_shape_per_seed":[SAMPLES,BLOCK_LENGTH],
        "calibration_tokens_per_seed":SAMPLES*BLOCK_LENGTH,
        "sampling_seeds":list(SEEDS),
        "evaluation_tokens":evaluation_tokens.numel(),
        "expected_scored_tokens":evaluation_tokens.numel()-1,
        "shared_article_ids":0,"shared_normalized_exact_contexts":0,
        "status":"Data prepared; model weights unchanged; no GPU experiment run yet."
    },indent=2),flush=True)
    return {"evaluation_ids":evaluation_tokens,"calibration_ids":calibration_tensors,
            "calibration_manifests":calibration_manifests,"summary":summary,
            "summary_path":str(summary_path),"output_dir":str(output)}
