"""Rebuild the 3B study's input files from the pinned public datasets (CPU only)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "src/calibration_study"
sys.path.insert(0, str(ROOT / "experiments/qwen3b/src"))
import design


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main(project):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from score_io import digest, encode_documents

    # Use the same sampler, document cleaning and data validation as the experiments.
    repeats = module("wiki_repeats", SCRIPTS / "run_awq_repeats.py")
    bio = module("bio_prep", SCRIPTS / "pubmedqa_contexts_v1/prepare_pubmedqa.py")
    piqa = module("piqa_prep", SCRIPTS / "run_piqa_evaluation.py")
    saved = ROOT / "results/qwen_3b.json"
    previous = json.loads(saved.read_text())
    proto = design.original_protocol(previous)
    ref = proto["evaluation_protocol"]
    study = project / "calibration_study"
    wiki = study / "repeats_v1/data/wikitext"
    tok = AutoTokenizer.from_pretrained(bio.MODEL_ID, revision=bio.MODEL_REVISION,
                                        use_fast=True, trust_remote_code=False)
    dataset = load_dataset(ref["wiki_dataset"], ref["wiki_dataset_config"],
                           revision=ref["wiki_dataset_revision"])

    def encode(split):
        return tok(ref["text_separator"].join(dataset[split]["text"]), add_special_tokens=False,
                   truncation=False, return_tensors="pt", verbose=False)["input_ids"].cpu().long().contiguous()

    test = encode("test")
    require(test.numel() == design.N["wikitext"] + 1 and
            repeats.token_hash(test) == design.TEST_HASH["wikitext"], "Different WikiText test tokens.")
    repeats.save_tensor(wiki / "evaluation_tokens.pt", test)
    train = encode("train")
    for seed in design.SEEDS:
        data, indices = repeats.sample_blocks(train, seed)
        manifest = json.loads((ROOT / f"results/sampling_manifests/wikitext_{seed}.json").read_text())
        require(indices == manifest["block_indices"] and
                repeats.token_hash(data) == design.CAL_HASH[seed], f"Different WikiText draw: {seed}")
        repeats.save_tensor(wiki / f"seed_{seed}/calibration_tokens.pt", data)
    baseline = dict(model=bio.MODEL_ID, model_revision=bio.MODEL_REVISION, context_length=1024,
                    stride=512, add_special_tokens=False)
    data = bio.prepare_pubmedqa(tok, baseline, study / "pubmedqa_contexts_v1")
    require(data["summary"]["evaluation_tokens_sha256"] == design.TEST_HASH["biomedical"],
            "Different biomedical test tokens.")
    for seed in design.SEEDS:
        manifest = json.loads((ROOT / f"results/sampling_manifests/biomedical_{seed}.json").read_text())
        require(data["calibration_manifests"][seed] == manifest, f"Different biomedical draw: {seed}")
    items = piqa.get_documents(study / "piqa_v1/source")
    require(len(items) == design.NQ and digest(encode_documents(items, tok)) == design.PIQA_HASH,
            "Different PIQA inputs or answer labels.")
    ref_path = study / "qwen25_3b_core_v1/comparison.json"
    if ref_path.exists():
        require(json.loads(ref_path.read_text()) == previous, f"Different existing baseline: {ref_path}")
    else:
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        with ref_path.open("xb") as f:
            f.write(saved.read_bytes())
    print("Input checks passed. Continue with experiments/qwen3b/src/run_study.py core.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True,
                        help="Output workspace for the GPU study; an empty directory is recommended.")
    main(parser.parse_args().project)
