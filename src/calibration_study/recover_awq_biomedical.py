"""Finish the saved domain experiment in a fresh process with ONE model.
No calibration search, tokenizer download, or repeated baseline evaluation.
"""
from pathlib import Path
import gc
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import torch
import transformers
from tqdm.auto import tqdm


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_original(config_path, weights_path, baseline, device='cuda:0'):
    config_values = read_json(config_path)
    model_type = config_values.pop('model_type')
    require(model_type == 'qwen2', 'Expected a Qwen2 model.')
    config = transformers.AutoConfig.for_model(model_type, **config_values)
    print('Creating one model and moving it to the GPU...', flush=True)
    model = transformers.AutoModelForCausalLM.from_config(
        config, dtype=torch.float16, attn_implementation='sdpa'
    ).eval().to(device)
    print('Reading saved FP16 weights from Drive (this may take a while)...', flush=True)
    payload = torch.load(weights_path, map_location='cpu', weights_only=True)
    metadata = payload['metadata']
    require(metadata['model'] == baseline['model'] and
            metadata['revision'] == baseline['model_revision'] and
            metadata['format'] == 'FP16', 'Saved weight identity differs.')
    model.load_state_dict(payload['state_dict'], strict=True)
    model.tie_weights()
    del payload
    gc.collect()
    print('Original weights restored.', flush=True)
    return model


@torch.inference_mode()
def evaluate(model, tokens, context_length, stride):
    require(0 < stride < context_length, 'Invalid evaluation stride.')
    model.eval()
    n = tokens.shape[1]
    require(n > 1 and tokens.shape[0] == 1, 'Expected one test token stream.')
    device = next(model.parameters()).device
    total_nll, scored, previous_end = 0.0, 0, 0
    windows = 1 + max(0, math.ceil((n - context_length) / stride))
    with tqdm(total=windows, desc='Biomedical AWQ evaluation') as progress:
        for begin in range(0, n, stride):
            end = min(begin + context_length, n)
            new_tokens = end - previous_end
            inputs = tokens[:, begin:end].to(device)
            labels = inputs.clone()
            labels[:, :-new_tokens] = -100
            outputs = model(input_ids=inputs, labels=labels, use_cache=False)
            count = (labels[:, 1:] != -100).sum().item()
            loss = outputs.loss.item()
            require(math.isfinite(loss), 'Non-finite evaluation loss.')
            total_nll += loss * count
            scored += count
            previous_end = end
            del outputs, inputs, labels
            progress.update(1)
            if end == n:
                break
    require(scored == n - 1, 'Evaluation token count differs.')
    return {'perplexity': math.exp(total_nll / scored), 'scored_tokens': scored,
            'representation': 'simulated_4bit_weights_stored_as_fp16'}


def main(project='/content/drive/MyDrive/AWQ_Final_Project'):
    root = Path(project)
    checkpoint = root / 'awq_seed42'
    study = root / 'calibration_study'
    packed_dir = checkpoint / 'packed_storage_v1'
    data_dir = study / 'pubmedqa_contexts_v1'
    manifest = read_json(checkpoint / 'manifest.json')
    comparison = read_json(checkpoint / 'quality_comparison.json')
    bio = read_json(study / 'pubmedqa_awq_seed42/domain_evaluation.json')
    saved_path = study / 'biomedical_baselines.json'
    saved = read_json(saved_path)
    base = comparison['fp16']
    meta = saved['metadata']
    require(manifest['metadata']['baseline'] == base, 'Original baseline metadata differs.')
    require(comparison['awq']['implementation_fingerprint'] == manifest['fingerprint'] ==
            meta['wiki_awq_fingerprint'], 'AWQ checkpoint identity differs.')
    for key in ('model', 'model_revision'):
        require(base[key] == meta[key] == bio[key], f'Mismatched {key}.')
    for key in ('context_length', 'stride', 'text_separator', 'add_special_tokens'):
        require(base[key] == meta[key] == bio['evaluation_protocol'][key],
                f'Mismatched evaluation setting: {key}.')
    require(manifest['metadata']['calibration']['seed'] == bio['calibration']['seed'] == 42,
            'This comparison expects calibration seed 42.')
    require(manifest['group_size'] == comparison['rtn']['group_size'] ==
            bio['group_size'] == meta['group_size'] == 128, 'Group sizes differ.')
    for key in ('fp16', 'rtn'):
        require(key in saved['results'], f'Saved {key} result is missing; no evaluations started.')
        result = saved['results'][key]
        require(result['scored_tokens'] == meta['scored_tokens'] and
                math.isfinite(result['perplexity']), f'Invalid saved {key} result.')
        print(f"Reusing saved {key}: {result['perplexity']:.6f}", flush=True)
    destination = study / Path(__file__).name
    if Path(__file__).resolve() != destination.resolve():
        shutil.copy2(__file__, destination)
    key = 'awq_wikitext_seed42'
    if key not in saved['results']:
        require(torch.cuda.is_available(), 'Enable a GPU runtime, then rerun this recovery cell.')
        environment = comparison['environment']
        require(str(torch.__version__) == environment['torch'],
                f"PyTorch differs: current={torch.__version__}, original={environment['torch']}. Report this message before continuing.")
        require(transformers.__version__ == environment['transformers'],
                f"Install transformers=={environment['transformers']}, then rerun.")
        source = checkpoint / 'awq_qwen_runner.py'
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        require(source_sha == manifest['implementation_sha256'] == meta['awq_implementation_sha256'] ==
                bio['awq_implementation_sha256'], 'AWQ source changed.')
        tokens = torch.load(data_dir / 'evaluation_tokens.pt', map_location='cpu', weights_only=True)
        token_sha = hashlib.sha256(tokens.contiguous().numpy().astype('<i8', copy=False).tobytes()).hexdigest()
        data_meta = read_json(data_dir / 'biomedical_data_summary.json')
        require(token_sha == meta['tokens_sha256'] == data_meta['evaluation_tokens_sha256'] ==
                bio['evaluation_protocol']['biomedical_tokens_sha256'], 'Test tokens changed.')
        require(tokens.numel()-1 == meta['scored_tokens'] == 159293, 'Unexpected test token count.')
        packed_results = read_json(packed_dir / 'packed_comparison.json')
        weights = packed_dir / 'fp16_weights.pt'
        require(weights.exists(), f'Saved weights missing: {weights}')
        require(weights.stat().st_size == packed_results['packed_storage']['fp16']['file_bytes'],
                'Saved FP16 file size differs from the completed checkpoint.')
        for i in range(28):
            require((checkpoint / f'block_{i:02d}.pt').exists(), f'Missing saved recipe for block {i}.')
        torch.backends.cuda.matmul.allow_tf32 = False
        spec = importlib.util.spec_from_file_location('recovery_awq_reference', source)
        awq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(awq)
        model = load_original(packed_dir / 'model_config.json', weights, base)
        require(len(model.model.layers) == 28, 'Unexpected model layer count.')
        print('Applying saved AWQ choices: NO calibration search...', flush=True)
        linear_count = 0
        with torch.no_grad():
            for i, block in enumerate(tqdm(model.model.layers, desc='Restoring AWQ blocks')):
                recipe = torch.load(checkpoint / f'block_{i:02d}.pt', map_location='cpu', weights_only=True)
                require(recipe['fingerprint'] == manifest['fingerprint'] and recipe['index'] == i,
                        f'Recipe identity mismatch at block {i}.')
                awq.apply_scales(block, recipe['scales'])
                awq.apply_clips(block, recipe['clips'], 128)
                awq.quantize_block(block, 128)
                linear_count += sum(isinstance(m, torch.nn.Linear) for m in block.modules())
                del recipe
        require(linear_count == 196, 'Unexpected quantized module count.')
        saved['results'][key] = evaluate(model, tokens, base['context_length'], base['stride'])
        saved.setdefault('recovery_runs', []).append({
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'torch': str(torch.__version__), 'transformers': transformers.__version__,
            'gpu': torch.cuda.get_device_name(0),
            'model_restoration': 'saved FP16 weights plus original per-block AWQ recipes',
            'evaluated': key, 'quantized_modules': linear_count})
        atomic_json(saved_path, saved)
        print('Remaining AWQ score saved.', flush=True)
        del model
    else:
        print('The remaining AWQ score was already saved; reusing it.', flush=True)
    rows = {}
    for label, original_key, bio_key in [('FP16','fp16','fp16'), ('RTN_4bit','rtn','rtn'),
                                        ('AWQ_WikiText_seed42','awq',key)]:
        rows[label] = {'wikitext_perplexity': comparison[original_key]['perplexity'],
                       'biomedical_perplexity': saved['results'][bio_key]['perplexity']}
    rows['AWQ_PubMedQA_seed42'] = {
        'wikitext_perplexity': bio['results']['wikitext']['perplexity'],
        'biomedical_perplexity': bio['results']['biomedical']['perplexity']}
    combined = {'model': base['model'], 'model_revision': base['model_revision'], 'rows': rows,
                'biomedical_baselines': saved, 'biomedical_calibrated_awq': bio,
                'original_comparison': comparison,
                'interpretation_limits': ['One calibration draw per source; repeats are still needed.',
                    'Compare models within each test corpus; raw perplexities across corpora are not comparable.',
                    'Biomedical results measure abstract-context perplexity, not medical QA accuracy.']}
    result_path = study / 'domain_comparison_seed42.json'
    atomic_json(result_path, combined)
    print('\nCompleted comparison:\n' + json.dumps(rows, indent=2), flush=True)
    print('Saved: ' + str(result_path), flush=True)
    return str(result_path)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/content/drive/MyDrive/AWQ_Final_Project')
