"""Scaling/clipping component ablation for the completed Qwen2.5 project.

Two NEW variants; original RTN and full-AWQ seed-42 scores are reused.
Scaling only replays scaling recipes selected BEFORE clipping in the original
runner. Clipping only reoptimizes thresholds on pristine, unscaled FP16 blocks.
Both use original FP16 calibration propagation. Each worker loads one fresh
model. Original experiments are read only; new work resumes in ablation_v1/.
This is a quality experiment using simulated INT4 weights held in FP16.
"""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time

AWQ_SHA = 'eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'
RECOVERY_SHA = '799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c'
REPEAT_SHA = '25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf'
ORIGINAL_FP = 'c71961618ea5b34d1f638955b48597a32ceea0cdb15b5a1817683b40a2f0035b'
CALIB_SHA = 'e9a00470de324250b1e59a17e5c2252e5f28b95c7e63b2627586cae1178bc55b'
MODES = ('scaling_only', 'clipping_only')
DOMAINS = ('wikitext', 'biomedical')
FEATURE_FOR = {
    'self_attn.v_proj': 'self_attn.q_proj',
    'self_attn.o_proj': 'self_attn.o_proj',
    'mlp.gate_proj': 'mlp.gate_proj',
    'mlp.up_proj': 'mlp.gate_proj',
    'mlp.down_proj': 'mlp.down_proj',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def load_module(name, path, expected):
    require(sha(path) == expected, f'Helper has changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(root):
    root = Path(root)
    study = root / 'calibration_study'
    repeats = load_module('ablation_repeats', study / 'run_awq_repeats.py', REPEAT_SHA)
    root, study, original, base, protocol = repeats.context(root)
    manifest = read(root / 'awq_seed42/manifest.json')
    require(manifest['fingerprint'] == ORIGINAL_FP ==
            original['original_comparison']['awq']['implementation_fingerprint'],
            'Original AWQ recipe identity differs.')
    require(manifest['metadata']['baseline'] == base, 'FP16 reference changed.')
    require(manifest['group_size'] == original['original_comparison']['rtn']['group_size'] == 128,
            'Quantization group sizes differ.')
    require(manifest['metadata']['calibration']['tokens_sha256'] == CALIB_SHA,
            'Original calibration draw changed.')
    recipe_hashes = {f'block_{i:02d}.pt': sha(root / 'awq_seed42' / f'block_{i:02d}.pt')
                     for i in range(28)}
    return root, study, original, base, protocol, manifest, recipe_hashes, repeats


def build_variant(model, mode, awq, output, fingerprint, original_dir,
                  original_fingerprint, hidden=None, kwargs=None, group_size=128):
    """Mutate a freshly restored FP16 model; supports tiny CPU validation too."""
    import torch
    require(mode in MODES, 'Unknown ablation variant.')
    output, original_dir = Path(output), Path(original_dir)
    output.mkdir(parents=True, exist_ok=True)
    blocks = model.model.layers
    if mode == 'clipping_only':
        require(hidden is not None and kwargs is not None, 'Clipping needs calibration inputs.')
        require(kwargs.get('past_key_values') is None, 'Unexpected KV cache.')
        hidden = hidden.detach().cpu()
    summaries, quantized = [], []
    with torch.no_grad():
        for i, block in enumerate(blocks):
            started = time.perf_counter()
            print(f'[{mode}] Block {i+1}/{len(blocks)}', flush=True)
            if mode == 'scaling_only':
                recipe = torch.load(original_dir / f'block_{i:02d}.pt',
                                    map_location='cpu', weights_only=True)
                require(recipe['fingerprint'] == original_fingerprint and recipe['index'] == i,
                        'Original scaling recipe does not match.')
                expected = [(previous, names, feature) for _, previous, names, feature, _
                            in awq.scale_specs(block)]
                actual = [(s['previous'], s['layers'], s['feature']) for s in recipe['scales']]
                require(actual == expected, 'Scaling recipe structure differs.')
                for entry in recipe['scales']:
                    require(torch.isfinite(entry['scales']).all().item() and
                            (entry['scales'] > 0).all().item(), 'Invalid saved scales.')
                awq.apply_scales(block, recipe['scales'])
                # Intentionally do not load/apply the full-AWQ clipping thresholds.
                info = {'block': i, 'scale_search': recipe['summary']['scale_search'],
                        'clip_search': {}, 'scales_reused_from_full_awq': True}
            else:
                checkpoint = output / f'block_{i:02d}.pt'
                # This block is pristine FP16 here. Its outputs, computed before
                # any clipping/quantization, are propagated to the next block.
                next_hidden, features = awq.collect_features(
                    block, hidden, kwargs, collect=not checkpoint.exists())
                if checkpoint.exists():
                    recipe = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    require(recipe['fingerprint'] == fingerprint and recipe['index'] == i and
                            recipe['scales'] == [], 'Clipping checkpoint identity differs.')
                    require([e['name'] for e in recipe['clips']] == list(FEATURE_FOR),
                            'Clipping checkpoint targets differ.')
                    info = recipe['summary']
                    print('  Restored saved clipping thresholds.', flush=True)
                else:
                    entries, logs = [], {}
                    for name, feature in FEATURE_FOR.items():
                        print(f'  Searching unscaled {name}...', flush=True)
                        limits, log = awq.search_clip(
                            block.get_submodule(name).weight, features[feature], group_size)
                        entries.append({'name': name, 'limits': limits})
                        logs[name] = log
                    info = {'block': i, 'scale_search': {}, 'clip_search': logs,
                            'clipping_search_on': 'original unscaled FP16 weights and features'}
                    recipe = {'fingerprint': fingerprint, 'index': i,
                              'scales': [], 'clips': entries, 'summary': info}
                    awq.atomic_torch_save(checkpoint, recipe)
                awq.apply_clips(block, recipe['clips'], group_size)
                hidden = next_hidden
                del features, next_hidden
            awq.quantize_block(block, group_size)
            for name, layer in block.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    require(torch.isfinite(layer.weight).all().item(), 'Non-finite quantized weight.')
                    quantized.append(f'model.layers.{i}.{name}')
            summaries.append(info)
            atomic_json(output / 'progress.json', {'mode': mode, 'fingerprint': fingerprint,
                        'completed_blocks': i+1, 'total_blocks': len(blocks)})
            print(f'  Finished block in {time.perf_counter()-started:.1f}s.', flush=True)
            del recipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    summary = {'mode': mode, 'fingerprint': fingerprint, 'complete': True,
               'completed_blocks': len(blocks), 'quantized_modules': quantized, 'blocks': summaries}
    atomic_json(output / 'ablation_summary.json', summary)
    return summary


def validate_scores(results, protocol):
    require(set(results) <= set(DOMAINS), 'Unknown saved evaluation.')
    for domain, value in results.items():
        prefix = 'wiki' if domain == 'wikitext' else 'biomedical'
        require(value['scored_tokens'] == protocol[prefix+'_scored_tokens'] and
                math.isfinite(value['perplexity']) and value['perplexity'] > 0,
                f'Invalid {domain} result.')


def worker(root, mode):
    import torch
    import transformers
    root, study, original, base, protocol, manifest, recipe_hashes, repeats = context(root)
    require(mode in MODES, 'Unknown ablation variant.')
    require(torch.cuda.is_available(), 'Choose a GPU runtime in Colab.')
    env = original['original_comparison']['environment']
    require(str(torch.__version__) == env['torch'],
            f"PyTorch changed: {torch.__version__}; expected {env['torch']}. Report this message.")
    require(transformers.__version__ == env['transformers'],
            f"Install transformers=={env['transformers']} and rerun this helper.")
    require(torch.cuda.get_device_name(0) == manifest['gpu'], 'Use the same Tesla T4 GPU.')
    wiki = study / 'repeats_v1/data/wikitext'
    bio = study / 'pubmedqa_contexts_v1'
    calibration = torch.load(wiki / 'seed_42/calibration_tokens.pt', map_location='cpu', weights_only=True)
    require(tuple(calibration.shape) == (128,512) and repeats.token_hash(calibration) == CALIB_SHA,
            'WikiText seed-42 calibration tokens differ.')
    tokens = {d: torch.load(p / 'evaluation_tokens.pt', map_location='cpu', weights_only=True)
              for d, p in [('wikitext', wiki), ('biomedical', bio)]}
    for domain, ids in tokens.items():
        prefix = 'wiki' if domain == 'wikitext' else 'biomedical'
        require(tuple(ids.shape) == (1, protocol[prefix+'_scored_tokens']+1) and
                repeats.token_hash(ids) == protocol[prefix+'_tokens_sha256'],
                f'{domain} evaluation tokens differ.')
    output = study / 'ablation_v1' / mode
    settings = {
        'version': 'awq-component-ablation-v1', 'variant': mode,
        'model': base['model'], 'model_revision': base['model_revision'],
        'calibration': manifest['metadata']['calibration'], 'evaluation_protocol': protocol,
        'group_size': 128, 'precision': 'W4A16', 'quantizer': 'uniform_asymmetric',
        'quantizer_arithmetic': 'float32', 'minimum_group_range': 1e-5,
        'representation': 'simulated_4bit_weights_stored_as_fp16',
        'calibration_propagation': 'original FP16 outputs',
        'scaling_policy': 'reuse original pre-clipping scale search' if mode=='scaling_only' else 'disabled',
        'clipping_policy': 'disabled' if mode=='scaling_only' else 'fresh search on unscaled FP16 weights and features',
        'clip_exclusions': ['self_attn.q_proj', 'self_attn.k_proj'],
        'clip_grid': manifest['clip_grid'], 'clip_sample_tokens': 512,
        'source_awq_fingerprint': ORIGINAL_FP, 'source_recipe_sha256': recipe_hashes,
        'source_comparison_sha256': sha(study / 'domain_comparison_seed42.json'),
        'awq_implementation_sha256': AWQ_SHA, 'recovery_implementation_sha256': RECOVERY_SHA,
        'repeat_implementation_sha256': REPEAT_SHA, 'ablation_implementation_sha256': sha(__file__),
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'matmul_allow_tf32': False,
    }
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    manifest_new = {'fingerprint': fingerprint, 'settings': settings}
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        require(read(manifest_path) == manifest_new, 'Ablation settings changed; saved work was not overwritten.')
    atomic_json(manifest_path, manifest_new)
    result_path = output / 'domain_evaluation.json'
    result = {'fingerprint': fingerprint, 'settings': settings, 'results': {}}
    if result_path.exists():
        result = read(result_path)
        require(result['fingerprint'] == fingerprint and result['settings'] == settings, 'Saved results differ.')
        validate_scores(result['results'], protocol)
        if set(result['results']) == set(DOMAINS):
            print(f'Reusing completed {mode}; no GPU computation needed.', flush=True)
            return
    awq = load_module('ablation_awq', root / 'awq_seed42/awq_qwen_runner.py', AWQ_SHA)
    recovery = load_module('ablation_recovery', study / 'recover_awq_biomedical.py', RECOVERY_SHA)
    packed = root / 'awq_seed42/packed_storage_v1'
    weights = packed / 'fp16_weights.pt'
    require(weights.stat().st_size == read(packed / 'packed_comparison.json')['packed_storage']['fp16']['file_bytes'],
            'Saved FP16 weight file size changed.')
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f'\nSTART {mode}: loading original FP16 weights.', flush=True)
    started = time.perf_counter()
    model = recovery.load_original(packed / 'model_config.json', weights, base)
    require(len(model.model.layers) == 28, 'Unexpected model depth.')
    hidden = kwargs = None
    if mode == 'clipping_only':
        hidden, kwargs = repeats.capture_inputs(model, calibration)
        require(tuple(hidden.shape) == (128,512,1536), 'Captured input shape differs.')
    summary = build_variant(model, mode, awq, output, fingerprint, root / 'awq_seed42',
                            ORIGINAL_FP, hidden, kwargs)
    require(len(summary['quantized_modules']) == 196, 'Quantized module count differs.')
    require(summary['quantized_modules'] == original['original_comparison']['rtn']['quantized_modules'],
            'Quantized module names differ from RTN.')
    del hidden, kwargs, calibration
    gc.collect()
    torch.cuda.empty_cache()
    atomic_json(result_path, result)
    # The original evaluator's progress-bar caption says Biomedical. Replace only
    # its display factory; all loss, masking, token counting and PPL code is unchanged.
    from tqdm.auto import tqdm as original_tqdm
    for domain in DOMAINS:
        if domain in result['results']:
            print(f'Reusing saved {domain} evaluation.', flush=True)
            continue
        print(f'Evaluating {mode} on {domain}...', flush=True)
        def labeled_tqdm(*args, **kwargs):
            kwargs['desc'] = f'{mode}: {domain}'
            kwargs['mininterval'] = 10.0
            return original_tqdm(*args, **kwargs)
        recovery.tqdm = labeled_tqdm
        result['results'][domain] = recovery.evaluate(model, tokens[domain], base['context_length'], base['stride'])
        validate_scores(result['results'], protocol)
        atomic_json(result_path, result)
        print(f"Saved {domain}: perplexity={result['results'][domain]['perplexity']:.6f}", flush=True)
    result['elapsed_seconds_this_invocation'] = time.perf_counter()-started
    atomic_json(result_path, result)
    print(f'FINISHED {mode}. GPU memory is released when this process exits.', flush=True)


def comparison_rows(original, new_results):
    rows = {}
    old = original['original_comparison']
    bio = original['biomedical_baselines']['results']
    for name, wk, bk in [('fp16','fp16','fp16'), ('rtn','rtn','rtn'),
                         ('full_awq','awq','awq_wikitext_seed42')]:
        rows[name] = {'wikitext': {'perplexity': old[wk]['perplexity'], 'scored_tokens': old[wk]['scored_tokens']},
                      'biomedical': {'perplexity': bio[bk]['perplexity'], 'scored_tokens': bio[bk]['scored_tokens']}}
    for mode in MODES:
        rows[mode] = new_results[mode]['results']
    return {k: rows[k] for k in ('fp16','rtn','scaling_only','clipping_only','full_awq')}


def effects_for(rows, domain):
    p = {k: v[domain]['perplexity'] for k,v in rows.items()}
    pairs = {'scaling_without_clipping': ('rtn','scaling_only'),
             'clipping_without_scaling': ('rtn','clipping_only'),
             'clipping_after_scaling': ('scaling_only','full_awq'),
             'scaling_with_clipping_reoptimized': ('clipping_only','full_awq')}
    effects = {label: {'reference': a, 'variant': b,
                      'ppl_change': p[b]-p[a], 'ppl_change_percent': 100*(p[b]/p[a]-1),
                      'mean_nll_change_nats': math.log(p[b])-math.log(p[a])}
               for label,(a,b) in pairs.items()}
    effects['interaction_mean_nll_nats'] = (math.log(p['full_awq'])-math.log(p['scaling_only'])
                                           -math.log(p['clipping_only'])+math.log(p['rtn']))
    return effects


def summarize(root):
    root, study, original, base, protocol, manifest, recipe_hashes, _ = context(root)
    output = study / 'ablation_v1'
    results = {}
    for mode in MODES:
        result = read(output / mode / 'domain_evaluation.json')
        settings = result['settings']
        require(settings['variant'] == mode and settings['model_revision'] == base['model_revision'] and
                settings['calibration'] == manifest['metadata']['calibration'] and
                settings['evaluation_protocol'] == protocol and settings['source_recipe_sha256'] == recipe_hashes and
                settings['source_comparison_sha256'] == sha(study / 'domain_comparison_seed42.json') and
                settings['ablation_implementation_sha256'] == sha(__file__), 'Ablation provenance differs.')
        require(set(result['results']) == set(DOMAINS), f'{mode} is not finished.')
        validate_scores(result['results'], protocol)
        results[mode] = result
    rows = comparison_rows(original, results)
    for entry in rows.values():
        validate_scores(entry, protocol)
    report = {'model': base['model'], 'model_revision': base['model_revision'],
              'calibration_domain': 'wikitext', 'calibration_seed': 42,
              'calibration': manifest['metadata']['calibration'], 'evaluation_protocol': protocol,
              'rows': rows, 'component_effects': {d: effects_for(rows,d) for d in DOMAINS},
              'new_runs': results, 'original_seed42_comparison': original,
              'interpretation': [
                  'Negative change means lower perplexity or lower mean token NLL.',
                  'Interaction is full - scaling_only - clipping_only + RTN in mean token NLL; negative is beyond additive reductions in that metric.',
                  'Scaling choices are reused because the original search precedes clipping and propagates original FP16 outputs.',
                  'Clipping-only thresholds are searched anew on unscaled weights and activations; they differ from full AWQ thresholds.',
                  'One calibration draw: descriptive component ablation, not a statistical significance claim.',
                  'Same adapted AWQ implementation and 196 decoder linear modules; Q/K excluded from clipping in both clipping variants.',
                  'Quality only: simulated INT4 values remain stored as FP16; no new memory or speed measurements.',
                  'Biomedical text perplexity is not medical question-answering accuracy.',
              ]}
    path = output / 'scaling_clipping_ablation.json'
    atomic_json(path, report)
    csv_path = output / 'scaling_clipping_ablation.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant', 'wikitext_perplexity', 'biomedical_perplexity'])
        for name, scores in rows.items():
            writer.writerow([name, scores['wikitext']['perplexity'], scores['biomedical']['perplexity']])
    print('\nCOMPLETE: lower perplexity is better.', flush=True)
    for name, scores in rows.items():
        print(f"{name:15s} WikiText={scores['wikitext']['perplexity']:.6f}  Biomedical={scores['biomedical']['perplexity']:.6f}", flush=True)
    print(f'\nSaved: {path}\nSaved: {csv_path}', flush=True)


def run_child(command, label, heartbeat_seconds=30):
    """Forward child output and keep long Drive reads visibly alive in Colab."""
    import queue
    import threading
    messages = queue.Queue()
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    def reader():
        try:
            for line in process.stdout:
                messages.put(line)
        finally:
            messages.put(None)
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    while True:
        try:
            line = messages.get(timeout=heartbeat_seconds)
        except queue.Empty:
            print(f'[{label}] Process is still running; waiting for its next progress message '
                  f'({(time.perf_counter()-started)/60:.1f} minutes elapsed).', flush=True)
            continue
        if line is None:
            break
        print(line, end='', flush=True)
    code = process.wait()
    thread.join()
    process.stdout.close()
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--stage', choices=('all','worker','summarize'), default='all')
    parser.add_argument('--variant', choices=MODES)
    args = parser.parse_args()
    if args.stage == 'worker':
        require(args.variant in MODES, '--variant is required for a worker.')
        worker(args.project, args.variant)
    elif args.stage == 'summarize':
        summarize(args.project)
    else:
        # Colab is Linux. Prevent two notebook launches from writing the same
        # checkpoint directory at once; the OS releases this lock on exit.
        import fcntl
        lock_dir = Path(args.project) / 'calibration_study/ablation_v1'
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock = (lock_dir / '.run.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('An ablation run is already active. Wait for it or stop its notebook cell.')
        print('Two new variants. Existing FP16, RTN and full AWQ results will be reused.', flush=True)
        for mode in MODES:
            run_child([sys.executable, '-u', str(Path(__file__).resolve()),
                       '--project', args.project, '--stage', 'worker', '--variant', mode], mode)
        summarize(args.project)


if __name__ == '__main__':
    main()
