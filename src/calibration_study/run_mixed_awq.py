"""Fixed-budget 50/50 calibration baseline for the saved Qwen2.5 experiment.

Uses the original, unchanged AWQ implementation and existing seed-42 training
samples. Interleaves the first 64 WikiText and first 64 biomedical sequences.
No new scale objective, test-set selection, training, or quantizer changes.
Runs calibration, perplexity and PIQA in separate processes with checkpoints.
Old results are read only; new results live in calibration_study/mixed_awq_seed42.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time

PIQA_SHA = '487c3e5726ba0d8d33f4ced01614199ec18e2676908992afc8e13d61620fe4a8'
REPEAT_SHA = '25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf'
SOURCE_CALIB_HASHES = {
    'wikitext': 'e9a00470de324250b1e59a17e5c2252e5f28b95c7e63b2627586cae1178bc55b',
    'biomedical': '37d5071f62384b1e7a14cc47525abfa0767de133f49048f70ed994cec2402522',
}
DOMAINS = ('wikitext', 'biomedical')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def helpers(root):
    root = Path(root)
    path = root / 'calibration_study/run_piqa_evaluation.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == PIQA_SHA, 'The original PIQA helper changed.')
    spec = importlib.util.spec_from_file_location('mixed_piqa', path)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    repeats = p.load_module('mixed_repeats', root / 'calibration_study/run_awq_repeats.py', REPEAT_SHA)
    root, study, original, base, evaluation = repeats.context(root)
    _, _, comparison, old_manifest, provenance = p.context(root)
    require(base == comparison['fp16'], 'FP16 references differ.')
    output = study / 'mixed_awq_seed42'
    return p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance


def mix_calibration(wiki, bio):
    """Prefix sampling preserves the original seeded random ordering; no resampling."""
    import torch
    require(tuple(wiki.shape) == tuple(bio.shape) == (128, 512), 'Expected two saved 128-by-512 draws.')
    require(wiki.dtype == bio.dtype == torch.int64, 'Calibration tokens must be int64.')
    mixed = torch.stack((wiki[:64], bio[:64]), dim=1).reshape(128, 512).contiguous()
    require(torch.equal(mixed[0::2], wiki[:64]) and torch.equal(mixed[1::2], bio[:64]), 'Mixture ordering differs.')
    # The unchanged AWQ clip search selects 512 evenly spaced feature tokens.
    positions = range(0, mixed.numel(), max(1, mixed.numel()//512))
    labels = ['wikitext' if (position//512)%2 == 0 else 'biomedical' for position in list(positions)[:512]]
    require(labels.count('wikitext') == labels.count('biomedical') == 256, 'Clipping subsample is unbalanced.')
    return mixed


def piqa_reference(study, p):
    prepared = p.read(study / 'piqa_v1/prepared.json')
    report = p.read(study / 'piqa_v1/piqa_comparison.json')
    require(prepared['fingerprint'] == p.digest(prepared['settings']) == report['fingerprint'], 'PIQA reference differs.')
    require(prepared['settings'] == report['settings'] and
            prepared['settings']['script_sha256'] == PIQA_SHA and
            p.digest(prepared['examples']) == prepared['settings']['encoded_examples_sha256'] == p.ENCODED_SHA,
            'PIQA examples or scoring protocol changed.')
    require(prepared['settings']['provenance']['model_revision'] == p.REVISION and
            len(prepared['examples']) == 1838, 'PIQA model or question count differs.')
    return prepared, report


def prepare(root):
    import torch
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = helpers(root)
    source_dirs = {'wikitext': study / 'repeats_v1/data/wikitext',
                   'biomedical': study / 'pubmedqa_contexts_v1'}
    bio_summary = p.read(source_dirs['biomedical'] / 'biomedical_data_summary.json')
    require(bio_summary['checks']['shared_pmids'] == 0 and
            bio_summary['checks']['shared_normalized_exact_contexts'] == 0, 'Biomedical split overlap detected.')
    source_manifests, source_tokens = {}, {}
    for domain, directory in source_dirs.items():
        meta = p.read(directory / 'seed_42/calibration_manifest.json')
        tokens = torch.load(directory / 'seed_42/calibration_tokens.pt', map_location='cpu', weights_only=True)
        require(meta['seed'] == 42 and meta['samples'] == 128 and meta['sequence_length'] == 512 and
                meta['total_tokens'] == 65536 and meta['tokenizer_revision'] == base['model_revision'],
                f'{domain} calibration metadata differs.')
        require(repeats.token_hash(tokens) == meta['tokens_sha256'] == SOURCE_CALIB_HASHES[domain],
                f'{domain} calibration token identity differs.')
        reference = (p.read(directory / 'prepared.json')['calibrations']['42'] if domain == 'wikitext'
                     else bio_summary['calibrations']['42'])
        require(meta == reference and len(set(meta['block_indices'])) == 128, 'Calibration manifest differs.')
        source_manifests[domain], source_tokens[domain] = meta, tokens
        prefix = 'wiki' if domain == 'wikitext' else domain
        ids = torch.load(directory / 'evaluation_tokens.pt', map_location='cpu', weights_only=True)
        require(tuple(ids.shape) == (1, evaluation[prefix+'_scored_tokens']+1) and
                repeats.token_hash(ids) == evaluation[prefix+'_tokens_sha256'], 'Evaluation tokens changed.')
    mixed = mix_calibration(source_tokens['wikitext'], source_tokens['biomedical'])
    order = [{'domain': domain, 'source_row': i, 'source_block': source_manifests[domain]['block_indices'][i]}
             for i in range(64) for domain in DOMAINS]
    calibration = {
        'dataset': '50/50 WikiText training text and PubMedQA non-test article contexts',
        'seed': 42, 'samples': 128, 'sequence_length': 512, 'total_tokens': 65536,
        'sequences_per_domain': {'wikitext': 64, 'biomedical': 64},
        'tokens_per_domain': {'wikitext': 32768, 'biomedical': 32768},
        'sampling': 'first 64 rows of each original seed-42 random sample; alternate WikiText then biomedical',
        'source_calibrations': source_manifests, 'sequence_order': order,
        'clipping_sample_tokens_per_domain': {'wikitext': 256, 'biomedical': 256},
        'tokens_sha256': repeats.token_hash(mixed),
        'tokenizer': base['model'], 'tokenizer_revision': base['model_revision'],
        'add_special_tokens': False, 'mixture_chosen_without_new_evaluation_results': True,
    }
    piqa_data, piqa_old = piqa_reference(study, p)
    require(piqa_data['settings']['provenance'] == provenance, 'PIQA original checkpoint identity differs.')
    print('Verifying original saved FP16 weights; this Drive read may take a while...', flush=True)
    weight_hash = p.sha(root / 'awq_seed42/packed_storage_v1/fp16_weights.pt')
    require(weight_hash == piqa_data['settings']['fp16_weights_sha256'], 'Original saved FP16 weights changed.')
    settings = {
        'version': 'mixed-calibration-baseline-v1', 'model': base['model'], 'model_revision': base['model_revision'],
        'calibration': calibration, 'evaluation_protocol': evaluation,
        'original_checkpoint_provenance': provenance, 'original_fp16_weights_sha256': weight_hash,
        'original_domain_comparison_sha256': p.digest(original),
        'piqa_reference_fingerprint': piqa_data['fingerprint'], 'piqa_reference_report_sha256': p.digest(piqa_old),
        'awq_source_sha256': p.AWQ_SHA, 'recovery_source_sha256': p.RECOVERY_SHA,
        'repeat_source_sha256': REPEAT_SHA, 'piqa_source_sha256': PIQA_SHA, 'script_sha256': p.sha(__file__),
        'group_size': 128, 'scale_grid': old_manifest['scale_grid'], 'clip_grid': old_manifest['clip_grid'],
        'method': 'unchanged AWQ reimplementation: ordinary pooled reconstruction objective, scaling and clipping',
        'precision': 'W4A16', 'representation': 'simulated_4bit_weights_stored_as_fp16',
        'runtime': piqa_old['runtime'],
        'scope': 'one fixed calibration mixture; descriptive initial comparison, not a novel-method claim',
    }
    protocol = {'fingerprint': p.digest(settings), 'settings': settings}
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'protocol.json'
    if path.exists():
        require(p.read(path) == protocol, 'Mixed-run settings changed; existing results were not overwritten.')
    repeats.save_tensor(output / 'calibration_tokens.pt', mixed)
    p.atomic_json(output / 'calibration_manifest.json', calibration)
    p.atomic_json(path, protocol)
    print('Prepared 64 WikiText + 64 biomedical sequences: 65,536 tokens total.', flush=True)
    print('The existing AWQ algorithm, search grids and quantization settings are unchanged.', flush=True)


def load_protocol(root):
    h = helpers(root)
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    protocol = p.read(output / 'protocol.json')
    s = protocol['settings']
    require(protocol['fingerprint'] == p.digest(s) and s['script_sha256'] == p.sha(__file__) and
            s['original_domain_comparison_sha256'] == p.digest(original) and
            s['original_checkpoint_provenance'] == provenance and s['evaluation_protocol'] == evaluation,
            'Mixed-run protocol or original references changed.')
    require(p.read(output / 'calibration_manifest.json') == s['calibration'], 'Mixed calibration metadata changed.')
    return h, protocol


def environment(p, settings, minimum_free_gib):
    import torch
    import transformers
    require(torch.cuda.is_available(), 'Select a Tesla T4 GPU runtime, then rerun this cell.')
    expected = settings['runtime']
    actual = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
              'gpu': torch.cuda.get_device_name(0), 'attention': 'sdpa', 'dtype': 'float16',
              'matmul_allow_tf32': False, 'python': sys.version.split()[0]}
    require(actual == expected, f'Runtime differs from PIQA: current={actual}, expected={expected}. Report this message.')
    free, _ = torch.cuda.mem_get_info()
    require(free >= minimum_free_gib*1024**3,
            f'Need {minimum_free_gib} GiB free GPU memory. Restart the Colab session and run only this new cell.')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False


def checkpoint_info(output, protocol, p):
    """Validate a finished AWQ run without loading a GPU model."""
    s = protocol['settings']
    folder = output / 'awq'
    manifest, summary = p.read(folder/'manifest.json'), p.read(folder/'awq_summary.json')
    fields = {k:v for k,v in manifest.items() if k != 'fingerprint'}
    expected_fp = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    require(manifest['fingerprint'] == expected_fp and
            all(summary.get(k) == v for k,v in manifest.items()) and summary['complete'] and
            summary['completed_blocks'] == 28, 'Mixed AWQ checkpoint is incomplete or inconsistent.')
    require(manifest['metadata']['calibration'] == s['calibration'] and
            manifest['metadata']['baseline']['model_revision'] == s['model_revision'] and
            manifest['implementation_sha256'] == p.AWQ_SHA and manifest['group_size'] == 128 and
            manifest['scale_grid'] == s['scale_grid'] and manifest['clip_grid'] == s['clip_grid'] and
            manifest['torch'] == s['runtime']['torch'] and manifest['gpu'] == s['runtime']['gpu'] and
            manifest['input_shape'] == [128,512,1536], 'Mixed AWQ settings differ from the fixed protocol.')
    hashes = {f'block_{i:02d}.pt': p.sha(folder/f'block_{i:02d}.pt') for i in range(28)}
    info = {'protocol_fingerprint': protocol['fingerprint'], 'awq_fingerprint': expected_fp,
            'recipe_sha256': hashes,
            'sum_block_calibration_seconds': sum(b['elapsed_seconds'] for b in summary['blocks']),
            'timing_scope': 'sum of saved per-block feature collection, search, checks and quantization; excludes model loading and input capture'}
    saved = output / 'calibration_complete.json'
    if saved.exists():
        require(p.read(saved) == info, 'Saved AWQ recipes or timing summary changed.')
    else:
        p.atomic_json(saved, info)
    return info


def calibrate(root):
    import torch
    h, protocol = load_protocol(root)
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    if (output / 'awq/awq_summary.json').exists():
        checkpoint_info(output, protocol, p)
        print('Reusing completed mixed AWQ calibration. No new search.', flush=True)
        return
    environment(p, protocol['settings'], 10)
    calibration = torch.load(output/'calibration_tokens.pt', map_location='cpu', weights_only=True)
    require(tuple(calibration.shape) == (128,512) and
            repeats.token_hash(calibration) == protocol['settings']['calibration']['tokens_sha256'], 'Mixed tokens changed.')
    recovery = p.load_module('mixed_loader', study/'recover_awq_biomedical.py', p.RECOVERY_SHA)
    awq = p.load_module('mixed_awq_core', root/'awq_seed42/awq_qwen_runner.py', p.AWQ_SHA)
    packed = root / 'awq_seed42/packed_storage_v1'
    source = recovery.load_original(packed/'model_config.json', packed/'fp16_weights.pt', base)
    inputs, kwargs = repeats.capture_inputs(source, calibration)
    require(tuple(inputs.shape) == (128,512,1536), 'Captured calibration inputs differ.')
    print('Starting ordinary AWQ with the fixed 50/50 mixture. Progress saves after each block.', flush=True)
    quantized, _ = awq.run_awq(source, inputs, kwargs,
        metadata={'baseline': base, 'calibration': protocol['settings']['calibration']},
        output_dir=str(output/'awq'), group_size=128)
    del quantized, source, inputs, kwargs
    gc.collect(); torch.cuda.empty_cache()
    checkpoint_info(output, protocol, p)
    print('Mixed calibration complete. Evaluation follows in a fresh process.', flush=True)


def restore(h, protocol):
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    info = checkpoint_info(output, protocol, p)
    environment(p, protocol['settings'], 5)
    recovery = p.load_module('mixed_eval_loader', study/'recover_awq_biomedical.py', p.RECOVERY_SHA)
    awq = p.load_module('mixed_eval_awq', root/'awq_seed42/awq_qwen_runner.py', p.AWQ_SHA)
    packed = root / 'awq_seed42/packed_storage_v1'
    model = recovery.load_original(packed/'model_config.json', packed/'fp16_weights.pt', base)
    require(len(model.model.layers) == 28, 'Unexpected model layer count.')
    names = p.restore_variant(model, 'full_awq', awq, output/'awq', fingerprint=info['awq_fingerprint'])
    require(names == provenance['quantized_modules'], 'Quantized module scope differs.')
    return model, recovery, info


def validate_ppl(result, protocol):
    require(result['fingerprint'] == protocol['fingerprint'] and set(result['results']) <= set(DOMAINS),
            'Perplexity result identity differs.')
    for domain, row in result['results'].items():
        prefix = 'wiki' if domain == 'wikitext' else domain
        require(row['scored_tokens'] == protocol['settings']['evaluation_protocol'][prefix+'_scored_tokens'] and
                math.isfinite(row['perplexity']) and row['perplexity'] > 0, 'Invalid saved perplexity result.')


def evaluate_ppl(root):
    import torch
    from tqdm.auto import tqdm
    h, protocol = load_protocol(root)
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    path = output/'domain_evaluation.json'
    result = p.read(path) if path.exists() else {'fingerprint': protocol['fingerprint'], 'results': {}}
    validate_ppl(result, protocol)
    info = checkpoint_info(output, protocol, p)
    if 'awq_fingerprint' in result:
        require(result['awq_fingerprint'] == info['awq_fingerprint'], 'PPL checkpoint identity differs.')
    if set(result['results']) == set(DOMAINS):
        print('Both mixed-calibration perplexity evaluations are already complete.', flush=True)
        return
    model, recovery, info = restore(h, protocol)
    result['awq_fingerprint'] = info['awq_fingerprint']
    for domain, directory in [('wikitext', study/'repeats_v1/data/wikitext'),
                              ('biomedical', study/'pubmedqa_contexts_v1')]:
        if domain in result['results']:
            print(f'Reusing completed {domain} perplexity.', flush=True)
            continue
        ids = torch.load(directory/'evaluation_tokens.pt', map_location='cpu', weights_only=True)
        prefix = 'wiki' if domain == 'wikitext' else domain
        require(repeats.token_hash(ids) == evaluation[prefix+'_tokens_sha256'], 'Evaluation token identity differs.')
        def labeled_tqdm(*args, **kwargs):
            kwargs.update(desc=f'Mixed AWQ: {domain}', mininterval=10.0)
            return tqdm(*args, **kwargs)
        recovery.tqdm = labeled_tqdm
        result['results'][domain] = recovery.evaluate(model, ids, base['context_length'], base['stride'])
        validate_ppl(result, protocol)
        p.atomic_json(path, result)
        print(f"Saved {domain}: perplexity={result['results'][domain]['perplexity']:.6f}", flush=True)


def evaluate_piqa(root):
    h, protocol = load_protocol(root)
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    data, reference = piqa_reference(study, p)
    require(data['fingerprint'] == protocol['settings']['piqa_reference_fingerprint'] and
            p.digest(reference) == protocol['settings']['piqa_reference_report_sha256'], 'PIQA reference changed.')
    info = checkpoint_info(output, protocol, p)
    path = output/'piqa_predictions.json'
    result = {'mode': 'awq_mixed_seed42', 'fingerprint': protocol['fingerprint'],
              'piqa_reference_fingerprint': data['fingerprint'], 'awq_fingerprint': info['awq_fingerprint'],
              'runtime': protocol['settings']['runtime'], 'complete': False, 'predictions': []}
    if path.exists():
        saved = p.read(path)
        require(all(saved[k] == result[k] for k in result if k not in ('complete','predictions')), 'PIQA run identity changed.')
        result = saved
        p.validate_predictions(result['predictions'], data['examples'])
        require(result['complete'] == (len(result['predictions']) == len(data['examples'])), 'PIQA completion flag differs.')
        if result['complete']:
            require(result['metrics'] == p.metrics(result['predictions']), 'PIQA counts differ.')
            print('Mixed-calibration PIQA evaluation is already complete.', flush=True)
            return
    model, _, _ = restore(h, protocol)
    p.evaluate_questions(model, data['examples'], result, path, 'cuda:0', 'AWQ mixed')


def report(root):
    h, protocol = load_protocol(root)
    p, repeats, root, study, output, original, base, evaluation, old_manifest, provenance = h
    info = checkpoint_info(output, protocol, p)
    ppl = p.read(output/'domain_evaluation.json')
    validate_ppl(ppl, protocol)
    data, reference = piqa_reference(study, p)
    require(data['fingerprint'] == protocol['settings']['piqa_reference_fingerprint'] and
            p.digest(reference) == protocol['settings']['piqa_reference_report_sha256'], 'Reference PIQA report changed.')
    task = p.read(output/'piqa_predictions.json')
    p.validate_predictions(task['predictions'], data['examples'])
    require(set(ppl['results']) == set(DOMAINS) and ppl['awq_fingerprint'] == info['awq_fingerprint'] and
            task['fingerprint'] == protocol['fingerprint'] and task['awq_fingerprint'] == info['awq_fingerprint'] and
            task['piqa_reference_fingerprint'] == data['fingerprint'] and task['runtime'] == reference['runtime'] and
            task['complete'] and len(task['predictions']) == 1838 and task['metrics'] == p.metrics(task['predictions']),
            'Mixed evaluation is incomplete or inconsistent.')
    rows = {}
    for label, old_key, piqa_key in [('fp16','FP16','fp16'), ('rtn','RTN_4bit','rtn'),
            ('awq_wikitext_seed42','AWQ_WikiText_seed42','full_awq'),
            ('awq_biomedical_seed42','AWQ_PubMedQA_seed42',None)]:
        rows[label] = dict(original['rows'][old_key])
        rows[label]['piqa'] = reference['rows'][piqa_key] if piqa_key else None
    rows['awq_mixed_seed42'] = {d+'_perplexity': ppl['results'][d]['perplexity'] for d in DOMAINS}
    rows['awq_mixed_seed42']['piqa'] = task['metrics']
    pairs = {}
    for mode in ('fp16','rtn','full_awq'):
        prior = p.read(study/f'piqa_v1/{mode}/predictions.json')
        p.validate_predictions(prior['predictions'], data['examples'])
        require(prior['fingerprint'] == data['fingerprint'] and prior['complete'] and
                len(prior['predictions']) == 1838 and prior['metrics'] == reference['rows'][mode] ==
                p.metrics(prior['predictions']), 'Original PIQA predictions differ.')
        pairs['mixed_vs_'+mode] = p.paired_changes(prior['predictions'], task['predictions'])
    result = {'protocol': protocol, 'calibration_checkpoint': info, 'rows': rows, 'paired_piqa_comparisons': pairs,
        'mixed_domain_evaluation': ppl, 'mixed_piqa_metrics': task['metrics'],
        'limitations': [
            'Initial fixed 50/50 calibration mixture, seed 42 only; repeats are needed for calibration robustness claims.',
            'The AWQ algorithm is unchanged. This is the mixed-data baseline for a future scale-selection extension.',
            'Compare perplexities within each evaluation domain; raw perplexities across different corpora are not directly comparable.',
            'Biomedical evaluation uses article contexts only, not medical question-answer accuracy.',
            'Biomedical-only AWQ has no PIQA result here; its value is null, not zero.',
            'PIQA public validation uses the original independent scorer and fixed questions; no PIQA calibration or tuning.',
            'No new storage, GPU memory, or optimized-kernel speed measurement.',
            'Existing evaluation sets have already been inspected; later tuning needs separate development and confirmation data.',
        ]}
    path = output/'mixed_calibration_comparison.json'
    p.atomic_json(path, result)
    print('\nCOMPLETE: lower perplexity and higher PIQA accuracy are better.', flush=True)
    for name, row in rows.items():
        accuracy = f"{row['piqa']['acc_norm']:.2%}" if row['piqa'] else 'not evaluated'
        print(f"{name:25s} WikiText={row['wikitext_perplexity']:.6f}  Biomedical={row['biomedical_perplexity']:.6f}  PIQA={accuracy}", flush=True)
    print('Saved: '+str(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--stage', choices=('all','prepare','calibrate','ppl','piqa','report'), default='all')
    args = parser.parse_args()
    functions = {'prepare': prepare, 'calibrate': calibrate, 'ppl': evaluate_ppl, 'piqa': evaluate_piqa, 'report': report}
    if args.stage != 'all':
        functions[args.stage](args.project)
        return
    import fcntl
    p, _, _, _, output, *_ = helpers(args.project)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A mixed AWQ run is already active. Wait for it or stop its notebook cell.')
        for stage in ('prepare','calibrate','ppl','piqa','report'):
            p.run_child([sys.executable, '-u', str(Path(__file__).resolve()), '--project', args.project,
                         '--stage', stage], 'mixed '+stage)


if __name__ == '__main__':
    main()
