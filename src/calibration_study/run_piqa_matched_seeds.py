"""Complete the WikiText-versus-mixed PIQA comparison at seeds 42,123,456.

Restores already calibrated WikiText AWQ recipes for seeds 123 and 456.
Uses the unchanged saved PIQA scorer, questions, original weights and runtime.
Does not run AWQ calibration or overwrite any previous experiment.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import statistics
import sys

SEEDS = (42, 123, 456)
PIQA_SHA = '487c3e5726ba0d8d33f4ced01614199ec18e2676908992afc8e13d61620fe4a8'
OUTPUT = 'piqa_matched_seeds_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    path = Path(path)
    require(path.is_file(), f'Missing saved file: {path}. No new calibration was started.')
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def helper(root):
    path = Path(root) / 'calibration_study/run_piqa_evaluation.py'
    require(path.is_file(), f'Missing original PIQA helper: {path}')
    require(sha(path) == PIQA_SHA, 'The original PIQA scorer changed. Stop and share this message.')
    spec = importlib.util.spec_from_file_location('saved_piqa_scorer', path)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    return p


def validate_run(p, run, data, runtime, complete=True):
    p.validate_predictions(run['predictions'], data['examples'])
    n = len(run['predictions'])
    require(run['complete'] == (n == len(data['examples'])), 'Inconsistent completion flag.')
    require(run['runtime'] == runtime, 'Saved PIQA evaluation environments differ.')
    if complete:
        require(run['complete'] and n == 1838, 'A required PIQA run is incomplete.')
    if n:
        require(run['metrics'] == p.metrics(run['predictions']), 'Saved accuracy differs from predictions.')
    return run


def checkpoint(p, folder, original_manifest, base, seed, mixed=False):
    m = read(folder / 'manifest.json')
    summary = read(folder / 'awq_summary.json')
    fields = {k: v for k, v in m.items() if k != 'fingerprint'}
    fp = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    require(m['fingerprint'] == fp, f'Checkpoint manifest changed: {folder}')
    require(all(summary.get(k) == v for k, v in m.items()) and
            summary['complete'] and summary['completed_blocks'] == 28,
            f'AWQ calibration was not completed: {folder}')
    # Every algorithm/runtime field matches. Only the calibration source/draw differs.
    for k, v in original_manifest.items():
        if k not in ('fingerprint', 'metadata'):
            require(m.get(k) == v, f'AWQ setting {k!r} differs in {folder}.')
    require(m['metadata']['baseline'] == base, 'Original model/evaluation baseline differs.')
    cal = m['metadata']['calibration']
    require(cal['seed'] == seed and cal['samples'] == 128 and
            cal['sequence_length'] == 512 and cal['total_tokens'] == 65536,
            f'Calibration seed or token budget differs in {folder}.')
    require(cal['tokenizer_revision'] == p.REVISION and cal['add_special_tokens'] is False,
            'Calibration tokenizer settings differ.')
    if mixed:
        require(cal['sequences_per_domain'] == {'wikitext': 64, 'biomedical': 64},
                'Mixed calibration must use 64 sequences from each source.')
    else:
        require(cal['dataset'] == 'Salesforce/wikitext' and cal['split'] == 'train',
                'Expected WikiText training calibration.')
    hashes = {f'block_{i:02d}.pt': sha(folder / f'block_{i:02d}.pt') for i in range(28)}
    return {'directory': str(folder), 'fingerprint': fp, 'recipe_sha256': hashes,
            'calibration': cal}


def audit(root, verify_weight_bytes=False):
    root = Path(root)
    p = helper(root)
    _, _, comparison, original_manifest, provenance = p.context(root)
    study = root / 'calibration_study'
    data = read(study / 'piqa_v1/prepared.json')
    old = read(study / 'piqa_v1/piqa_comparison.json')
    require(data['fingerprint'] == p.digest(data['settings']) == old['fingerprint'] and
            data['settings'] == old['settings'], 'The saved PIQA protocol changed.')
    require(data['settings']['script_sha256'] == PIQA_SHA and
            data['settings']['provenance'] == provenance and
            data['settings']['encoded_examples_sha256'] == p.digest(data['examples']) == p.ENCODED_SHA and
            len(data['examples']) == 1838, 'The PIQA questions, tokenizer, or checkpoint changed.')
    originals = {}
    source_files = [study/'piqa_v1/prepared.json', study/'piqa_v1/piqa_comparison.json']
    for mode in ('fp16', 'rtn', 'full_awq'):
        path = study / f'piqa_v1/{mode}/predictions.json'
        run = validate_run(p, read(path), data, old['runtime'])
        require(run['mode'] == mode and run['fingerprint'] == data['fingerprint'] and
                run['metrics'] == old['rows'][mode], 'An original PIQA result changed.')
        originals[mode] = run
        source_files.append(path)
    wiki = {'42': checkpoint(p, root/'awq_seed42', original_manifest, comparison['fp16'], 42)}
    for seed in (123, 456):
        folder = study / f'repeats_v1/wikitext_seed{seed}'
        info = checkpoint(p, folder, original_manifest, comparison['fp16'], seed)
        prior = read(folder/'domain_evaluation.json')
        require(prior['awq_fingerprint'] == info['fingerprint'] and
                prior['settings']['calibration'] == info['calibration'] and
                prior['settings']['model_revision'] == p.REVISION,
                f'WikiText seed {seed} does not match the completed calibration study.')
        for k in ('torch', 'transformers', 'gpu'):
            require(prior['settings'][k] == old['runtime'][k], f'WikiText calibration {k} differs.')
        wiki[str(seed)] = info
        source_files.append(folder/'domain_evaluation.json')
    mixed = {}
    for seed in SEEDS:
        folder = study / f'mixed_awq_seed{seed}'
        rep = read(folder/'mixed_calibration_comparison.json')
        protocol = rep['protocol']
        s = protocol['settings']
        require(protocol['fingerprint'] == p.digest(s), 'Mixed protocol fingerprint differs.')
        info = checkpoint(p, folder/'awq', original_manifest, comparison['fp16'], seed, mixed=True)
        require(s['calibration'] == info['calibration'] and
                s['model'] == p.MODEL and s['model_revision'] == p.REVISION and
                s['piqa_source_sha256'] == PIQA_SHA and
                s['piqa_reference_fingerprint'] == data['fingerprint'] and
                s['piqa_reference_report_sha256'] == p.digest(old) and
                s['original_fp16_weights_sha256'] == data['settings']['fp16_weights_sha256'] and
                s['runtime'] == old['runtime'], 'Mixed and WikiText conditions differ.')
        # Match the WikiText source draw used to form this seed's mixture.
        source = s['calibration']['source_calibrations']['wikitext']
        require(source['tokens_sha256'] == wiki[str(seed)]['calibration']['tokens_sha256'] and
                source['seed'] == seed, 'The mixture used a different WikiText source draw.')
        run = validate_run(p, read(folder/'piqa_predictions.json'), data, old['runtime'])
        require(run['mode'] == f'awq_mixed_seed{seed}' and
                run['fingerprint'] == protocol['fingerprint'] and
                run['awq_fingerprint'] == info['fingerprint'] and
                run['piqa_reference_fingerprint'] == data['fingerprint'] and
                run['metrics'] == rep['mixed_piqa_metrics'] == rep['rows'][f'awq_mixed_seed{seed}']['piqa'],
                'Mixed PIQA predictions do not match their saved report.')
        require(rep['calibration_checkpoint']['recipe_sha256'] == info['recipe_sha256'],
                'Mixed checkpoint recipes changed after evaluation.')
        mixed[str(seed)] = run
        source_files.extend([folder/'mixed_calibration_comparison.json', folder/'piqa_predictions.json'])
    weights = root/'awq_seed42/packed_storage_v1/fp16_weights.pt'
    stat = weights.stat()
    if verify_weight_bytes:
        print('Checking original saved weights. This Drive read can take a few minutes...', flush=True)
        require(sha(weights) == data['settings']['fp16_weights_sha256'], 'Original FP16 weights changed.')
    settings = {
        'version': 'matched-piqa-seeds-v1', 'seeds': list(SEEDS),
        'model': p.MODEL, 'model_revision': p.REVISION,
        'piqa_reference_fingerprint': data['fingerprint'], 'runtime': old['runtime'],
        'calibration_tokens_per_model': 65536, 'group_size': 128,
        'n_questions': 1838, 'wiki_checkpoints': wiki,
        'fp16_weights_sha256': data['settings']['fp16_weights_sha256'],
        'fp16_weights_size': stat.st_size, 'fp16_weights_mtime_ns': stat.st_mtime_ns,
        'source_sha256': {str(f.relative_to(root)): sha(f) for f in source_files},
        'script_sha256': sha(__file__), 'piqa_scorer_sha256': PIQA_SHA,
        'original_primary_metric': data['settings']['primary_metric_predeclared'],
        'presentation_metric': 'acc',
    }
    return p, data, old, originals, mixed, {'fingerprint': p.digest(settings), 'settings': settings}


def prepare(root):
    p, _, _, _, _, protocol = audit(root, verify_weight_bytes=True)
    path = Path(root)/'calibration_study'/OUTPUT/'protocol.json'
    if path.exists():
        require(read(path) == protocol, 'New run settings differ from the saved matched study. Nothing overwritten.')
    else:
        p.atomic_json(path, protocol)
    print('AUDIT PASSED: same model, AWQ settings, token budget, questions, scorer and runtime.', flush=True)
    print('Reusing WikiText seed 42, all three mixed runs, FP16 and RTN.', flush=True)
    print('Only missing WikiText PIQA evaluations (seeds 123 and 456) will run.', flush=True)


def environment(expected):
    import torch
    import transformers
    require(torch.cuda.is_available(), 'Select a Tesla T4 GPU runtime in Colab.')
    torch.backends.cuda.matmul.allow_tf32 = False
    actual = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
              'gpu': torch.cuda.get_device_name(0), 'attention': 'sdpa', 'dtype': 'float16',
              'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'python': sys.version.split()[0]}
    require(actual == expected, f'Runtime mismatch. Current: {actual}; expected: {expected}. '
            'Keep the original runtime; share this message instead of bypassing the check.')
    free, _ = torch.cuda.mem_get_info()
    require(free >= 5*1024**3, 'Need at least 5 GiB free VRAM. Restart the Colab session and run only this cell.')
    torch.manual_seed(42)  # Execution RNG fixed; calibration seed is in the saved recipe.


def worker(root, seed):
    require(seed in (123, 456), 'Only WikiText seeds 123 and 456 need new evaluation.')
    root = Path(root)
    p, data, old, _, _, protocol = audit(root)
    out = root/'calibration_study'/OUTPUT
    require(read(out/'protocol.json') == protocol, 'Inputs or recipes changed after the audit.')
    s = protocol['settings']
    info = s['wiki_checkpoints'][str(seed)]
    identity = {'mode': f'awq_wikitext_seed{seed}', 'fingerprint': protocol['fingerprint'],
                'piqa_reference_fingerprint': data['fingerprint'],
                'awq_fingerprint': info['fingerprint'], 'runtime': old['runtime']}
    path = out/f'wikitext_seed{seed}/predictions.json'
    run = {**identity, 'complete': False, 'predictions': []}
    if path.exists():
        run = read(path)
        require(all(run.get(k) == v for k,v in identity.items()), 'Saved partial-run identity differs.')
        validate_run(p, run, data, old['runtime'], complete=False)
        if run['complete']:
            print(f'Reusing completed WikiText seed {seed} PIQA.', flush=True)
            return
    environment(old['runtime'])
    awq = p.load_module('matched_awq', root/'awq_seed42/awq_qwen_runner.py', p.AWQ_SHA)
    recovery = p.load_module('matched_loader', root/'calibration_study/recover_awq_biomedical.py', p.RECOVERY_SHA)
    packed = root/'awq_seed42/packed_storage_v1'
    base = read(root/'awq_seed42/quality_comparison.json')['fp16']
    model = recovery.load_original(packed/'model_config.json', packed/'fp16_weights.pt', base)
    names = p.restore_variant(model, 'full_awq', awq, Path(info['directory']),
                              group_size=128, fingerprint=info['fingerprint'])
    require(names == data['settings']['provenance']['quantized_modules'], 'Quantized modules differ.')
    model.eval()
    p.evaluate_questions(model, data['examples'], run, path, 'cuda:0', f'WikiText seed {seed}')
    print(f'FINISHED WikiText seed {seed}: accuracy={100*run["metrics"]["acc"]:.2f}%.', flush=True)


def summarize(values):
    require(len(values) == 3, 'Both AWQ methods require exactly three completed seeds.')
    return {'n_seeds': 3, 'mean_percent': 100*statistics.mean(values),
            'sample_sd_percentage_points': 100*statistics.stdev(values)}


def report(root):
    root = Path(root)
    p, data, old, original, mixed, protocol = audit(root)
    out = root/'calibration_study'/OUTPUT
    require(read(out/'protocol.json') == protocol, 'Matched-study protocol changed.')
    wiki = {'42': original['full_awq']}
    for seed in (123, 456):
        run = validate_run(p, read(out/f'wikitext_seed{seed}/predictions.json'), data, old['runtime'])
        require(run['mode'] == f'awq_wikitext_seed{seed}' and
                run['fingerprint'] == protocol['fingerprint'] and
                run['piqa_reference_fingerprint'] == data['fingerprint'] and
                run['awq_fingerprint'] == protocol['settings']['wiki_checkpoints'][str(seed)]['fingerprint'],
                'The new WikiText PIQA result has a different identity.')
        wiki[str(seed)] = run
    rows, stats, paired = [], {}, []
    for label, runs in [('WikiText AWQ', wiki), ('Mixed 50/50 AWQ', mixed)]:
        for seed in SEEDS:
            m = runs[str(seed)]['metrics']
            rows.append({'calibration': label, 'seed': seed, 'questions': 1838,
                         'acc_percent': 100*m['acc'], 'acc_norm_percent': 100*m['acc_norm']})
        stats[label] = {metric: summarize([runs[str(seed)]['metrics'][metric] for seed in SEEDS])
                        for metric in ('acc', 'acc_norm')}
    for seed in SEEDS:
        paired.append({'seed': seed, 'mixed_vs_wikitext': p.paired_changes(
            wiki[str(seed)]['predictions'], mixed[str(seed)]['predictions'])})
    result = {'protocol': protocol, 'per_seed': rows, 'statistics': stats,
              'baselines': {k: old['rows'][k] for k in ('fp16', 'rtn')}, 'paired_comparisons': paired,
              'notes': ['Both AWQ rows average the same calibration seeds: 42,123,456.',
                        'Every run uses the same 1838 PIQA questions; seeds change calibration selection.',
                        'SD is sample SD across calibration selections, not a confidence interval.',
                        'FP16 and RTN do not use these calibration selections; their existing scores are reused.',
                        'acc is the presentation accuracy. Original predeclared acc_norm is also retained.',
                        'This completes an existing comparison; the evaluation set has already been examined.']}
    p.atomic_json(out/'piqa_matched_comparison.json', result)
    with (out/'piqa_matched_per_seed.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out/'slide19_accuracy.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Configuration', 'Calibration seeds', 'Accuracy (%)', 'SD (percentage points)'])
        for key in ('fp16', 'rtn'):
            writer.writerow([key.upper(), 'not applicable', 100*old['rows'][key]['acc'], ''])
        for label in stats:
            m = stats[label]['acc']
            writer.writerow([label, '42,123,456', m['mean_percent'], m['sample_sd_percentage_points']])
    print('\nCOMPLETE: matched PIQA comparison. Higher accuracy is better.', flush=True)
    for key in ('fp16', 'rtn'):
        print(f'{key.upper():18s} {100*old["rows"][key]["acc"]:.2f}% (no calibration seeds)', flush=True)
    for label in stats:
        m = stats[label]['acc']
        print(f'{label:18s} {m["mean_percent"]:.2f}% +/- {m["sample_sd_percentage_points"]:.2f} percentage points', flush=True)
    print('Both AWQ rows: mean +/- sample SD across seeds 42, 123, 456.', flush=True)
    print('Saved: '+str(out/'piqa_matched_comparison.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--stage', choices=('all', 'prepare', 'evaluate', 'report'), default='all')
    parser.add_argument('--seed', type=int, choices=(123,456))
    args = parser.parse_args()
    if args.stage == 'prepare': return prepare(args.project)
    if args.stage == 'evaluate': return worker(args.project, args.seed)
    if args.stage == 'report': return report(args.project)
    import fcntl
    out = Path(args.project)/'calibration_study'/OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('This matched PIQA study is already running.')
        p = helper(args.project)
        environment(read(Path(args.project)/'calibration_study/piqa_v1/piqa_comparison.json')['runtime'])
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--project', args.project]
        p.run_child(command+['--stage','prepare'], 'Checking saved experiments')
        for seed in (123,456):
            p.run_child(command+['--stage','evaluate','--seed',str(seed)], f'WikiText seed {seed}')
        p.run_child(command+['--stage','report'], 'Matched comparison')


if __name__ == '__main__':
    main()
