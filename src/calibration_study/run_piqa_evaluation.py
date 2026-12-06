"""Resume-safe zero-shot PIQA evaluation of the saved Qwen2.5 project.

FP16, RTN and adapted full AWQ (WikiText calibration, seed 42). No calibration
search or training. Quantized values are dequantized and held in FP16 here.
Independent scorer following the pinned lm-evaluation-harness PIQA prompt and
acc/acc_norm definitions; this is not a run of that harness itself.
PIQA: Bisk et al., AAAI 2020; data license AFL-3.0.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
import urllib.request

MODEL = 'Qwen/Qwen2.5-1.5B'
REVISION = '8faed761d45a263340a0528343f099c05c9a4323'
AWQ_SHA = 'eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'
RECOVERY_SHA = '799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c'
ORIGINAL_FP = 'c71961618ea5b34d1f638955b48597a32ceea0cdb15b5a1817683b40a2f0035b'
HARNESS_REVISION = 'd6de81643928d653435c431bae19945d41d32520'
DATA_URL = 'https://yonatanbisk.com/piqa/data/'
DATA_HASHES = {
    'valid.jsonl': '93503cc97c679e459b065c3d13e848282e44b2a25213985bed3e5d458abef72d',
    'valid-labels.lst': 'b4192dc3a2a0363d9d60ccf79800cbbe2f32ebb17726efdde6970e0b8131bceb',
}
MODES = ('fp16', 'rtn', 'full_awq')
N_QUESTIONS = 1838
ENCODED_SHA = '5cee87a205c42a5caa3c3e2cfe7668528213cf6a067b662eb69d66a9f787e056'
PRIMARY = 'acc_norm'
SAVE_EVERY = 50


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def load_module(name, path, expected):
    require(sha(path) == expected, f'Saved helper changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(root):
    root = Path(root)
    original = root / 'awq_seed42'
    study = root / 'calibration_study'
    output = study / 'piqa_v1'
    comparison = read(original / 'quality_comparison.json')
    manifest = read(original / 'manifest.json')
    base = comparison['fp16']
    require(base['model'] == MODEL and base['model_revision'] == REVISION,
            'Unexpected model checkpoint.')
    require(manifest['metadata']['baseline'] == base and
            manifest['fingerprint'] == comparison['awq']['implementation_fingerprint'] == ORIGINAL_FP,
            'Saved AWQ identity differs.')
    require(manifest['group_size'] == comparison['rtn']['group_size'] == 128 and
            manifest['metadata']['calibration']['seed'] == 42,
            'Expected group-128 WikiText seed-42 AWQ.')
    require(sha(original / 'awq_qwen_runner.py') == manifest['implementation_sha256'] == AWQ_SHA,
            'AWQ implementation changed.')
    require(sha(study / 'recover_awq_biomedical.py') == RECOVERY_SHA, 'Recovery helper changed.')
    packed = original / 'packed_storage_v1'
    weights = packed / 'fp16_weights.pt'
    require(weights.stat().st_size == read(packed / 'packed_comparison.json')
            ['packed_storage']['fp16']['file_bytes'], 'Saved FP16 weights have an unexpected size.')
    provenance = {
        'model': MODEL, 'model_revision': REVISION,
        'original_awq_fingerprint': ORIGINAL_FP,
        'original_calibration': manifest['metadata']['calibration'],
        'awq_source_sha256': AWQ_SHA, 'recovery_source_sha256': RECOVERY_SHA,
        'model_config_sha256': sha(packed / 'model_config.json'),
        'recipe_sha256': {f'block_{i:02d}.pt': sha(original / f'block_{i:02d}.pt') for i in range(28)},
        'fp16_file_bytes': weights.stat().st_size,
        'quantized_modules': comparison['rtn']['quantized_modules'],
    }
    require(len(provenance['quantized_modules']) == 196, 'Expected 196 decoder linear modules.')
    return root, output, comparison, manifest, provenance


def get_documents(source):
    source = Path(source)
    source.mkdir(parents=True, exist_ok=True)
    for name, expected in DATA_HASHES.items():
        path = source / name
        if not path.exists():
            print(f'Downloading official PIQA {name}...', flush=True)
            with urllib.request.urlopen(DATA_URL + name, timeout=90) as response:
                data = response.read()
            require(hashlib.sha256(data).hexdigest() == expected, f'Official {name} changed; stopping.')
            tmp = path.with_name(name + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(path)
        require(sha(path) == expected, f'PIQA data hash differs: {name}')
    documents = [json.loads(line) for line in (source/'valid.jsonl').read_text(encoding='utf-8').splitlines()]
    labels = [int(line) for line in (source/'valid-labels.lst').read_text().splitlines()]
    require(len(documents) == len(labels) == N_QUESTIONS, 'Unexpected PIQA validation size.')
    for doc, label in zip(documents, labels):
        require(label in (0, 1) and all(isinstance(doc.get(k), str) and doc[k].strip()
                for k in ('goal', 'sol1', 'sol2')), 'Invalid PIQA example.')
        doc['label'] = label
    return documents


def encode_documents(documents, tokenizer):
    examples = []
    for i, doc in enumerate(documents):
        prompt = f"Question: {doc['goal']}\nAnswer:"
        context_ids = tokenizer.encode(prompt, add_special_tokens=False)
        require(bool(context_ids), 'Empty prompt.')
        choices = []
        for key in ('sol1', 'sol2'):
            full = tokenizer.encode(prompt + ' ' + doc[key], add_special_tokens=False)
            require(full[:len(context_ids)] == context_ids, f'Token boundary changed for question {i}; stopping.')
            completion = full[len(context_ids):]
            require(bool(completion) and len(full) <= 2048, 'Unexpected sequence length; no truncation permitted.')
            choices.append({'input_ids': full, 'context_tokens': len(context_ids),
                            'completion_tokens': len(completion), 'characters': len(doc[key])})
        examples.append({'index': i, 'question_sha256': digest(doc), 'label': doc['label'], 'choices': choices})
    return examples


def prepare(root):
    import transformers
    from transformers import AutoTokenizer
    root, output, comparison, manifest, provenance = context(root)
    require(transformers.__version__ == comparison['environment']['transformers'],
            'Install transformers==5.21.0 before running this helper.')
    docs = get_documents(output / 'source')
    print('Loading the original pinned tokenizer...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    examples = encode_documents(docs, tokenizer)
    require(digest(examples) == ENCODED_SHA, 'Tokenization differs from the verified pinned-tokenizer preparation.')
    settings = {
        'version': 'piqa-zero-shot-v1', 'provenance': provenance,
        'dataset': 'PIQA', 'split': 'validation', 'n_questions': len(examples),
        'data_source': DATA_URL, 'data_sha256': DATA_HASHES, 'data_license': 'AFL-3.0',
        'prompt_template': 'Question: {goal}\nAnswer:', 'continuation_prefix': ' ',
        'num_fewshot': 0, 'chat_template': False, 'add_special_tokens': False,
        'truncation': False, 'batch_size': 1, 'use_cache': False,
        'score': 'sum of FP32 log_softmax probabilities of continuation tokens only',
        'acc_rule': 'argmax of summed continuation log likelihood',
        'acc_norm_rule': 'argmax of summed log likelihood divided by Python len(original solution string)',
        'primary_metric_predeclared': PRIMARY, 'secondary_metric': 'acc',
        'tie_break': 'first choice', 'harness_reference_revision': HARNESS_REVISION,
        'harness_reference_url': 'https://github.com/EleutherAI/lm-evaluation-harness/tree/'+HARNESS_REVISION,
        'implementation': 'independent scorer; prompt and metric conventions follow referenced harness',
        'encoded_examples_sha256': digest(examples), 'tokenizer_revision': REVISION,
        'tokenizer_class': type(tokenizer).__name__, 'transformers': transformers.__version__,
        'script_sha256': sha(__file__), 'quantization_group_size': 128,
        'representation': 'FP16 or simulated INT4 values held as FP16; no speed or memory measurement',
    }
    print('Verifying the saved original weights (Drive reads may take a while)...', flush=True)
    settings['fp16_weights_sha256'] = sha(root / 'awq_seed42/packed_storage_v1/fp16_weights.pt')
    prepared = {'fingerprint': digest(settings), 'settings': settings, 'examples': examples}
    path = output / 'prepared.json'
    if path.exists():
        require(read(path) == prepared, 'PIQA inputs/settings changed. Existing results were not overwritten.')
    else:
        atomic_json(path, prepared)
    maximum = max(len(choice['input_ids']) for e in examples for choice in e['choices'])
    print(f'Prepared {len(examples)} questions; longest prompt + solution: {maximum} tokens. No truncation.', flush=True)


def restore_variant(model, mode, awq, recipe_dir, group_size=128, fingerprint=ORIGINAL_FP):
    import torch
    require(mode in MODES, 'Unknown model variant.')
    names = []
    if mode == 'fp16':
        return names
    with torch.no_grad():
        for i, block in enumerate(model.model.layers):
            if mode == 'full_awq':
                recipe = torch.load(Path(recipe_dir)/f'block_{i:02d}.pt', map_location='cpu', weights_only=True)
                require(recipe['fingerprint'] == fingerprint and recipe['index'] == i, 'AWQ recipe identity differs.')
                awq.apply_scales(block, recipe['scales'])
                awq.apply_clips(block, recipe['clips'], group_size)
                del recipe
            awq.quantize_block(block, group_size)
            for name, layer in block.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    require(torch.isfinite(layer.weight).all().item(), 'Non-finite quantized weights.')
                    names.append(f'model.layers.{i}.{name}')
            print(f'[{mode}] Restored block {i+1}/{len(model.model.layers)}', flush=True)
    return names


def score_choice(model, choice, device):
    import torch
    # Predict each continuation token from its preceding tokens. The final
    # input token is excluded because its next-token distribution is unused.
    tokens = torch.tensor(choice['input_ids'], dtype=torch.long, device=device)
    start = choice['context_tokens'] - 1
    with torch.inference_mode():
        logits = model(input_ids=tokens[:-1].unsqueeze(0), use_cache=False).logits
        relevant = logits[0, start:, :].float()
        targets = tokens[choice['context_tokens']:]
        require(relevant.shape[0] == targets.numel() == choice['completion_tokens'], 'Scoring mask differs.')
        values = relevant.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
        result = values.sum().item()
    require(math.isfinite(result), 'Non-finite continuation score.')
    return result


def prediction(example, scores):
    require(len(scores) == 2 and all(math.isfinite(s) for s in scores), 'Invalid answer scores.')
    normalized = [score / c['characters'] for score, c in zip(scores, example['choices'])]
    pred = int(scores[1] > scores[0])
    pred_norm = int(normalized[1] > normalized[0])
    return {'index': example['index'], 'question_sha256': example['question_sha256'],
            'label': example['label'], 'log_likelihood': scores, 'normalized_log_likelihood': normalized,
            'prediction_acc': pred, 'prediction_acc_norm': pred_norm,
            'correct_acc': pred == example['label'], 'correct_acc_norm': pred_norm == example['label'],
            'completion_tokens': [c['completion_tokens'] for c in example['choices']],
            'choice_characters': [c['characters'] for c in example['choices']]}


def validate_predictions(rows, examples):
    require(len(rows) <= len(examples), 'Too many saved predictions.')
    for row, example in zip(rows, examples):
        require(row == prediction(example, row['log_likelihood']), 'Saved prediction/order/label mismatch.')


def metrics(rows):
    n = len(rows)
    require(n > 0, 'No predictions to summarize.')
    out = {'n_questions': n}
    for metric in ('acc', 'acc_norm'):
        k = sum(r['correct_'+metric] for r in rows)
        p, z = k/n, 1.959963984540054
        denominator = 1+z*z/n
        center = (p+z*z/(2*n))/denominator
        radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
        out[metric] = p
        out[metric+'_correct'] = k
        out[metric+'_wilson95'] = [center-radius, center+radius]
    return out


def evaluate_questions(model, examples, result, path, device, mode):
    validate_predictions(result['predictions'], examples)
    start = len(result['predictions'])
    started = time.perf_counter()
    print(f'[{mode}] Evaluating from question {start+1}/{len(examples)}...', flush=True)
    for i in range(start, len(examples)):
        example = examples[i]
        scores = [score_choice(model, choice, device) for choice in example['choices']]
        result['predictions'].append(prediction(example, scores))
        if (i+1) % SAVE_EVERY == 0 or i+1 == len(examples):
            result['complete'] = i+1 == len(examples)
            result['metrics'] = metrics(result['predictions'])
            atomic_json(path, result)
            elapsed = time.perf_counter()-started
            remaining = elapsed/(i+1-start)*(len(examples)-i-1)/60
            print(f"[{mode}] Saved {i+1}/{len(examples)} | acc_norm={result['metrics']['acc_norm']:.2%} | "
                  f"estimated remaining for this model: {remaining:.1f} min", flush=True)


def worker(root, mode):
    import torch
    import transformers
    root, output, comparison, manifest, provenance = context(root)
    prepared = read(output / 'prepared.json')
    settings, examples = prepared['settings'], prepared['examples']
    require(prepared['fingerprint'] == digest(settings) and settings['provenance'] == provenance and
            settings['encoded_examples_sha256'] == digest(examples) and settings['script_sha256'] == sha(__file__),
            'Prepared inputs no longer match this run.')
    path = output / mode / 'predictions.json'
    result = {'mode': mode, 'fingerprint': prepared['fingerprint'], 'complete': False, 'predictions': []}
    if path.exists():
        result = read(path)
        require(result['mode'] == mode and result['fingerprint'] == prepared['fingerprint'], 'Saved run identity differs.')
        validate_predictions(result['predictions'], examples)
        require(result['complete'] == (len(result['predictions']) == len(examples)), 'Saved completion flag is inconsistent.')
        if len(result['predictions']) == len(examples) and result['complete']:
            print(f'Reusing completed {mode} results.', flush=True)
            return
    require(torch.cuda.is_available(), 'A GPU is required. Select a Tesla T4 Colab runtime, then rerun.')
    env = comparison['environment']
    require(str(torch.__version__) == env['torch'],
            f"PyTorch changed: {torch.__version__}; original was {env['torch']}. Report this message.")
    require(transformers.__version__ == env['transformers'], 'Install transformers==5.21.0 and rerun.')
    require(torch.cuda.get_device_name(0) == manifest['gpu'], 'Select the same Tesla T4 GPU used previously.')
    free, _ = torch.cuda.mem_get_info()
    require(free >= 5*1024**3, 'Less than 5 GiB of GPU memory is free. Restart the Colab session and run only the PIQA cell; earlier results are saved on Drive.')
    runtime = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
               'gpu': torch.cuda.get_device_name(0), 'attention': 'sdpa', 'dtype': 'float16',
               'matmul_allow_tf32': False, 'python': sys.version.split()[0]}
    if 'runtime' in result:
        require(result['runtime'] == runtime, 'Runtime changed within an unfinished evaluation.')
    result['runtime'] = runtime
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    awq = load_module('piqa_awq', root / 'awq_seed42/awq_qwen_runner.py', AWQ_SHA)
    recovery = load_module('piqa_recovery', root / 'calibration_study/recover_awq_biomedical.py', RECOVERY_SHA)
    packed = root / 'awq_seed42/packed_storage_v1'
    model = recovery.load_original(packed / 'model_config.json', packed / 'fp16_weights.pt', comparison['fp16'])
    require(len(model.model.layers) == 28, 'Unexpected model layer count.')
    names = restore_variant(model, mode, awq, root / 'awq_seed42')
    require(names == ([] if mode == 'fp16' else provenance['quantized_modules']), 'Quantized scope differs.')
    model.eval()
    evaluate_questions(model, examples, result, path, 'cuda:0', mode)
    print(f'FINISHED {mode}. Its GPU memory is released on process exit.', flush=True)


def paired_changes(reference, candidate):
    require(len(reference) == len(candidate) and len(reference)>0, 'Paired sample sizes differ.')
    output = {}
    for metric in ('acc', 'acc_norm'):
        counts = {'both_correct': 0, 'both_wrong': 0, 'reference_only_correct': 0, 'candidate_only_correct': 0}
        for a, b in zip(reference, candidate):
            require(a['index'] == b['index'] and a['question_sha256'] == b['question_sha256'], 'Unmatched examples.')
            left, right = a['correct_'+metric], b['correct_'+metric]
            key = ('both_correct' if left and right else 'both_wrong' if not left and not right
                   else 'reference_only_correct' if left else 'candidate_only_correct')
            counts[key] += 1
        counts['candidate_minus_reference_percentage_points'] = (
            100*(counts['candidate_only_correct']-counts['reference_only_correct'])/len(reference))
        output[metric] = counts
    return output


def report(root):
    output = Path(root) / 'calibration_study/piqa_v1'
    prepared = read(output / 'prepared.json')
    runs = {m: read(output / m / 'predictions.json') for m in MODES}
    for mode, run in runs.items():
        require(run['mode'] == mode and run['fingerprint'] == prepared['fingerprint'] and run['complete'] and
                len(run['predictions']) == N_QUESTIONS, f'{mode} evaluation is incomplete.')
        validate_predictions(run['predictions'], prepared['examples'])
        require(run['metrics'] == metrics(run['predictions']), 'Saved summary differs from predictions.')
    require(len({digest(r['runtime']) for r in runs.values()}) == 1, 'Model evaluation environments differ.')
    rows = {m: r['metrics'] for m, r in runs.items()}
    pairs = {b+'_vs_'+a: paired_changes(runs[a]['predictions'], runs[b]['predictions'])
             for a,b in [('fp16','rtn'), ('fp16','full_awq'), ('rtn','full_awq')]}
    combined = {'fingerprint': prepared['fingerprint'], 'settings': prepared['settings'], 'rows': rows,
                'runtime': runs['fp16']['runtime'], 'paired_comparisons': pairs,
                'prediction_files': {m: f'{m}/predictions.json' for m in MODES},
                'limitations': [
                    'PIQA public validation, used only for evaluation here; not the hidden test split.',
                    'Independent likelihood scorer follows the referenced prompt/metric conventions; not an official lm-eval run.',
                    'One model and one existing WikiText AWQ calibration draw (seed 42).',
                    'Wilson intervals describe individual accuracies; do not infer significance from their overlap.',
                    'No pretraining contamination audit; no general reasoning or medical QA claim.',
                    'Simulated quantization: no new compression or optimized-kernel speed measurements.',
                ]}
    atomic_json(output / 'piqa_comparison.json', combined)
    with (output / 'piqa_comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant', 'questions', 'acc_norm_correct', 'acc_norm_percent', 'acc_correct', 'acc_percent'])
        for mode, m in rows.items():
            writer.writerow([mode, m['n_questions'], m['acc_norm_correct'], 100*m['acc_norm'], m['acc_correct'], 100*m['acc']])
    print('\nCOMPLETE: higher PIQA accuracy is better. Primary metric: acc_norm.', flush=True)
    for mode, m in rows.items():
        print(f"{mode:12s} acc_norm={m['acc_norm']:.2%} ({m['acc_norm_correct']}/{N_QUESTIONS})  acc={m['acc']:.2%}", flush=True)
    print('Saved: '+str(output / 'piqa_comparison.json'), flush=True)


def run_child(command, label):
    import queue
    import threading
    messages = queue.Queue()
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
            line = messages.get(timeout=30)
        except queue.Empty:
            print(f'[{label}] Still running; {(time.perf_counter()-started)/60:.1f} min elapsed.', flush=True)
            continue
        if line is None:
            break
        print(line, end='', flush=True)
    code = process.wait()
    thread.join()
    process.stdout.close()
    require(code == 0, f'{label} stopped (exit {code}). Saved progress remains; report the error above.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--stage', choices=('all','prepare','report')+MODES, default='all')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.project)
    elif args.stage == 'report':
        report(args.project)
    elif args.stage in MODES:
        worker(args.project, args.stage)
    else:
        import fcntl
        output = Path(args.project) / 'calibration_study/piqa_v1'
        output.mkdir(parents=True, exist_ok=True)
        with (output / '.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('A PIQA run is already active. Wait for it or stop that notebook cell.')
            print('PIQA: original FP16, RTN and saved full AWQ. Each model runs in a separate process.', flush=True)
            for stage in ('prepare',)+MODES:
                run_child([sys.executable, '-u', str(Path(__file__).resolve()), '--project', args.project,
                           '--stage', stage], stage)
            report(args.project)


if __name__ == '__main__':
    main()
