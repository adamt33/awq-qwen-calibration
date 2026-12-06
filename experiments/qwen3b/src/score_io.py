"""Unchanged PIQA encoding and scoring functions from the earlier Qwen study. No model is loaded on import."""
import hashlib, json, math, time
from pathlib import Path
SAVE_EVERY = 50


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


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
